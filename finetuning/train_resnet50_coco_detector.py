"""Fine-tune a COCO-pretrained ResNet-50 RetinaNet on YOLO-format wood boxes."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    RetinaNet_ResNet50_FPN_Weights, retinanet_resnet50_fpn,
)
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


def class_names(root):
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    return [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)


def augment_image(image, boxes, labels):
    """Apply paired flips and a small translation/scale to an image and its boxes."""
    width, height = image.size
    if random.random() < 0.5:
        image = TF.hflip(image)
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    if random.random() < 0.5:
        image = TF.vflip(image)
        boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
    if random.random() < 0.5:
        scale = random.uniform(0.9, 1.1)
        dx = round(random.uniform(-0.03, 0.03) * width)
        dy = round(random.uniform(-0.03, 0.03) * height)
        image = TF.affine(image, angle=0, translate=[dx, dy], scale=scale,
                          shear=[0, 0], interpolation=InterpolationMode.BILINEAR, fill=114)
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - width/2) * scale + width/2 + dx
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - height/2) * scale + height/2 + dy
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, labels = boxes[keep], labels[keep]
    return image, boxes, labels


class WoodBoxes(Dataset):
    def __init__(self, root, split, limit, seed, names, augment=False):
        self.augment = augment
        paths = sorted((root / "images" / split).glob("*.jpg"))
        random.Random(seed).shuffle(paths)
        self.paths = paths[:limit] if limit else paths
        if not self.paths:
            raise ValueError(f"No JPG images in {root / 'images' / split}")
        self.samples = []
        for path in self.paths:
            label_path = root / "labels" / split / f"{path.stem}.txt"
            with Image.open(path) as image:
                width, height = image.size
            boxes, labels = [], []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Expected YOLO class and xywh in {label_path}")
                cls = int(fields[0])
                x, y, w, h = map(float, fields[1:])
                if not 0 <= cls < len(names) or not all(map(math.isfinite, (x, y, w, h))):
                    raise ValueError(f"Invalid annotation in {label_path}")
                x1, y1 = max(0, (x-w/2)*width), max(0, (y-h/2)*height)
                x2, y2 = min(width, (x+w/2)*width), min(height, (y+h/2)*height)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Degenerate box in {label_path}")
                boxes.append([x1, y1, x2, y2])
                labels.append(cls)
            self.samples.append((width, height, boxes, labels))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
        _, _, boxes, labels = self.samples[index]
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)
        if self.augment:
            image, boxes, labels = augment_image(image, boxes, labels)
        return TF.to_tensor(image), {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(index, dtype=torch.int64),
        }


def freeze_batch_norm(module):
    # Match the normalization layers in torchvision's pretrained detector.
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=0.0))
        else:
            freeze_batch_norm(child)


def build_detector(num_classes, pretrained, min_size=357, max_size=1024):
    weights = RetinaNet_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model = retinanet_resnet50_fpn(
        weights=weights, weights_backbone=None, min_size=min_size, max_size=max_size,
        score_thresh=0.001, detections_per_img=100,
    )
    if not pretrained:
        freeze_batch_norm(model.backbone)
    # Keep the same trainable layers when loading a saved checkpoint.
    for name, parameter in model.backbone.body.named_parameters():
        if name.startswith(("conv1.", "bn1.", "layer1.")):
            parameter.requires_grad_(False)
    head = model.head.classification_head
    old = head.cls_logits
    head.cls_logits = nn.Conv2d(old.in_channels, head.num_anchors * num_classes,
                                kernel_size=3, stride=1, padding=1)
    nn.init.normal_(head.cls_logits.weight, std=0.01)
    nn.init.constant_(head.cls_logits.bias, -math.log(99.0))
    head.num_classes = num_classes
    return model


def collate(batch):
    return tuple(zip(*batch))


def evaluate(model, dataset, loader, device, names):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, annotations, detections = [], [], []
    for i, (width, height, boxes, labels) in enumerate(dataset.samples):
        images.append({"id": i, "width": width, "height": height})
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box
            annotations.append({"id": len(annotations)+1, "image_id": i,
                "category_id": label+1, "bbox": [x1, y1, x2-x1, y2-y1],
                "area": (x2-x1)*(y2-y1), "iscrowd": 0})
    categories = [{"id": i+1, "name": name} for i, name in enumerate(names)]
    model.eval()
    with torch.inference_mode():
        for batch_images, targets in loader:
            outputs = model([image.to(device) for image in batch_images])
            for output, target in zip(outputs, targets):
                image_id = int(target["image_id"])
                for box, label, score in zip(output["boxes"].cpu().tolist(),
                                              output["labels"].cpu().tolist(),
                                              output["scores"].cpu().tolist()):
                    x1, y1, x2, y2 = box
                    detections.append({"image_id": image_id, "category_id": label+1,
                        "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
    with contextlib.redirect_stdout(io.StringIO()):
        ground = COCO()
        ground.dataset = {"info": {}, "images": images, "annotations": annotations,
                          "categories": categories}
        ground.createIndex()
        if detections:
            predicted = ground.loadRes(detections)
        else:
            predicted = COCO()
            predicted.dataset = {"images": images, "annotations": [], "categories": categories}
            predicted.createIndex()
        evaluator = COCOeval(ground, predicted, "bbox")
        evaluator.params.imgIds = list(range(len(dataset)))
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    def metric(value):
        return float(value) if value >= 0 else None
    precision = evaluator.eval["precision"]
    per_class = {}
    for index, name in enumerate(names):
        values = precision[:, :, index, 0, -1]
        valid = values[values >= 0]
        per_class[name] = float(valid.mean()) if valid.size else None
    return {"images": len(dataset), "map": metric(evaluator.stats[0]),
            "map_50": metric(evaluator.stats[1]), "map_75": metric(evaluator.stats[2]),
            "mar_100": metric(evaluator.stats[8]), "per_class_ap": per_class}


def save_atomic(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    p.add_argument("--output", type=Path, default=Path("results/resnet50_coco_detection"))
    p.add_argument("--train", type=int, default=1200, help="Training image limit, 0 means all")
    p.add_argument("--eval", type=int, default=300, help="Validation/test limit, 0 means all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--min-size", type=int, default=357)
    p.add_argument("--max-size", type=int, default=1024)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--evaluate-test", action="store_true")
    args = p.parse_args()
    if min(args.train, args.eval, args.workers) < 0 or min(args.epochs, args.batch, args.min_size, args.max_size) < 1 or args.lr <= 0 or args.max_size < args.min_size:
        p.error("Invalid limits, sizes, learning rate or epoch count")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    names = class_names(args.data)
    train = WoodBoxes(args.data, "train", args.train, args.seed, names, augment=not args.no_augment)
    val = WoodBoxes(args.data, "val", args.eval, args.seed+1, names)
    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=args.batch, shuffle=shuffle,
                          num_workers=args.workers, collate_fn=collate)
    train_loader, val_loader = loader(train, True), loader(val)
    fingerprint = hashlib.sha256("\n".join(p.name for p in train.paths + val.paths).encode()).hexdigest()
    config = {"classes": names, "seed": args.seed, "batch": args.batch, "lr": args.lr,
              "min_size": args.min_size, "max_size": args.max_size, "split_hash": fingerprint,
              "augment": not args.no_augment}
    args.output.mkdir(parents=True, exist_ok=True)
    best_path, last_path = args.output / "best.pt", args.output / "last.pt"
    if not args.resume and (best_path.exists() or last_path.exists()):
        p.error("Output already has checkpoints. Use a new output directory or --resume.")
    model = build_detector(len(names), pretrained=not args.resume,
                           min_size=args.min_size, max_size=args.max_size).to(device)
    optimizer = torch.optim.SGD([v for v in model.parameters() if v.requires_grad],
                                lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)
    start, best, history = 0, -1.0, []
    if args.resume:
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["config"] != config:
            p.error("Resume configuration differs from the saved run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, history = state["epoch"], state["best"], state["history"]
    if start >= args.epochs:
        p.error("The checkpoint already reached the requested number of epochs.")
    for epoch in range(start, args.epochs):
        model.train()
        total, batches = 0.0, 0
        for images, targets in train_loader:
            images = [x.to(device) for x in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            total += loss.item()
            batches += 1
        metrics = evaluate(model, val, val_loader, device, names)
        score = metrics["map"]
        if score is None:
            raise RuntimeError("Validation has no annotated objects to evaluate.")
        history.append({"epoch": epoch+1, "train_loss": total/batches,
                        "val_map": score, "val_map_50": metrics["map_50"]})
        print(f"Epoch {epoch+1}/{args.epochs} loss={total/batches:.4f} val mAP={score:.4f}", flush=True)
        if score > best:
            best = score
            save_atomic({"model": model.state_dict(), "config": config, "epoch": epoch+1}, best_path)
            (args.output / "val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        scheduler.step()
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "config": config, "epoch": epoch+1,
                     "best": best, "history": history}, last_path)
        with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
    if args.evaluate_test:
        state = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        test = WoodBoxes(args.data, "test", args.eval, args.seed+2, names)
        metrics = evaluate(model, test, loader(test), device, names)
        (args.output / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("Test:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
