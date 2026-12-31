"""Train U-Net on true pixel masks prepared by prepare_wood_segmentation.py."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.segmentation.unet import UNet

IGNORE = 255


def image_tensor(array):
    tensor = torch.from_numpy(np.array(array, dtype=np.uint8, copy=True)).permute(2, 0, 1)
    return tensor.float().div_(127.5).sub_(1)


def read_manifest(root, split):
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = [dict(row) for row in csv.DictReader(f) if row["split"] == split]
    if not rows:
        raise ValueError(f"No prepared images for split {split}")
    for row in rows:
        row["boxes"] = json.loads(row["boxes"])
    return rows


def read_pair(image_root, mask_root, row):
    split, stem = row["split"], row["stem"]
    with Image.open(image_root / "images" / split / f"{stem}.jpg") as im:
        image = np.array(im.convert("RGB"))
    with Image.open(mask_root / "masks" / split / f"{stem}.png") as im:
        mask = np.array(im.convert("L"), dtype=np.uint8)
    if image.shape[:2] != mask.shape:
        raise ValueError(f"Image/mask size mismatch: {stem}")
    return image, mask


def crop_pair(image, mask, x, y, size):
    height, width = mask.shape
    out_image = np.zeros((size, size, 3), dtype=np.uint8)
    out_mask = np.full((size, size), IGNORE, dtype=np.uint8)
    part_image, part_mask = image[y:min(y+size, height), x:min(x+size, width)], mask[y:min(y+size, height), x:min(x+size, width)]
    h, w = part_mask.shape
    out_image[:h, :w] = part_image
    out_mask[:h, :w] = part_mask
    return out_image, out_mask


class PatchDataset(Dataset):
    def __init__(self, rows, image_root, mask_root, size, patches, class_weights):
        self.rows, self.image_root, self.mask_root = rows, image_root, mask_root
        self.size, self.patches, self.class_weights = size, patches, class_weights

    def __len__(self):
        return len(self.rows) * self.patches

    def __getitem__(self, index):
        row = self.rows[index // self.patches]
        image, mask = read_pair(self.image_root, self.mask_root, row)
        h, w = mask.shape
        max_x, max_y = max(0, w-self.size), max(0, h-self.size)
        if row["boxes"] and random.random() < 0.8:
            boxes = row["boxes"]
            box = random.choices(boxes, weights=[self.class_weights[int(b[0])] for b in boxes], k=1)[0]
            _, cx, cy, _, _ = box
            x = round(cx*w - self.size/2 + random.uniform(-0.2, 0.2)*self.size)
            y = round(cy*h - self.size/2 + random.uniform(-0.2, 0.2)*self.size)
            x, y = min(max(x, 0), max_x), min(max(y, 0), max_y)
        else:
            x, y = random.randint(0, max_x), random.randint(0, max_y)
        image, mask = crop_pair(image, mask, x, y, self.size)
        if random.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if random.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
        return image_tensor(image), torch.from_numpy(mask.copy()).long()


class TileDataset(Dataset):
    """Cover every original pixel once, including the right and bottom edges."""
    def __init__(self, rows, image_root, mask_root, size):
        self.rows, self.image_root, self.mask_root, self.size = rows, image_root, mask_root, size
        self.tiles, self.cached_index, self.cached_pair = [], None, None
        for index, row in enumerate(rows):
            with Image.open(image_root / "images" / row["split"] / f'{row["stem"]}.jpg') as im:
                w, h = im.size
            self.tiles.extend((index, x, y) for y in range(0, h, size) for x in range(0, w, size))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        row_index, x, y = self.tiles[index]
        if row_index != self.cached_index:
            self.cached_pair = read_pair(self.image_root, self.mask_root, self.rows[row_index])
            self.cached_index = row_index
        image, mask = crop_pair(*self.cached_pair, x, y, self.size)
        return image_tensor(image), torch.from_numpy(mask).long()


def weights_from_counts(counts):
    counts = np.asarray(counts, dtype=np.float64)
    positive = counts[counts > 0]
    if not positive.size:
        raise ValueError("Training masks have no pixels")
    weights = np.sqrt(np.median(positive) / np.maximum(counts, 1)).clip(0.1, 10)
    weights[counts == 0] = 0
    return weights


def loss_function(logits, target, weights):
    logits = logits.float()
    ce = F.cross_entropy(logits, target, weight=weights, ignore_index=IGNORE)
    valid = target != IGNORE
    safe = target.masked_fill(~valid, 0)
    truth = F.one_hot(safe, logits.shape[1]).permute(0, 3, 1, 2).float() * valid[:, None]
    probs = logits.softmax(dim=1) * valid[:, None]
    dims = (0, 2, 3)
    present = truth.sum(dims)[1:] > 0
    dice = (2 * (probs * truth).sum(dims) + 1) / (probs.sum(dims) + truth.sum(dims) + 1)
    return ce + (1 - dice[1:][present].mean() if present.any() else 0)


def metrics_from_confusion(confusion, classes):
    matrix = np.asarray(confusion, dtype=np.float64)
    tp = np.diag(matrix)
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    union, denom = support + predicted - tp, support + predicted
    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    dice = np.divide(2*tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)
    def value(x):
        return float(x) if np.isfinite(x) else None
    def mean_foreground(values):
        valid = values[1:][np.isfinite(values[1:])]
        return float(valid.mean()) if len(valid) else None
    # Collapse all defect types into one foreground class for localization.
    defect_tp = matrix[1:, 1:].sum()
    defect_fp, defect_fn = matrix[0, 1:].sum(), matrix[1:, 0].sum()
    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None
    return {"foreground_mean_iou": mean_foreground(iou),
            "foreground_mean_dice": mean_foreground(dice),
            "defect_binary": {
                "iou": ratio(defect_tp, defect_tp + defect_fp + defect_fn),
                "dice": ratio(2*defect_tp, 2*defect_tp + defect_fp + defect_fn),
                "precision": ratio(defect_tp, defect_tp + defect_fp),
                "recall": ratio(defect_tp, defect_tp + defect_fn),
            },
            "pixel_accuracy": float(tp.sum()/matrix.sum()) if matrix.sum() else None,
            "classes": [{"class": name, "iou": value(iou[i]), "dice": value(dice[i]),
                         "target_pixels": int(support[i]), "predicted_pixels": int(predicted[i])}
                        for i, name in enumerate(classes)]}


@torch.inference_mode()
def evaluate(model, loader, device, classes):
    model.eval()
    n = len(classes)
    confusion = torch.zeros(n*n, dtype=torch.int64, device=device)
    for images, masks in loader:
        masks = masks.to(device)
        predictions = model(images.to(device)).argmax(dim=1)
        valid = masks != IGNORE
        indices = masks[valid] * n + predictions[valid]
        confusion += torch.bincount(indices, minlength=n*n)
    matrix = confusion.reshape(n, n).cpu().numpy()
    return metrics_from_confusion(matrix, classes), matrix


def save_checkpoint(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, default=Path("data/wood_yolo"))
    p.add_argument("--masks", type=Path, default=Path("data/wood_segmentation"))
    p.add_argument("--output", type=Path, default=Path("results/unet"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch-size", type=int, default=512)
    p.add_argument("--patches", type=int, default=2, help="Random patches per training image per epoch")
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--validate-every", type=int, default=1, help="Evaluate validation every N epochs")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA")
    p.add_argument("--init-from", type=Path, help="Initialize weights from an earlier U-Net run")
    p.add_argument("--evaluate-test", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.batch, args.patch_size, args.patches, args.base, args.validate_every) < 1 or args.workers < 0 or args.patch_size % 16 or args.lr <= 0:
        p.error("Use positive settings and a patch size divisible by 16")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    cfg = json.loads((args.masks / "preparation.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    counts = json.loads((args.masks / "pixel_counts.json").read_text(encoding="utf-8"))["train"]
    weights = weights_from_counts(counts)
    train_rows = read_manifest(args.masks, "train")
    val_rows = read_manifest(args.masks, "val")
    train = PatchDataset(train_rows, args.images, args.masks, args.patch_size, args.patches, weights)
    val = TileDataset(val_rows, args.images, args.masks, args.patch_size)
    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                          pin_memory=device.type == "cuda")
    train_loader, val_loader = loader(train, True), loader(val)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "best.pt").exists() or (args.output / "last.pt").exists():
        p.error("Checkpoints already exist. Choose a new output directory.")
    model = UNet(len(classes), args.base).to(device)
    if args.init_from:
        initial = torch.load(args.init_from, map_location=device, weights_only=True)
        if initial.get("model") != "unet" or initial["classes"] != classes or initial["base"] != args.base:
            p.error("The initial checkpoint must have the same classes and base width.")
        model.load_state_dict(initial["state_dict"])
        del initial
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    run_config.update({"classes": classes, "device_used": str(device), "mixed_precision": amp,
                       "torch_version": str(torch.__version__)})
    (args.output / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    best, history = -1.0, []
    model_config = {"model": "unet", "classes": classes, "base": args.base,
                    "patch_size": args.patch_size, "normalization": "minus_one_to_one"}
    print(f"Device {device} | {len(train_rows)} train images | {len(val_rows)} val images | {len(val)} val tiles", flush=True)
    if args.init_from:
        metrics, matrix = evaluate(model, val_loader, device, classes)
        if metrics["foreground_mean_iou"] is not None:
            best = metrics["foreground_mean_iou"]
            history.append({"epoch": 0, "loss": None, "val_miou": best,
                            "val_dice": metrics["foreground_mean_dice"]})
            save_checkpoint({"state_dict": model.state_dict(), **model_config, "epoch": 0},
                            args.output / "best.pt")
            (args.output / "val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            np.save(args.output / "val_confusion.npy", matrix)
            print(f"Initial checkpoint mIoU={best:.4f}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, masks in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = loss_function(model(images.to(device)), masks.to(device), weight_tensor)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        metrics, matrix, score = None, None, None
        if (epoch+1) % args.validate_every == 0 or epoch+1 == args.epochs:
            metrics, matrix = evaluate(model, val_loader, device, classes)
            score = metrics["foreground_mean_iou"]
            if score is None:
                raise ValueError("Validation has no foreground pixels or predictions")
        row = {"epoch": epoch+1, "loss": total/len(train_loader), "val_miou": score,
               "val_dice": metrics["foreground_mean_dice"] if metrics else None}
        history.append(row)
        message = f"Epoch {epoch+1}/{args.epochs} loss={row['loss']:.4f}"
        if metrics:
            message += f" mIoU={score:.4f} Dice={row['val_dice']:.4f}"
        print(message, flush=True)
        state = {"state_dict": model.state_dict(), **model_config, "epoch": epoch+1}
        if score is not None and score > best:
            best = score
            save_checkpoint(state, args.output / "best.pt")
            (args.output / "val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            np.save(args.output / "val_confusion.npy", matrix)
        scheduler.step()
        save_checkpoint({**state, "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict()}, args.output / "last.pt")
        with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)
    if args.evaluate_test:
        best_state = torch.load(args.output / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best_state["state_dict"])
        test = TileDataset(read_manifest(args.masks, "test"), args.images, args.masks, args.patch_size)
        metrics, matrix = evaluate(model, loader(test), device, classes)
        (args.output / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        np.save(args.output / "test_confusion.npy", matrix)
        print("Test mIoU:", metrics["foreground_mean_iou"], "Dice:", metrics["foreground_mean_dice"], flush=True)


if __name__ == "__main__":
    main()
