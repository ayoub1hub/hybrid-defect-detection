"""Train whole-image multi-label DL classifiers on the ML benchmark splits."""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             hamming_loss, precision_recall_curve, precision_score, recall_score)
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.dl.classifiers import build_classifier


class WoodImages(Dataset):
    def __init__(self, root, split, limit, seed, num_classes, transform):
        paths = sorted((root / "images" / split).glob("*.jpg"))
        random.Random(seed).shuffle(paths)
        self.paths = paths[:limit] if limit else paths
        self.targets = []
        self.transform = transform
        for path in self.paths:
            label = root / "labels" / split / (path.stem + ".txt")
            target = np.zeros(num_classes, dtype=np.float32)
            for line in label.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cls = int(line.split()[0])
                    if not 0 <= cls < num_classes:
                        raise ValueError(f"Invalid class in {label}")
                    target[cls] = 1
            self.targets.append(target)
        if not self.paths:
            raise ValueError(f"Empty split: {split}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            x = self.transform(image.convert("RGB"))
        return x, torch.from_numpy(self.targets[index])


def get_scores(model, loader, device):
    model.eval()
    scores, targets = [], []
    with torch.inference_mode():
        for x, y in loader:
            scores.append(model(x.to(device)).sigmoid().cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(scores), np.concatenate(targets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    p.add_argument("--output", type=Path, default=Path("results/dl_runs/local_run"))
    p.add_argument("--model", choices=[
        "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
        "resnet50_coco", "efficientnet_b0", "swin_t",
    ], default="resnet50")
    p.add_argument("--train", type=int, default=1200)
    p.add_argument("--eval", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--device", default="auto")
    p.add_argument("--scratch", action="store_true", help="Train without pretrained weights")
    a = p.parse_args()
    if min(a.train, a.eval) < 0 or min(a.epochs, a.batch, a.size) < 1:
        p.error("Invalid limits, epochs, batch or size")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    cfg = yaml.safe_load((a.data / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    transform = transforms.Compose([
        transforms.Resize((a.size, a.size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    datasets = {s: WoodImages(a.data, s, a.train if i == 0 else a.eval,
                             a.seed + i, len(names), transform)
                for i, s in enumerate(("train", "val", "test"))}
    loaders = {s: DataLoader(d, batch_size=a.batch, shuffle=s == "train", num_workers=0)
               for s, d in datasets.items()}
    out = a.output / a.model
    out.mkdir(parents=True, exist_ok=True)
    model = build_classifier(a.model, len(names), not a.scratch).to(device)
    positives = np.asarray(datasets["train"].targets).sum(axis=0)
    weight = np.clip((len(datasets["train"]) - positives) / np.maximum(positives, 1), 1, 20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    best = float("inf")
    checkpoint = out / "best.pt"
    for epoch in range(a.epochs):
        model.train()
        for x, y in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
        scores, truth = get_scores(model, loaders["val"], device)
        # Unweighted validation BCE selects the checkpoint.
        val_loss = nn.functional.binary_cross_entropy(
            torch.tensor(scores).clamp(1e-7, 1-1e-7), torch.tensor(truth)).item()
        print(f"Epoch {epoch+1}/{a.epochs} val_loss={val_loss:.5f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"state_dict": model.state_dict(), "model": a.model,
                        "classes": names, "size": a.size, "epoch": epoch + 1}, checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    val_scores, val_truth = get_scores(model, loaders["val"], device)
    thresholds = np.full(len(names), 0.5)
    for j in range(len(names)):
        y = val_truth[:, j]
        if min(int(y.sum()), int(len(y) - y.sum())) < 5:
            continue
        pval, rval, t = precision_recall_curve(y, val_scores[:, j])
        f = 2 * pval[:-1] * rval[:-1] / np.maximum(pval[:-1] + rval[:-1], 1e-12)
        thresholds[j] = t[int(np.argmax(f))]
    saved["thresholds"] = thresholds.tolist()
    torch.save(saved, checkpoint)
    rows = []
    for split in ("val", "test"):
        scores, truth = (val_scores, val_truth) if split == "val" else get_scores(model, loaders[split], device)
        pred = (scores >= thresholds).astype(np.uint8)
        rows.append(dict(model=a.model, split=split, images=len(truth),
            subset_accuracy=accuracy_score(truth, pred), hamming_loss=hamming_loss(truth, pred),
            precision_micro=precision_score(truth, pred, average="micro", zero_division=0),
            recall_micro=recall_score(truth, pred, average="micro", zero_division=0),
            f1_micro=f1_score(truth, pred, average="micro", zero_division=0),
            f1_macro=f1_score(truth, pred, average="macro", zero_division=0)))
        (out / f"{split}_report.txt").write_text(
            classification_report(truth, pred, target_names=names, zero_division=0), encoding="utf-8")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Results:", out.resolve())


if __name__ == "__main__":
    main()

