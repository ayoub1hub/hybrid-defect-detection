"""Select a U-Net background logit margin on validation masks."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetuning.train_unet import IGNORE, TileDataset, metrics_from_confusion, read_manifest, save_checkpoint
from models.segmentation.inference import load_unet, pixel_labels


@torch.inference_mode()
def sweep(model, loader, device, classes, margins):
    n = len(classes)
    matrices = torch.zeros((len(margins), n*n), dtype=torch.int64, device=device)
    for images, targets in loader:
        targets = targets.to(device)
        logits = model(images.to(device))
        foreground, label = logits[:, 1:].max(dim=1)
        delta = foreground - logits[:, 0]
        valid = targets != IGNORE
        truth = targets[valid]
        for i, margin in enumerate(margins):
            predicted = torch.where(delta > margin, label + 1, 0)[valid]
            matrices[i] += torch.bincount(truth*n + predicted, minlength=n*n)
    return [matrix.reshape(n, n).cpu().numpy() for matrix in matrices]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images", type=Path, default=Path("data/wood_yolo"))
    p.add_argument("--masks", type=Path, default=Path("data/wood_segmentation"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--margins", type=float, nargs="+", default=[-2, -1, 0, 1, 2, 3, 4, 5, 6])
    p.add_argument("--evaluate-test", action="store_true")
    args = p.parse_args()
    if args.batch < 1 or not np.isfinite(args.margins).all():
        p.error("Invalid batch or margins")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Use an empty output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    model, device, classes, size, _ = load_unet(args.checkpoint)
    def tiles(split):
        data = TileDataset(read_manifest(args.masks, split), args.images, args.masks, size)
        return DataLoader(data, batch_size=args.batch, shuffle=False)
    matrices = sweep(model, tiles("val"), device, classes, args.margins)
    results = [metrics_from_confusion(matrix, classes) for matrix in matrices]
    scores = [r["foreground_mean_iou"] for r in results]
    if any(s is None for s in scores):
        raise ValueError("Validation has no foreground to calibrate.")
    index = max(range(len(scores)), key=lambda i: (scores[i], -abs(args.margins[i])))
    margin = args.margins[index]
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved["background_margin"] = margin
    save_checkpoint(saved, args.output / "best.pt")
    (args.output / "val_metrics.json").write_text(json.dumps(results[index], indent=2), encoding="utf-8")
    np.save(args.output / "val_confusion.npy", matrices[index])
    report = {"source": str(args.checkpoint), "selected_margin": margin,
              "validation": [{"margin": m, "foreground_mean_iou": s} for m, s in zip(args.margins, scores)]}
    (args.output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    history = args.checkpoint.parent / "history.csv"
    if history.exists():
        shutil.copyfile(history, args.output / "history.csv")
    print("Validation margin:", margin, "| foreground mIoU:", scores[index], flush=True)
    if args.evaluate_test:
        matrix = sweep(model, tiles("test"), device, classes, [margin])[0]
        metrics = metrics_from_confusion(matrix, classes)
        (args.output / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        np.save(args.output / "test_confusion.npy", matrix)
        print("Test mIoU:", metrics["foreground_mean_iou"], "| Dice:", metrics["foreground_mean_dice"])


if __name__ == "__main__":
    main()
