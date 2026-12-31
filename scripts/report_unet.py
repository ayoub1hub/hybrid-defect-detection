"""Plot U-Net metrics and optionally make a validation-mask preview."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--images", type=Path, default=Path("data/wood_yolo"))
    parser.add_argument("--masks", type=Path, default=Path("data/wood_segmentation"))
    args = parser.parse_args()
    metrics = json.loads((args.run / "val_metrics.json").read_text(encoding="utf-8"))
    classes = [row for row in metrics["classes"][1:] if row["iou"] is not None]
    if classes:
        x = np.arange(len(classes))
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(x-0.2, [r["iou"] for r in classes], 0.4, label="IoU")
        ax.bar(x+0.2, [r["dice"] for r in classes], 0.4, label="Dice")
        ax.set(xticks=x, xticklabels=[r["class"] for r in classes], ylim=(0, 1),
               ylabel="Score", title="Validation · per-class segmentation")
        ax.tick_params(axis="x", labelrotation=45)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.run / "val_per_class.png", dpi=150)
        plt.close(fig)
    with (args.run / "history.csv").open(encoding="utf-8", newline="") as f:
        history = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8, 4))
    losses = [(int(r["epoch"]), float(r["loss"])) for r in history if r["loss"]]
    scores = [(int(r["epoch"]), float(r["val_miou"]), float(r["val_dice"]))
              for r in history if r["val_miou"] and r["val_dice"]]
    if losses:
        ax.plot(*zip(*losses), label="Training loss", color="tab:blue")
    other = ax.twinx()
    if scores:
        epochs, iou, dice = zip(*scores)
        other.plot(epochs, iou, label="Foreground mIoU", color="tab:orange")
        other.plot(epochs, dice, label="Foreground Dice", color="tab:green")
    ax.set(xlabel="Epoch", ylabel="Loss", title="U-Net training")
    other.set(ylabel="Validation score", ylim=(0, 1))
    lines = ax.get_lines() + other.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    fig.savefig(args.run / "training_curves.png", dpi=150)
    plt.close(fig)
    if args.preview:
        from finetuning.train_unet import read_manifest
        from models.segmentation.inference import load_unet, overlay_mask, segment_image

        row = read_manifest(args.masks, "val")[0]
        with Image.open(args.images / "images/val" / f"{row['stem']}.jpg") as f:
            image = f.convert("RGB")
        with Image.open(args.masks / "masks/val" / f"{row['stem']}.png") as f:
            truth = np.array(f.convert("L"))
        predicted = segment_image(image, load_unet(args.run / "best.pt"))
        views = [image, overlay_mask(image, truth), overlay_mask(image, predicted)]
        views = [v.resize((min(1400, image.width), round(image.height * min(1400, image.width)/image.width)))
                 for v in views]
        width, height = views[0].size
        preview = Image.new("RGB", (width, 3 * (height+28)), "#14243a")
        draw = ImageDraw.Draw(preview)
        for i, (view, label) in enumerate(zip(views, ("Source", "Ground truth", "U-Net prediction"))):
            y = i * (height+28)
            draw.text((10, y+6), label, fill="white")
            preview.paste(view, (0, y+28))
        preview.save(args.run / "validation_preview.png")
    print("Reports saved to", args.run)


if __name__ == "__main__":
    main()
