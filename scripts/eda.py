
import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from datasets import Image as DatasetImage, load_dataset
from PIL import Image

from inspect_data import DATASET_ID, ROOT


def open_image(image):
    source = BytesIO(image["bytes"]) if image.get("bytes") else image["path"]
    with Image.open(source) as opened:
        return opened.convert("RGB")


def box_in_pixels(box, width, height):
    """Convert a normalized center-x, center-y, width, height box."""
    try:
        cx, cy, bw, bh = map(float, box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
        return None
    x0 = max(0, math.floor((cx - bw / 2) * width))
    y0 = max(0, math.floor((cy - bh / 2) * height))
    x1 = min(width, math.ceil((cx + bw / 2) * width))
    y1 = min(height, math.ceil((cy + bh / 2) * height))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def write_scope(dataset, output, ranked, objects, image_counts, samples, args, scope):
    output.mkdir(parents=True, exist_ok=True)
    labels = [label for label, _ in ranked]
    counts = [count for _, count in ranked]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(labels[::-1], counts[::-1], color="#397b72")
    ax.set_xscale("log")
    ax.set_xlabel("Annotated objects (log scale)")
    ax.set_title("Kodytek class distribution — " + scope)
    fig.tight_layout()
    fig.savefig(output / "class_distribution.png", dpi=160)
    plt.close(fig)

    with (output / "class_distribution.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "objects", "images", "percent_of_all_objects", "percent_of_scope_objects"])
        for label, count in ranked:
            writer.writerow([label, count, image_counts[label],
                             round(100 * count / sum(objects.values()), 4),
                             round(100 * count / sum(counts), 4)])

    with (output / "selected_images.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "dataset_row", "image_id"])
        for label in labels:
            fig, axes = plt.subplots(2, 2, figsize=(16, 7), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for column, index in enumerate(samples[label]):
                row = dataset[index]
                writer.writerow([label, index, row["id"]])
                image = open_image(row["image"])
                width, height = image.size
                boxes = [box_in_pixels(a.get("bb"), width, height)
                         for a in row.get("objects") or []
                         if str(a.get("label") or "").strip() == label]
                boxes = [box for box in boxes if box is not None]
                axes[0, column].imshow(image)
                axes[0, column].set_title(f"Image {row['id']} — {label}")
                for x0, y0, x1, y1 in boxes:
                    axes[0, column].add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                                                        fill=False, edgecolor="lime", linewidth=1.5))
                if boxes:
                    x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
                    margin = max(4, int(max(x1-x0, y1-y0) * 0.2))
                    crop = image.crop((max(0, x0-margin), max(0, y0-margin),
                                       min(width, x1+margin), min(height, y1+margin)))
                    axes[1, column].imshow(crop)
                    axes[1, column].set_title("Largest target box, with context")
            fig.tight_layout()
            safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", label)
            fig.savefig(output / f"examples_{safe_label}.png", dpi=140)
            plt.close(fig)

    summary = {"dataset": DATASET_ID, "requested_revision": args.revision,
               "seed": args.seed, "scope": scope, "classes": labels,
               "objects_in_scope": sum(counts), "objects_in_dataset": sum(objects.values())}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=None, help="Hugging Face dataset revision")
    parser.add_argument("--seed", type=int, default=42, help="Image sampling seed")
    parser.add_argument("--scope", choices=("top2", "all", "both"), default="both")
    args = parser.parse_args()
    dataset = load_dataset(DATASET_ID, split="train", revision=args.revision,
                           cache_dir=str(ROOT / "data" / "hf_cache"))
    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    objects, image_counts = Counter(), Counter()
    samples = defaultdict(list)
    rng = random.Random(args.seed)
    for index, row in enumerate(dataset):
        labels = set()
        for annotation in row.get("objects") or []:
            label = str(annotation.get("label") or "").strip()
            if label:
                objects[label] += 1
                labels.add(label)
        for label in sorted(labels):
            image_counts[label] += 1
            if len(samples[label]) < 2:
                samples[label].append(index)
            else:
                slot = rng.randrange(image_counts[label])
                if slot < 2:
                    samples[label][slot] = index

    ranked = sorted(objects.items(), key=lambda item: (-item[1], item[0]))
    if not ranked:
        raise RuntimeError("No labeled objects found in the dataset.")
    scopes = ("top2", "all") if args.scope == "both" else (args.scope,)
    for scope in scopes:
        selected = ranked[:2] if scope == "top2" else ranked
        output = ROOT / "reports" / "eda" / scope
        write_scope(dataset, output, selected, objects, image_counts, samples, args, scope)
        print(f"EDA outputs saved to {output}")


if __name__ == "__main__":
    main()
