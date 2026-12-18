"""Inspect the Kodytek wood defects Hugging Face dataset without training."""

import argparse
import csv
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

from datasets import Image as DatasetImage, load_dataset
from PIL import Image


DATASET_ID = "iluvvatar/wood_surface_defects"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=None, help="Hugging Face dataset revision")
    args = parser.parse_args()

    dataset = load_dataset(
        DATASET_ID,
        split="train",
        revision=args.revision,
        cache_dir=str(ROOT / "data" / "hf_cache"),
    )
    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    objects_by_class: Counter[str] = Counter()
    images_by_class: Counter[str] = Counter()
    resolutions: Counter[tuple[int, int]] = Counter()
    empty_images = 0
    unreadable_images = 0
    missing_labels = 0
    object_count = 0

    for row in dataset:
        annotations = row.get("objects") or []
        object_count += len(annotations)
        empty_images += not bool(annotations)
        labels = set()
        for annotation in annotations:
            label = str(annotation.get("label") or "").strip()
            if not label:
                missing_labels += 1
                continue
            objects_by_class[label] += 1
            labels.add(label)
        images_by_class.update(labels)

        image = row["image"]
        try:
            source = BytesIO(image["bytes"]) if image.get("bytes") else image["path"]
            with Image.open(source) as opened:
                resolutions[opened.size] += 1
        except (OSError, TypeError, KeyError, ValueError):
            unreadable_images += 1

    output = ROOT / "reports"
    output.mkdir(parents=True, exist_ok=True)
    labeled_count = sum(objects_by_class.values())
    with (output / "class_distribution.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "objects", "images", "percent_of_labeled_objects"])
        for label, count in objects_by_class.most_common():
            writer.writerow([label, count, images_by_class[label], round(100 * count / labeled_count, 4)])

    with (output / "resolution_distribution.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["width_px", "height_px", "images"])
        for (width, height), count in resolutions.most_common():
            writer.writerow([width, height, count])

    counts = list(objects_by_class.values())
    summary = {
        "dataset": DATASET_ID,
        "requested_revision": args.revision,
        "images": len(dataset),
        "objects": object_count,
        "classes": len(objects_by_class),
        "empty_annotation_images": empty_images,
        "unreadable_image_headers": unreadable_images,
        "missing_labels": missing_labels,
        "largest_to_smallest_class_ratio": max(counts) / min(counts) if counts else None,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Reports saved to {output}")


if __name__ == "__main__":
    main()
