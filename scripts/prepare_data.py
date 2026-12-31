"""Download the Hugging Face dataset and export it in YOLO detection format."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from datasets import load_dataset


DATASET_ID = "iluvvatar/wood_surface_defects"
DATASET_REVISION = "4b12277dc906869ec6e0552ac9d3975df9a7aa12"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/wood_yolo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train <= 0 or args.val < 0 or args.train + args.val >= 1:
        raise SystemExit("Il faut train > 0, val >= 0 et train + val < 1.")

    source = load_dataset(DATASET_ID, revision=DATASET_REVISION, split="train")
    valid_indices = [i for i, row in enumerate(source) if row.get("objects") is not None]
    names = sorted({obj["label"] for i in valid_indices for obj in (source[i].get("objects") or [])})
    if not names:
        raise SystemExit("Aucune classe trouvée dans les annotations du dataset.")
    class_to_id = {name: i for i, name in enumerate(names)}

    indices = valid_indices
    random.Random(args.seed).shuffle(indices)
    train_end = int(len(indices) * args.train)
    val_end = train_end + int(len(indices) * args.val)
    partitions = {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }

    for split, split_indices in partitions.items():
        image_dir = args.output / "images" / split
        label_dir = args.output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index in split_indices:
            row = source[index]
            image = row["image"].convert("RGB")
            stem = f"{index:06d}"
            image.save(image_dir / f"{stem}.jpg", quality=95)
            lines = []
            for obj in row.get("objects") or []:
                box = [float(v) for v in obj["bb"]]
                if len(box) != 4:
                    continue
                # Clamp normalized xywh values to valid image bounds.
                xc, yc, width, height = box
                xc, yc = min(max(xc, 0.0), 1.0), min(max(yc, 0.0), 1.0)
                width, height = min(max(width, 0.0), 1.0), min(max(height, 0.0), 1.0)
                if width == 0 or height == 0:
                    continue
                lines.append(f"{class_to_id[obj['label']]} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}")
            (label_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml = ["train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml.extend(f"  {i}: {name}" for i, name in enumerate(names))
    (args.output / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    print(f"Export terminé: {len(indices)} images, {len(names)} classes -> {args.output}")
    print(f"Images exclues car annotations absentes/nulles: {len(source) - len(indices)}")
    print("Classes:", ", ".join(names))


if __name__ == "__main__":
    main()
