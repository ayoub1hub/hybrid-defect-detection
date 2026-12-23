"""Convert the original Kodytek semantic maps to indexed masks for local splits."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

CLASSES = ["Background", "Blue_Stain", "Crack", "Dead_Knot", "Knot_missing",
           "Live_Knot", "Marrow", "Quartzity", "knot_with_crack", "overgrown", "resin"]
COLORS = ["000000", "10FFFF", "FF0064", "FF0000", "FF6400", "00FF00",
          "0000FF", "640064", "FFAF00", "004000", "FF00FF"]
MAPS_MD5 = "b06ab6c11b82eb906f64e8bc032cbc66"


def file_hash(path, algorithm):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def color_lut():
    lut = np.full(1 << 24, 255, dtype=np.uint8)
    for index, color in enumerate(COLORS):
        lut[int(color, 16)] = index
    return lut


def decode_mask(raw, lut):
    with Image.open(BytesIO(raw)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint32)
    packed = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    mask = lut[packed]
    if np.any(mask == 255):
        raise ValueError("Semantic map contains an unknown color")
    return mask


def read_boxes(path):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(c)+1, *map(float, (x, y, w, h))
        if not 1 <= c < len(CLASSES) or not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            raise ValueError(f"Invalid box in {path}")
        boxes.append((c, x, y, w, h))
    return boxes


def box_coverage(mask, boxes):
    """Fraction of foreground pixels covered by a same-class YOLO box."""
    height, width = mask.shape
    covered = np.zeros(mask.shape, dtype=bool)
    for cls, x, y, w, h in boxes:
        x1, x2 = max(0, int((x-w/2)*width)-3), min(width, math.ceil((x+w/2)*width)+3)
        y1, y2 = max(0, int((y-h/2)*height)-3), min(height, math.ceil((y+h/2)*height)+3)
        covered[y1:y2, x1:x2] |= mask[y1:y2, x1:x2] == cls
    foreground = int(np.count_nonzero(mask))
    return float(np.count_nonzero(covered) / foreground) if foreground else 1.0


def select_training_paths(paths, label_dir, limit, minimum):
    """Reserve rare-class images from the training split before random filling."""
    if not limit or not minimum:
        return paths[:limit] if limit else paths
    classes = {}
    candidates = [[] for _ in CLASSES]
    for path in paths:
        present = {b[0] for b in read_boxes(label_dir / f"{path.stem}.txt")}
        classes[path] = present
        for cls in present:
            candidates[cls].append(path)
    chosen, counts = set(), Counter()
    for cls in sorted(range(1, len(CLASSES)), key=lambda i: len(candidates[i])):
        for path in candidates[cls]:
            if counts[cls] >= minimum or len(chosen) >= limit:
                break
            if path not in chosen:
                chosen.add(path)
                counts.update(classes[path])
    for path in paths:
        if len(chosen) >= limit:
            break
        if path not in chosen:
            chosen.add(path)
            counts.update(classes[path])
    print("Training image counts by class:", {CLASSES[i]: counts[i] for i in range(1, len(CLASSES))})
    return [path for path in paths if path in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    parser.add_argument("--maps", type=Path, default=Path("data/segmentation_source/Semantic Maps.zip"))
    parser.add_argument("--ids", type=Path, default=Path("metadata/wood_image_ids.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/wood_segmentation"))
    parser.add_argument("--train-limit", type=int, default=1200, help="0 uses the full split")
    parser.add_argument("--eval-limit", type=int, default=150, help="Limit per validation/test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-per-class", type=int, default=0,
                        help="Reserve up to this many training images per class")
    parser.add_argument("--min-coverage", type=float, default=0.98)
    args = parser.parse_args()
    if min(args.train_limit, args.eval_limit, args.min_train_per_class) < 0 or not 0 <= args.min_coverage <= 1:
        parser.error("Invalid limits or coverage")
    if file_hash(args.maps, "md5") != MAPS_MD5:
        raise SystemExit("The maps archive does not match the original Zenodo checksum.")
    import yaml
    names = yaml.safe_load((args.data / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    if [str(n).lower() for n in names] != [n.lower() for n in CLASSES[1:]]:
        raise SystemExit("The YOLO class order does not match the semantic-map class order.")
    with args.ids.open(encoding="utf-8", newline="") as f:
        ids = {int(r["image_index"]): int(r["original_id"]) for r in csv.DictReader(f)}
    config = {"train_limit": args.train_limit, "eval_limit": args.eval_limit,
              "seed": args.seed, "min_coverage": args.min_coverage,
              "min_train_per_class": args.min_train_per_class,
              "ids_sha256": file_hash(args.ids, "sha256"), "maps_md5": MAPS_MD5,
              "classes": CLASSES, "format_version": 1}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "preparation.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise SystemExit("Output belongs to a different preparation. Use a new directory.")
    else:
        if any(args.output.iterdir()):
            raise SystemExit("Use an empty output directory.")
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    lut, records = color_lut(), []
    counts = {split: np.zeros(len(CLASSES), dtype=np.int64) for split in ("train", "val", "test")}
    with ZipFile(args.maps) as archive:
        entries = {Path(n).stem: n for n in archive.namelist() if n.lower().endswith(".bmp")}
        for offset, split in enumerate(("train", "val", "test")):
            paths = sorted((args.data / "images" / split).glob("*.jpg"))
            random.Random(args.seed + offset).shuffle(paths)
            limit = args.train_limit if split == "train" else args.eval_limit
            if split == "train" and args.min_train_per_class:
                paths = select_training_paths(paths, args.data / "labels" / split,
                                              limit, args.min_train_per_class)
            elif limit:
                paths = paths[:limit]
            if not paths:
                raise ValueError(f"Empty image split {split}")
            for index, image_path in enumerate(paths):
                stem = image_path.stem
                original = ids[int(stem)]
                entry = entries.get(f"{original}_segm")
                if entry is None:
                    raise ValueError(f"Missing semantic map for {stem} · {original}")
                target = args.output / "masks" / split / f"{stem}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(image_path) as image:
                    image_size = image.size
                if target.exists():
                    with Image.open(target) as image:
                        mask = np.array(image, dtype=np.uint8)
                else:
                    mask = decode_mask(archive.read(entry), lut)
                if mask.shape != (image_size[1], image_size[0]):
                    raise ValueError(f"Image and mask dimensions differ for {stem}")
                boxes = read_boxes(args.data / "labels" / split / f"{stem}.txt")
                coverage = box_coverage(mask, boxes)
                if coverage < args.min_coverage or (boxes and not np.any(mask)):
                    raise ValueError(f"Mask/box mismatch for {stem} · coverage {coverage:.3f}")
                if not target.exists():
                    temporary = target.with_suffix(".tmp")
                    Image.fromarray(mask).save(temporary, format="PNG", compress_level=1)
                    temporary.replace(target)
                counts[split] += np.bincount(mask.ravel(), minlength=len(CLASSES))
                records.append({"split": split, "stem": stem, "original_id": original,
                                "boxes": json.dumps(boxes, separators=(",", ":"))})
                if (index+1) % 100 == 0:
                    print(split, index+1, "/", len(paths), flush=True)
            print(split, "prepared", len(paths), flush=True)
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "stem", "original_id", "boxes"])
        writer.writeheader()
        writer.writerows(records)
    (args.output / "pixel_counts.json").write_text(json.dumps(
        {s: c.tolist() for s, c in counts.items()}, indent=2), encoding="utf-8")
    print("Prepared masks:", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
