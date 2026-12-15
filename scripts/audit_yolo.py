"""Audit a YOLO image/label tree and freeze its current split manifest.

This script never edits images or labels. It writes CSV reports under
data/audit/ so suspicious annotations can be reviewed before retraining.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image


SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    parser.add_argument("--out", type=Path, default=Path("data/audit"))
    parser.add_argument("--tiny-px", type=float, default=4.0,
                        help="Flag box if either side is smaller than this many pixels")
    args = parser.parse_args()
    names = read_names(args.data / "data.yaml")
    args.out.mkdir(parents=True, exist_ok=True)

    class_boxes: Counter[str] = Counter()
    class_images: Counter[str] = Counter()
    empty_count = 0
    image_count = 0
    issues: list[dict[str, object]] = []
    manifest: list[dict[str, str]] = []
    hashes: dict[str, list[str]] = {}

    for split in SPLITS:
        image_dir = args.data / "images" / split
        label_dir = args.data / "labels" / split
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in label_dir.glob("*.txt")}
        for stem in sorted(image_stems - label_stems):
            issues.append(issue(split, stem, "missing_label", "No matching .txt file"))
        for stem in sorted(label_stems - image_stems):
            issues.append(issue(split, stem, "orphan_label", "Label has no matching image"))

        for image_path in images:
            image_count += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            try:
                with Image.open(image_path) as im:
                    width_px, height_px = im.size
            except Exception as exc:
                issues.append(issue(split, image_path.stem, "unreadable_image", str(exc)))
                continue
            # Fast candidate check using file size and short edge samples; review
            # candidates visually because this is not a proof of duplication.
            size = image_path.stat().st_size
            with image_path.open("rb") as f:
                first = f.read(4096)
                f.seek(max(0, size - 4096))
                last = f.read(4096)
            digest = hashlib.sha256(size.to_bytes(8, "little") + first + last).hexdigest()
            hashes.setdefault(digest, []).append(f"{split}/{image_path.name}")
            manifest.append({"split": split, "image": image_path.relative_to(args.data).as_posix(),
                             "label": (label_path.relative_to(args.data).as_posix() if label_path.exists() else "")})
            if not label_path.exists():
                continue
            lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                empty_count += 1
                continue
            seen: set[tuple[str, ...]] = set()
            classes_in_image: set[str] = set()
            for line_no, line in enumerate(lines, 1):
                parts = line.split()
                if len(parts) != 5:
                    issues.append(issue(split, image_path.stem, "bad_column_count", f"line {line_no}: expected 5 values, got {len(parts)}"))
                    continue
                try:
                    cls = int(parts[0]); xc, yc, bw, bh = map(float, parts[1:])
                except ValueError:
                    issues.append(issue(split, image_path.stem, "non_numeric", f"line {line_no}: {line}"))
                    continue
                if cls < 0 or cls >= len(names):
                    issues.append(issue(split, image_path.stem, "class_id_out_of_range", f"line {line_no}: {cls}"))
                    class_name = f"INVALID_{cls}"
                else:
                    class_name = names[cls]
                class_boxes[class_name] += 1
                classes_in_image.add(class_name)
                vals = (xc, yc, bw, bh)
                if any(v < 0 or v > 1 for v in vals) or bw == 0 or bh == 0:
                    issues.append(issue(split, image_path.stem, "invalid_box", f"line {line_no}: {line}"))
                px_w, px_h = bw * width_px, bh * height_px
                if px_w < args.tiny_px or px_h < args.tiny_px:
                    issues.append(issue(split, image_path.stem, "tiny_box",
                                        f"line {line_no}: class={class_name}, box={px_w:.1f}x{px_h:.1f}px"))
                key = tuple(parts)
                if key in seen:
                    issues.append(issue(split, image_path.stem, "duplicate_box", f"line {line_no}: {line}"))
                seen.add(key)
            class_images.update(classes_in_image)

    for paths in hashes.values():
        if len(paths) > 1:
            issues.append(issue("multiple", Path(paths[0]).stem, "possible_duplicate_image", " | ".join(paths)))

    write_csv(args.out / "split_manifest.csv", manifest, ["split", "image", "label"])
    write_csv(args.out / "issues.csv", issues, ["split", "image_stem", "issue", "details"])
    summary = [{"class": name, "boxes": class_boxes[name], "images_with_class": class_images[name]}
               for name in names]
    write_csv(args.out / "class_counts.csv", summary, ["class", "boxes", "images_with_class"])
    split_counts = Counter(row["split"] for row in manifest)
    print(f"Images checked: {image_count}; empty-label images: {empty_count}")
    print("Images by split:", ", ".join(f"{s}={split_counts[s]}" for s in SPLITS))
    print(f"Flagged issues: {len(issues)} (review {args.out / 'issues.csv'})")
    print(f"Reports written to: {args.out}")
    print("The manifest records the existing split; it does not verify group leakage.")


def read_names(path: Path) -> list[str]:
    names = []
    in_names = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "names:":
            in_names = True
            continue
        if in_names and line.startswith("  ") and ":" in line:
            _, name = line.strip().split(":", 1)
            names.append(name.strip())
    if not names:
        raise SystemExit(f"No class names found in {path}")
    return names


def issue(split: str, stem: str, kind: str, details: str) -> dict[str, object]:
    return {"split": split, "image_stem": stem, "issue": kind, "details": details}


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
