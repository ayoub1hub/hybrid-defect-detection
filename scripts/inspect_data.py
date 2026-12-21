"""Inspect dataset examples and annotation coverage before preparing training data."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from PIL import Image, ImageDraw

DATASET_ID = "iluvvatar/wood_surface_defects"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/inspection"))
    parser.add_argument("--samples", type=int, default=24, help="Nombre d'images par planche")
    args = parser.parse_args()

    dataset = load_dataset("iluvvatar/wood_surface_defects", split="train")
    class_counts: Counter[str] = Counter()
    empty, missing = [], []
    annotated = []
    for i, row in enumerate(dataset):
        if "objects" not in row or row["objects"] is None:
            missing.append(i)
            continue
        objects = row["objects"]
        if not objects:
            empty.append(i)
        else:
            annotated.append(i)
            class_counts.update(obj.get("label", "<sans classe>") for obj in objects)

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Total images : {len(dataset)}")
    print(f"Avec annotations de défauts : {len(annotated)}")
    print(f"Liste objects vide (négatifs selon les annotations) : {len(empty)}")
    print(f"Champ objects absent ou nul (à vérifier/exclure) : {len(missing)}")
    print("Nombre de boîtes par classe :")
    for label, count in class_counts.most_common():
        print(f"  {label}: {count}")

    # Separate preview sheets make the two cases easy to inspect.
    for title, indices in (("annotated", annotated), ("empty_objects", empty), ("missing_objects", missing)):
        chosen = indices[: args.samples]
        if not chosen:
            continue
        thumb_w, thumb_h, label_h, columns = 320, 240, 30, 4
        rows = (len(chosen) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        for n, idx in enumerate(chosen):
            image = dataset[idx]["image"].convert("RGB")
            image.thumbnail((thumb_w, thumb_h))
            x, y = (n % columns) * thumb_w, (n // columns) * (thumb_h + label_h)
            sheet.paste(image, (x, y))
            objs = dataset[idx].get("objects") or []
            caption = f"row={idx} id={dataset[idx].get('id')} boxes={len(objs)}"
            draw.text((x + 3, y + thumb_h + 3), caption, fill="black")
        path = args.output / f"{title}.jpg"
        sheet.save(path, quality=90)
        print(f"Aperçu : {path}")


if __name__ == "__main__":
    main()
