"""Recreate the image-index mapping used by prepare_data.py."""
import argparse
import csv
from pathlib import Path

from datasets import load_dataset

DATASET = "iluvvatar/wood_surface_defects"
REVISION = "4b12277dc906869ec6e0552ac9d3975df9a7aa12"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_dataset(DATASET, revision=REVISION, split="train").select_columns(["id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image_index", "original_id"])
        writer.writerows(enumerate(dataset["id"]))
    print("Wrote", len(dataset), "IDs to", args.output)


if __name__ == "__main__":
    main()
