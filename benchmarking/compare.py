"""Combine the saved whole-image ML and DL metrics into one CSV."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ml", type=Path, default=Path("results/ml_multilabel_tuned/metrics.csv"))
    parser.add_argument("--dl", type=Path, default=Path("results/dl_multilabel"))
    parser.add_argument("--include-coco", action="store_true", help="Include the COCO-backbone classifier")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        name = "multilabel_with_coco.csv" if args.include_coco else "multilabel_comparison.csv"
        args.output = Path("results/benchmarks") / name
    models = ["resnet50", "efficientnet_b0", "swin_t"]
    if args.include_coco:
        models.append("resnet50_coco")
    sources = [("ML", args.ml)] + [
        ("DL", args.dl / name / "metrics.csv")
        for name in models
    ]
    fields = ["family", "model", "split", "images", "subset_accuracy", "hamming_loss",
              "precision_micro", "recall_micro", "f1_micro", "f1_macro"]
    rows = []
    for family, path in sources:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rows.append({"family": family, **{k: row[k] for k in fields[1:]}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Written:", args.output.resolve())


if __name__ == "__main__":
    main()

