import argparse
import csv
import json
from collections import Counter

import numpy as np
from datasets import load_dataset
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from inspect_data import DATASET_ID, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    scopes = json.loads((ROOT / "config" / "categories.json").read_text(encoding="utf-8"))
    classes = scopes["all"]
    if len(set(classes)) != len(classes) or not set(scopes["top2"]).issubset(classes):
        raise ValueError("Invalid categories")
    dataset = load_dataset(DATASET_ID, split="train", revision=args.revision,
                           cache_dir=str(ROOT / "data" / "hf_cache")).remove_columns("image")
    ids, labels_by_image = [], []
    for row in dataset:
        ids.append(row["id"])
        labels = set()
        for obj in row.get("objects") or []:
            label = str(obj.get("label") or "").strip()
            if label not in classes:
                raise ValueError(f"Unknown or missing label {label!r} in image {row['id']}")
            labels.add(label)
        labels_by_image.append(labels)
    if len(set(ids)) != len(ids):
        raise ValueError("Image IDs must be unique")

    targets = np.array([[label in labels for label in classes] for labels in labels_by_image],
                       dtype=np.int8)
    indices = np.arange(len(ids))
    first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train, holdout = next(first.split(indices, targets))
    second = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed + 1)
    validation, test = next(second.split(holdout, targets[holdout]))
    partitions = {"train": train, "validation": holdout[validation], "test": holdout[test]}
    assignment = {int(index): name for name, part in partitions.items() for index in part}
    if len(assignment) != len(ids):
        raise ValueError("Incomplete partition")

    output = ROOT / "splits"
    reports = ROOT / "reports" / "splits"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": DATASET_ID, "requested_revision": args.revision,
               "dataset_fingerprint": dataset._fingerprint, "seed": args.seed,
               "target_fractions": {"train": 0.8, "validation": 0.1, "test": 0.1}, "scopes": {}}
    with (reports / "class_support.csv").open("w", newline="", encoding="utf-8") as support_file:
        support = csv.writer(support_file)
        support.writerow(["scope", "split", "class", "images"])
        for scope, selected in scopes.items():
            summary["scopes"][scope] = {"classes": selected, "splits": {}}
            with (output / f"{scope}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["image_id", "dataset_row", "split", "class_ids", "labels"])
                counts = {name: Counter() for name in partitions}
                image_counts = Counter()
                for index, labels in enumerate(labels_by_image):
                    matched = [label for label in selected if label in labels]
                    if scope != "all" and not matched:
                        continue
                    name = assignment[index]
                    writer.writerow([ids[index], index, name, json.dumps([selected.index(label) for label in matched]),
                                     json.dumps(matched)])
                    counts[name].update(matched)
                    image_counts[name] += 1
            for name in partitions:
                summary["scopes"][scope]["splits"][name] = image_counts[name]
                for label in selected:
                    support.writerow([scope, name, label, counts[name][label]])
    (reports / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
