import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


ROOT = Path(__file__).resolve().parents[1]


def evaluate(y_true, y_pred, labels):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(labels)
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("y_true and y_pred must be non-empty one-dimensional arrays of equal length")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be non-empty and unique")
    unknown = (set(y_true.tolist()) | set(y_pred.tolist())) - set(labels)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown, key=str)}")

    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "labels": labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_per_class": {label: float(value) for label, value in zip(labels, recalls)},
        "support_per_class": {label: int(value) for label, value in zip(labels, matrix.sum(axis=1))},
        "confusion_matrix": matrix.tolist(),
    }


def save_evaluation(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    labels = result["labels"]
    with (output / "recall_per_class.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "recall", "support"])
        for label in labels:
            writer.writerow([label, result["recall_per_class"][label], result["support_per_class"][label]])
    with (output / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_class", *labels])
        for label, row in zip(labels, result["confusion_matrix"]):
            writer.writerow([label, *row])


def format_evaluation(result, title=None):
    labels = result["labels"]
    width = max(12, *(len(str(label)) for label in labels),
                *(len(str(value)) for row in result["confusion_matrix"] for value in row))
    lines = [title] if title else []
    lines.extend([
        f"Accuracy : {result['accuracy']:.4f} ({result['accuracy']:.2%})",
        f"F1 macro : {result['macro_f1']:.4f}",
        "Rappel par classe",
        f"{'Classe':<{width}}  {'Rappel':>8}  {'Support':>8}",
    ])
    for label in labels:
        lines.append(f"{str(label):<{width}}  {result['recall_per_class'][label]:>8.4f}  "
                     f"{result['support_per_class'][label]:>8}")
    lines.append("Matrice de confusion (lignes réelles, colonnes prédites)")
    lines.append(f"{'Réel / Prédit':<{width}}  " + "  ".join(f"{str(label):>{width}}" for label in labels))
    for label, row in zip(labels, result["confusion_matrix"]):
        lines.append(f"{str(label):<{width}}  " + "  ".join(f"{value:>{width}}" for value in row))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "top2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads((ROOT / "config" / "categories.json").read_text(encoding="utf-8"))[args.scope]
    with args.input.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"label", "prediction"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain label and prediction columns")
        rows = list(reader)
    result = evaluate([row["label"] for row in rows], [row["prediction"] for row in rows], labels)
    save_evaluation(result, args.output)
    print(format_evaluation(result), flush=True)


if __name__ == "__main__":
    main()
