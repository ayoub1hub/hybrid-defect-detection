"""Benchmark whole-image multi-label classifiers on YOLO image splits."""
import argparse
import csv
import hashlib
import random
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import yaml
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             hamming_loss, precision_score, recall_score, precision_recall_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ml.features import extract_features
from models.ml.hog_svm import make_model as hog_model
from models.ml.glcm_svm import make_model as glcm_model
from models.ml.lbp_random_forest import make_model as lbp_model

FACTORIES = {"hog": hog_model, "glcm": glcm_model, "lbp": lbp_model}


def load_split(root, split, count, seed, n_classes, cache_dir):
    paths = sorted((root / "images" / split).glob("*.jpg"))
    random.Random(seed).shuffle(paths)
    if count:
        paths = paths[:count]
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update((Path(__file__).resolve().parents[1] / "models/ml/features.py").read_bytes())
    for path in paths:
        label = root / "labels" / split / (path.stem + ".txt")
        if not label.exists():
            raise FileNotFoundError(label)
        digest.update(repr((str(path), path.stat().st_size, path.stat().st_mtime_ns,
                            label.stat().st_mtime_ns)).encode())
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{split}_{digest.hexdigest()[:16]}.npz"
    if cache.exists():
        with np.load(cache) as data:
            return {m: data[m] for m in FACTORIES}, data["labels"]
    features = {m: [] for m in FACTORIES}
    targets = []
    for path in paths:
        label = root / "labels" / split / (path.stem + ".txt")
        target = np.zeros(n_classes, dtype=np.uint8)
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cls = int(line.split()[0])
                if not 0 <= cls < n_classes:
                    raise ValueError(f"Invalid class {cls} in {label}")
                target[cls] = 1
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read {path}")
        for method in FACTORIES:
            features[method].append(extract_features(image, method))
        targets.append(target)
    if not targets:
        raise ValueError(f"Empty split: {split}")
    features = {m: np.asarray(v) for m, v in features.items()}
    targets = np.asarray(targets)
    np.savez(cache, **features, labels=targets)
    return features, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    parser.add_argument("--output", type=Path, default=Path("results/ml_runs/local_run"))
    parser.add_argument("--train", type=int, default=1200, help="Image limit, 0 for all")
    parser.add_argument("--eval", type=int, default=300, help="Images per evaluation split, 0 for all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train, args.eval) < 0:
        parser.error("Image limits must be nonnegative")
    config = yaml.safe_load((args.data / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    for i, split in enumerate(("train", "val", "test")):
        data[split] = load_split(args.data, split, args.train if i == 0 else args.eval,
                                 args.seed+i, len(names), args.output / "cache")
        print(split, "images:", len(data[split][1]), "positives:", data[split][1].sum(axis=0),
              flush=True)
    rows = []
    for method, factory in FACTORIES.items():
        print("Training", method, flush=True)
        base = factory(args.seed)
        model = OneVsRestClassifier(base)
        start = time.perf_counter()
        model.fit(data["train"][0][method], data["train"][1])
        elapsed = time.perf_counter() - start
        def scores(features):
            if method == "lbp":
                return model.predict_proba(features)
            return model.decision_function(features)

        validation_scores = scores(data["val"][0][method])
        thresholds = np.full(len(names), 0.5 if method == "lbp" else 0.0)
        for j in range(len(names)):
            truth = data["val"][1][:, j]
            if min(int(truth.sum()), int(len(truth) - truth.sum())) < 5:
                continue
            p, r, t = precision_recall_curve(truth, validation_scores[:, j])
            f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
            thresholds[j] = t[int(np.argmax(f))]
        joblib.dump({"model": model, "descriptor": method, "classes": names,
                     "thresholds": thresholds},
                    args.output / f"{method}.joblib")
        for split in ("val", "test"):
            truth = data[split][1]
            pred = (scores(data[split][0][method]) >= thresholds).astype(np.uint8)
            rows.append(dict(model=method, split=split, images=len(truth),
                subset_accuracy=accuracy_score(truth, pred),
                hamming_loss=hamming_loss(truth, pred),
                precision_micro=precision_score(truth, pred, average="micro", zero_division=0),
                recall_micro=recall_score(truth, pred, average="micro", zero_division=0),
                f1_micro=f1_score(truth, pred, average="micro", zero_division=0),
                f1_macro=f1_score(truth, pred, average="macro", zero_division=0),
                fit_seconds=elapsed))
            report = classification_report(truth, pred, target_names=names, zero_division=0)
            (args.output / f"{method}_{split}_report.txt").write_text(report, encoding="utf-8")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Results:", args.output.resolve())


if __name__ == "__main__":
    main()
