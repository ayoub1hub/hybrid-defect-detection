"""Compare CPU crop classifiers using the existing image-level YOLO splits."""
import argparse
import csv
import hashlib
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ml.features import extract_features
from models.ml.hog_svm import make_model as hog_model
from models.ml.glcm_svm import make_model as glcm_model
from models.ml.lbp_random_forest import make_model as lbp_model

MODELS = {"hog": hog_model, "glcm": glcm_model, "lbp": lbp_model}


def sample_split(root, split, cap, seed, background):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for label in sorted((root / "labels" / split).glob("*.txt")):
        image = root / "images" / split / (label.stem + ".jpg")
        if not image.exists():
            continue
        lines = label.read_text(encoding="utf-8").splitlines()
        if not any(line.strip() for line in lines):
            groups[background].append((image, None))
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls = int(parts[0])
                box = tuple(map(float, parts[1:]))
            except ValueError:
                continue
            if 0 <= cls < background and np.isfinite(box).all() and box[2] > 0 and box[3] > 0:
                groups[cls].append((image, box))
    selected = []
    for cls, records in sorted(groups.items()):
        for image, box in rng.sample(records, min(cap, len(records))):
            selected.append((image, box, cls))
    rng.shuffle(selected)
    return sorted(selected, key=lambda item: str(item[0]))


def load_features(records, methods, seed):
    rng = random.Random(seed)
    features = {method: [] for method in methods}
    labels = []
    previous = None
    image = None
    for path, box, cls in records:
        if path != previous:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            previous = path
        if image is None:
            continue
        h, w = image.shape
        if box is None:
            xc, yc, bw, bh = rng.uniform(.3, .7), rng.uniform(.3, .7), .4, .4
        else:
            xc, yc, bw, bh = box
            bw, bh = bw * 1.15, bh * 1.15
        x1, x2 = max(0, int((xc-bw/2)*w)), min(w, int(np.ceil((xc+bw/2)*w)))
        y1, y2 = max(0, int((yc-bh/2)*h)), min(h, int(np.ceil((yc+bh/2)*h)))
        if x2-x1 < 2 or y2-y1 < 2:
            continue
        crop = image[y1:y2, x1:x2]
        for method in methods:
            features[method].append(extract_features(crop, method))
        labels.append(cls)
    if not labels:
        raise ValueError("No usable crops in split")
    return {k: np.asarray(v) for k, v in features.items()}, np.asarray(labels)


def cached_features(records, methods, seed, cache_dir, split):
    digest = hashlib.sha256()
    digest.update(Path(__file__).read_bytes())
    digest.update((Path(__file__).resolve().parents[1] / "models/ml/features.py").read_bytes())
    digest.update(str(seed).encode())
    for path, box, cls in records:
        digest.update(repr((str(path), path.stat().st_mtime_ns, path.stat().st_size, box, cls)).encode())
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{split}_{digest.hexdigest()[:16]}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            return {m: saved[m] for m in methods}, saved["labels"]
    features, labels = load_features(records, methods, seed)
    np.savez(cache, **features, labels=labels)
    return features, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wood_yolo"))
    parser.add_argument("--output", type=Path, default=Path("results/crop_runs/local_run"))
    parser.add_argument("--train-cap", type=int, default=200, help="Maximum crops per class")
    parser.add_argument("--eval-cap", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_cap, args.eval_cap) < 1:
        parser.error("Caps must be positive")
    config = yaml.safe_load((args.data / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    background = len(names)
    names.append("background")
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    for i, split in enumerate(("train", "val", "test")):
        records = sample_split(args.data, split, args.train_cap if i == 0 else args.eval_cap,
                               args.seed + i, background)
        data[split] = cached_features(records, MODELS, args.seed + i, args.output / "cache", split)
        print(split, "crops:", len(data[split][1]), flush=True)
    rows = []
    for method, factory in MODELS.items():
        print("Training", method, flush=True)
        model = factory(args.seed)
        start = time.perf_counter()
        model.fit(data["train"][0][method], data["train"][1])
        elapsed = time.perf_counter() - start
        joblib.dump({"model": model, "descriptor": method, "classes": names},
                    args.output / f"{method}.joblib")
        for split in ("val", "test"):
            truth = data[split][1]
            pred = model.predict(data[split][0][method])
            supported = sorted(set(truth))
            p, r, f, _ = precision_recall_fscore_support(truth, pred, labels=supported,
                                                         average="macro", zero_division=0)
            rows.append(dict(model=method, split=split, samples=len(truth),
                             accuracy=accuracy_score(truth, pred), precision_macro=p,
                             recall_macro=r, f1_macro=f, fit_seconds=elapsed))
            labels = list(range(len(names)))
            report = classification_report(truth, pred, labels=labels,
                target_names=[names[i] for i in labels], zero_division=0)
            (args.output / f"{method}_{split}_report.txt").write_text(report, encoding="utf-8")
            cm = confusion_matrix(truth, pred, labels=labels)
            fig, ax = plt.subplots(figsize=(9, 8))
            ax.imshow(cm, cmap="Blues")
            ax.set(xticks=range(len(labels)), yticks=range(len(labels)),
                   xticklabels=[names[i] for i in labels], yticklabels=[names[i] for i in labels],
                   xlabel="Predicted", ylabel="True", title=f"{method} — {split}")
            plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
            for (y, x), count in np.ndenumerate(cm):
                ax.text(x, y, str(count), ha="center", va="center", fontsize=8)
            fig.tight_layout()
            fig.savefig(args.output / f"{method}_{split}_confusion.png", dpi=140)
            plt.close(fig)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Results:", args.output.resolve())


if __name__ == "__main__":
    main()
