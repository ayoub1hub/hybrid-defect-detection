import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from datasets import Image as DatasetImage, load_dataset
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from skimage.color import rgb2gray
from skimage.feature import hog, local_binary_pattern
from threadpoolctl import threadpool_limits

from evaluate import evaluate, format_evaluation, save_evaluation
from inspect_data import DATASET_ID, ROOT


def box_pixels(box, width, height):
    try:
        cx, cy, bw, bh = map(float, box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
        return None
    x0 = max(0, math.floor((cx - bw / 2) * width))
    y0 = max(0, math.floor((cy - bh / 2) * height))
    x1 = min(width, math.ceil((cx + bw / 2) * width))
    y1 = min(height, math.ceil((cy + bh / 2) * height))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def extract_features(crop, feature_type):
    crop = ImageOps.pad(crop.convert("RGB"), (64, 64), method=Image.Resampling.BILINEAR, color=(127, 127, 127))
    gray = rgb2gray(np.asarray(crop))
    if feature_type == "raw":
        return gray.reshape(-1).astype(np.float32)
    features = []
    if feature_type in ("hog", "combined"):
        features.append(hog(gray, orientations=9, pixels_per_cell=(8, 8),
                            cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True))
    if feature_type in ("lbp", "combined"):
        gray_uint8 = np.rint(gray * 255).astype(np.uint8)
        lbp = local_binary_pattern(gray_uint8, P=8, R=1, method="uniform").astype(np.int32)
        for tile in (lbp[:32, :32], lbp[:32, 32:], lbp[32:, :32], lbp[32:, 32:]):
            histogram = np.bincount(tile.ravel(), minlength=10).astype(np.float32)
            features.append(histogram / histogram.sum())
    return np.concatenate(features).astype(np.float32)


def image_features(dataset, row, classes, feature_type):
    item = dataset[int(row["dataset_row"])]
    if str(item["id"]) != row["image_id"]:
        raise ValueError("Dataset revision or image IDs do not match the split file")
    if row["split"] not in ("train", "validation", "test"):
        raise ValueError(f"Invalid split: {row['split']}")
    image_data = item["image"]
    source = BytesIO(image_data["bytes"]) if image_data.get("bytes") else image_data["path"]
    values, records, skipped = [], [], Counter()
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    for object_index, obj in enumerate(item.get("objects") or []):
        label = str(obj.get("label") or "").strip()
        if label not in classes:
            continue
        box = box_pixels(obj.get("bb"), *image.size)
        if box is None:
            skipped[label] += 1
            continue
        values.append(extract_features(image.crop(box), feature_type))
        records.append({"image_id": row["image_id"], "object_index": object_index,
                        "split": row["split"], "label": label})
    return values, records, skipped


def load_features(scope, feature_type, revision, workers, rebuild_cache=False, train_images=0, seed=42):
    classes = json.loads((ROOT / "config" / "categories.json").read_text(encoding="utf-8"))[scope]
    split_path = ROOT / "splits" / f"{scope}.csv"
    identity = {"version": 1, "scope": scope, "features": feature_type,
                "revision": revision, "classes": classes,
                "train_images": train_images, "sampling_seed": seed if train_images else None,
                "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = ROOT / "data" / "features" / key
    matrix_path, metadata_path = cache / "features.bin", cache / "metadata.json"
    if not rebuild_cache and matrix_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        shape = tuple(metadata["shape"])
        if metadata["identity"] != identity or matrix_path.stat().st_size != math.prod(shape) * 4:
            raise ValueError("Cache invalide. Relancer avec --rebuild-cache.")
        print(f"Cache chargé : {cache}", flush=True)
        x = np.memmap(matrix_path, dtype=np.float32, mode="r", shape=shape)
        return x, metadata["records"], classes, metadata["skipped"]
    with split_path.open(newline="", encoding="utf-8-sig") as file:
        split_rows = list(csv.DictReader(file))
    if len({row["image_id"] for row in split_rows}) != len(split_rows):
        raise ValueError("Image IDs must be unique")
    if train_images:
        train_positions = [i for i, row in enumerate(split_rows) if row["split"] == "train"]
        if len(train_positions) > train_images:
            rng = np.random.default_rng(seed)
            selected = set(rng.choice(train_positions, size=train_images, replace=False).tolist())
            split_rows = [row for i, row in enumerate(split_rows) if row["split"] != "train" or i in selected]
    dataset = load_dataset(DATASET_ID, split="train", revision=revision,
                           cache_dir=str(ROOT / "data" / "hf_cache"))
    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    records = []
    skipped = Counter()
    cache.mkdir(parents=True, exist_ok=True)
    temporary = cache / f"features-{uuid4().hex}.tmp"
    temporary_metadata = temporary.with_suffix(".json.tmp")
    dimensions = None
    try:
        with temporary.open("wb") as file, ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(split_rows), 64):
                batch = split_rows[start:start + 64]
                results = pool.map(lambda row: image_features(dataset, row, classes, feature_type), batch)
                for values, batch_records, batch_skipped in results:
                    if values:
                        block = np.stack(values)
                        dimensions = block.shape[1]
                        block.tofile(file)
                        records.extend(batch_records)
                    skipped.update(batch_skipped)
                if start % 1024 == 0:
                    print(f"Images traitées : {min(start + 64, len(split_rows))}/{len(split_rows)}", flush=True)
        if not records:
            raise ValueError("Aucun crop valide")
        metadata = {"identity": identity, "shape": [len(records), dimensions],
                    "records": records, "skipped": dict(skipped)}
        temporary_metadata.write_text(json.dumps(metadata), encoding="utf-8")
        os.replace(temporary, matrix_path)
        os.replace(temporary_metadata, metadata_path)
    finally:
        temporary.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    if not records:
        raise ValueError("Aucun crop valide")
    print(f"Cache enregistré : {cache}", flush=True)
    return np.memmap(matrix_path, dtype=np.float32, mode="r", shape=(len(records), dimensions)), records, classes, dict(skipped)


def build_model(name, seed, workers=4, trees=100, max_depth=20, linear_solver="standard"):
    if linear_solver == "sgd" and name in ("svm", "logreg"):
        loss = "hinge" if name == "svm" else "log_loss"
        return make_pipeline(StandardScaler(), SGDClassifier(
            loss=loss, class_weight="balanced", max_iter=20, tol=1e-3,
            average=True, random_state=seed,
        ))
    if name == "svm":
        return make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", dual="auto",
                                                         max_iter=3000, tol=1e-3, random_state=seed))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            solver="saga", class_weight="balanced", max_iter=200, tol=1e-3, random_state=seed,
        ))
    if name == "rf":
        return RandomForestClassifier(n_estimators=trees, max_depth=max_depth, min_samples_leaf=2,
                                      class_weight="balanced", n_jobs=workers, random_state=seed)
    if name == "cart":
        return DecisionTreeClassifier(class_weight="balanced", max_depth=max_depth,
                                      min_samples_leaf=2, random_state=seed)
    raise ValueError(f"Unknown model: {name}")


def training_indices(y, split, limit, seed):
    indices = np.flatnonzero(split == "train")
    if not limit:
        return indices
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(y[indices]):
        candidates = indices[y[indices] == label]
        selected.extend(rng.choice(candidates, size=min(limit, len(candidates)), replace=False))
    return np.sort(np.asarray(selected, dtype=int))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("all", "top2"), default="top2")
    parser.add_argument("--features", choices=("raw", "hog", "lbp", "combined"), default="combined")
    parser.add_argument("--model", choices=("svm", "logreg", "rf", "cart", "linear", "all"), default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--max-train-per-class", type=int, default=0)
    parser.add_argument("--train-images", type=int, default=0)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=20)
    parser.add_argument("--linear-solver", choices=("standard", "sgd"), default="standard")
    args = parser.parse_args()
    if args.workers < 1 or args.trees < 1 or args.max_depth < 1 or args.max_train_per_class < 0 or args.train_images < 0:
        parser.error("workers, trees et max-depth doivent être positifs et la limite doit être >= 0")
    x, records, classes, skipped = load_features(args.scope, args.features, args.revision,
                                               args.workers, args.rebuild_cache, args.train_images, args.seed)
    y = np.asarray([row["label"] for row in records])
    split = np.asarray([row["split"] for row in records])
    masks = {name: split == name for name in ("train", "validation", "test")}
    if any(not mask.any() for mask in masks.values()) or len(set(y[masks["train"]])) < 2:
        raise ValueError("Partitions insuffisantes pour entraîner et évaluer les modèles")
    train_indices = training_indices(y, split, args.max_train_per_class, args.seed)
    x_train, y_train = x[train_indices], y[train_indices]
    print(f"Crops d’entraînement utilisés : {len(train_indices)}/{int(masks['train'].sum())}", flush=True)
    if args.model == "all":
        models = ("svm", "logreg", "rf", "cart")
    elif args.model == "linear":
        models = ("svm", "logreg")
    else:
        models = (args.model,)
    for name in models:
        run = f"{args.scope}_{args.features}_{name}"
        if args.linear_solver == "sgd" and name in ("svm", "logreg"):
            run += "_sgd"
        if args.train_images:
            run += f"_images{args.train_images}_seed{args.seed}"
        if args.max_train_per_class:
            run += f"_cap{args.max_train_per_class}_seed{args.seed}"
        model = build_model(name, args.seed, args.workers, args.trees, args.max_depth, args.linear_solver)
        print(f"Entraînement {run}", flush=True)
        with threadpool_limits(limits=1):
            model.fit(x_train, y_train)
        model_dir = ROOT / "models" / "classical"
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "classes": classes, "features": args.features,
                     "image_size": 64, "seed": args.seed, "revision": args.revision,
                     "max_train_per_class": args.max_train_per_class, "trees": args.trees,
                     "max_depth": args.max_depth, "train_images": args.train_images,
                     "linear_solver": args.linear_solver}, model_dir / f"{run}.joblib")
        for partition in ("validation", "test"):
            mask = masks[partition]
            predictions = model.predict(x[mask])
            result = evaluate(y[mask], predictions, classes)
            output = ROOT / "results" / "classical" / run / partition
            save_evaluation(result, output)
            with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["image_id", "object_index", "label", "prediction"])
                writer.writeheader()
                for index, prediction in zip(np.flatnonzero(mask), predictions):
                    writer.writerow({**{key: records[index][key] for key in ("image_id", "object_index", "label")},
                                     "prediction": prediction})
            print(format_evaluation(result, f"{run} — {partition}"), flush=True)
        (output.parent / "run.json").write_text(json.dumps({"scope": args.scope, "features": args.features,
            "model": name, "seed": args.seed, "revision": args.revision, "skipped_boxes": skipped,
            "training_crops": len(train_indices), "max_train_per_class": args.max_train_per_class,
            "train_images": args.train_images, "trees": args.trees, "max_depth": args.max_depth,
            "linear_solver": args.linear_solver}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
