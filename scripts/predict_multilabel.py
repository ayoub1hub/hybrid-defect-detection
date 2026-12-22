"""Predict defect labels on a complete image using a saved ML classifier."""
import argparse
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ml.features import extract_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("results/ml_multilabel_tuned/glcm.joblib"))
    args = parser.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    bundle = joblib.load(args.model)
    features = np.asarray([extract_features(image, bundle["descriptor"])])
    model = bundle["model"]
    scores = (model.predict_proba(features) if bundle["descriptor"] == "lbp"
              else model.decision_function(features))[0]
    labels = [name for name, score, threshold in zip(bundle["classes"], scores, bundle["thresholds"])
              if score >= threshold]
    print("Défauts prédits :", ", ".join(labels) if labels else "aucun")


if __name__ == "__main__":
    main()
