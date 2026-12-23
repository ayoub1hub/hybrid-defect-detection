"""Discover trusted local checkpoints and run the selected inspection model."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class ModelSpec:
    label: str
    backend: str
    path: Path

    @property
    def key(self):
        return str(self.path)

    @property
    def version(self):
        stat = self.path.stat()
        return stat.st_mtime_ns, stat.st_size


DL_NAMES = {
    "swin_t": "Swin-T",
    "resnet18": "ResNet-18",
    "resnet34": "ResNet-34",
    "resnet50": "ResNet-50",
    "resnet101": "ResNet-101",
    "resnet152": "ResNet-152",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50_coco": "ResNet-50 COCO · classification",
}
ML_NAMES = {"hog": "HOG + SVM", "glcm": "GLCM + SVM", "lbp": "LBP + Random Forest"}


def discover_models(root):
    """List trained models in the project's known output directories."""
    root = Path(root).resolve()
    found = []
    seen = set()

    def add(path, label, backend):
        if path.is_file() and path not in seen:
            found.append(ModelSpec(label, backend, path))
            seen.add(path)

    for name, label in DL_NAMES.items():
        add(root / "results/dl_multilabel" / name / "best.pt", label, "dl")
    for name, label in ML_NAMES.items():
        add(root / "results/ml_multilabel_tuned" / f"{name}.joblib", label, "ml")
    add(root / "models/weights/yolo/best.pt", "YOLO · détection", "yolo")
    add(root / "results/resnet50_coco_detection/best.pt", "RetinaNet ResNet-50 COCO · détection", "retinanet")
    add(root / "results/unet/best.pt", "U-Net · segmentation", "unet")
    add(root / "results/unet_pilot/best.pt", "U-Net · pilote · segmentation", "unet")
    for path in sorted((root / "results/unet_runs").glob("*/best.pt")):
        add(path, f"U-Net · {path.parent.name} · segmentation", "unet")

    for path in sorted((root / "results/dl_runs").glob("*/*/best.pt")):
        name = path.parent.name
        if name in DL_NAMES:
            add(path, f"{DL_NAMES[name]} · {path.parent.parent.name}", "dl")
    for path in sorted((root / "results/dl_runs").glob("*/best.pt")):
        if path.parent.name in DL_NAMES:
            add(path, f"{DL_NAMES[path.parent.name]} · dl_runs", "dl")
    for path in sorted((root / "results/ml_runs").glob("*/*.joblib")):
        if path.stem in ML_NAMES:
            add(path, f"{ML_NAMES[path.stem]} · {path.parent.name}", "ml")
    for path in sorted((root / "results/ml_runs").glob("*.joblib")):
        if path.stem in ML_NAMES:
            add(path, f"{ML_NAMES[path.stem]} · ml_runs", "ml")
    for path in sorted((root / "runs").glob("**/weights/best.pt")):
        add(path, f"YOLO · {path.parent.parent.name}", "yolo")
    return found


def load_inspector(backend, path):
    """Load only a checkpoint from a trusted local project directory."""
    path = Path(path)
    if backend == "ml":
        import joblib
        import warnings
        from sklearn.exceptions import InconsistentVersionWarning

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                bundle = joblib.load(path)
        except InconsistentVersionWarning as exc:
            raise ValueError(
                f"Ce modèle nécessite scikit-learn {exc.original_sklearn_version}. "
                "Installez les dépendances de requirements-streamlit.txt."
            ) from exc
        if bundle["descriptor"] not in ML_NAMES:
            raise ValueError("Descripteur ML inconnu.")
        if not bundle.get("classes") or len(bundle["classes"]) != len(bundle["thresholds"]):
            raise ValueError("Métadonnées de classification ML invalides.")
        return bundle
    if backend == "yolo":
        from ultralytics import YOLO

        return YOLO(str(path))
    if backend == "unet":
        from models.segmentation.inference import load_unet

        return load_unet(path)
    if backend in ("dl", "retinanet"):
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if backend == "dl":
            from models.dl.classifiers import build_classifier
            from torchvision import transforms

            name, classes = saved["model"], list(saved["classes"])
            thresholds, size = list(saved["thresholds"]), int(saved["size"])
            if name not in DL_NAMES or not classes or len(classes) != len(thresholds) or size < 1:
                raise ValueError("Métadonnées de classification invalides.")
            if any(not 0 <= float(t) <= 1 for t in thresholds):
                raise ValueError("Seuils de classification invalides.")
            model = build_classifier(name, len(classes), pretrained=False)
            model.load_state_dict(saved["state_dict"])
            transform = transforms.Compose([
                transforms.Resize((size, size)), transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            return model.to(device).eval(), device, transform, classes, thresholds
        from finetuning.train_resnet50_coco_detector import build_detector

        cfg = saved["config"]
        model = build_detector(len(cfg["classes"]), pretrained=False,
                               min_size=cfg["min_size"], max_size=cfg["max_size"])
        model.load_state_dict(saved["model"])
        return model.to(device).eval(), device, cfg["classes"]
    raise ValueError(f"Type de modèle inconnu · {backend}")


def classification_rows(classes, scores, thresholds):
    return [{"Classe": str(name), "Score": float(score), "Seuil": float(threshold),
             "Présent": bool(score >= threshold)}
            for name, score, threshold in zip(classes, scores, thresholds)]


def draw_detections(image, rows, show_labels=True, show_scores=True):
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default()
    width = max(2, round(max(result.size) / 600))
    for row in rows:
        box = (row["X min"], row["Y min"], row["X max"], row["Y max"])
        draw.rectangle(box, outline="#e2ad5f", width=width)
        text = " ".join(part for part in [
            row["Classe"] if show_labels else "",
            f'{row["Confiance"]:.2f}' if show_scores else "",
        ] if part)
        if text:
            draw.text((box[0], max(0, box[1]-14)), text, fill="#fff8e8",
                      font=font, stroke_width=2, stroke_fill="#34271f")
    return result


def inspect_image(backend, bundle, image, confidence=0.25, iou=0.45,
                  imgsz=640, show_labels=True, show_scores=True):
    """Return classification scores or localized detections for one RGB image."""
    image = image.convert("RGB")
    if backend == "unet":
        from models.segmentation.inference import overlay_mask, segment_image

        classes = bundle[2]
        mask = segment_image(image, bundle)
        counts = np.bincount(mask.ravel(), minlength=len(classes))
        rows = [{"Classe": name, "Pixels": int(counts[i]),
                 "Part de l’image": float(counts[i] / mask.size)}
                for i, name in enumerate(classes) if i > 0]
        return {"task": "segmentation", "rows": rows, "image": overlay_mask(image, mask)}
    if backend == "ml":
        import cv2
        from models.ml.features import extract_features

        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        features = np.asarray([extract_features(gray, bundle["descriptor"])])
        model = bundle["model"]
        probability = bundle["descriptor"] == "lbp"
        scores = (model.predict_proba(features) if probability else model.decision_function(features))[0]
        return {"task": "classification", "score_type": "Probabilité" if probability else "Marge SVM",
                "rows": classification_rows(bundle["classes"], scores, bundle["thresholds"])}
    if backend == "dl":
        import torch

        model, device, transform, classes, thresholds = bundle
        with torch.inference_mode():
            scores = model(transform(image).unsqueeze(0).to(device)).sigmoid()[0].cpu().tolist()
        return {"task": "classification", "score_type": "Score sigmoid",
                "rows": classification_rows(classes, scores, thresholds)}
    if backend == "yolo":
        prediction = bundle.predict(source=image, conf=confidence, iou=iou, imgsz=imgsz,
                                    verbose=False)[0]
        rows = []
        if prediction.boxes is not None:
            for box, cls, score in zip(prediction.boxes.xyxy.cpu().tolist(),
                                       prediction.boxes.cls.cpu().tolist(),
                                       prediction.boxes.conf.cpu().tolist()):
                rows.append(detection_row(box, prediction.names[int(cls)], score))
    elif backend == "retinanet":
        import torch
        from torchvision.transforms.functional import to_tensor

        model, device, classes = bundle
        previous_iou = model.nms_thresh
        try:
            model.nms_thresh = iou
            with torch.inference_mode():
                prediction = model([to_tensor(image).to(device)])[0]
        finally:
            model.nms_thresh = previous_iou
        rows = [detection_row(box, classes[int(cls)], score)
                for box, cls, score in zip(prediction["boxes"].cpu().tolist(),
                                            prediction["labels"].cpu().tolist(),
                                            prediction["scores"].cpu().tolist()) if score >= confidence]
    else:
        raise ValueError(f"Type de modèle inconnu · {backend}")
    return {"task": "detection", "rows": rows,
            "image": draw_detections(image, rows, show_labels, show_scores)}


def detection_row(box, name, score):
    x1, y1, x2, y2 = box
    return {"Classe": str(name), "Confiance": float(score), "X min": round(x1, 1),
            "Y min": round(y1, 1), "X max": round(x2, 1), "Y max": round(y2, 1)}
