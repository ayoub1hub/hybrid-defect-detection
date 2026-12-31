import tempfile
import unittest
from pathlib import Path

from models.inspection import classification_rows, discover_models


class InspectionTests(unittest.TestCase):
    def test_discovery_only_lists_supported_trained_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [
                "results/dl_multilabel/swin_t/best.pt",
                "results/ml_multilabel_tuned/hog.joblib",
                "models/weights/yolo/best.pt",
                "models/weights/yolo/yolo11n.pt",
                "results/dl_runs/experiment/resnet50_coco/best.pt",
                "results/dl_multilabel/unknown/best.pt",
            ]
            for relative in files:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            models = discover_models(root)
            self.assertEqual(len(models), 4)
            self.assertEqual({m.backend for m in models}, {"dl", "ml", "yolo"})
            self.assertFalse(any(m.path.name == "yolo11n.pt" for m in models))

    def test_multilabel_scores_use_saved_thresholds(self):
        rows = classification_rows(["crack", "knot"], [-0.2, 0.8], [-0.5, 0.9])
        self.assertTrue(rows[0]["Présent"])
        self.assertFalse(rows[1]["Présent"])
        self.assertEqual(rows[0]["Score"], -0.2)

    def test_standard_resnet_classifier_variants(self):
        try:
            from models.dl.classifiers import build_classifier
        except (ImportError, ModuleNotFoundError) as exc:
            self.skipTest(f"Dépendances PyTorch/Torchvision indisponibles : {exc}")

        for name in ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152"):
            try:
                model = build_classifier(name, 3, pretrained=False)
            except (ImportError, ModuleNotFoundError) as exc:
                self.skipTest(f"Dépendances PyTorch/Torchvision indisponibles : {exc}")
            self.assertEqual(model.fc.out_features, 3)


if __name__ == "__main__":
    unittest.main()
