"""Offline smoke tests using synthetic images and randomly initialized weights."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.models.detection import (
    RetinaNet_ResNet50_FPN_Weights, retinanet_resnet50_fpn,
)

from finetuning import train_resnet50_coco_detector as training
from models.dl.classifiers import build_classifier


class CocoTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        model = retinanet_resnet50_fpn(weights=None, weights_backbone=None)
        cls.state = model.state_dict()

    def test_backbone_transfer(self):
        weights = RetinaNet_ResNet50_FPN_Weights
        with patch.object(weights, "get_state_dict", return_value=self.state):
            model = build_classifier("resnet50_coco", 2, pretrained=True)
        self.assertTrue(torch.equal(model.conv1.weight, self.state["backbone.body.conv1.weight"]))
        model.eval()
        with torch.inference_mode():
            self.assertEqual(tuple(model(torch.zeros(1, 3, 64, 64)).shape), (1, 2))
        restored = build_classifier("resnet50_coco", 2, pretrained=False)
        restored.load_state_dict(model.state_dict())

    def test_box_augmentation(self):
        image = Image.new("RGB", (100, 80))
        boxes = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        labels = torch.tensor([1])
        with patch.object(training.random, "random", side_effect=[0.0, 0.0, 1.0]):
            _, flipped, output_labels = training.augment_image(image, boxes.clone(), labels)
        self.assertTrue(torch.equal(flipped, torch.tensor([[70.0, 40.0, 90.0, 60.0]])))
        self.assertTrue(torch.equal(output_labels, labels))
        with patch.object(training.random, "random", side_effect=[1.0, 1.0, 0.0]), \
             patch.object(training.random, "uniform", side_effect=[1.0, 0.0, 0.0]):
            _, scaled, _ = training.augment_image(image, boxes.clone(), labels)
        self.assertTrue(torch.equal(scaled, boxes))

    def test_detector_training_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, output = root / "data", root / "run"
            data.mkdir()
            (data / "data.yaml").write_text("names: [crack, knot]\n", encoding="utf-8")
            for split in ("train", "val", "test"):
                image_dir, label_dir = data / "images" / split, data / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                Image.new("RGB", (96, 64), "tan").save(image_dir / "000001.jpg")
                (label_dir / "000001.txt").write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")
            argv = ["train", "--data", str(data), "--output", str(output),
                    "--epochs", "1", "--batch", "1", "--min-size", "64",
                    "--max-size", "96", "--device", "cpu", "--evaluate-test"]
            with patch.object(RetinaNet_ResNet50_FPN_Weights, "get_state_dict", return_value=self.state), \
                 patch.object(sys, "argv", argv):
                training.main()
            for filename in ("best.pt", "last.pt", "history.csv", "val_metrics.json", "test_metrics.json"):
                self.assertTrue((output / filename).is_file(), filename)
            metrics = json.loads((output / "val_metrics.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(metrics["map"])
            checkpoint = torch.load(output / "best.pt", weights_only=True)
            restored = training.build_detector(2, pretrained=False, min_size=64, max_size=96)
            restored.load_state_dict(checkpoint["model"])
            resume = ["train", "--data", str(data), "--output", str(output),
                      "--epochs", "2", "--batch", "1", "--min-size", "64",
                      "--max-size", "96", "--device", "cpu", "--resume"]
            with patch.object(sys, "argv", resume):
                training.main()
            self.assertEqual(torch.load(output / "last.pt", weights_only=True)["epoch"], 2)


if __name__ == "__main__":
    unittest.main()
