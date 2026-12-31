import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from finetuning.train_unet import crop_pair, loss_function, metrics_from_confusion
from models.segmentation.inference import pixel_labels, segment_image
from models.segmentation.unet import UNet
from scripts.prepare_wood_segmentation import box_coverage, color_lut, decode_mask, select_training_paths


class UNetTests(unittest.TestCase):
    def test_mask_colors_and_coverage(self):
        colors = np.zeros((4, 4, 3), dtype=np.uint8)
        colors[1:3, 1:3] = (255, 0, 100)
        buffer = BytesIO()
        Image.fromarray(colors).save(buffer, format="BMP")
        mask = decode_mask(buffer.getvalue(), color_lut())
        self.assertEqual(int(mask[1, 1]), 2)
        self.assertEqual(box_coverage(mask, [(2, 0.5, 0.5, 0.5, 0.5)]), 1.0)

    def test_metrics_exclude_background_and_absent_classes(self):
        result = metrics_from_confusion([[90, 5, 0], [2, 8, 0], [0, 0, 0]],
                                        ["Background", "Crack", "Absent"])
        self.assertAlmostEqual(result["foreground_mean_iou"], 8 / 15)
        self.assertAlmostEqual(result["foreground_mean_dice"], 16 / 23)
        self.assertIsNone(result["classes"][2]["iou"])
        binary = metrics_from_confusion([[80, 5, 5], [2, 6, 2], [1, 3, 6]],
                                        ["Background", "A", "B"])["defect_binary"]
        self.assertAlmostEqual(binary["iou"], 17 / 30)
        self.assertAlmostEqual(binary["dice"], 34 / 47)

    def test_forward_loss_and_tiling(self):
        torch.set_num_threads(2)
        model = UNet(3, base=2)
        x = torch.zeros(1, 3, 32, 32)
        y = torch.zeros(1, 32, 32, dtype=torch.long)
        y[:, 5:10, 5:10] = 1
        loss = loss_function(model(x), y, torch.ones(3))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        model.eval()
        mask = segment_image(Image.new("RGB", (45, 38)), (model, torch.device("cpu"),
                             ["Background", "A", "B"], 32))
        self.assertEqual(mask.shape, (38, 45))
        _, padded = crop_pair(np.zeros((4, 5, 3), np.uint8), np.zeros((4, 5), np.uint8), 0, 0, 8)
        self.assertEqual(int(padded[7, 7]), 255)

    def test_background_margin(self):
        logits = torch.tensor([[[[2.0, 1.0]], [[3.0, 4.0]], [[0.0, 2.0]]]])
        self.assertTrue(torch.equal(pixel_labels(logits), logits.argmax(1)))
        self.assertEqual(pixel_labels(logits, background_margin=2).tolist(), [[[0, 1]]])

    def test_rare_training_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f"{i}.jpg" for i in range(4)]
            for i in range(4):
                (root / f"{i}.txt").write_text(f"{9 if i == 3 else 0} .5 .5 .1 .1\n")
            selected = select_training_paths(paths, root, 2, 1)
            self.assertIn(paths[3], selected)
            self.assertEqual(len(selected), 2)


if __name__ == "__main__":
    unittest.main()
