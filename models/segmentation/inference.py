"""Tile an image through a trained U-Net and visualize pixel labels."""
from pathlib import Path
import math

import numpy as np
import torch
from PIL import Image

from models.segmentation.unet import UNet


def load_unet(path):
    saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    if saved.get("model") != "unet" or saved.get("normalization") != "minus_one_to_one":
        raise ValueError("Checkpoint U-Net incompatible.")
    classes, size = list(saved["classes"]), int(saved["patch_size"])
    if len(classes) < 2 or size < 16 or size % 16:
        raise ValueError("Métadonnées U-Net invalides.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(len(classes), base=int(saved["base"]))
    model.load_state_dict(saved["state_dict"])
    margin = float(saved.get("background_margin", 0.0))
    if not math.isfinite(margin):
        raise ValueError("Marge de fond invalide.")
    return model.to(device).eval(), device, classes, size, margin


def pixel_labels(logits, background_margin=0.0):
    # A positive margin requires stronger foreground evidence.
    foreground, labels = logits[:, 1:].max(dim=1)
    return torch.where(foreground - logits[:, 0] > background_margin, labels + 1, 0)


def segment_image(image, bundle, batch_size=4):
    """Predict each original pixel once, padding edge tiles when necessary."""
    model, device, classes, size, *rest = bundle
    margin = rest[0] if rest else 0.0
    array = np.asarray(image.convert("RGB"))
    height, width = array.shape[:2]
    prediction = np.zeros((height, width), dtype=np.uint8)
    tiles, positions = [], []

    def run_batch():
        tensor = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
        with torch.inference_mode():
            labels = pixel_labels(model(tensor.to(device)), margin).cpu().numpy().astype(np.uint8)
        for label, (x, y, w, h) in zip(labels, positions):
            prediction[y:y+h, x:x+w] = label[:h, :w]
        tiles.clear()
        positions.clear()

    for y in range(0, height, size):
        for x in range(0, width, size):
            part = array[y:y+size, x:x+size]
            h, w = part.shape[:2]
            tile = np.zeros((size, size, 3), dtype=np.uint8)
            tile[:h, :w] = part
            tiles.append(tile)
            positions.append((x, y, w, h))
            if len(tiles) == batch_size:
                run_batch()
    if tiles:
        run_batch()
    return prediction


def overlay_mask(image, mask, alpha=0.45):
    colors = np.array([(0, 0, 0), (16, 255, 255), (255, 0, 100), (255, 0, 0),
                       (255, 100, 0), (0, 255, 0), (0, 0, 255), (100, 0, 100),
                       (255, 175, 0), (0, 64, 0), (255, 0, 255)], dtype=np.float32)
    if mask.max(initial=0) >= len(colors):
        raise ValueError("Classe de segmentation inconnue.")
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    foreground = mask > 0
    base[foreground] = (1-alpha)*base[foreground] + alpha*colors[mask[foreground]]
    return Image.fromarray(base.clip(0, 255).astype(np.uint8))
