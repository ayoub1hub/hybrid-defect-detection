"""Create a short moving view of bundled images for a video smoke test."""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'examples/videos/wood_demo.mp4')
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != '.mp4':
        parser.error('Choisissez un nouveau fichier .mp4.')
    names = ['02_crack.jpg', '03_dead_knot.jpg', '05_live_knot.jpg', '10_resin.jpg']
    images = [cv2.imread(str(ROOT / 'examples/wood' / name)) for name in names]
    if any(image is None for image in images):
        parser.error('Image de démonstration introuvable.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    width, height, fps, frames_per_image = 960, 384, 12, 24
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit('Impossible de créer la vidéo.')
    try:
        for image in images:
            h, w = image.shape[:2]
            for i in range(frames_per_image):
                crop_h = int(min(h, w * height / width) * (1 - 0.06 * i / frames_per_image))
                crop_w = min(w, int(crop_h * width / height))
                x = int((w - crop_w) * i / (frames_per_image - 1))
                y = (h - crop_h) // 2
                frame = cv2.resize(image[y:y + crop_h, x:x + crop_w], (width, height))
                writer.write(frame)
    finally:
        writer.release()
    print(args.output)


if __name__ == '__main__':
    main()
