"""Package the existing YOLO splits and checkpoint for Kaggle."""
import argparse
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/exports/wood_kaggle.zip"))
    args = parser.parse_args()
    dataset = Path("data/wood_yolo")
    checkpoint = Path("models/weights/yolo/best.pt")
    if not (dataset / "data.yaml").is_file() or not checkpoint.is_file():
        raise SystemExit("Missing data/wood_yolo/data.yaml or models/weights/yolo/best.pt")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", compression=ZIP_STORED, allowZip64=True) as archive:
        archive.write(checkpoint, "best.pt")
        archive.write(dataset / "data.yaml", "wood_yolo/data.yaml")
        for kind in ("images", "labels"):
            for split in ("train", "val", "test"):
                folder = dataset / kind / split
                if not folder.is_dir():
                    raise SystemExit(f"Missing folder: {folder}")
                for file in sorted(folder.iterdir()):
                    if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png", ".txt"}:
                        archive.write(file, f"wood_yolo/{kind}/{split}/{file.name}")
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
