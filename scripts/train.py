"""Train an Ultralytics YOLO object detector on the exported dataset."""
import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/wood_yolo/data.yaml")
    parser.add_argument("--model", default="models/weights/yolo/yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="Ex.: 0 pour GPU, cpu pour processeur")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="wood_defects")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--optimizer", default="auto", help="Use SGD to apply a chosen lr0 during fine-tuning")
    parser.add_argument("--resume", action="store_true", help="Resume an unstripped checkpoint with optimizer state")
    args = parser.parse_args()

    model = YOLO(args.model)
    if args.resume:
        model.train(resume=True)
        return
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        lr0=args.lr0,
        optimizer=args.optimizer,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
