# ResNet-50 with COCO transfer learning

Kodytek, Bodzas and Bilik describe a COCO-pretrained ResNet-50 detector in the
technical validation of their [wood dataset paper](https://f1000research.com/articles/10-581/v2).
They report 81% accuracy after 30 epochs, using a 40/60 training/test split.
The paper does not fully specify the detector or define the reported accuracy
well enough to reproduce that number exactly.

This project offers two experiments.

| Experiment | Output | Evaluation |
|---|---|---|
| RetinaNet with ResNet-50 FPN, pretrained on COCO | Boxes and defect classes | COCO bbox mAP and per-class AP |
| ResNet-50 backbone transferred from the COCO detector | Whole-image multi-label predictions | Micro/macro F1 and other classification metrics |

RetinaNet is an implementation choice. Its architecture, data splits,
augmentation settings and evaluation differ from the paper. The 81% figure cannot be
compared directly with our mAP or F1. The classifier transfers only the ResNet
backbone and trains a new multi-label head. The original ImageNet ResNet-50
benchmark remains unchanged.

## Kaggle

Import `notebooks/wood_resnet50_coco_kaggle.ipynb` into a Kaggle notebook.
Attach the private `wood_kaggle` dataset, enable GPU and Internet, then run all
cells. Select `TASK = 'classification'` for the multi-label benchmark or
`TASK = 'both'` for both experiments. Save a version with outputs to retain
files in `/kaggle/working`. COCO weights are downloaded on the first run.

The default pilot uses 1,200 training images and 300 validation images.
Set `TRAIN_LIMIT = 0` and `EVAL_LIMIT = 0` for the full existing splits.
Detection trains for 30 epochs. Select the checkpoint using validation mAP.
The optional test evaluation uses the existing test split, which has already
been inspected in earlier experiments. Use a fresh holdout for a final study.

## Local commands

```powershell
python -m pip install -r requirements-coco.txt
python finetuning/train_resnet50_coco_detector.py --device cuda
python scripts/benchmark_dl_multilabel.py --model resnet50_coco --output results/dl_multilabel
python benchmarking/compare.py --include-coco
```

The last command expects the other three DL metric files and the ML metrics to
exist in the selected directories. The classification command evaluates the
existing exploratory test split, following the existing benchmark protocol.
Use `--help` for training options. To continue an interrupted detector run,
use the same arguments and output directory with `--resume`. Checkpoints are
saved each epoch. Resume restores optimizer and scheduler state, with a new
data shuffle, so it is not bit-for-bit identical to uninterrupted training.

Detector outputs include `best.pt`, `last.pt`, `history.csv` and
`val_metrics.json`. Add `--evaluate-test` to write `test_metrics.json` after
training. Scores are on a 0–1 scale. `best.pt` is chosen by validation mAP.
The detector retains the COCO regression head and replaces the class logits.
It uses the existing YOLO boxes and splits, with aspect-ratio-preserving
resizing. Training applies horizontal and vertical flips, small translations
and scaling to images and boxes. Use `--no-augment` to disable augmentation.
The paper's exact split and augmentation settings are not reproduced.

If a GPU runs out of memory, reduce `--batch` to 1. For a short smoke test,
use a new output directory and `--train 2 --eval 1 --epochs 1 --min-size 128 --max-size 256`.
