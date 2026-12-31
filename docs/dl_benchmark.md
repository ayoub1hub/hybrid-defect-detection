# Whole-image multi-label DL benchmark

The DL classifiers predict the presence of each of the ten defect classes in a
complete image. Targets are derived from the YOLO annotation class IDs.
ResNet-50, EfficientNet-B0 and Swin-T use independent sigmoid outputs.

## Run

Install the dependencies in a working Python environment. On Kaggle, use a GPU
and the prepared wood_yolo dataset. ImageNet weights require internet access
unless already cached. Use --scratch only for an explicitly unpretrained run.

```powershell
python -m pip install -r requirements-dl.txt
python scripts/benchmark_dl_multilabel.py --model resnet50
python scripts/benchmark_dl_multilabel.py --model efficientnet_b0
python scripts/benchmark_dl_multilabel.py --model swin_t
```

On Kaggle, run the same commands in a notebook with paths adjusted to the
attached project and data. For example

```bash
python scripts/benchmark_dl_multilabel.py --model resnet50 --data /kaggle/working/wood_input/wood_yolo --output /kaggle/working/dl_results
```

## Protocol

The default selection uses the same sorted image paths, seeded shuffles and
limits as scripts/benchmark_multilabel.py. It uses 1,200 training images and
300 images each for validation and test, with seed 42. Keep these arguments
identical across ML and DL. The inputs have different feature representations.
DL uses 224 × 224 RGB images and ImageNet normalization. Class-weighted binary
cross entropy trains the models. The lowest validation binary cross entropy
selects the checkpoint. Per-class thresholds are selected on validation when
there are at least five positives and negatives. Other thresholds remain 0.5.

Each model writes best.pt, metrics.csv and per-class reports under its output
folder. Compare validation macro F1, micro F1, per-class recall, training cost
and deployment cost when selecting a model. Use an independent final test
set after model selection. The current test subset has already been inspected
in exploratory experiments and is unsuitable as a fresh holdout.

Rare classes have limited or zero support in the default subset. For a more
representative final study, use the same larger splits for every model with
--train 0 --eval 0 and document class counts. For ML the same flags apply to
scripts/benchmark_multilabel.py.

