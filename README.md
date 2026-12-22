# Hybrid Defect Detection

IDSI3 project for visual inspection of wood.

- **Swin-T classification** predicts which defects are present in an image.
- **YOLO detection** also draws boxes around defects. The Streamlit app uses YOLO.

## Quick start

From the project folder in PowerShell, with Python 3.12 installed

```powershell
py -3.12 -m venv .venv-new
.\.venv-new\Scripts\Activate.ps1
python -m pip install -r requirements-streamlit.txt
python -m streamlit run app.py
```

The app uses YOLO from `models/weights/yolo/best.pt` and Swin-T from
`results/dl_multilabel/swin_t/best.pt`. Upload a wood image and launch the
inspection. The **Classification Swin-T** tab shows labels, scores and thresholds.
If the Swin-T checkpoint is missing, restore it from the Kaggle results archive.
YOLO inspection remains available without it.

## Project map

| Folder | Purpose |
|---|---|
| `models/ml/` | HOG + SVM, GLCM + SVM, LBP + Random Forest |
| `models/dl/` | ResNet-50, EfficientNet-B0 and Swin-T |
| `models/weights/yolo/` | YOLO checkpoints for the app and training |
| `data/` | Local dataset, audits and exports |
| `finetuning/` | DL training entry point |
| `benchmarking/` | Combine saved ML and DL metrics |
| `scripts/` | Data preparation, training and prediction |
| `notebooks/` | Kaggle notebooks |
| `results/` | Reference metrics, reports and local model files |
| `archive/` | Older experiments |
| `docs/` | Detailed DL protocol |

## Run the benchmark

Install the extra dependencies and prepare the dataset if it is missing

```powershell
python -m pip install -r requirements-ml.txt -r requirements-dl.txt -r requirements.txt
python scripts/prepare_data.py
```

Training commands

```powershell
python scripts/benchmark_multilabel.py --output results/ml_runs/new_run
python finetuning/train_dl.py --model swin_t --output results/dl_runs/new_run
```

Other DL choices are `resnet50` and `efficientnet_b0`. Pretrained weights
require internet access or a local cache. Use a new output folder for each run.
GPU training requires a compatible PyTorch installation.

To combine the saved reference metrics

```powershell
python benchmarking/compare.py
```

For a new comparison, train all three DL models, then pass
`--ml results/ml_runs/new_run/metrics.csv --dl results/dl_runs/new_run`.
For ML predictions after training

```powershell
python scripts/predict_multilabel.py path/to/image.jpg --model results/ml_runs/new_run/glcm.joblib
```

## Results

The reference CSV is `results/benchmarks/multilabel_comparison.csv`.

| Model | Test F1 micro | Test F1 macro |
|---|---:|---:|
| Swin-T | 76.78% | 54.98% |
| EfficientNet-B0 | 66.95% | 41.12% |
| ResNet-50 | 63.03% | 35.48% |
| HOG + SVM | 48.19% | 25.05% |
| GLCM + SVM | 45.88% | 25.92% |
| LBP + Random Forest | 41.33% | 22.52% |

These are exploratory whole-image multi-label results from 1,200 training
images and 300 images per evaluation split. Rare classes have limited support.
Use validation to select models and a fresh holdout for final evaluation.
YOLO detection mAP measures a different task.

## Sharing with the team

Git includes code, notebooks and reference metrics. The dataset, virtual
environments, Kaggle ZIP and most trained model files are ignored. Recreate the
dataset and ML models using the commands above. For the original DL checkpoints,
share the Kaggle `results.zip` separately and extract its `dl_results/` folder
as `results/dl_multilabel/`. Keep model files from trusted sources.

Kaggle notebooks live in `notebooks/`. The DL notebook needs the wood dataset,
a GPU and access to ImageNet weights. YOLO fine-tuning is described in
[finetuning](finetuning/README.md). See [benchmarking](benchmarking/README.md)
and the [DL protocol](docs/dl_benchmark.md) for details.
