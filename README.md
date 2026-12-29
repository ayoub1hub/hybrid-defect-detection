# Hybrid Defect Detection

Wood inspection project with a Streamlit interface, trained ML and DL models,
YOLO detection and experimental U-Net segmentation. Everything needed for the
demo is in this folder.

## Run the interface

Open PowerShell in this folder and run the following commands with Python 3.12
or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Choose a trained model, select **Exemple fourni** or upload an image, then click
**Lancer l’analyse**. The interface offers CSV export and annotated images for
localization models. The first installation downloads Python packages and may
take some time. In the other guides, run `python` from the activated virtual
environment or use `.\.venv\Scripts\python.exe` in its place.

For webcam and video inspection, see the [video guide](docs/video.md).

## Where everything is

| Folder | Purpose |
| --- | --- |
| `app.py`, `ui/` | Streamlit interface |
| `models/ml/` | HOG, GLCM and LBP feature extraction and classifiers |
| `models/dl/` | ResNet, EfficientNet and Swin classifiers |
| `models/segmentation/` | U-Net architecture and inference |
| `models/weights/yolo/` | Trained YOLO checkpoint and YOLO starting weights |
| `results/` | Trained ML/DL and U-Net checkpoints, metrics and plots |
| `examples/` | Ten demo images and their source information |
| `data/` | Instructions for downloading optional training data |
| `finetuning/` | DL, RetinaNet and U-Net training entry points |
| `scripts/` | Data preparation, training, evaluation and notebook generation |
| `benchmarking/` | Combine saved classification metrics |
| `notebooks/` | Kaggle notebooks |
| `metadata/` | Image IDs for matching original segmentation masks |
| `docs/` | Interface and experiment guides |
| `tests/` | Automated tests |

## Models and evaluation

The included models are HOG + SVM, GLCM + SVM, LBP + Random Forest, ResNet-50,
EfficientNet-B0, Swin-T, YOLO and the extended U-Net pilot. The U-Net pilot has
low segmentation scores and is intended for demonstration and further training.
Whole-image classification uses F1, detection uses mAP, and segmentation uses
IoU and Dice. The scores describe different tasks and should be read separately.

The reference classification comparison is in
`results/benchmarks/multilabel_comparison.csv`. The U-Net pilot metrics and plots
are in `results/unet_runs/pilot_extended/`.

## Training and datasets

The full dataset is not included because it occupies many gigabytes. The demo
images are provided for inspection and should not be used as an evaluation set.
To prepare the full YOLO-format dataset, install its dependencies and run

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
```

This downloads and exports the full dataset under `data/`. For Kaggle, attach the
`wood_kaggle` dataset and follow the notebook instructions. U-Net additionally
requires the original semantic maps. See the guides for
[U-Net](docs/unet.md), [COCO transfer learning](docs/resnet50_coco.md),
[DL benchmarking](docs/dl_benchmark.md), [YOLO training](finetuning/README.md)
and [Streamlit](docs/streamlit.md).

## Check the project

Install the optional COCO evaluation dependency to run the full test suite.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-coco.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe benchmarking/compare.py
```

The trained model files are included in this folder. Git ignores `.pt` and
`.joblib` files by default, so share them separately if you publish the code to a
repository. Keep the full dataset and virtual environment outside version control.
