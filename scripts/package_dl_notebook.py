"""Build a self-contained Kaggle notebook for the multi-label DL benchmark."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

    def code(source):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": source.splitlines(keepends=True)})

    markdown("""# Wood defects — pretrained multi-label DL benchmark
Enable a GPU and attach the wood_kaggle dataset. The notebook runs ResNet-50,
EfficientNet-B0 and Swin-T using the same default image selection as the ML
benchmark. Internet access or cached ImageNet weights is needed for pretraining.
""")
    code("""import sys, subprocess, zipfile
from pathlib import Path
import torch
assert torch.cuda.is_available(), "Enable GPU in notebook settings."
print("GPU:", torch.cuda.get_device_name(0), "Torch:", torch.__version__)
""")
    code("""input_root = Path('/kaggle/input')
matches = [p for p in input_root.rglob('data.yaml')
           if (p.parent / 'images/train').is_dir() and (p.parent / 'labels/train').is_dir()]
if not matches:
    archives = list(input_root.rglob('wood_kaggle.zip'))
    assert len(archives) == 1, f"Expected one wood_kaggle.zip, found {archives}"
    extracted = Path('/kaggle/working/wood_input')
    extracted.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(extracted)
    matches = [p for p in extracted.rglob('data.yaml')
               if (p.parent / 'images/train').is_dir() and (p.parent / 'labels/train').is_dir()]
assert len(matches) == 1, f"Expected one YOLO dataset, found {matches}"
data_dir = matches[0].parent
print("Dataset:", data_dir)
""")
    for relative in ("models/dl/classifiers.py", "scripts/benchmark_dl_multilabel.py"):
        source = (ROOT / relative).read_text(encoding="utf-8-sig")
        code(f"target = Path('/kaggle/working/wood_dl_project') / {relative!r}\ntarget.parent.mkdir(parents=True, exist_ok=True)\ntarget.write_text({source!r}, encoding='utf-8')\n")
    markdown("""## Train and evaluate
Each model uses 1,200 training images and 300 images per evaluation split, seed 42.
The best validation-loss checkpoint is retained. Thresholds are selected on
validation. Results are exploratory, especially for rare classes.
""")
    code("""project = Path('/kaggle/working/wood_dl_project')
out = Path('/kaggle/working/dl_results')
for name in ('resnet50', 'efficientnet_b0', 'swin_t'):
    command = [sys.executable, '-u', str(project / 'scripts/benchmark_dl_multilabel.py'),
               '--model', name, '--data', str(data_dir), '--output', str(out),
               '--device', 'cuda', '--epochs', '10', '--batch', '16']
    subprocess.run(command, check=True)
""")
    code("""import csv
for path in sorted(out.glob('*/metrics.csv')):
    print(path.parent.name)
    with path.open() as f:
        for row in csv.DictReader(f):
            print(row)
""")
    markdown("""Save a notebook version with outputs to retain the checkpoints and reports
under dl_results. Select models using validation metrics. The exploratory test
subset has already been viewed and is unsuitable as a fresh final holdout.
""")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    path = ROOT / "notebooks/wood_multilabel_dl_kaggle.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

