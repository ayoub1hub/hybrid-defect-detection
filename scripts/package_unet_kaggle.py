"""Build the self-contained Kaggle notebook for wood U-Net segmentation."""
import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": source.splitlines(keepends=True)})

    def code(source):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": source.splitlines(keepends=True)})

    markdown("""# Wood defects — U-Net segmentation

Enable GPU and Internet in Kaggle settings. Attach the existing `wood_kaggle`
dataset containing `wood_kaggle.zip` or the prepared `wood_yolo` folders.
The original pixel masks are downloaded from Zenodo unless
`Semantic Maps.zip` is already attached. The archive checksum is verified.

U-Net learns 10 defect classes plus background from the original semantic maps.
Validation and test use complete images tiled without overlap. The default
training subset is a pilot. Use the validation foreground mIoU and Dice to
assess segmentation quality.
""")
    code("""import base64, gzip, shutil, subprocess, sys, urllib.request
from pathlib import Path
import torch

assert torch.cuda.is_available(), 'Enable GPU in Kaggle notebook settings.'
print('GPU:', torch.cuda.get_device_name(0), '| Torch:', torch.__version__)
PROJECT = Path('/kaggle/working/wood_unet_project')
for folder in ('models/segmentation', 'scripts', 'finetuning', 'metadata'):
    (PROJECT / folder).mkdir(parents=True, exist_ok=True)
(PROJECT / 'models/__init__.py').touch()
(PROJECT / 'models/segmentation/__init__.py').touch()
(PROJECT / 'finetuning/__init__.py').touch()

TRAIN_IMAGES = 1200   # 0 uses the entire existing train split
EVAL_IMAGES = 150     # 0 uses entire validation/test splits
PATCH_SIZE = 512
BASE = 16
BATCH = 8
PATCHES = 2
EPOCHS = 15
EVALUATE_TEST = False  # Enable after selecting the final checkpoint
CALIBRATE = False  # Optionally tune the foreground/background margin on validation
PREPARED = Path('/kaggle/working/wood_segmentation')
OUTPUT = Path('/kaggle/working/unet_run')
""")
    code("""def find_data(root):
    return [p.parent for p in root.rglob('data.yaml')
            if all((p.parent / 'images' / s).is_dir() and (p.parent / 'labels' / s).is_dir()
                   for s in ('train', 'val', 'test'))]

inputs = Path('/kaggle/input')
matches = find_data(inputs)
if not matches:
    archives = list(inputs.rglob('wood_kaggle.zip'))
    assert len(archives) == 1, f'Expected wood_kaggle.zip, found {archives}'
    extracted = Path('/kaggle/working/wood_unet_input')
    extracted.mkdir(parents=True, exist_ok=True)
    if not find_data(extracted):
        shutil.unpack_archive(str(archives[0]), str(extracted))
    matches = find_data(extracted)
assert len(matches) == 1, f'Expected one wood dataset, found {matches}'
DATA = matches[0]
maps = list(inputs.rglob('Semantic Maps.zip'))
if maps:
    assert len(maps) == 1
    MAPS = maps[0]
else:
    MAPS = Path('/kaggle/working/Semantic Maps.zip')
    if not MAPS.exists():
        urllib.request.urlretrieve(
            'https://zenodo.org/api/records/4694695/files/Semantic%20Maps.zip/content', MAPS)
print('Images:', DATA, '| Maps:', MAPS)
""")
    markdown("""## Experiment code

The image-ID mapping connects the existing YOLO split names to the original
semantic maps. Preparation checks the map dimensions and same-class box coverage.
""")
    for relative in ("models/segmentation/unet.py", "models/segmentation/inference.py",
                     "scripts/prepare_wood_segmentation.py", "scripts/calibrate_unet.py",
                     "finetuning/train_unet.py"):
        source = (ROOT / relative).read_text(encoding="utf-8-sig")
        code(f"%%writefile /kaggle/working/wood_unet_project/{relative}\n{source}")
    mapping = base64.b64encode(gzip.compress(
        (ROOT / "metadata/wood_image_ids.csv").read_bytes(), mtime=0)).decode("ascii")
    code(f"""mapping = "{mapping}"
(PROJECT / 'metadata/wood_image_ids.csv').write_bytes(gzip.decompress(base64.b64decode(mapping)))
""")
    markdown("""## Prepare masks

Preparation can take several minutes. It reuses already prepared masks when
the settings match. The original images remain in the attached dataset or
the extracted input folder.
""")
    code("""subprocess.run([
    sys.executable, '-u', str(PROJECT / 'scripts/prepare_wood_segmentation.py'),
    '--data', str(DATA), '--maps', str(MAPS),
    '--ids', str(PROJECT / 'metadata/wood_image_ids.csv'), '--output', str(PREPARED),
    '--train-limit', str(TRAIN_IMAGES), '--eval-limit', str(EVAL_IMAGES), '--seed', '42',
    '--min-train-per-class', '5',
], check=True, cwd=PROJECT)
""")
    markdown("""## Train

The model is trained from scratch with weighted cross-entropy and foreground
soft Dice. The best checkpoint is selected using validation foreground mIoU.
Use a new output folder for each run.
""")
    code("""cmd = [sys.executable, '-u', str(PROJECT / 'finetuning/train_unet.py'),
       '--images', str(DATA), '--masks', str(PREPARED), '--output', str(OUTPUT),
       '--epochs', str(EPOCHS), '--batch', str(BATCH), '--patch-size', str(PATCH_SIZE),
       '--base', str(BASE), '--patches', str(PATCHES), '--workers', '2', '--device', 'cuda']
if EVALUATE_TEST and not CALIBRATE:
    cmd.append('--evaluate-test')
subprocess.run(cmd, check=True, cwd=PROJECT)

REPORT_DIR = OUTPUT
if CALIBRATE:
    REPORT_DIR = Path('/kaggle/working/unet_calibrated')
    cmd = [sys.executable, '-u', str(PROJECT / 'scripts/calibrate_unet.py'),
           '--checkpoint', str(OUTPUT / 'best.pt'), '--images', str(DATA),
           '--masks', str(PREPARED), '--output', str(REPORT_DIR)]
    if EVALUATE_TEST:
        cmd.append('--evaluate-test')
    subprocess.run(cmd, check=True, cwd=PROJECT)
""")
    code("""import json
for name in ('val_metrics.json', 'test_metrics.json'):
    path = REPORT_DIR / name
    if path.exists():
        print(name, json.loads(path.read_text()))
""")
    markdown("""## Inspect a validation image

The overlay shows predicted pixel classes. The original semantic mask is shown
alongside it. The displayed example is from the validation split.
""")
    code("""import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, str(PROJECT))
from models.segmentation.inference import load_unet, segment_image, overlay_mask
from finetuning.train_unet import read_manifest

row = read_manifest(PREPARED, 'val')[0]
with Image.open(DATA / 'images' / 'val' / (row['stem'] + '.jpg')) as f:
    image = f.convert('RGB')
with Image.open(PREPARED / 'masks/val' / (row['stem'] + '.png')) as f:
    truth = __import__('numpy').array(f.convert('L'))
bundle = load_unet(REPORT_DIR / 'best.pt')
prediction = segment_image(image, bundle)
fig, axes = plt.subplots(3, 1, figsize=(15, 11))
for ax, view, title in zip(axes, (image, overlay_mask(image, truth), overlay_mask(image, prediction)),
                           ('Source', 'Ground truth', 'Prediction')):
    ax.imshow(view)
    ax.set_title(title)
    ax.axis('off')
plt.tight_layout()
plt.show()
""")
    markdown("""Save a notebook version with outputs to retain `best.pt`,
`history.csv` and the metric reports in Kaggle's output. Foreground means
exclude background and classes absent from both target and prediction.
""")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    path = ROOT / "notebooks/wood_unet_kaggle.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
