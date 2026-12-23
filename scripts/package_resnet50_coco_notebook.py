"""Generate the self-contained Kaggle notebook for COCO transfer learning."""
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

    markdown("""# Wood defects — ResNet-50 with COCO transfer learning

Enable a GPU and Internet in Kaggle notebook settings. Attach your private
`wood_kaggle` dataset, containing `wood_kaggle.zip` or the prepared YOLO folders.
The first run downloads the COCO detection weights from PyTorch.

The default experiment is **object detection** with RetinaNet and a ResNet-50
backbone. The source paper describes a ResNet-50 detector without identifying
its full architecture, so this is a reproducible approximation. The optional
**classification** experiment transfers the backbone to a multi-label head and
uses the existing whole-image benchmark protocol.
""")
    code("""import importlib.util, subprocess, sys, shutil
from pathlib import Path
import torch

assert torch.cuda.is_available(), 'Enable a GPU in Kaggle notebook settings.'
print('GPU:', torch.cuda.get_device_name(0), '| Torch:', torch.__version__)
if importlib.util.find_spec('pycocotools') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pycocotools>=2.0.7'])

# Choose 'detection', 'classification', or 'both'.
TASK = 'detection'
DETECTION_EPOCHS = 30
CLASSIFICATION_EPOCHS = 10
TRAIN_LIMIT = 1200  # 0 uses the entire existing split
EVAL_LIMIT = 300    # 0 uses the entire existing split
EVALUATE_TEST = False  # Set True once for the selected detector.
PROJECT = Path('/kaggle/working/wood_coco_project')
for folder in ('finetuning', 'models/dl', 'scripts'):
    (PROJECT / folder).mkdir(parents=True, exist_ok=True)
""")
    code("""def find_dataset(root):
    return [p for p in root.rglob('data.yaml')
            if all((p.parent / part / split).is_dir()
                   for part in ('images', 'labels') for split in ('train', 'val', 'test'))]

input_root = Path('/kaggle/input')
matches = find_dataset(input_root)
if not matches:
    archives = list(input_root.rglob('wood_kaggle.zip'))
    assert len(archives) == 1, f'Expected one wood_kaggle.zip, found {archives}'
    extracted = Path('/kaggle/working/wood_coco_input')
    extracted.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(archives[0]), str(extracted))
    matches = find_dataset(extracted)
assert len(matches) == 1, f'Expected one prepared dataset, found {matches}'
DATA = matches[0].parent
print('Dataset:', DATA)
""")
    markdown("""## Experiment code

These cells write the project scripts into Kaggle's working directory.
""")
    for relative in ("finetuning/train_resnet50_coco_detector.py", "models/dl/classifiers.py",
                     "scripts/benchmark_dl_multilabel.py"):
        source = (ROOT / relative).read_text(encoding="utf-8-sig")
        code(f"%%writefile /kaggle/working/wood_coco_project/{relative}\n{source}")
    markdown("""## Train

Detection selects the checkpoint using validation COCO mAP. The optional
classifier uses the project's multi-label protocol. The 1,200/300 limits are a
pilot. Full splits require more GPU time and storage. Save a notebook version
with outputs to keep the files in `/kaggle/working`.
""")
    code("""assert TASK in ('detection', 'classification', 'both')
if TASK in ('detection', 'both'):
    cmd = [sys.executable, '-u', str(PROJECT / 'finetuning/train_resnet50_coco_detector.py'),
           '--data', str(DATA), '--output', '/kaggle/working/resnet50_coco_detection',
           '--epochs', str(DETECTION_EPOCHS), '--train', str(TRAIN_LIMIT),
           '--eval', str(EVAL_LIMIT), '--batch', '2', '--device', 'cuda']
    if EVALUATE_TEST:
        cmd.append('--evaluate-test')
    subprocess.run(cmd, check=True)
if TASK in ('classification', 'both'):
    cmd = [sys.executable, '-u', str(PROJECT / 'scripts/benchmark_dl_multilabel.py'),
           '--model', 'resnet50_coco', '--data', str(DATA),
           '--output', '/kaggle/working/dl_results', '--epochs', str(CLASSIFICATION_EPOCHS),
           '--train', str(TRAIN_LIMIT), '--eval', str(EVAL_LIMIT), '--device', 'cuda']
    subprocess.run(cmd, check=True)
""")
    markdown("""## Inspect a validation image

For the detector, compare the annotated boxes with predictions from the best
validation checkpoint. Adjust the display threshold to inspect more boxes.
""")
    code("""if TASK in ('detection', 'both'):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    sys.path.insert(0, str(PROJECT / 'finetuning'))
    from train_resnet50_coco_detector import build_detector, WoodBoxes, class_names

    checkpoint = torch.load('/kaggle/working/resnet50_coco_detection/best.pt',
                            map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    detector = build_detector(len(cfg['classes']), pretrained=False,
                              min_size=cfg['min_size'], max_size=cfg['max_size'])
    detector.load_state_dict(checkpoint['model'])
    detector = detector.cuda().eval()
    example = WoodBoxes(DATA, 'val', 1, cfg['seed'] + 1, cfg['classes'])
    image, target = example[0]
    with torch.inference_mode():
        prediction = {k: v.cpu() for k, v in detector([image.cuda()])[0].items()}
    threshold = 0.4
    keep = prediction['scores'] >= threshold

    def draw_boxes(ax, boxes, labels, scores=None):
        ax.imshow(image.permute(1, 2, 0).numpy())
        for i, (box, label) in enumerate(zip(boxes.tolist(), labels.tolist())):
            x1, y1, x2, y2 = box
            ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                           fill=False, edgecolor='lime', linewidth=1.5))
            text = cfg['classes'][label]
            if scores is not None:
                text += f' {scores[i]:.2f}'
            ax.text(x1, y1, text, color='black', fontsize=8,
                    bbox=dict(facecolor='lime', alpha=0.8, pad=1))
        ax.axis('off')

    fig, axes = plt.subplots(2, 1, figsize=(15, 9))
    draw_boxes(axes[0], target['boxes'], target['labels'])
    axes[0].set_title('Ground truth')
    draw_boxes(axes[1], prediction['boxes'][keep], prediction['labels'][keep],
               prediction['scores'][keep])
    axes[1].set_title(f'Prediction, threshold {threshold}')
    plt.tight_layout()
    plt.show()
""")
    code("""for path in sorted(Path('/kaggle/working').glob('resnet50_coco_detection/*metrics.json')):
    print(path.name, path.read_text())
for path in sorted(Path('/kaggle/working').glob('dl_results/*/metrics.csv')):
    print(path, path.read_text())
""")
    path = ROOT / "notebooks/wood_resnet50_coco_kaggle.ipynb"
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
