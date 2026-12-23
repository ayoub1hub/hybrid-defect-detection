# Fine-tuning

The DL training entry point fine-tunes ImageNet-pretrained backbones for the
10-label wood inspection task. It writes a checkpoint and metrics per model.
For a COCO-pretrained ResNet-50 detector and classifier, see
[the COCO experiment](../docs/resnet50_coco.md).
Run from the project root. Use a new output directory for each experiment.

```powershell
python finetuning/train_dl.py --model swin_t --output results/dl_runs/local_swin
```

Available models are `resnet50`, `efficientnet_b0` and `swin_t`. Use
`--scratch` only for an explicitly unpretrained experiment. See
`scripts/benchmark_dl_multilabel.py --help` for options. GPU is used when
available. ImageNet weights require internet access or a cached copy.

YOLO detection fine-tuning is a separate task. Use `scripts/train.py` or
`notebooks/wood_finetune_kaggle.ipynb`. The existing `models/weights/yolo/best.pt` is a
stripped checkpoint, so fine-tune from its weights without `--resume`.

