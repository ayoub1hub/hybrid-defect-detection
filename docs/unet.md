# U-Net segmentation of wood defects

U-Net predicts a defect class for each pixel. The model uses the original
semantic maps from [Kodytek, Bodzas and Bilik](https://zenodo.org/records/4694695).
The maps contain ten defect classes and a background. The source maps carry
the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.

The project’s YOLO files contain bounding boxes. The preparation script joins
the images to the original pixel maps using `metadata/wood_image_ids.csv`.
The index mapping comes from the
[Hugging Face dataset](https://huggingface.co/datasets/iluvvatar/wood_surface_defects/tree/4b12277dc906869ec6e0552ac9d3975df9a7aa12)
used by `scripts/prepare_data.py`. The preparation checks image dimensions,
map colors and same-class box coverage for each selected image.

## Kaggle

Import `notebooks/wood_unet_kaggle.ipynb`, attach `wood_kaggle.zip` or the
prepared `wood_yolo` folders, and enable GPU and Internet. The notebook
downloads the public semantic-map archive from Zenodo unless it is attached.
It prepares masks, trains U-Net and displays a validation overlay and metrics.
Save a notebook version with outputs to retain the checkpoints.

The default pilot uses 1,200 training images and 150 images per evaluation
split. Training selection reserves up to five images per class when possible.
Validation and test images are sampled from their existing splits without
class balancing. Set the limits to zero for the full splits. Rare classes may
have little or no support, even with this pilot size.

## Local run

Install a PyTorch build compatible with your GPU if you have one, then run
these commands from the project root.

```powershell
python -m pip install -r requirements-unet.txt
python scripts/prepare_wood_segmentation.py --maps "data/segmentation_source/Semantic Maps.zip" --min-train-per-class 5
python finetuning/train_unet.py --masks data/wood_segmentation --output results/unet
```

Download `Semantic Maps.zip` from the Zenodo record above if it is not
already in `data/segmentation_source/`. Its MD5 is
`b06ab6c11b82eb906f64e8bc032cbc66`. Use a new output directory when
changing preparation settings. `--train-limit 0 --eval-limit 0` prepares the
full existing splits and may take substantial time and storage.

The model starts from random weights. Training uses randomly sampled patches,
foreground-focused sampling, weighted cross-entropy and soft Dice loss.
Validation covers every pixel of the selected images once, with padding
excluded. Use `--evaluate-test` for a final test evaluation after selecting
the model. The existing test split has been used in earlier project experiments.
`--init-from` starts a new run from a compatible U-Net checkpoint with a new
optimizer. Set `--base` to the checkpoint’s base width.

## Metrics

IoU is the intersection of predicted and true pixels divided by their union.
Dice is twice the intersection divided by the sum of predicted and true pixels.
The foreground means exclude background and classes absent from both target and
prediction. Per-class results include target and predicted pixel counts.
Pixel accuracy includes background and can be misleading when defects are small.
The reports also merge all defect classes into one foreground class and
calculate binary defect IoU, Dice, precision and recall. These measure
localization while ignoring the predicted defect type.
These segmentation metrics answer a different question from the whole-image
multi-label F1 benchmark.

## Local CPU pilot

The extended pilot initialized from a four-epoch run on 48 images, then
trained for 12 epochs on 128 training images. Validation and test each used
eight images. The best checkpoint was selected at epoch 9 by validation
foreground mIoU. The same small evaluation splits were used in earlier pilot
checks, so these figures are exploratory.

| Split | Class mIoU | Class Dice | Defect IoU | Defect Dice |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4.61% | 7.47% | 13.68% | 24.06% |
| Test | 4.69% | 7.33% | 30.17% | 46.36% |

Class metrics average the defect classes with a nonzero union. Defect metrics
pool all defect types into foreground. Validation pixel accuracy was 96.03%,
largely reflecting background pixels. The model is not ready for inspection
use. Train on more images and examine per-class support and overlays before
selecting a final model.

The [pilot outputs](../results/unet_runs/pilot_extended/) include the history,
confusion matrices, per-class metrics, plots and a validation overlay. The
optional validation margin sweep selected zero and did not improve this pilot.

`best.pt` is selected by validation foreground mIoU. The run also writes
`history.csv`, `val_metrics.json`, `val_confusion.npy` and `last.pt`.
The optional test evaluation writes corresponding test metrics. Copy a trained
`best.pt` to `results/unet/best.pt` to add it to the Streamlit model selector.

Optional calibration selects a foreground/background logit margin using the
validation split. A positive margin requires stronger evidence for a defect.
This adds another validation-based choice and can overfit a small validation
sample. The selected margin is saved in the calibrated checkpoint.

```powershell
python scripts/calibrate_unet.py --checkpoint results/unet/best.pt --output results/unet_runs/calibrated --masks data/wood_segmentation --evaluate-test
```

Generate validation plots and an overlay with

```powershell
python scripts/report_unet.py --run results/unet --preview --masks data/wood_segmentation
```
