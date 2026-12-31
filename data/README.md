# Optional training data

The full dataset is not bundled. The interface uses the images in `examples/`
and can also analyze uploads.

From the project root, install `requirements-data.txt` and run

```powershell
python scripts/prepare_data.py
```

This downloads the pinned Hugging Face dataset and exports YOLO images and
labels into `data/wood_yolo/`. The export and download cache can take many
gigabytes. The `wood_kaggle` input can be used with the Kaggle notebooks.

For U-Net, download `Semantic Maps.zip` from the
[original dataset record](https://zenodo.org/records/4694695) into
`data/segmentation_source/`, then follow [the U-Net guide](../docs/unet.md).
