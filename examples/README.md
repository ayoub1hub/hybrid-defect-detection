# Demo images

`wood/` contains ten JPEG examples selected to cover the annotated defect classes.
An image can contain several classes. `manifest.csv` records the original ID,
source split and annotation labels. These examples are for interface demonstrations.
They are part of the original project splits and must not be used as a fresh test set.

Source images and annotations come from the
[wood surface defects dataset](https://huggingface.co/datasets/iluvvatar/wood_surface_defects/tree/4b12277dc906869ec6e0552ac9d3975df9a7aa12),
based on the work of Kodytek, Bodzas and Bilik. The dataset card lists
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images were exported
as JPEGs by `scripts/prepare_data.py` and selected from the existing splits.
