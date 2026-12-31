# Benchmarking

From the project root, run `python benchmarking/compare.py` to combine the
saved whole-image multi-label results in
`results/benchmarks/multilabel_comparison.csv`.

The ML benchmark is `scripts/benchmark_multilabel.py`. The DL benchmark is
`scripts/benchmark_dl_multilabel.py`. Both select the same default shuffled
image paths with seed 42 and limits of 1,200 train and 300 per evaluation split.
Keep these arguments and the dataset identical when rerunning. The combined CSV
uses existing metrics and does not verify that image selections match.

Choose models using validation metrics and deployment constraints. The test
subset has already been inspected, so a fresh independent holdout is needed for
a final unbiased estimate. Rare classes are poorly represented in this sample.
The crop-classification experiments are a separate task and are excluded.

