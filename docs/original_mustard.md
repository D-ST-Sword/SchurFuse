# Original MUStARD replication

This protocol corresponds to the original-MUStARD replication and conditional
source-query analysis in the manuscript. The original corpus overlaps MUStARD++;
it is a separate protocol, not an independent fourth task.

## Inputs and partitions

Use the 690 utterances and five official outer-fold assignments from
[MUStARD](https://github.com/soujanyaporia/MUStARD), preserving the feature-matched
manifest's row order. Each outer fold has 469 training, 83 validation and 138 test
rows. The validation split uses seed `142 + fold` for folds numbered 0 through 4.
Do not regenerate the outer folds from a new random split. Every utterance must
occur in exactly one outer-test fold.

The reported replication uses these frozen features:

| Input | Feature source | Model input width |
| --- | --- | ---: |
| Text | RoBERTa-large utterance vector | 1024 |
| Audio | eGeMAPS-v02, 25 coordinates per time bin | 50 |
| Video | ResNet-152, 2048 coordinates per time bin | 4096 |

The matched acoustic and visual cache contains 50 temporal bins. Concatenate
their temporal mean and population standard deviation (`ddof=0`) in that order.
For the reported cache, pooling uses all 50 bins. Preserve the upstream temporal
adaptation; switching to a different pooling or padding convention changes the
experiment. Keep the text vector unchanged. Provide finite arrays with keys
`text`, `audio`, `vision`, `target` and `ids`; targets are -1/+1 and IDs are unique.

The original provider's released BERT/acoustic feature files are a different
input protocol. They do not reproduce this RoBERTa/eGeMAPS comparison. Obtaining
the same features and split manifest is required to reproduce the reported
numbers; neither feature files nor raw recordings are included in this repository.
The manuscript reports the older released-feature/cross-show experiments separately.

Arrange prepared files as follows:

```text
data/original_mustard/
  fold0/train.npz
  fold0/valid.npz
  fold0/test.npz
  ...
  fold4/train.npz
  fold4/valid.npz
  fold4/test.npz
```

## Fit SchurFuse

After installing the repository with `python -m pip install -e .`:

```bash
for seed in 7 22 42 93 99; do
  for fold in 0 1 2 3 4; do
    python -m schurfuse train --dataset mustard --seed "$seed" \
      --train "data/original_mustard/fold${fold}/train.npz" \
      --output "runs/original_mustard/fold${fold}_s${seed}.joblib"
  done
done
```

This uses the existing estimator without a dataset-specific architecture:

- Four RBF-SVM scores, `C=10`, kernel scale 1.
- Joint kernel weights: text 0.6, audio 0.2, vision 0.2.
- Three-fold base cross-fitting and three-fold meta cross-fitting.
- Training-only standardization, followed by sample-wise normalization.
- Ledoit--Wolf residual covariance plus `1e-6` diagonal regularization.
- Prior precision 1 and the existing scalar task calibration.

The seeds vary cross-fit partitions. Full-training SVM fits are deterministic;
the simple loop refits them for convenience. No validation or test label selects
the source or changes the frozen hyperparameters. The `valid.npz` files are kept
separate and are not concatenated into the fitting data. CUDA can accelerate
kernel construction with `--device cuda:0`; the support-vector solver remains
on the CPU. The reference runs use float64 kernels.

## Evaluate full fusion and source queries

```bash
python examples/evaluate_mustard.py \
  --folds data/original_mustard \
  --runs runs/original_mustard \
  --output outputs/original_mustard
```

Only load trusted joblib checkpoints. The evaluator pools the five outer-test
folds into 690 unique rows **within each seed**, then computes the mean and sample
SD (`ddof=1`) across the five seed-level metrics. It does not treat 25 fold/seed
fits as independent metric replicates.

The output separates these arms:

- `full`: all four prediction pathways.
- `C`, `C+T`, `C+A`, `C+V`: fixed subsets with the full-model calibration.
- `conditional`: maximize information after C using training-fitted geometry.
- `marginal`: maximize standalone information, then add that predictor to C.

C already receives text, audio and video. Adding V consults a separate visual
prediction; it does not introduce a previously missing raw modality. Selection
is fixed per fit, not a test-label-dependent or per-utterance routing rule.
The main benchmark uses `full`; the query result must not replace its table row.

`summary.json` contains all score/classification metrics, per-class reports,
confusion matrices, selected sources, and repairs/new errors relative to C.
Per-seed prediction archives retain IDs and targets. These generated files are
local outputs excluded from version control.

For the manuscript's feature-matched run, full fusion has 74.00 +/- 0.52% accuracy;
the conditional query has 75.01 +/- 0.36%, and marginal selection has
74.52 +/- 0.76%. These values identify the evaluation arms, not a requirement to
tune new runs until they match. The classification threshold includes zero.
