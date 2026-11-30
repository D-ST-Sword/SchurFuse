# Data and fitting protocol

SchurFuse takes frozen, aligned feature vectors. Feature extraction is upstream
of this package. The primary experiments use the target utterance, without
preceding dialogue, speaker labels or unimodal task labels.

## Prepared inputs

Store each partition as an `.npz` file with `text`, `audio`, `vision`, `target`
and `ids`. Features are finite two-dimensional arrays with a shared row order;
targets and string IDs are one-dimensional. Use unique IDs and disjoint train,
validation and test partitions. Loading does not enable NumPy pickle support.

| Dataset | CLI name | Text encoder | Text width | Audio width | Visual width |
| --- | --- | --- | ---: | ---: | ---: |
| MUStARD++ | `mustardpp` | RoBERTa-large | 1024 | 50 | 4096 |
| UR-FUNNY | `urfunny` | RoBERTa-large | 1024 | 162 | 742 |
| CH-SIMS | `sims` | Chinese RoBERTa-wwm-ext | 768 | 66 | 1418 |
| Original MUStARD | `mustard` | RoBERTa-large | 1024 | 50 | 4096 |

Audio and visual widths above are **after pooling**: temporal mean followed by
population standard deviation (`ddof=0`). Per-frame widths are 25/2048,
81/371 and 33/709 for MUStARD++, UR-FUNNY and CH-SIMS, respectively. Exclude
padded frames where masks are available. The matched original-MUStARD cache
uses all 50 adapted bins, as specified in [its protocol](original_mustard.md).
Do not standardize the entire dataset before creating partitions; `fit`
estimates standardization within the appropriate training fold.

| Dataset | Partition protocol |
| --- | --- |
| MUStARD++ | 1,202 feature-complete utterances; five stratified outer folds with seed 42; reserve 15% of each outer-training partition for validation using seed `142 + fold` |
| UR-FUNNY | Fixed 7,614 / 980 / 994 train / validation / test rows |
| CH-SIMS | Fixed 1,368 / 456 / 457 train / validation / test rows |
| Original MUStARD | Five official outer folds; 469 / 83 / 138 rows per fold |

Preserve the paper's feature-matched manifests. Regenerating row order or using
the original providers' alternative feature releases defines a different input
protocol. Prepared features, manifests and trained checkpoints are not included.

## Estimator

1. Standardize each feature coordinate on the fitting partition and normalize
   each example to unit L2 norm.
2. Fit three RBF kernel predictors and an independently fitted joint-kernel
   predictor. The joint kernel is `0.6 K_T + 0.2 K_A + 0.2 K_V`, with kernel
   scale 1. Classification uses `SVC(C=10)`; CH-SIMS uses
   `SVR(C=10, epsilon=0.1)`. The joint score is not a weighted mean of scores.
3. Construct a four-column out-of-fold score table using three base folds.
   Fit the offset and task direction by least squares, and residual covariance
   by Ledoit-Wolf shrinkage with `1e-6` diagonal regularization.
4. Use a second three-fold split of the score table to obtain calibration
   scores. Calibrate with `tanh((exp(alpha) * mu + beta) / 2)`. The loss is MAE
   on CH-SIMS; binary tasks use logistic loss plus `0.5 * MAE`. Both add
   `0.001 * (alpha**2 + beta**2)`, with bounds `[-3, 3]` and `[-2, 2]`.
5. Fit the final geometry to all OOF rows and the four final predictors to the
   full training partition. Validation and test rows are not added to training.

All datasets use seeds **7, 22, 42, 93 and 99**. The calibration folds use
`seed + 1000`. Seeds vary cross-fit partitions; full-training kernel predictors
are deterministic. Prior precision is 1. The implementation uses float64 kernel
construction. CUDA is optional and does not replace the CPU support-vector solver.

## Full prediction and source queries

Predictor indices are T=0, A=1, V=2, C=3. The main benchmark uses all four.
For a source query, the same fitted offset, task direction, covariance and
scalar calibration are retained. Given an existing set, `rank_sources` orders
candidates by the conditional information increment. The ordering is fixed
within a fit; `query` additionally returns an example-dependent signed update.

A set containing C already uses all three raw modalities. Predictor-subset
queries are therefore distinct from tests with missing input modalities.
The returned `correction` is in latent-state units, while `prediction_before`
and `prediction_after` are calibrated task scores. No test labels enter the
selection API.

## Metrics and aggregation

- Sarcasm and humor use targets -1/+1; predictions equal to zero are positive.
- CH-SIMS keeps neutral targets. Positive means strictly greater than zero.
  Acc-3 cut points are -0.1 and 0.1; Acc-5 adds -0.7 and 0.7. Boundary values
  belong to the lower interval. Scores are clipped to [-1, 1] for these bins.
- Main metrics are MAE, Pearson correlation, Acc-2 and weighted F1; CH-SIMS
  also reports Acc-3 and Acc-5. The evaluator exports additional class metrics.
  Accuracy and F1 in JSON are fractions, not percentages.
- Pool outer-test folds **within each seed**, compute its metrics, then report
  mean and sample SD (`ddof=1`) across the five seeds. Do not average fold
  correlations or treat the 25 fits as 25 independent test replicates.

For the original-MUStARD evaluator, use [the dedicated commands](original_mustard.md).
