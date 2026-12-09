<div align="center">

# SchurFuse

### When the Stronger Predictor Adds Less:<br>Schur Innovation Geometry for Multimodal Fusion

**Yiwen Wang · Jiahao Qin**

[Datasets](#datasets) · [Method](#method) · [Training](#training) · [Conditional Queries](#conditional-queries) · [Protocol](docs/protocol.md) · [Citation](#citation)

</div>

The strongest standalone predictor need not provide the most useful correction to an existing judgment. SchurFuse combines three unimodal kernel predictors and one joint predictor in a learned error metric. Conditional innovation geometry separates the information supplied by an additional score from the signed correction it makes to an individual prediction.

## Datasets

| Dataset | Task | Official repository |
| --- | --- | --- |
| MUStARD++ | Multimodal sarcasm detection | [cfiltnlp/MUStARD_Plus_Plus](https://github.com/cfiltnlp/MUStARD_Plus_Plus) |
| MUStARD | Original sarcasm protocol | [soujanyaporia/MUStARD](https://github.com/soujanyaporia/MUStARD) |
| UR-FUNNY | Multimodal humor detection | [ROC-HCI/UR-FUNNY](https://github.com/ROC-HCI/UR-FUNNY) |
| CH-SIMS | Chinese multimodal sentiment analysis | [thuiar/MMSA](https://github.com/thuiar/MMSA) |

Follow each provider's download instructions and terms of use. Data are obtained from the providers; this repository supplies the model code and dataset entry points. Feature preparation and evaluation splits are described in the [protocol](docs/protocol.md).

## Method

<p align="center"><a href="assets/overview.pdf"><img src="assets/overview.png" width="900" alt="SchurFuse: four kernel predictions, cross-fitted error geometry, and conditional innovation queries"></a></p>

The same fitted model provides the fused score, conditional precision increments, and signed corrections for individual examples. The implementation covers kernel observers, cross-fitting, shrinkage covariance, task calibration, and evaluation.

| Component | Entry point |
| --- | --- |
| Kernel predictors, residual covariance, calibration and metrics | [`schurfuse/core.py`](schurfuse/core.py) |
| Full fusion, predictor subsets and conditional queries | [`schurfuse/model.py`](schurfuse/model.py) |
| Training and evaluation commands | [`schurfuse/__main__.py`](schurfuse/__main__.py) |
| Original-MUStARD pooled-fold evaluation | [`examples/evaluate_mustard.py`](examples/evaluate_mustard.py) |

## Installation

```bash
git clone https://github.com/D-ST-Sword/SchurFuse.git
cd SchurFuse
python -m pip install -e .
python -m schurfuse --help
```

Use Python 3.10 or later. CPU execution is supported. CUDA accelerates kernel construction; the support-vector solvers run on the CPU.

## Data

Use prepared `.npz` files with aligned rows:

| Key | Shape | Content |
| --- | --- | --- |
| `text` | N × D_t | Frozen text features |
| `audio` | N × D_a | Pooled acoustic features |
| `vision` | N × D_v | Pooled visual features |
| `target` | N | Signed task target |
| `ids` | N | Unique example identifiers |

The dataset links are listed [above](#datasets). This repository contains SchurFuse code, tests, documentation and architecture artwork; baseline implementations and checkpoints are not included.

Use the manuscript's text encoders and data partitions. Acoustic and visual sequences are summarized by temporal mean and standard deviation, excluding padded frames. Training-only standardization and sample normalization are handled by the model. Binary targets are -1/+1; CH-SIMS uses continuous targets in [-1,1].

The [data and fitting protocol](docs/protocol.md) gives input widths, partition sizes, hyperparameters and metric boundaries. Prepared features must be obtained separately from the dataset providers; this package starts from those features.

## Training

```bash
python -m schurfuse train --dataset mustardpp --seed 42 \
  --train data/fold0/train.npz --output runs/fold0_s42.joblib
python -m schurfuse evaluate --checkpoint runs/fold0_s42.joblib \
  --data data/fold0/test.npz --output runs/fold0_s42_test
```

Repeat for the five outer folds of MUStARD++; pool their held-out predictions within each seed before computing metrics. UR-FUNNY and CH-SIMS use their fixed splits. The five seeds are 7, 22, 42, 93 and 99. Seeds change cross-fit partitions; the final full-training kernel predictors are deterministic.

Original MUStARD uses `--dataset mustard`, the same binary estimator with its own data partitions. Its 690-utterance replication uses the five official outer folds. See the [protocol and evaluation commands](docs/original_mustard.md) for feature preparation, fold pooling and source-query evaluation.

## Conditional Queries

```python
import joblib
import numpy as np

model = joblib.load("runs/fold0_s42.joblib")
with np.load("data/fold0/test.npz", allow_pickle=False) as archive:
    test_data = dict(archive)
scores = model.observations(test_data)
prediction = model.predict_scores(scores)
visual_update = model.innovation(scores, existing=(3,), added=2)
ranking = model.rank_sources(existing=(3,))
next_source = ranking[0][0]
query = model.query(scores, existing=(3,), added=next_source)
```

Predictor indices are text (0), audio (1), vision (2), and joint (3). Subsetting predictors is not modality masking: the joint predictor still uses all three inputs. Load only trusted joblib files.

`rank_sources` returns `(predictor_index, conditional_information)` pairs in descending order. It uses the fitted training geometry, needs no query labels, and is fixed across examples within a fit. `query` returns conditional information, the signed **latent-state** correction, and calibrated predictions before and after the addition. Both predictions retain the full-model calibration. The main benchmark model always uses all four scores; the source-budget queries are a separate evaluation arm.

For marginal selection, use `model.rank_sources(existing=(), candidates=(0, 1, 2))`; for selection after the joint predictor, use `existing=(3,)`. The [original-MUStARD evaluator](examples/evaluate_mustard.py) compares both rules and records repairs and new errors relative to C.

Binary decisions include zero for MUStARD++, original MUStARD and UR-FUNNY. CH-SIMS retains neutral targets and uses a strictly positive threshold; its three- and five-class boundaries follow the paper. Evaluation exports all metrics as JSON and aligned predictions as NumPy arrays.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use small synthetic inputs, without dataset downloads or GPU access. They cover Schur identities, source queries, coordinate invariance, metric boundaries, model serialization, command-line training/evaluation and five-fold pooling. See [verification notes](docs/verification.md).

## Citation

```bibtex
@unpublished{wang2026schurfuse,
  title = {When the Stronger Predictor Adds Less: Schur Innovation Geometry for Multimodal Fusion},
  author = {Yiwen Wang and Jiahao Qin},
  year = {2026},
  note = {Manuscript}
}
```

The arXiv identifier will be added after announcement. Machine-readable citation metadata is in [CITATION.cff](CITATION.cff).

Correspondence: jiahao.qin19@gmail.com
