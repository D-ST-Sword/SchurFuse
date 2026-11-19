<div align="center">

# SchurFuse

### When the Stronger Predictor Adds Less:<br>Schur Innovation Fusion for Multimodal Decisions

**Yiwen Wang · Jiahao Qin**

[Method](#method) · [Data](#data) · [Training](#training) · [Inference](#inference)

</div>

SchurFuse combines three unimodal kernel predictors and a joint predictor through their cross-fitted error covariance. Its Schur decomposition measures what an added predictor contributes after the existing predictions are known.

## Method

<p align="center"><img src="assets/overview.png" width="900" alt="SchurFuse model and training procedure"></p>

The same fitted model provides the fused score, conditional precision increments, and signed corrections for individual examples. The implementation covers kernel observers, cross-fitting, shrinkage covariance, task calibration, and evaluation.

## Installation

```bash
python -m pip install -e .
```

CPU execution is supported. CUDA accelerates kernel construction; the support-vector solvers run on the CPU.

## Data

Use prepared `.npz` files with aligned rows:

| Key | Shape | Content |
| --- | --- | --- |
| `text` | N × D_t | Frozen text features |
| `audio` | N × D_a | Pooled acoustic features |
| `vision` | N × D_v | Pooled visual features |
| `target` | N | Signed task target |
| `ids` | N | Unique example identifiers |

Source datasets: [MUStARD++](https://github.com/cfiltnlp/MUStARD_Plus_Plus), [UR-FUNNY](https://github.com/ROC-HCI/UR-FUNNY), [CH-SIMS](https://github.com/thuiar/MMSA). The repository does not redistribute recordings, feature banks, or checkpoints.

Use the manuscript's text encoders and data partitions. Acoustic and visual sequences are summarized by temporal mean and standard deviation, excluding padded frames. Training-only standardization and sample normalization are handled by the model. Binary targets are -1/+1; CH-SIMS uses continuous targets in [-1,1].

## Training

```bash
python -m schurfuse train --dataset mustardpp --seed 42 \
  --train data/fold0/train.npz --output runs/fold0_s42.joblib
python -m schurfuse evaluate --checkpoint runs/fold0_s42.joblib \
  --data data/fold0/test.npz --output runs/fold0_s42_test
```

Repeat for the five outer folds of MUStARD++; pool their held-out predictions within each seed before computing metrics. UR-FUNNY and CH-SIMS use their fixed splits. The five seeds are 7, 22, 42, 93 and 99. Seeds change cross-fit partitions; the final full-training kernel predictors are deterministic.

## Inference

```python
import joblib

model = joblib.load("runs/fold0_s42.joblib")
scores = model.observations(test_data)
prediction = model.predict_scores(scores)
visual_update = model.innovation(scores, existing=(3,), added=2)
```

Predictor indices are text (0), audio (1), vision (2), and joint (3). Subsetting predictors is not modality masking: the joint predictor still uses all three inputs. Load only trusted joblib files.

Binary decisions include zero for MUStARD++ and UR-FUNNY. CH-SIMS retains neutral targets and uses a strictly positive threshold; its three- and five-class boundaries follow the paper. Evaluation exports all metrics as JSON and aligned predictions as NumPy arrays.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@unpublished{wang2026schurfuse,
  title = {When the Stronger Predictor Adds Less: Schur Innovation Fusion for Multimodal Decisions},
  author = {Yiwen Wang and Jiahao Qin},
  year = {2026},
  note = {Manuscript}
}
```

Correspondence: jiahao.qin19@gmail.com
