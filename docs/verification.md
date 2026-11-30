# Release verification

The 30 November 2026 packaging check ran 15 CPU tests with synthetic inputs.
It did not retrain benchmarks or alter the estimator used in the manuscript.

The suite covers:

- Sequential Schur updates against direct subset solutions.
- Consistent affine-coordinate transformations of the fitted geometry.
- Full fusion, conditional ranking, tied scores and invalid candidate indices.
- Fixed full-model calibration before and after a source addition.
- Inference without targets and permutation-equivariant sample corrections.
- Binary metric thresholds and original-MUStARD estimator parity.
- Five-fold pooling, unique IDs, five-seed aggregation and decision changes.
- CH-SIMS model fitting, serialization and restored conditional queries.
- Command-line training and evaluation with aligned exported predictions.

Reference packaging environment:

| Package | Version |
| --- | --- |
| NumPy | 1.26.4 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| PyTorch | 2.9.1 |
| threadpoolctl | 3.6.0 |

Run `python -m unittest discover -s tests -v` after installation. These checks
test the released computations and interfaces. Reproducing the benchmark
numbers additionally requires the paper's frozen features and split manifests,
described in [the protocol](protocol.md).
