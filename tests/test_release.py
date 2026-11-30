"""Portable-package checks, with synthetic inputs only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np

from schurfuse import SchurFuse


def record(seed=8, regression=False):
    rng = np.random.default_rng(seed)
    data = {k: rng.normal(size=(36, 5)) for k in ("text", "audio", "vision")}
    data["target"] = np.linspace(-1, 1, 36) if regression else np.tile([-1., 1.], 18)
    data["ids"] = np.array([f"synthetic_{seed}_{i}" for i in range(36)])
    return data


class ReleaseTest(unittest.TestCase):
    def test_regression_serialization_and_queries(self):
        data = record(regression=True)
        model = SchurFuse("sims", seed=7).fit(data)
        expected = model.predict(data)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
        np.testing.assert_allclose(restored.predict(data), expected, atol=1e-12)
        scores = restored.observations(data)
        query = restored.query(scores, existing=(3,), added=2)
        direct, _ = restored.state(scores, (3, 2))
        np.testing.assert_allclose(query["state_after"], direct, atol=1e-12)

    def test_inference_does_not_consume_targets(self):
        data = record()
        model = SchurFuse(seed=7).fit(data)
        features = {k: data[k] for k in ("text", "audio", "vision")}
        with_wrong_targets = {**features, "target": -data["target"]}
        np.testing.assert_array_equal(model.predict(features), model.predict(with_wrong_targets))
        scores = model.observations(features)
        ranking = model.rank_sources(existing=(3,))
        permuted = scores[::-1]
        source = ranking[0][0]
        q = model.query(scores, added=source)
        q_permuted = model.query(permuted, added=source)
        np.testing.assert_allclose(q["correction"][::-1], q_permuted["correction"])
        self.assertEqual(q["information"], q_permuted["information"])

    def test_cli_train_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "train.npz", **record(8))
            np.savez(root / "test.npz", **record(9))
            env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
            for arguments in (
                ["train", "--dataset", "urfunny", "--seed", "7", "--train",
                 str(root / "train.npz"), "--output", str(root / "model.joblib")],
                ["evaluate", "--checkpoint", str(root / "model.joblib"), "--data",
                 str(root / "test.npz"), "--output", str(root / "test")],
            ):
                result = subprocess.run([sys.executable, "-m", "schurfuse", *arguments],
                                        capture_output=True, text=True, env=env, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads((root / "test/metrics.json").read_text())
            self.assertEqual(metrics["n"], 36)
            self.assertTrue(all(k in metrics for k in ("MAE", "Corr", "Acc2", "F1w")))
            with np.load(root / "test/predictions.npz", allow_pickle=False) as output:
                np.testing.assert_array_equal(output["ids"], record(9)["ids"])
                self.assertEqual(output["observations"].shape, (36, 4))


if __name__ == "__main__":
    unittest.main()
