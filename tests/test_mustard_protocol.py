import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from examples.evaluate_mustard import ARMS, decision_changes, pool_folds
from examples import evaluate_mustard
from schurfuse import SchurFuse


class MustardProtocolTest(unittest.TestCase):
    def fold(self, ids):
        y = np.array([-1., 1.])
        return dict(ids=np.array(ids), target=y, **{arm: y.copy() for arm in ARMS})

    def test_pooling_and_unique_ids(self):
        result = pool_folds([self.fold(['a', 'b']), self.fold(['c', 'd'])], expected_count=4)
        np.testing.assert_array_equal(result['target'], [-1, 1, -1, 1])
        np.testing.assert_array_equal(result['full'], result['target'])
        with self.assertRaises(ValueError):
            pool_folds([self.fold(['a', 'b']), self.fold(['b', 'd'])], expected_count=4)
        with self.assertRaises(ValueError):
            pool_folds([self.fold(['a', 'b'])], expected_count=4)

    def test_decision_changes_include_zero_as_positive(self):
        y = np.array([-1., 1., 1., -1.])
        before = np.array([.2, -.2, .2, -.2])
        after = np.array([-.2, 0., -.1, -.2])
        self.assertEqual(decision_changes(y, before, after),
                         dict(repaired=2, new_errors=1, accuracy_gain_pp=25.))

    def test_evaluation_outputs_five_pooled_seeds(self):
        def checkpoint(path):
            seed = int(path.stem.split('_s')[1])
            model = SchurFuse('mustard', seed=seed)
            model.geometry_ = dict(offset=np.zeros(4), h=np.array([.8,.2,.4,.9]), covariance=np.eye(4))
            model.calibration_ = np.zeros(2)
            model.observations = lambda record: record['scores']
            return model

        def record(path):
            fold = int(path.parent.name.removeprefix('fold'))
            y = np.tile([-1., 1.], 69)
            scores = y[:,None] * np.array([.8,.2,.4,.9]) + np.random.default_rng(fold).normal(size=(138,4))
            return dict(ids=np.arange(fold*138,(fold+1)*138), target=y, scores=scores)

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(runs=Path('runs'), folds=Path('folds'), output=Path(tmp), device='cpu')
            with patch.object(evaluate_mustard.joblib, 'load', side_effect=checkpoint), \
                 patch.object(evaluate_mustard, 'load', side_effect=record), \
                 contextlib.redirect_stdout(io.StringIO()):
                evaluate_mustard.main(args)
            result = json.loads((Path(tmp)/'summary.json').read_text())
            self.assertEqual(len(result['per_seed']), 5)
            self.assertEqual(len(result['training_defined_choices']), 25)
            self.assertEqual(set(result['summary']), set(ARMS))
            for seed, arms in result['per_seed'].items():
                self.assertEqual(arms['full']['metrics']['n'], 690)
                with np.load(Path(tmp)/f'seed{seed}_predictions.npz', allow_pickle=False) as saved:
                    self.assertEqual(len(np.unique(saved['ids'])), 690)
