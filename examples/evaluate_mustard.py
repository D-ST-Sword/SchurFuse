"""Pool five original-MUStARD test folds per seed and evaluate fixed source queries."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from schurfuse.__main__ import load
from schurfuse.core import metrics

SEEDS = (7, 22, 42, 93, 99)
ARMS = ('full', 'C', 'C+T', 'C+A', 'C+V', 'conditional', 'marginal')
METRICS = ('MAE', 'MSE', 'Corr', 'Acc2', 'F1w', 'MacroF1', 'UAR',
           'PrecisionWeighted', 'RecallWeighted', 'NLL', 'Brier')


def pool_folds(folds, expected_count=690):
    ids = np.concatenate([f['ids'] for f in folds])
    y = np.concatenate([f['target'] for f in folds])
    if len(ids) != expected_count or len(set(ids.tolist())) != expected_count:
        raise ValueError('Outer-test folds must partition the expected unique utterances')
    if len(y) != expected_count or set(np.unique(y)) != {-1., 1.}:
        raise ValueError('Expected aligned binary targets -1/+1')
    result = {'ids': ids, 'target': y}
    for arm in ARMS:
        p = np.concatenate([f[arm] for f in folds])
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError('Invalid predictions for ' + arm)
        result[arm] = p
    return result


def decision_changes(y, before, after):
    previous = (before >= 0) == (y >= 0)
    current = (after >= 0) == (y >= 0)
    repaired = int(np.sum(~previous & current))
    spoiled = int(np.sum(previous & ~current))
    return dict(repaired=repaired, new_errors=spoiled,
                accuracy_gain_pp=100 * (repaired - spoiled) / len(y))


def main(args):
    by_seed, choices = {}, []
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        folds = []
        for fold in range(5):
            model = joblib.load(args.runs / f'fold{fold}_s{seed}.joblib')
            if model.dataset not in ('mustard', 'mustardpp'):
                raise ValueError('Expected an original-MUStARD binary checkpoint')
            if model.seed != seed:
                raise ValueError('Checkpoint seed does not match its filename')
            model.device = args.device
            data = load(args.folds / f'fold{fold}' / 'test.npz')
            if len(data['ids']) != 138:
                raise ValueError('Each original-MUStARD test fold must contain 138 rows')
            obs = model.observations(data)
            conditional = model.rank_sources(existing=(3,), candidates=(0,1,2))[0][0]
            marginal = model.rank_sources(existing=(), candidates=(0,1,2))[0][0]
            row = dict(ids=data['ids'], target=data['target'], full=model.predict_scores(obs),
                       C=model.predict_scores(obs, (3,)))
            for j, name in enumerate(('T', 'A', 'V')):
                row['C+' + name] = model.query(obs, existing=(3,), added=j)['prediction_after']
            row['conditional'] = row['C+' + 'TAV'[conditional]]
            row['marginal'] = row['C+' + 'TAV'[marginal]]
            choices.append(dict(seed=seed, fold=fold, conditional='TAV'[conditional], marginal='TAV'[marginal]))
            folds.append(row)
        pooled = pool_folds(folds)
        y = pooled['target']
        by_seed[str(seed)] = {arm: dict(metrics=metrics(y, pooled[arm], 'mustard'),
                                      changes_from_C=decision_changes(y, pooled['C'], pooled[arm]))
                             for arm in ARMS}
        np.savez_compressed(args.output / f'seed{seed}_predictions.npz', **pooled)
    summary = {arm: {key: dict(mean=float(np.mean([v[arm]['metrics'][key] for v in by_seed.values()])),
                              sd=float(np.std([v[arm]['metrics'][key] for v in by_seed.values()], ddof=1)))
                     for key in METRICS} for arm in ARMS}
    report = dict(summary=summary, per_seed=by_seed, training_defined_choices=choices)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    with threadpool_limits(limits=2):
        main(parser.parse_args())
