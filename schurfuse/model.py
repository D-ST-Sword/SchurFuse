"""Fitting, inference, and conditional contributions in the four-score model."""
import numpy as np
from . import core

class SchurFuse:
    def __init__(self, dataset="mustardpp", seed=42, device="cpu"):
        if dataset not in ("mustard", "mustardpp", "urfunny", "sims"):
            raise ValueError("dataset must be mustard, mustardpp, urfunny, or sims")
        self.dataset, self.seed, self.device = dataset, seed, device
        self.regression = dataset == "sims"

    @staticmethod
    def features(record):
        x = [np.asarray(record[k], dtype=np.float64) for k in ("text","audio","vision")]
        if any(a.ndim != 2 or not np.isfinite(a).all() for a in x):
            raise ValueError("Provide finite, pooled two-dimensional feature arrays")
        if len({len(a) for a in x}) != 1:
            raise ValueError("Modalities must have aligned rows")
        return x

    def fit(self, record):
        raw = self.features(record)
        y = np.asarray(record["target"], dtype=np.float64).reshape(-1)
        if len(y) != len(raw[0]) or not np.isfinite(y).all():
            raise ValueError("Targets must align with the feature rows")
        if not self.regression and set(np.unique(y)) != {-1.,1.}:
            raise ValueError("Binary targets must be -1 and +1")
        oof = np.empty((len(y),4))
        for fit, held in core.splits(y,self.seed,self.regression):
            a,b,_ = core.standardize([x[fit] for x in raw],[x[held] for x in raw])
            oof[held],_ = core.fit_observers(a,b,y[fit],self.device,self.regression)
        raw_cal = np.empty(len(y))
        for fit,held in core.splits(y,self.seed+1000,self.regression):
            geometry = core.fit_geometry(oof[fit],y[fit])
            raw_cal[held] = core.global_score(oof[held],geometry)
        self.calibration_,self.calibration_status_ = core.calibrate(raw_cal,y,self.regression)
        self.geometry_ = core.fit_geometry(oof,y)
        train,_,scalers = core.standardize(raw,raw)
        _,models = core.fit_observers(train,train,y,self.device,self.regression)
        self.observers_ = dict(train_features=train,scalers=scalers,
                               classifiers=models,weights=core.WEIGHTS.copy())
        self.oof_scores_ = oof
        return self

    def observations(self, record):
        raw = self.features(record)
        normalized = [core.normalize(s.transform(x))
                      for s,x in zip(self.observers_["scalers"],raw)]
        return core.predict_observers(self.observers_,normalized,self.device,self.regression)

    def state(self, observations, subset=(0,1,2,3)):
        subset = tuple(subset)
        if len(set(subset)) != len(subset) or any(i not in range(4) for i in subset):
            raise ValueError("Subset must contain unique indices from 0,1,2,3")
        if not subset:
            return np.zeros(len(observations)),1.
        idx = np.array(subset)
        g = self.geometry_
        a = g["h"][idx]
        direction = np.linalg.solve(g["covariance"][np.ix_(idx,idx)],a)
        precision = float(1+a@direction)
        return (observations[:,idx]-g["offset"][idx])@direction/precision,precision

    def predict_scores(self, observations, subset=(0,1,2,3)):
        mu,_ = self.state(observations,subset)
        alpha,beta = self.calibration_
        return np.tanh((np.exp(alpha)*mu+beta)/2)

    def predict(self, record):
        return self.predict_scores(self.observations(record))

    def innovation(self, observations, existing=(3,), added=2):
        if added in existing or added not in range(4):
            raise ValueError("Added predictor must be outside the existing subset")
        mu,J = self.state(observations,existing)
        g=self.geometry_;S=g["covariance"];a=g["h"];h=observations-g["offset"]
        ix=list(existing)
        if ix:
            q=np.linalg.solve(S[np.ix_(ix,ix)],S[ix,added])
            variance=S[added,added]-q@S[ix,added]
            B=(a[added]-q@a[ix])/np.sqrt(variance)
            v=(h[:,added]-h[:,ix]@q)/np.sqrt(variance)
        else:
            variance=S[added,added];B=a[added]/np.sqrt(variance);v=h[:,added]/np.sqrt(variance)
        delta=B/(J+B*B)*(v-B*mu)
        return dict(correction=delta,precision_increment=float(B*B),
                    information=float(.5*np.log1p(B*B/J)),task_sensitivity=float(B),
                    error_variance=float(variance))

    def rank_sources(self, existing=(3,), candidates=None):
        """Return (index, information) pairs, highest first; ties use index order.

        This ranking is fixed by the fitted geometry, not by query labels or
        individual examples. An empty candidate set returns an empty list.
        """
        existing = tuple(existing)
        if candidates is None:
            candidates = tuple(j for j in range(4) if j not in existing)
        candidates = tuple(candidates)
        if len(set(candidates)) != len(candidates):
            raise ValueError("Candidate indices must be unique")
        self.state(np.zeros((1,4)), existing)
        values = [(j, self.innovation(np.zeros((1,4)), existing, j)["information"])
                  for j in candidates]
        return sorted(values, key=lambda item: (-item[1], item[0]))

    def query(self, observations, existing=(3,), added=2):
        """Return information, raw-state correction, and calibrated predictions.

        Both predictions retain the full-model calibration. The correction is
        in latent-state units, not the difference of calibrated predictions.
        """
        existing = tuple(existing)
        result = self.innovation(observations, existing, added)
        before, _ = self.state(observations, existing)
        result.update(state_before=before, state_after=before+result["correction"],
                      prediction_before=self.predict_scores(observations, existing),
                      prediction_after=self.predict_scores(observations, existing+(added,)))
        return result
