"""SchurFuse kernel observers, error geometry, and task calibration."""
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC, SVR

WEIGHTS = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [.6, .2, .2]])

def splits(y, seed, regression=False):
    if regression:
        return list(KFold(3, shuffle=True, random_state=seed).split(y))
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(y, y))

def standardize(train, other):
    scalers = [StandardScaler().fit(x) for x in train]
    return ([normalize(s.transform(x)) for s, x in zip(scalers, train)],
            [normalize(s.transform(x)) for s, x in zip(scalers, other)], scalers)

def kernels(left, right, device):
    result = []
    for a, b in zip(left, right):
        if device == 'cpu':
            result.append(np.exp(-np.maximum(2 - 2 * a @ b.T, 0)))
            continue
        y = torch.as_tensor(b, dtype=torch.float64, device=device)
        out = np.empty((len(a), len(b)), dtype=np.float64)
        for start in range(0, len(a), 512):
            x = torch.as_tensor(a[start:start+512], dtype=torch.float64, device=device)
            out[start:start+512] = torch.exp(-(2 - 2 * x @ y.T).clamp_min(0)).cpu().numpy()
        result.append(out)
    return np.stack(result)

def fit_observers(train, other, y, device, regression=False):
    kt, kv = kernels(train, train, device), kernels(other, train, device)
    models, observations = [], []
    for w in WEIGHTS:
        model = (SVR(C=10, epsilon=.1, kernel='precomputed', cache_size=256)
                 if regression else SVC(C=10, kernel='precomputed', cache_size=256))
        model.fit(np.einsum('m,mij->ij', w, kt), y)
        evaluate = model.predict if regression else model.decision_function
        observations.append(evaluate(np.einsum('m,mij->ij', w, kv)))
        models.append(model)
    return np.stack(observations, 1), models

def predict_observers(saved, other, device, regression=False):
    gram = kernels(other, saved['train_features'], device)
    return np.stack([(m.predict if regression else m.decision_function)(
        np.einsum('m,mij->ij', w, gram))
        for w, m in zip(saved['weights'], saved['classifiers'])], 1)

def fit_geometry(o, y):
    offset, h = np.linalg.lstsq(np.column_stack([np.ones(len(y)), y]), o, rcond=None)[0]
    error = o - offset - y[:, None] * h
    cov = LedoitWolf().fit(error).covariance_ + np.eye(o.shape[1]) * 1e-6
    scaler = StandardScaler().fit(o)
    return dict(offset=offset, h=h, covariance=cov, error=error,
                context=scaler.transform(o), scaler=scaler)

def global_score(o, state, diagonal=False):
    cov = state['covariance']
    if diagonal:
        cov = np.diag(np.diag(cov))
    direction = np.linalg.solve(cov, state['h'])
    return (o - state['offset']) @ direction / (1 + state['h'] @ direction)

def calibrate(raw, y, regression=False):
    def objective(v):
        logits = np.exp(v[0]) * raw + v[1]
        pred = np.tanh(logits / 2)
        task = np.abs(y - pred)
        if not regression:
            task = np.logaddexp(0, -y * logits) + .5 * task
        return task.mean() + .001 * np.sum(v*v)
    fitted = minimize(objective, np.zeros(2), method='L-BFGS-B', bounds=[(-3, 3), (-2, 2)])
    if not np.isfinite(fitted.fun):
        raise FloatingPointError('Non-finite calibration objective')
    return fitted.x, dict(success=bool(fitted.success), message=str(fitted.message),
                         objective=float(fitted.fun))

def metrics(y, p, dataset):
    y, p = np.asarray(y).reshape(-1), np.asarray(p).reshape(-1)
    assert np.isfinite(y).all() and np.isfinite(p).all()
    a, b = (y > 0, p > 0) if dataset == 'sims' else (y >= 0, p >= 0)
    report = classification_report(a, b, labels=[False, True], output_dict=True, zero_division=0)
    out = dict(MAE=float(np.abs(y-p).mean()), MSE=float(mean_squared_error(y, p)),
               Corr=float(np.corrcoef(y, p)[0, 1]) if min(y.std(), p.std()) > 1e-10 else 0.,
               Acc2=float(accuracy_score(a, b)), F1w=float(f1_score(a, b, average='weighted', zero_division=0)),
               MacroF1=float(report['macro avg']['f1-score']), UAR=float(report['macro avg']['recall']),
               PrecisionWeighted=float(report['weighted avg']['precision']),
               RecallWeighted=float(report['weighted avg']['recall']),
               per_class={k: report[k] for k in ('False', 'True')},
               confusion_matrix=confusion_matrix(a, b, labels=[False, True]).tolist(),
               n=len(y), prediction_std=float(p.std()))
    if dataset == 'sims':
        for k, edges in ((3, [-.1, .1]), (5, [-.7, -.1, .1, .7])):
            edges = np.asarray(edges, dtype=y.dtype)
            out[f'Acc{k}'] = float(accuracy_score(np.digitize(np.clip(y, -1, 1), edges, right=True),
                                                np.digitize(np.clip(p, -1, 1), edges, right=True)))
        keep = y != 0
        out['Non0Acc2'] = float(accuracy_score(y[keep] > 0, p[keep] > 0))
        out['Non0F1w'] = float(f1_score(y[keep] > 0, p[keep] > 0, average='weighted', zero_division=0))
    else:
        prob = np.clip((p+1)/2, 1e-7, 1-1e-7)
        out['NLL'] = float(-(a*np.log(prob)+(~a)*np.log(1-prob)).mean())
        out['Brier'] = float(np.mean((prob-a)**2))
    return out
