"""Après les prédictions : cohérence dans le temps d'un même moteur et combinaison apprise de plusieurs modèles.

Tout part des prédictions hors pli à tous les cycles. La cohérence dans le temps vient d'une évidence : la RUL perd
exactement 1 par vol. La prédiction faite il y a k vols, diminuée de k, est donc un autre avis sur la RUL d'aujourd'hui.
Seul le passé du moteur est utilisé.

Les combinaisons apprises le sont **à pli exclu** : pour juger un pli, les poids sont appris sur les moteurs des 4 autres.
"""
import numpy as np

from .traj import N_FOLDS, eval_mask, folds_of, reference, row_weights
from .windows import WINDOW

MIN_CYCLE = 20      # une prédiction faite avant ce cycle n'est pas rappelée (historique trop court pour être fiable)


def lagged_on(tab, pred, k):
    """Prédiction d'il y a `k` vols diminuée de `k` (au plus tôt au cycle MIN_CYCLE, ou au vol courant s'il est avant)."""
    rows = np.arange(len(pred))
    first = tab.start[tab.engine]
    floor = first + np.minimum(MIN_CYCLE - 1, rows - first)
    past = np.maximum(rows - k, floor)
    return pred[past] - (rows - past)


def smooth(tab, pred, lags=(0, 5, 10, 20), weights=None, gate=None):
    """Moyenne (pondérée) des avis des vols passés ; `gate` : seulement là où la prédiction du jour est sous ce seuil."""
    q = np.stack([lagged_on(tab, pred, k) for k in lags])
    w = np.ones(len(lags)) if weights is None else np.asarray(weights, dtype=float)
    out = (w[:, None] * q).sum(0) / w.sum()
    if gate is not None:
        soft = np.clip((gate + 20.0 - pred) / 40.0, 0.0, 1.0)          # transition douce autour du seuil
        out = soft * out + (1.0 - soft) * pred
    return out


def design(tab, preds, lags=(0,), extras=()):
    """Variables d'une combinaison apprise. `preds` : liste de vecteurs. `extras` : "age", "spread", "level"."""
    cols = [lagged_on(tab, p, k) for p in preds for k in lags]
    if "age" in extras:
        cols.append(tab.cycle.astype(float))
    if "spread" in extras:
        cols.append(np.std(np.stack(preds), axis=0))
    if "level" in extras:
        cols.append(np.mean(np.stack(preds), axis=0))
    return np.stack(cols, axis=1).astype(np.float64)


def _nnls_simplex(A, y, w):
    """Poids positifs et une constante : moindres carrés pondérés sous contrainte (scipy)."""
    from scipy.optimize import lsq_linear
    sq = np.sqrt(w)[:, None]
    M = np.concatenate([A, np.ones((len(A), 1))], axis=1) * sq
    lb = np.concatenate([np.zeros(A.shape[1]), [-np.inf]])
    return lsq_linear(M, y * sq[:, 0], bounds=(lb, np.full(A.shape[1] + 1, np.inf)), method="bvls").x


def fit_combiner(tab, X, rows, method="nnls", target_cap=195, params=None):
    """Apprend la combinaison sur les lignes `rows`. Renvoie une fonction X -> prédictions."""
    y = np.minimum(tab.rul[rows].astype(float), target_cap)
    mask = np.zeros(len(tab.rul), bool)
    mask[rows] = True
    w = row_weights(tab, mask)
    if method == "nnls":
        coef = _nnls_simplex(X[rows], y, w)
        return lambda Z: Z @ coef[:-1] + coef[-1]
    if method == "lgb":
        import lightgbm as lgb
        p = {"n_estimators": 300, "learning_rate": 0.02, "num_leaves": 7, "min_child_samples": 500, "reg_lambda": 10.0,
             **(params or {})}
        base = X[rows, 0]
        m = lgb.LGBMRegressor(verbose=-1, n_jobs=6, **p)
        m.fit(X[rows], y - base, sample_weight=w / w.mean())              # corrige la première colonne
        return lambda Z: Z[:, 0] + m.predict(Z)
    if method == "iso":
        from sklearn.isotonic import IsotonicRegression
        m = IsotonicRegression(out_of_bounds="clip").fit(X[rows, 0], y, sample_weight=w)
        return lambda Z: m.predict(Z[:, 0])
    raise ValueError(f"méthode inconnue : {method}")


def cross_combine(preds, split, lags=(0,), extras=(), method="nnls", target_cap=195, rows_kind="eval", params=None):
    """Combinaison apprise à pli exclu. `rows_kind` : "eval" (cycles évalués) ou "all" (tous les cycles à partir du 30e)."""
    tab, ids = reference(), folds_of(split)
    X = design(tab, preds, lags, extras)
    mask = eval_mask(tab) if rows_kind == "eval" else tab.cycle >= WINDOW
    out = np.full(len(tab.rul), np.nan)
    for k in range(N_FOLDS):
        other = np.flatnonzero(mask & (ids[tab.engine] != k))
        mine = np.flatnonzero(ids[tab.engine] == k)
        out[mine] = fit_combiner(tab, X, other, method, target_cap, params)(X[mine])
    return out
