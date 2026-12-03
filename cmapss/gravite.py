"""Note « de gravité » : plus la panne est proche, plus l'erreur compte (règle fixée dans docs/amelioration3.md).

Pour une annonce P quand il reste R vols : gravité = côté × importance × ((P − R) / (R + C))², avec
importance = 1 / (1 + (min(R, P) / H)²) et côté = LATE si P > R (trop annoncé), 1 sinon.
Note = 100 × racine de la gravité moyenne, chaque moteur pesant autant. Plus petit = meilleur.
"""
import numpy as np

from .traj import N_FOLDS, folds_of, reference, row_weights, score
from .windows import WINDOW

H, C, LATE = 20.0, 10.0, 2.0
RUL_MAX = 195                       # en validation : RUL vraie de 0 à 195
NOTES = {"A": 0.0, "B": 5.0}        # les deux versions : en B, tout nombre sous 5, réel ou annoncé, vaut 5


def gravity(pred, true, floor=0.0):
    """Gravité de chaque annonce (0 = parfaite). Les tableaux se diffusent entre eux.
    `floor` : tout nombre inférieur, réel ou annoncé, est remplacé par `floor` (note B)."""
    pred, true = np.maximum(pred, floor), np.maximum(true, floor)
    weight = 1.0 / (1.0 + (np.minimum(pred, true) / H) ** 2)
    side = np.where(pred > true, LATE, 1.0)
    return side * weight * ((pred - true) / (true + C)) ** 2


def note(values, weights=None):
    return float(100.0 * np.sqrt(np.average(values, weights=weights)))


def cycles(tab):
    """Lignes évaluées en validation : à partir du 30e cycle, jusqu'à la panne, RUL au plus 195."""
    return (tab.cycle >= WINDOW) & (tab.rul <= RUL_MAX)


def engine_gravity(pred, tab, mask, floor=0.0):
    """(gravité moyenne de chaque moteur sur les lignes de `mask`, nombre de lignes de chaque moteur)."""
    n = len(tab.engine_id)
    count = np.bincount(tab.engine[mask], minlength=n)
    total = np.bincount(tab.engine[mask], weights=gravity(np.asarray(pred, float)[mask], tab.rul[mask], floor), minlength=n)
    return total / np.maximum(count, 1), count


def fold_notes(pred, split, folds=range(N_FOLDS), floor=0.0):
    tab, ids = reference(), folds_of(split)
    mask = cycles(tab) & np.isin(ids, list(folds))[tab.engine]
    if not np.isfinite(np.asarray(pred, float)[mask]).all():
        raise ValueError("prédictions manquantes sur des cycles évalués")
    mean, count = engine_gravity(pred, tab, mask, floor)
    return np.array([100.0 * np.sqrt(mean[(ids == k) & (count > 0)].mean()) for k in folds])


def measure(pred, split, folds=range(N_FOLDS), floor=0.0):
    """La note et les chiffres lisibles suivis à côté."""
    folds = list(folds)
    pred = np.asarray(pred, float)
    per = fold_notes(pred, split, folds, floor)
    tab, ids = reference(), folds_of(split)
    mask = cycles(tab) & np.isin(ids, folds)[tab.engine]
    w, r, p = row_weights(tab, mask), tab.rul[mask], np.maximum(pred[mask], 0.0)
    share = lambda hit, among: float(w[among & hit].sum() / w[among].sum())
    return {"note": float(per.mean()), "per_fold": per.tolist(),
            "mae20": float(np.average(np.abs(p - r)[r <= 20], weights=w[r <= 20])),
            "danger": share(p - r > 10, r <= 30),          # à 30 vols ou moins, plus de 10 vols de trop
            "alarm": share(p < 30, r > 100),               # plus de 100 vols restants, moins de 30 annoncés
            "mae5": float(np.average(np.abs(p - r)[r <= 5], weights=w[r <= 5])),
            "missed5": share(p > 5.5, r <= 5),             # maintenance urgente ratée : à 5 vols ou moins, plus annoncé
            "mae6_30": float(np.average(np.abs(p - r)[(r > 5) & (r <= 30)], weights=w[(r > 5) & (r <= 30)])),
            "rmse": score(pred, split, folds)["rmse"]}


def bootstrap(pred_a, pred_b, split, n=2000, seed=0, floor=0.0):
    """Écart relatif des notes (a / b − 1, moyenne des plis) et intervalle à 95 %, moteurs rééchantillonnés par pli."""
    tab, ids = reference(), folds_of(split)
    mask = cycles(tab)
    ga, count = engine_gravity(pred_a, tab, mask, floor)
    gb, _ = engine_gravity(pred_b, tab, mask, floor)
    rng = np.random.default_rng(seed)
    a, b, pa, pb = np.zeros(n), np.zeros(n), 0.0, 0.0
    for k in range(N_FOLDS):
        idx = np.flatnonzero((ids == k) & (count > 0))
        draw = idx[rng.integers(0, len(idx), (n, len(idx)))]
        a, b = a + np.sqrt(ga[draw].mean(1)), b + np.sqrt(gb[draw].mean(1))
        pa, pb = pa + np.sqrt(ga[idx].mean()), pb + np.sqrt(gb[idx].mean())
    d = a / b - 1.0
    return float(pa / pb - 1.0), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ---------------------------------------------------------------------------------------------------------------------
# Recalage : une fonction croissante « annonce -> annonce » qui baisse la gravité, sans réentraîner
def fit_map(pred, true, weight, bins=100, step=0.5, top=200.0, floor=0.0):
    """La fonction croissante (constante par morceaux puis interpolée) de gravité moyenne minimale sur ces annonces."""
    p = np.maximum(np.asarray(pred, float), 0.0)
    grid = np.arange(0.0, top + step, step)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    groups = [which == b for b in range(len(edges) - 1)]
    groups = [g for g in groups if g.any()]
    cost = np.stack([weight[g] @ gravity(grid[None, :], true[g][:, None], floor) for g in groups])
    best, back = cost[0], np.zeros(cost.shape, dtype=int)
    for b in range(1, len(groups)):                              # programmation dynamique : annonces croissantes
        low = np.minimum.accumulate(best)
        back[b] = np.maximum.accumulate(np.where(best <= low, np.arange(len(grid)), 0))
        best = cost[b] + low
    pick = np.zeros(len(groups), dtype=int)
    pick[-1] = int(np.argmin(best))
    for b in range(len(groups) - 1, 0, -1):
        pick[b - 1] = back[b][pick[b]]
    centres = np.array([np.average(p[g], weights=weight[g]) for g in groups])
    values = grid[pick]
    return lambda x: np.interp(np.maximum(x, 0.0), centres, values)


def recalibrate(pred, split, floor=0.0, folds=range(N_FOLDS)):
    """Annonces recalées, la fonction de chaque pli étant apprise sur les moteurs des autres plis de `folds`."""
    tab, ids = reference(), folds_of(split)
    pred, out = np.asarray(pred, float), np.full(len(tab.rul), np.nan)
    folds = list(folds)
    for k in folds:
        other = cycles(tab) & (np.isin(ids, folds) & (ids != k))[tab.engine]
        f = fit_map(pred[other], tab.rul[other].astype(float), row_weights(tab, other), floor=floor)
        mine = (ids == k)[tab.engine]
        out[mine] = f(pred[mine])
    return out


class Judge:
    """La note de plusieurs mélanges à la fois (même usage que `select2.Judge`)."""

    def __init__(self, split, floor=0.0):
        self.floor = floor
        tab = reference()
        mask = cycles(tab)
        rows = np.flatnonzero(mask)
        fold = folds_of(split)[tab.engine[rows]]
        order = np.argsort(fold, kind="stable")
        self.rows = rows[order]
        self.cut = np.searchsorted(fold[order], np.arange(N_FOLDS + 1))
        w = row_weights(tab, mask)[order]
        for k in range(N_FOLDS):
            w[self.cut[k]:self.cut[k + 1]] /= w[self.cut[k]:self.cut[k + 1]].sum()
        self.w = w.astype(np.float32)
        self.y = tab.rul[self.rows].astype(np.float32)

    def take(self, pred):
        return np.asarray(pred)[self.rows].astype(np.float32)

    def error(self, P):
        g = gravity(P, self.y, self.floor).astype(np.float32) * self.w
        return np.mean([100.0 * np.sqrt(g[:, self.cut[k]:self.cut[k + 1]].sum(1)) for k in range(N_FOLDS)], axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# La même gravité comme « faute » à l'entraînement (torch), avec des réglages qui peuvent différer de ceux de la note
def torch_gravity(pred, true, h=H, c=C, late=LATE, floor=0.0):
    """`pred` n'est pas borné dans le terme d'erreur : le gradient reste présent quand le modèle annonce sous `floor`
    alors qu'il reste davantage. Quand les deux sont sous `floor`, il n'y a rien à apprendre."""
    import torch
    true = true.clamp(min=floor)
    if floor > 0:
        pred = torch.where((true <= floor) & (pred < floor), true, pred)
    weight = 1.0 / (1.0 + (torch.minimum(pred.clamp(min=floor), true) / h) ** 2)
    side = torch.where(pred > true, late, 1.0)
    return side * weight * ((pred - true) / (true + c)) ** 2


def xgb_objective(true, h=H, c=C, late=LATE, floor=0.0, sample=None):
    """Objectif XGBoost : gradient et courbure de la gravité, l'importance étant tenue fixe à chaque arbre.
    L'ensemble est remis à une courbure moyenne de 1, pour que `min_child_weight` garde un sens.
    `sample` : poids de chaque ligne, dans l'ordre de `true` (XGBoost ne les accepte pas avec un objectif à soi)."""
    true = np.maximum(true, floor)
    sample = 1.0 if sample is None else np.asarray(sample, float) / np.mean(sample)
    scale = 1.0 / np.mean(sample * 2.0 / (true + c) ** 2 / (1.0 + (true / h) ** 2))

    def objective(y, pred):
        y = np.maximum(y, floor)
        pred = np.where((y <= floor) & (pred < floor), y, pred) if floor > 0 else pred
        weight = 1.0 / (1.0 + (np.minimum(np.maximum(pred, floor), y) / h) ** 2)
        k = np.where(pred > y, late, 1.0) * weight / (y + c) ** 2 * scale * sample
        return 2.0 * k * (pred - y), 2.0 * k

    return objective
