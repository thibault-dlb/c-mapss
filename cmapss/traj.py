"""Campagne 2 : toutes les trajectoires à plat (une ligne par cycle), préparées par pli, et la mesure de validation.

Au lieu de recopier chaque fenêtre (140 000 × 120 × 37 valeurs, 2,5 Go), on garde une seule ligne par cycle et on retrouve
les fenêtres par indices. Chaque modèle prédit **tous les cycles** des moteurs de validation : la mesure « façon test », les
mélanges et les corrections après coup se calculent ensuite sans réentraîner.

Le jeu de test n'est lu que par `table(None, "test")`, appelé uniquement à l'évaluation finale.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .data import CONDITIONS, SENSORS_KEPT, SETTINGS, load_all
from .folds import make_folds
from .loader import DELTA_FEATURES, RUL_TEST_MAX, RUL_TEST_MIN, add_start_delta
from .metrics import SUBSETS, phm_penalty
from .normalisation import ConditionScaler
from .windows import REGIME_OF_SUBSET, WINDOW

SPLITS = {"A": 42, "B": 7, "C": 2024}      # graine du découpage des moteurs en 5 plis
N_FOLDS = 5
AGE_SCALE = 250.0                           # l'âge (nombre de cycles faits) est divisé par cette durée
BASE = list(SENSORS_KEPT) + list(SETTINGS)  # 17 capteurs + 3 réglages
COLUMNS = BASE + list(DELTA_FEATURES) + ["age"]
BINS = [(6, 25), (26, 45), (46, 65), (66, 85), (86, 105), (106, 125), (126, 145), (146, 195)]


@dataclass
class Table:
    values: np.ndarray       # (N, colonnes) float32, normalisé
    columns: list
    engine: np.ndarray       # (N,) numéro du moteur (0 à n-1)
    engine_id: np.ndarray    # (n,) nom du moteur
    start: np.ndarray        # (n,) première ligne de chaque moteur
    length: np.ndarray       # (n,) nombre de cycles de chaque moteur
    cycle: np.ndarray        # (N,)
    rul: np.ndarray          # (N,) RUL vraie, non plafonnée
    subset: np.ndarray       # (n,) 0 à 3
    fold: np.ndarray = None  # (n,) pli de validation de chaque moteur (None : modèle final ou test)
    cond: np.ndarray = None  # (N,) numéro de la condition de vol (0 à 5)

    def cols(self, names):
        return [self.columns.index(c) for c in names]

    def rows_of(self, engines):
        """Lignes des moteurs donnés (masque booléen sur les moteurs)."""
        return np.flatnonzero(np.asarray(engines)[self.engine])

    @property
    def regime(self):
        """Étiquette de régime de panne de chaque moteur (0 = HPC seul, 1 = deux modes possibles)."""
        return np.array([REGIME_OF_SUBSET[SUBSETS[s]] for s in self.subset], dtype=np.int64)


@lru_cache(maxsize=None)
def _raw(kind):
    return load_all(kind).reset_index(drop=True)


@lru_cache(maxsize=None)
def folds_of(split):
    """Pli de chaque moteur, dans l'ordre d'apparition des moteurs dans les données d'entraînement."""
    train = _raw("train")
    f = make_folds(train, n_splits=N_FOLDS, seed=SPLITS[split])
    order = train["engine_id"].drop_duplicates()
    return f.set_index("engine_id").loc[order, "fold"].to_numpy()


@lru_cache(maxsize=16)
def table(split, fold):
    """Les trajectoires, normalisées avec les moteurs d'entraînement du pli `fold` du découpage `split`.

    `fold="all"` : normalisation sur tout l'entraînement (modèle final). `fold="test"` : les trajectoires de **test**,
    normalisées sur tout l'entraînement (évaluation finale seulement)."""
    train = _raw("train")
    pli = None
    if fold in ("all", "test"):
        fit_df, df = train, _raw("test" if fold == "test" else "train")
    else:
        pli = folds_of(split)
        ids = train["engine_id"].drop_duplicates().to_numpy()
        fit_df, df = train[~train["engine_id"].isin(set(ids[pli == fold]))], train
    scaled = add_start_delta(ConditionScaler().fit(fit_df).transform(df))
    scaled["age"] = scaled["cycle"] / AGE_SCALE
    engine_id = scaled["engine_id"].drop_duplicates().to_numpy().astype(str)
    code = {e: i for i, e in enumerate(engine_id)}
    engine = scaled["engine_id"].map(code).to_numpy().astype(np.int64)
    if np.any(np.diff(engine) < 0):
        raise RuntimeError("les cycles d'un moteur doivent être contigus")
    length = np.bincount(engine)
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    cycle = scaled["cycle"].to_numpy().astype(np.int64)
    if np.any(cycle != np.arange(len(cycle)) - start[engine] + 1):
        raise RuntimeError("les cycles doivent aller de 1 à la fin, sans trou")
    subset = np.array([SUBSETS.index(e.split("_")[0]) for e in engine_id])
    return Table(values=np.ascontiguousarray(scaled[COLUMNS].to_numpy(dtype=np.float32)), columns=list(COLUMNS),
                 engine=engine, engine_id=engine_id, start=start, length=length, cycle=cycle,
                 rul=scaled["rul"].to_numpy(dtype=np.float32), subset=subset, fold=pli,
                 cond=scaled["cond"].map({c: i for i, c in enumerate(CONDITIONS)}).to_numpy().astype(np.int64))


def train_ends(tab, split, fold):
    """Lignes d'entraînement : fin de chaque fenêtre complète (cycle ≥ 30) des moteurs hors du pli (`fold="all"` : tous)."""
    keep = np.ones(len(tab.engine_id), bool) if fold == "all" else folds_of(split) != fold
    return np.flatnonzero(keep[tab.engine] & (tab.cycle >= WINDOW))


def val_rows(split, fold):
    """Toutes les lignes (tous les cycles) des moteurs de validation du pli, dans l'ordre des données."""
    tab = reference()
    return tab.rows_of(folds_of(split) == fold)


# ---------------------------------------------------------------------------------------------------------------------
# Mesure « façon test » sur des prédictions à tous les cycles
def reference():
    """La table d'entraînement de référence : moteurs, cycles et RUL ne dépendent ni du pli ni de la normalisation."""
    return table("A", "all")


def eval_mask(tab, lo=RUL_TEST_MIN, hi=RUL_TEST_MAX):
    return (tab.cycle >= WINDOW) & (tab.rul >= lo) & (tab.rul <= hi)


def engine_mse(pred, tab, mask):
    """Erreur quadratique moyenne de chaque moteur sur les lignes de `mask` (NaN s'il n'en a aucune)."""
    d2 = (np.asarray(pred, dtype=float)[mask] - tab.rul[mask]) ** 2
    n = np.bincount(tab.engine[mask], minlength=len(tab.engine_id))
    s = np.bincount(tab.engine[mask], weights=d2, minlength=len(tab.engine_id))
    with np.errstate(invalid="ignore"):
        return s / n


def row_weights(tab, mask):
    """Poids des lignes de `mask` : chaque moteur pèse autant."""
    n = np.bincount(tab.engine[mask], minlength=len(tab.engine_id))
    return 1.0 / n[tab.engine[mask]]


def fold_rmse(pred, split, lo=RUL_TEST_MIN, hi=RUL_TEST_MAX, folds=range(N_FOLDS)):
    """RMSE « façon test » de chaque pli (chaque moteur pèse autant)."""
    tab, ids = reference(), folds_of(split)
    m = engine_mse(pred, tab, eval_mask(tab, lo, hi))
    return np.array([np.sqrt(np.nanmean(m[ids == k])) for k in folds])


def score(pred, split, folds=range(N_FOLDS)):
    """Toutes les mesures d'un vecteur de prédictions hors pli (une valeur par ligne d'entraînement, NaN hors `folds`)."""
    tab, ids, folds = reference(), folds_of(split), list(folds)
    pred = np.asarray(pred, dtype=float)
    mask = eval_mask(tab) & np.isin(ids, folds)[tab.engine]
    if not np.isfinite(pred[mask]).all():
        raise ValueError("prédictions manquantes sur des cycles évalués")
    per = fold_rmse(pred, split, folds=folds)
    w = row_weights(tab, mask)
    d = pred[mask] - tab.rul[mask]
    mean = lambda v, s=slice(None): float((w[s] * v[s]).sum() / w[s].sum())
    sub = tab.subset[tab.engine[mask]]
    out = {"rmse": float(per.mean()), "per_fold": per.tolist(),
           "rmse_125": float(fold_rmse(pred, split, hi=125, folds=folds).mean()),
           "rmse_145": float(fold_rmse(pred, split, hi=145, folds=folds).mean()),
           "bias": mean(d), "phm": mean(phm_penalty(d)) * int(np.isin(ids, folds).sum())}
    for i, s in enumerate(SUBSETS):
        out[s] = mean(d ** 2, sub == i) ** 0.5
    r = tab.rul[mask]
    for lo, hi in BINS:
        sel = (r >= lo) & (r <= hi)
        out[f"bin{lo}"] = mean(d ** 2, sel) ** 0.5
    return out


def bootstrap_diff(pred_a, pred_b, split, n=2000, seed=0, lo=RUL_TEST_MIN, hi=RUL_TEST_MAX):
    """RMSE(a) − RMSE(b), moyenne sur les plis, et son intervalle à 95 % par rééchantillonnage des moteurs de chaque pli."""
    tab, ids = reference(), folds_of(split)
    ma, mb = engine_mse(pred_a, tab, eval_mask(tab, lo, hi)), engine_mse(pred_b, tab, eval_mask(tab, lo, hi))
    rng = np.random.default_rng(seed)
    total, point = np.zeros(n), 0.0
    for k in range(N_FOLDS):
        idx = np.flatnonzero((ids == k) & np.isfinite(ma) & np.isfinite(mb))
        draw = rng.integers(0, len(idx), (n, len(idx)))
        total += np.sqrt(ma[idx][draw].mean(1)) - np.sqrt(mb[idx][draw].mean(1))
        point += np.sqrt(ma[idx].mean()) - np.sqrt(mb[idx].mean())
    total /= N_FOLDS
    return float(point / N_FOLDS), float(np.quantile(total, 0.025)), float(np.quantile(total, 0.975))
