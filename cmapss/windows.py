"""Fenêtres glissantes : tranches de l'historique récent d'un moteur, une par exemple d'apprentissage.

Une fenêtre = les WINDOW derniers cycles (WINDOW × 20 valeurs : 17 capteurs normalisés + 3 réglages).
Son étiquette est la RUL au dernier cycle de la fenêtre (non plafonnée : le plafond est appliqué à
l'entraînement avec `cap_rul`, pour pouvoir tester 100, 125 ou 150).

- Entraînement : une fenêtre se termine à chaque cycle à partir du WINDOW-ième (fenêtres complètes seulement).
- Test : une seule fenêtre par moteur, les WINDOW derniers cycles connus. Si le moteur en a moins, on complète
  au début en répétant le premier cycle.

Les fenêtres sont fabriquées moteur par moteur : aucune ne chevauche deux moteurs.

**Historique visible (`context`)** : le réseau voit CONTEXT cycles au lieu de WINDOW (mesuré : RMSE de validation 23,0 avec
30 cycles, 20,1 avec 60, 20,0 avec 90, 19,8 avec 120 et 150 cycles ; voir docs/reseau.md). Les fenêtres fabriquées restent **les mêmes** (mêmes cycles
de fin, même ordre, même RUL) : seule la longueur d'historique change, complétée au début en répétant le premier cycle quand
le moteur est plus jeune que CONTEXT cycles (comme au test). Les 30 derniers cycles de chaque fenêtre sont inchangés.
La baseline et les vidéos gardent WINDOW (context=None).
"""
from dataclasses import dataclass

import numpy as np

from .data import SENSORS_KEPT, SETTINGS

WINDOW = 30           # cycles minimum d'une fenêtre d'entraînement (la première se termine au 30e cycle)
CONTEXT = 120         # historique visible par le réseau (voir plus haut ; 120 et 150 cycles donnent le même RMSE, 120 est plus rapide)
FEATURES = SENSORS_KEPT + SETTINGS  # 17 capteurs + 3 réglages = 20 valeurs par cycle

# Étiquette proxy du régime de panne, donnée seulement par jeu (voir docs/plan.md) :
# 0 = « HPC seul » (FD001, FD002), 1 = « deux modes possibles » (FD003, FD004)
REGIME_OF_SUBSET = {"FD001": 0, "FD002": 0, "FD003": 1, "FD004": 1}


@dataclass
class Windows:
    X: np.ndarray          # (n, WINDOW, n_features) float32
    rul: np.ndarray        # (n,) RUL au dernier cycle, non plafonnée
    regime: np.ndarray     # (n,) 0 = HPC seul, 1 = deux modes possibles
    engine_id: np.ndarray  # (n,) identifiant du moteur
    end_cycle: np.ndarray  # (n,) numéro du dernier cycle de la fenêtre
    n_padded: np.ndarray   # (n,) cycles de remplissage au début (0 pour une fenêtre complète)

    def __len__(self):
        return len(self.X)


def n_windows(n_cycles, window=WINDOW):
    """Nombre de fenêtres complètes qu'un moteur de n_cycles cycles fournit à l'entraînement."""
    return max(n_cycles - window + 1, 0)


def pad_first(rows, window=WINDOW):
    """Complète au début, en répétant le premier cycle, jusqu'à `window` lignes. Retourne (fenêtre, nb de lignes ajoutées)."""
    missing = max(window - len(rows), 0)
    if missing == 0:
        return rows[-window:], 0
    return np.concatenate([np.repeat(rows[:1], missing, axis=0), rows]), missing


def cap_rul(rul, cap):
    """Plafonne la RUL (à appliquer à l'entraînement : un moteur neuf n'est pas « plus sain » à 300 cycles de la panne qu'à 150)."""
    return np.minimum(rul, cap)


def make_windows(df, kind, window=WINDOW, features=FEATURES, on_window=None, context=None):
    """Fabrique les fenêtres de df (déjà normalisé, colonnes engine_id, subset, cycle, rul + features).

    kind = "train" : toutes les fenêtres complètes ; kind = "test" : une fenêtre par moteur (remplissage si trop court).
    `context` (≥ window) : mêmes fenêtres, mais avec `context` cycles d'historique (remplissage au début si besoin).
    on_window(engine_id, start_cycle, end_cycle, rul, n_padded, fenêtre) est appelé pour chaque fenêtre créée :
    c'est ce qui permet de journaliser le vrai déroulement (très lent si appelé sur 140 000 fenêtres : à réserver à un moteur).
    """
    if kind not in ("train", "test"):
        raise ValueError("kind doit valoir 'train' ou 'test'")
    length = window if context is None else int(context)
    if length < window:
        raise ValueError(f"context ({context}) doit être au moins égal à window ({window})")
    X, rul, regime, eng, end, npad = [], [], [], [], [], []
    for engine_id, g in df.groupby("engine_id", sort=False):
        g = g.sort_values("cycle")
        rows = g[features].to_numpy(dtype=np.float32)
        cycles, ruls = g["cycle"].to_numpy(), g["rul"].to_numpy()
        reg = REGIME_OF_SUBSET[g["subset"].iloc[0]]
        if kind == "train":
            if len(rows) < window:
                continue  # trop court pour une fenêtre complète
            ends = range(window - 1, len(rows))
            if length == window:
                wins = [(rows[e - window + 1:e + 1], 0, e) for e in ends]
            else:
                wins = [pad_first(rows[max(0, e - length + 1):e + 1], length) + (e,) for e in ends]
        else:
            w, missing = pad_first(rows, length)
            wins = [(w, missing, len(rows) - 1)]
        for w, missing, e in wins:
            X.append(w); rul.append(ruls[e]); regime.append(reg); eng.append(engine_id)
            end.append(cycles[e]); npad.append(missing)
            if on_window is not None:
                on_window(engine_id, int(cycles[max(e - (length - missing) + 1, 0)]), int(cycles[e]),
                          float(ruls[e]), missing, w)
    if not X:
        return Windows(np.empty((0, length, len(features)), np.float32), np.empty(0, np.float32),
                       np.empty(0, np.int8), np.empty(0, object), np.empty(0, int), np.empty(0, int))
    return Windows(np.stack(X).astype(np.float32), np.array(rul, dtype=np.float32), np.array(regime, dtype=np.int8),
                   np.array(eng, dtype=object), np.array(end), np.array(npad))
