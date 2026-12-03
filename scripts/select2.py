"""Choix du mélange parmi tous les modèles entraînés sur les 5 plis du découpage A.

Sélection gloutonne avec remise (Caruana et al., 2004) : on ajoute tour à tour le modèle qui fait le plus baisser l'erreur du
mélange. Pour limiter la chance, elle est répétée sur des tirages au hasard d'une partie des modèles, et les poids sont
moyennés. Comme le découpage A sert aussi à choisir, **le résultat doit être confirmé sur B et C**.

    .\\.venv\\Scripts\\python.exe scripts\\select2.py --top 120
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import campaign2 as c2
from cmapss.traj import N_FOLDS, eval_mask, folds_of, reference, row_weights, score


def complete(split="A"):
    """{essai: RMSE} des essais faits sur les 5 plis."""
    names = sorted({f.stem.split("__f")[0] for f in (c2.OUT / "pred" / split).glob("*.npy")})
    out = {}
    for n in names:
        p = c2.oof(n, split)
        if p is not None:
            out[n] = (score(p, split)["rmse"], p)
    return out


class Judge:
    """Erreur « façon test » (moyenne des plis) de plusieurs mélanges à la fois, sur les seuls cycles évalués."""

    def __init__(self, split):
        tab = reference()
        mask = eval_mask(tab)
        self.rows = np.flatnonzero(mask)
        fold = folds_of(split)[tab.engine[self.rows]]
        w = row_weights(tab, mask)
        self.y = tab.rul[self.rows].astype(np.float32)
        order = np.argsort(fold, kind="stable")
        self.order = order
        self.cut = np.searchsorted(fold[order], np.arange(N_FOLDS + 1))
        w = w[order]
        for k in range(N_FOLDS):
            w[self.cut[k]:self.cut[k + 1]] /= w[self.cut[k]:self.cut[k + 1]].sum()
        self.w = w.astype(np.float32)
        self.y = self.y[order]

    def take(self, pred):
        return pred[self.rows][self.order].astype(np.float32)

    def error(self, P):
        """P : (mélanges, lignes). Renvoie l'erreur de chacun."""
        e = (P - self.y) ** 2 * self.w
        return np.mean([np.sqrt(e[:, self.cut[k]:self.cut[k + 1]].sum(1)) for k in range(N_FOLDS)], axis=0)


def greedy(judge, P, allowed, rounds):
    total, picks, history = np.zeros(P.shape[1], np.float32), [], []
    for r in range(1, rounds + 1):
        scores = np.concatenate([judge.error((total + P[allowed[i:i + 32]]) / r) for i in range(0, len(allowed), 32)])
        j = int(allowed[int(np.argmin(scores))])
        picks.append(j)
        total += P[j]
        history.append(float(scores.min()))
    best = int(np.argmin(history)) + 1
    return picks[:best], history[best - 1]


def select(split="A", top=120, rounds=24, bags=30, share=0.5, seed=0, quiet=False):
    runs = complete(split)
    names = sorted(runs, key=lambda n: runs[n][0])
    keep = names[:top]
    judge = Judge(split)
    P = np.stack([judge.take(runs[n][1]) for n in keep])
    rng = np.random.default_rng(seed)
    weight = np.zeros(len(keep))
    for _ in range(bags):
        allowed = np.sort(rng.choice(len(keep), max(2, int(share * len(keep))), replace=False))
        picks, _ = greedy(judge, P, allowed, rounds)
        for j in picks:
            weight[j] += 1.0 / (len(picks) * bags)
    blend = (weight[:, None] * P).sum(0).astype(np.float32)
    plain, plain_rmse = greedy(judge, P, np.arange(len(keep)), rounds)
    if not quiet:
        print(f"{len(runs)} essais complets sur {split}, {len(keep)} candidats ; meilleur seul : {keep[0]} {runs[keep[0]][0]:.3f}")
        print(f"gloutonne simple : {plain_rmse:.3f} avec " + ", ".join(
            f"{keep[j]}×{plain.count(j)}" for j in sorted(set(plain), key=plain.count, reverse=True)))
        print(f"moyenne de {bags} sélections : {float(judge.error(blend[None])[0]):.3f} ; poids principaux :")
        for j in np.argsort(-weight)[:15]:
            if weight[j] > 0:
                print(f"   {weight[j]:.3f}  {keep[j]:<24} {runs[keep[j]][0]:.3f}")
    return {keep[j]: float(weight[j]) for j in range(len(keep)) if weight[j] > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="A")
    ap.add_argument("--top", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--bags", type=int, default=30)
    ap.add_argument("--save", default="", help="fichier JSON où écrire les poids")
    a = ap.parse_args()
    w = select(a.split, a.top, a.rounds, a.bags)
    if a.save:
        Path(a.save).write_text(json.dumps(w, indent=1), encoding="utf-8")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
