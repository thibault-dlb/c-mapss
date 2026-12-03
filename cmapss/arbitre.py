"""Un petit réseau « arbitre » : à partir des réponses de plusieurs modèles (et de l'âge du moteur), il apprend, avec la
note de gravité comme faute, quelle annonce donner. Il corrige la moyenne des modèles de façon relative :
annonce = (moyenne + 10) × exp(correction) − 10.

Appris à pli exclu sur les prédictions hors pli, sur **tous** les cycles à partir du 30e, la vraie RUL plafonnée à 175
comme pour les modèles : il ne sait rien de la plage mesurée (RUL 0 à 195).
"""
import numpy as np

from .ensemble import lagged_on
from .gravite import C, torch_gravity
from .traj import AGE_SCALE, N_FOLDS, folds_of, reference, row_weights
from .windows import WINDOW

CAP = 175.0


def features(tab, preds, lags=(5, 15)):
    """(lignes, variables) et la moyenne de départ. `preds` : liste de vecteurs de prédictions (une valeur par ligne)."""
    p = np.stack([np.clip(np.asarray(x, float), 0.0, None) for x in preds])
    base = p.mean(0)
    rel = lambda v: np.log((np.clip(v, 0.0, None) + C) / (base + C))
    cols = [rel(x) for x in p] + [rel(lagged_on(tab, base, k)) for k in lags]
    cols += [rel(p.min(0)), rel(p.max(0)), np.log((base + C) / 60.0), tab.cycle / AGE_SCALE]
    return np.stack(cols, axis=1).astype(np.float32), base.astype(np.float32)


def fit(X, base, rul, weight, rows, floor=0.0, hidden=48, epochs=25, lr=3e-3, batch=4096, decay=0.05, seed=0, device="cpu"):
    """Apprend l'arbitre sur les lignes `rows`. Renvoie une fonction (X, base) -> annonces."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    mu, sd = X[rows].mean(0), X[rows].std(0) + 1e-3
    put = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    Z, b = put((X[rows] - mu) / sd), put(base[rows])
    y, w = put(np.minimum(rul[rows], CAP)), put(weight / weight.mean())
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)).to(device)
    with torch.no_grad():
        net[-1].weight.mul_(0.01)
        net[-1].bias.zero_()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    steps = max(1, len(rows) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    say = lambda Z_, b_: (b_ + C) * torch.exp(net(Z_).squeeze(1).clamp(-2.0, 2.0)) - C
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(rows), generator=gen).to(device)
        for s in range(steps):
            i = perm[s * batch:(s + 1) * batch]
            loss = (torch_gravity(say(Z[i], b[i]), y[i], floor=floor) * w[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

    def predict(X_, base_):
        with torch.no_grad():
            return np.clip(say(put((X_ - mu) / sd), put(base_)).cpu().numpy(), 0.0, None)

    return predict


def cross(preds, split, floor=0.0, seeds=(0, 1, 2), **settings):
    """Annonces de l'arbitre, à pli exclu, moyennées sur plusieurs graines."""
    tab, ids = reference(), folds_of(split)
    X, base = features(tab, preds)
    out = np.full(len(tab.rul), np.nan)
    for k in range(N_FOLDS):
        mask = (tab.cycle >= WINDOW) & (ids != k)[tab.engine]
        rows, mine = np.flatnonzero(mask), np.flatnonzero((ids == k)[tab.engine])
        answers = [fit(X, base, tab.rul, row_weights(tab, mask), rows, floor, seed=s, **settings)(X[mine], base[mine])
                   for s in seeds]
        out[mine] = np.mean(answers, axis=0)
    return out
