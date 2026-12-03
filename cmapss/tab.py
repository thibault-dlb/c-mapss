"""Variables « en tableau » d'un historique, calculées à chaque cycle (le passé seulement), et les méthodes qui les lisent.

Groupes de variables :
- `spans` : moyenne, écart-type, minimum, maximum, dernière valeur et pente sur les N derniers cycles (comme
  `baseline.window_features`, remplissage par le premier cycle compris) ;
- `age` : nombre de cycles déjà faits ;
- `full` : sur tout l'historique depuis le premier cycle : moyenne, écart-type et pente ;
- `ewm` : moyennes lissées (poids exponentiels) des écarts au début de vie ;
- `start` : niveau de départ du moteur (moyenne de ses 20 premiers cycles) ;
- `cond` : part des cycles déjà faits dans chacune des 6 conditions de vol.
"""
import math
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .gravite import torch_gravity, xgb_objective
from .data import SENSORS_KEPT, SETTINGS
from .loader import DELTA_FEATURES
from .traj import AGE_SCALE

EWM_ALPHAS = (0.1, 0.03)


def _span_stats(arr, n):
    """(cycles, colonnes) -> (cycles, colonnes, 6) : statistiques des n derniers cycles, premier cycle répété si besoin."""
    pad = np.concatenate([np.repeat(arr[:1], n - 1, axis=0), arr])
    w = sliding_window_view(pad, n, axis=0)                      # (cycles, colonnes, n)
    t = np.arange(n, dtype=np.float32)
    t -= t.mean()
    slope = (w @ t) / float((t ** 2).sum())
    return np.stack([w.mean(2), w.std(2), w.min(2), w.max(2), arr, slope], axis=2)


def _full_stats(arr):
    """(cycles, colonnes) -> (cycles, colonnes, 3) : moyenne, écart-type et pente sur tout l'historique connu."""
    a = arr.astype(np.float64)
    n = np.arange(1, len(a) + 1, dtype=np.float64)[:, None]
    t = np.arange(len(a), dtype=np.float64)[:, None]
    sx, sxx, stx = np.cumsum(a, 0), np.cumsum(a * a, 0), np.cumsum(t * a, 0)
    mean = sx / n
    std = np.sqrt(np.maximum(sxx / n - mean ** 2, 0.0))
    tm = (n - 1) / 2.0
    var_t = (n ** 2 - 1) / 12.0
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(var_t > 0, (stx / n - tm * mean) / var_t, 0.0)
    return np.stack([mean, std, slope * 100.0], axis=2).astype(np.float32)


def _ewm(arr, alpha):
    out = np.empty_like(arr)
    acc = arr[0].copy()
    for i, row in enumerate(arr):
        acc += alpha * (row - acc) if i else 0.0
        out[i] = acc
    return out


def build(tab, spans=(10, 30, 60, 120), delta=True, groups=()):
    """Variables de toutes les lignes de `tab`. Renvoie (X (lignes, variables) float32, offset_col).

    `offset_col[j]` : numéro de la colonne dont la variable j est un « niveau » (moyenne, minimum, maximum, dernière valeur) :
    un décalage constant de cette colonne la décale d'autant. -1 sinon. Sert à imiter la variation d'un moteur à l'autre."""
    names = list(SENSORS_KEPT) + list(SETTINGS) + (list(DELTA_FEATURES) if delta else [])
    V = tab.values[:, tab.cols(names)]
    d_idx = tab.cols(DELTA_FEATURES)
    base_idx = tab.cols(SENSORS_KEPT)
    F = len(names)
    blocks, offset = [], []
    for n in spans:
        offset += [c if k in (0, 2, 3, 4) else -1 for c in range(F) for k in range(6)]
    if "age" in groups:
        offset += [-1]
    if "full" in groups:
        offset += [c if k == 0 else -1 for c in range(F) for k in range(3)]
    if "ewm" in groups:
        offset += [-1] * (len(EWM_ALPHAS) * len(d_idx))
    if "start" in groups:
        offset += [-1] * len(base_idx)
    if "cond" in groups:
        offset += [-1] * 6
    X = np.empty((len(V), len(offset)), dtype=np.float32)
    for e, (s, length) in enumerate(zip(tab.start, tab.length)):
        arr = V[s:s + length]
        parts = [_span_stats(arr, n).reshape(length, -1) for n in spans]
        if "age" in groups:
            parts.append((tab.cycle[s:s + length] / AGE_SCALE).astype(np.float32)[:, None])
        if "full" in groups:
            parts.append(_full_stats(arr).reshape(length, -1))
        if "ewm" in groups:
            d = tab.values[s:s + length][:, d_idx]
            parts += [_ewm(d, a) for a in EWM_ALPHAS]
        if "start" in groups:
            x = tab.values[s:s + length]
            parts.append(x[:, base_idx] - x[:, d_idx])
        if "cond" in groups:
            one = np.eye(6, dtype=np.float32)[tab.cond[s:s + length]]
            parts.append(np.cumsum(one, axis=0) / np.arange(1, length + 1, dtype=np.float32)[:, None])
        X[s:s + length] = np.concatenate(parts, axis=1)
    return X, np.array(offset)


# ---------------------------------------------------------------------------------------------------------------------
# Méthodes
def fit_predict(Xtr, ytr, Xva, learner, params, seed=0, weight=None, device="cuda", offset_col=None, tr_engine=None):
    """Apprend `learner` sur (Xtr, ytr) et prédit Xva. Renvoie (prédictions, fonction de prédiction, infos)."""
    t0 = time.perf_counter()
    p = dict(params)
    if learner == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **p)
        m.fit(Xtr, ytr, sample_weight=weight)
        predict = m.predict
    elif learner == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(random_state=seed, verbose=-1, n_jobs=6, **p)
        m.fit(Xtr, ytr, sample_weight=weight)
        predict = m.predict
    elif learner == "xgb":
        import xgboost as xgb
        kind_of_loss = p.pop("loss", None)
        grav = {k[5:]: p.pop(k) for k in list(p) if k.startswith("grav_")}
        grav.pop("mix", None)
        if kind_of_loss == "grav":
            p.update(objective=xgb_objective(np.asarray(ytr, np.float64), sample=weight, **grav), base_score=40.0)
            weight = None
        m = xgb.XGBRegressor(random_state=seed, device=device, tree_method="hist", **p)
        m.fit(Xtr, ytr, sample_weight=weight)
        booster = m.get_booster()
        predict = lambda X: booster.inplace_predict(X)
    elif learner == "cat":
        from catboost import CatBoostRegressor
        gpu = {"task_type": "GPU", "devices": "0", "gpu_ram_part": 0.8} if device == "cuda" else {}
        m = CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False, **gpu, **p)
        m.fit(Xtr, ytr, sample_weight=weight)
        predict = lambda X: m.predict(X)
    elif learner == "et":
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(random_state=seed, n_jobs=6, **p)
        m.fit(Xtr, ytr, sample_weight=weight)
        predict = m.predict
    elif learner == "ridge":
        from sklearn.linear_model import Ridge
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        m = Ridge(**p)
        m.fit((Xtr - mu) / sd, ytr, sample_weight=weight)
        predict = lambda X: m.predict((X - mu) / sd)
    elif learner == "mlp":
        predict = _fit_mlp(Xtr, ytr, p, seed, weight, device, offset_col)
    else:
        raise ValueError(f"méthode inconnue : {learner}")
    pred = np.asarray(predict(Xva), dtype=np.float32)
    return pred, predict, {"seconds": round(time.perf_counter() - t0, 1), "n_features": int(Xtr.shape[1])}


def _fit_mlp(Xtr, ytr, p, seed, weight, device, offset_col):
    """Perceptron à couches résiduelles sur les variables centrées-réduites, avec décalage cohérent par colonne."""
    import torch
    from torch import nn
    from .train import _Ema, set_seed
    set_seed(seed, device)
    width, depth = p.get("width", 256), p.get("depth", 3)
    drop, epochs, lr, batch = p.get("dropout", 0.2), p.get("epochs", 20), p.get("lr", 2e-3), p.get("batch", 1024)
    cap, shift, noise = p.get("cap", 160), p.get("bias_noise", 0.0), p.get("input_noise", 0.05)
    mu = torch.from_numpy(Xtr.mean(0, dtype=np.float64).astype(np.float32)).to(device)
    std = Xtr.std(0, dtype=np.float64)
    # une variable constante à l'entraînement ne dit rien : poids nul (sinon un écart infime en validation devient énorme)
    sd = torch.from_numpy(np.where(std > 1e-4, std, np.inf).astype(np.float32)).to(device)
    clip = p.get("clip_z", 8.0)
    X = torch.from_numpy(Xtr).to(device)
    y = torch.from_numpy((np.minimum(ytr, cap) / cap).astype(np.float32)).to(device)
    w = None if weight is None else torch.from_numpy(np.asarray(weight, dtype=np.float32)).to(device)
    col = torch.from_numpy(np.where(offset_col < 0, 0, offset_col)).to(device)
    has = torch.from_numpy((offset_col >= 0).astype(np.float32)).to(device)
    n_col = int(offset_col.max()) + 1

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop),
                                   nn.Linear(width, width), nn.Dropout(drop))

        def forward(self, h):
            return h + self.f(h)

    model = nn.Sequential(nn.Linear(X.shape[1], width), nn.Dropout(drop), *[Block() for _ in range(depth)],
                          nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=p.get("weight_decay", 0.05))
    ema = _Ema(model, p.get("ema", 0.995))
    steps = len(X) // batch
    total, t = steps * epochs, 0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=gen).to(device)
        for b in range(steps):
            i = perm[b * batch:(b + 1) * batch]
            x = X[i]
            if shift > 0:
                off = shift * torch.randn(len(i), n_col, device=device)
                x = x + off[:, col] * has
            x = ((x - mu) / sd).clamp(-clip, clip)
            if noise > 0:
                x = x + noise * torch.randn_like(x)
            out = model(x).squeeze(1)
            if p.get("loss") == "grav":
                e = torch_gravity(out * cap, y[i] * cap, p.get("grav_h", 20.0), p.get("grav_c", 10.0), p.get("grav_late", 2.0),
                                  p.get("grav_floor", 0.0))
                e = e + p.get("grav_mix", 0.0) * (out - y[i]) ** 2
            else:
                e = (out - y[i]) ** 2
            loss = (e if w is None else e * w[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update()
            t += 1
            for g in opt.param_groups:
                g["lr"] = lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * t / total)))
    ev = ema.model.eval()

    def predict(Z):
        with torch.no_grad():
            Z = torch.from_numpy(np.ascontiguousarray(Z))
            return np.concatenate([(ev(((Z[i:i + 8192].to(device) - mu) / sd).clamp(-clip, clip)).squeeze(1) * cap).cpu().numpy()
                                   for i in range(0, len(Z), 8192)])

    return predict
