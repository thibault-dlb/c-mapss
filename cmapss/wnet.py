"""Réseau à fenêtre, version campagne 2 : les trajectoires restent sur la carte graphique, les fenêtres sont retrouvées par
indices (même contenu que `windows.make_windows`, remplissage par le premier cycle compris).

Différences avec `train.train_run` : nombre de passages **fixé d'avance** (le même en validation et à l'entraînement final),
prédictions à tous les cycles des moteurs de validation, et deux leviers nouveaux : étirement du temps (`warp`) et sortie
sous forme de distribution sur des cases de RUL (`bins`).
"""
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .gravite import torch_gravity
from .model import ModelConfig, build_model, n_params
from .train import _Ema, set_seed
from .traj import eval_mask, row_weights


@dataclass
class WNetConfig:
    inputs: str = "base+delta"   # groupes de colonnes : base, delta, age
    context: int = 120
    channels: tuple = (16, 32)
    hidden: int = 32
    kernel: int = 5
    arch: str = "gru"
    dropout: float = 0.0
    cap: int = 175
    lam: float = 0.05            # poids de la tête régime de panne
    lr: float = 3e-3
    batch: int = 128
    epochs: int = 8              # passages
    horizon: int = 0             # passages sur lesquels s'étale le cosinus (0 = `epochs`)
    weight_decay: float = 1e-3
    bias_noise: float = 0.4      # décalage constant par fenêtre et par canal (sauf l'âge)
    input_noise: float = 0.0
    ema: float = 0.999
    warp: float = 0.0            # étirement du temps : facteur tiré entre 1/(1+warp) et 1+warp, RUL divisée d'autant
    bins: int = 0                # > 0 : la sortie est une distribution sur `bins` cases de 0 à `cap` ; prédiction = espérance
    sigma: float = 1.5           # largeur de la cible en cases (distribution)
    channel_drop: float = 0.0    # probabilité d'effacer une colonne entière d'une fenêtre (sauf l'âge)
    age_noise: float = 0.0       # écart-type d'un décalage de l'âge, par fenêtre (en unités AGE_SCALE)
    mixup: float = 0.0           # > 0 : mélange deux à deux des fenêtres et de leurs RUL (loi bêta de paramètre `mixup`)
    engine_alpha: float = 0.0
    late_weight: float = 1.0
    loss: str = "mse"             # "grav" : la faute est la gravité (cmapss.gravite)
    grav_h: float = 20.0         # grav : réglages à l'entraînement (la note, elle, ne change pas)
    grav_c: float = 10.0
    grav_late: float = 2.0
    grav_mix: float = 0.0        # grav : part de l'erreur au carré ajoutée
    grav_floor: float = 0.0      # grav : plancher (note B : 5)
    huber: float = 0.0
    clip: float = 1.0
    seed: int = 0


def input_columns(tab, inputs):
    from .data import SENSORS_KEPT, SETTINGS
    from .loader import DELTA_FEATURES
    groups = {"base": list(SENSORS_KEPT) + list(SETTINGS), "delta": list(DELTA_FEATURES), "age": ["age"]}
    names = [c for g in inputs.split("+") for c in groups[g]]
    return names, tab.cols(names)


class _Windows:
    """Fenêtres retrouvées par indices dans les trajectoires à plat (tenues sur l'appareil de calcul)."""

    def __init__(self, tab, cfg, device):
        names, idx = input_columns(tab, cfg.inputs)
        self.names = names
        self.V = torch.from_numpy(np.ascontiguousarray(tab.values[:, idx])).to(device)
        self.start = torch.from_numpy(tab.start[tab.engine]).to(device)       # première ligne du moteur, pour chaque ligne
        self.back = torch.arange(cfg.context - 1, -1, -1, device=device)      # L-1, ..., 0
        self.age = names.index("age") if "age" in names else None
        self.noisy = torch.tensor([0.0 if n == "age" else 1.0 for n in names], device=device)

    def get(self, end):
        """Fenêtres (lot, contexte, colonnes) qui finissent aux lignes `end`."""
        pos = torch.maximum(end.unsqueeze(1) - self.back.unsqueeze(0), self.start[end].unsqueeze(1))
        return self.V.index_select(0, pos.reshape(-1)).view(len(end), len(self.back), -1)

    def get_warped(self, end, factor):
        """Comme `get`, mais le temps est étiré : un pas de la fenêtre vaut `factor` cycles réels (interpolation)."""
        start = self.start[end].unsqueeze(1).float()
        pos = torch.maximum(end.unsqueeze(1).float() - factor.unsqueeze(1) * self.back.unsqueeze(0).float(), start)
        lo = pos.floor()
        a = (pos - lo).unsqueeze(2)
        lo = lo.long()
        hi = torch.minimum(lo + 1, end.unsqueeze(1))
        n, L = len(end), len(self.back)
        x0 = self.V.index_select(0, lo.reshape(-1)).view(n, L, -1)
        x1 = self.V.index_select(0, hi.reshape(-1)).view(n, L, -1)
        x = x0 + a * (x1 - x0)
        if self.age is not None:                                # dans le temps étiré, l'âge compte autant de pas en moins
            scale = torch.ones(n, 1, x.shape[2], device=x.device)
            scale[:, :, self.age] = 1.0 / factor.unsqueeze(1)
            x = x * scale
        return x


def _build(cfg, n_features, device):
    model = build_model(ModelConfig(n_features=n_features, channels=tuple(cfg.channels), hidden=cfg.hidden, kernel=cfg.kernel,
                                    dropout=cfg.dropout, arch=cfg.arch, window=cfg.context))
    if cfg.bins:
        model.head_rul = nn.Linear(model.head_rul.in_features, cfg.bins)
    return model.to(device)


def _loss(cfg, out, rul, logit, regime, weight, centers):
    """Perte d'un lot : RUL (erreur quadratique, Huber, ou entropie croisée sur les cases) + λ · régime."""
    if cfg.bins:
        width = centers[1] - centers[0]
        target = torch.softmax(-0.5 * ((centers.unsqueeze(0) - rul.unsqueeze(1)) / (cfg.sigma * width)) ** 2, dim=1)
        e = -(target * torch.log_softmax(out, dim=1)).sum(1)
    elif cfg.loss == "grav":
        e = torch_gravity(out * cfg.cap, rul, cfg.grav_h, cfg.grav_c, cfg.grav_late, cfg.grav_floor)
        if cfg.grav_mix > 0:
            e = e + cfg.grav_mix * (out - rul / cfg.cap) ** 2
    else:
        d = out - rul / cfg.cap
        e = d ** 2
        if cfg.huber > 0:
            e = torch.where(d.abs() <= cfg.huber, e, cfg.huber * (2.0 * d.abs() - cfg.huber))
        if cfg.late_weight != 1.0:
            e = e * torch.where(d > 0, 2.0 * cfg.late_weight / (1.0 + cfg.late_weight), 2.0 / (1.0 + cfg.late_weight))
    if weight is not None:
        e = e * weight
    bce = nn.functional.binary_cross_entropy_with_logits(logit, regime)
    return e.mean() + cfg.lam * bce


def _decode(cfg, out, centers):
    return (torch.softmax(out, dim=1) * centers).sum(1) if cfg.bins else out * cfg.cap


@torch.no_grad()
def predict_rows(model, win, rows, cfg, centers, batch=4096):
    model.eval()
    rows = torch.as_tensor(rows, device=win.V.device)
    out = [_decode(cfg, model(win.get(rows[i:i + batch]))[0], centers) for i in range(0, len(rows), batch)]
    return torch.cat(out).float().cpu().numpy()


def train(tab, ends, cfg, device="cuda", val=None, graph=True, log=None):
    """Entraîne un réseau sur les fenêtres finissant aux lignes `ends`. Renvoie (modèle, infos, fonction de prédiction).

    `val` : lignes dont on suit l'erreur « façon test » à chaque passage (pour information : rien n'est choisi dessus)."""
    set_seed(cfg.seed, device)
    use_graph = graph and str(device).startswith("cuda")
    win = _Windows(tab, cfg, device)
    model = _build(cfg, len(win.names), device)
    centers = torch.linspace(0, cfg.cap, cfg.bins, device=device) if cfg.bins else None
    if cfg.weight_decay > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=use_graph)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=use_graph)
    E = torch.from_numpy(np.asarray(ends)).to(device)
    rul = torch.from_numpy(tab.rul[ends].astype(np.float32)).to(device)
    reg = torch.from_numpy(tab.regime[tab.engine[ends]].astype(np.float32)).to(device)
    sw = None
    if cfg.engine_alpha > 0:
        n = np.bincount(tab.engine[ends], minlength=len(tab.engine_id))[tab.engine[ends]]
        w = n.astype(np.float64) ** -cfg.engine_alpha
        sw = torch.from_numpy((w / w.mean()).astype(np.float32)).to(device)
    B = cfg.batch
    idx = torch.zeros(B, dtype=torch.long, device=device)

    def step():
        end = E[idx]
        y = rul[idx]
        if cfg.warp > 0:
            top = math.log1p(cfg.warp)
            factor = torch.exp((torch.rand(B, device=device) * 2.0 - 1.0) * top)
            x = win.get_warped(end, factor)
            y = y / factor
        else:
            x = win.get(end)
        if cfg.input_noise > 0:
            x = x + cfg.input_noise * torch.randn_like(x) * win.noisy
        if cfg.bias_noise > 0:
            x = x + cfg.bias_noise * torch.randn(B, 1, x.shape[2], device=device) * win.noisy
        if cfg.age_noise > 0 and win.age is not None:
            x = x + cfg.age_noise * torch.randn(B, 1, 1, device=device) * (1.0 - win.noisy)
        if cfg.channel_drop > 0:
            keep = (torch.rand(B, 1, x.shape[2], device=device) >= cfg.channel_drop).float()
            x = x * torch.maximum(keep, 1.0 - win.noisy)
        y = torch.clamp(y, max=float(cfg.cap))
        r = reg[idx]
        if mix is not None:                                     # mêmes tirages pour tout le lot : formes fixes
            lam = mix[0]
            other = torch.argsort(torch.rand(B, device=device))
            x = lam * x + (1.0 - lam) * x[other]
            y = lam * y + (1.0 - lam) * y[other]
            r = lam * r + (1.0 - lam) * r[other]
        out, logit = model(x)
        loss = _loss(cfg, out, y, logit, r, None if sw is None else sw[idx], centers)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)

    mix = torch.full((1,), 0.5, device=device) if cfg.mixup > 0 else None     # tiré à chaque lot, hors du graphe
    mix_rng = np.random.default_rng(cfg.seed)
    g = None
    if use_graph:
        saved = {k: v.clone() for k, v in model.state_dict().items()}
        model.train()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                idx.copy_(torch.arange(B, device=device))
                model.zero_grad(set_to_none=True)
                step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        with torch.cuda.graph(g):
            step()
        model.load_state_dict(saved)
    ema = _Ema(model, cfg.ema) if cfg.ema > 0 else None
    ev = ema.model if ema is not None else model
    n, steps = len(E), len(E) // B
    total, t = steps * (cfg.horizon or cfg.epochs), 0
    lr_at = lambda t: cfg.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t / total))))
    for pg in opt.param_groups:
        pg["lr"] = lr_at(0)
    gen = torch.Generator().manual_seed(cfg.seed)
    if val is not None:
        vm = eval_mask(tab)[val]
        vrows, vw = np.asarray(val)[vm], None
        vw = row_weights(tab, np.isin(np.arange(len(tab.rul)), vrows))
    curve, t0 = [], time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        for b in range(steps):
            idx.copy_(perm[b * B:(b + 1) * B])
            if mix is not None:
                mix.fill_(float(mix_rng.beta(cfg.mixup, cfg.mixup)))
            if g is not None:
                g.replay()
            else:
                model.zero_grad(set_to_none=True)
                step()
            opt.step()
            t += 1
            if ema is not None:
                ema.update()
            lr = lr_at(t)
            for pg in opt.param_groups:
                pg["lr"] = lr
        if val is not None:
            p = predict_rows(ev, win, vrows, cfg, centers)
            curve.append(float(np.sqrt((vw * (p - tab.rul[vrows]) ** 2).sum() / vw.sum())))
            if log:
                log(epoch, curve[-1])
    info = {"config": asdict(cfg), "n_params": n_params(model), "curve": [round(c, 3) for c in curve],
            "seconds": round(time.perf_counter() - t0, 1)}

    def predict(rows, other=None):
        """Prédictions aux lignes `rows` de la table d'entraînement, ou d'une autre table (`other`, mêmes colonnes)."""
        w = win if other is None else _Windows(other, cfg, device)
        return predict_rows(ev, w, rows, cfg, centers)

    return ev, info, predict
