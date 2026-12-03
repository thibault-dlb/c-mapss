"""Modèle séquentiel sur toute la vie d'un moteur : il lit l'historique depuis le premier cycle et prédit la RUL à chaque
cycle (au lieu d'une fenêtre de 120 cycles). Tout est causal : la prédiction au cycle t ne voit que les cycles 1 à t.

Chaque moteur fournit autant d'exemples qu'il a de cycles. Augmentations à l'entraînement : décalage constant par moteur
et par canal (variation d'un moteur à l'autre), bruit, étirement du temps (la RUL est divisée par le même facteur).
"""
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .gravite import torch_gravity
from .train import _Ema, set_seed
from .traj import eval_mask, row_weights
from .windows import WINDOW
from .wnet import input_columns


@dataclass
class SeqConfig:
    inputs: str = "base+delta+age"
    body: str = "gru"            # après des convolutions causales : "gru", "tcn" (convolutions dilatées) ou "attn"
    channels: int = 48
    hidden: int = 48
    layers: int = 1              # couches de GRU, ou blocs d'attention
    kernel: int = 5
    blocks: int = 6              # blocs dilatés (tcn) : dilatations 1, 2, 4...
    dropout: float = 0.1
    cap: int = 175
    lam: float = 0.05
    lr: float = 4e-3
    batch: int = 24              # moteurs par lot
    epochs: int = 60
    weight_decay: float = 1e-2
    bias_noise: float = 0.4
    input_noise: float = 0.05
    ema: float = 0.99
    warp: float = 0.15
    channel_drop: float = 0.0    # probabilité d'effacer une colonne entière d'un moteur (sauf l'âge)
    age_noise: float = 0.0       # écart-type d'un décalage de l'âge, par moteur
    engine_weight: float = 0.5   # 0 : chaque cycle pèse autant ; 1 : chaque moteur pèse autant
    clip: float = 1.0
    loss: str = "mse"             # "grav" : la faute est la gravité (cmapss.gravite)
    grav_h: float = 20.0         # grav : réglages à l'entraînement (la note, elle, ne change pas)
    grav_c: float = 10.0
    grav_late: float = 2.0
    grav_mix: float = 0.0        # grav : part de l'erreur au carré ajoutée
    grav_floor: float = 0.0      # grav : plancher (note B : 5)
    seed: int = 0


class _Causal(nn.Module):
    """Convolution causale (le passé seulement), normalisation par cycle, GELU, dropout."""

    def __init__(self, n_in, n_out, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(n_in, n_out, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(n_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                       # (lot, canaux, temps)
        x = nn.functional.pad(x, (self.pad, 0), mode="replicate")     # avant le 1er cycle : le 1er cycle répété
        x = self.conv(x).transpose(1, 2)
        return self.drop(nn.functional.gelu(self.norm(x))).transpose(1, 2)


class _Attend(nn.Module):
    """Attention causale (chaque cycle regarde tout son passé), puis une petite couche par cycle, avec raccourcis.
    La position n'est connue que par l'âge, donné en entrée."""

    def __init__(self, width, dropout, heads=4):
        super().__init__()
        self.heads = heads
        self.norm_a, self.norm_f = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):                                       # (lot, temps, largeur)
        n, steps, width = h.shape
        q, k, v = self.qkv(self.norm_a(h)).view(n, steps, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        # le remplissage est à la fin de chaque moteur : l'attention causale ne le voit jamais depuis un vrai cycle
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.drop(self.proj(a.transpose(1, 2).reshape(n, steps, width)))
        return h + self.drop(self.ff(self.norm_f(h)))


class SeqNet(nn.Module):
    def __init__(self, n_features, cfg):
        super().__init__()
        c = cfg.channels
        self.kind = cfg.body
        if cfg.body == "tcn":
            self.stem = _Causal(n_features, c, cfg.kernel, 1, cfg.dropout)
            self.res = nn.ModuleList(_Causal(c, c, cfg.kernel, 2 ** i, cfg.dropout) for i in range(cfg.blocks))
            width = c
        elif cfg.body == "attn":
            self.stem = nn.Sequential(_Causal(n_features, c, cfg.kernel, 1, cfg.dropout),
                                      _Causal(c, c, cfg.kernel, 2, cfg.dropout))
            self.lift = nn.Linear(c, cfg.hidden)
            self.att = nn.Sequential(*[_Attend(cfg.hidden, cfg.dropout) for _ in range(cfg.layers)])
            width = cfg.hidden + c
        elif cfg.body == "gru":
            self.stem = nn.Sequential(_Causal(n_features, c, cfg.kernel, 1, cfg.dropout),
                                      _Causal(c, c, cfg.kernel, 2, cfg.dropout))
            self.gru = nn.GRU(c, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                              dropout=cfg.dropout if cfg.layers > 1 else 0.0)
            width = cfg.hidden + c
        else:
            raise ValueError(f"corps inconnu : {cfg.body}")
        self.head = nn.Sequential(nn.Linear(width, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
        self.out_rul = nn.Linear(cfg.hidden, 1)
        self.out_regime = nn.Linear(cfg.hidden, 1)

    def forward(self, x):                                       # (lot, temps, canaux)
        a = self.stem(x.transpose(1, 2))
        if self.kind == "tcn":
            for b in self.res:
                a = a + b(a)
            h = a.transpose(1, 2)
        else:
            a = a.transpose(1, 2)
            memory = self.att(self.lift(a)) if self.kind == "attn" else self.gru(a)[0]
            h = torch.cat([memory, a], dim=2)
        h = self.head(h)
        return self.out_rul(h).squeeze(-1), self.out_regime(h).squeeze(-1)


class _Engines:
    """Les trajectoires rangées moteur par moteur sur l'appareil de calcul."""

    def __init__(self, tab, cfg, device):
        names, idx = input_columns(tab, cfg.inputs)
        self.names = names
        self.V = torch.from_numpy(np.ascontiguousarray(tab.values[:, idx])).to(device)
        self.rul = torch.from_numpy(tab.rul.astype(np.float32)).to(device)
        self.start = torch.from_numpy(tab.start).to(device)
        self.length = torch.from_numpy(tab.length).to(device)
        self.age = names.index("age") if "age" in names else None
        self.noisy = torch.tensor([0.0 if n == "age" else 1.0 for n in names], device=device)

    def batch(self, engines, warp=0.0):
        """(x, rul, masque des cycles réels) des moteurs donnés, complétés à la fin jusqu'au plus long du lot."""
        start, length = self.start[engines], self.length[engines]
        n, dev = len(engines), self.V.device
        if warp > 0:
            factor = torch.exp((torch.rand(n, device=dev) * 2.0 - 1.0) * math.log1p(warp))
        else:
            factor = torch.ones(n, device=dev)
        new_len = torch.clamp(((length - 1).float() / factor).floor().long() + 1, min=WINDOW)
        T = int(new_len.max())
        t = torch.arange(T, device=dev)
        mask = t.unsqueeze(0) < new_len.unsqueeze(1)
        # le dernier cycle (la panne) reste le dernier : on remonte le temps depuis la fin
        back = (new_len.unsqueeze(1) - 1 - t.unsqueeze(0)).clamp(min=0).float()
        pos = torch.clamp((length - 1).float().unsqueeze(1) - factor.unsqueeze(1) * back, min=0.0)
        lo = pos.floor()
        a = (pos - lo).unsqueeze(2)
        lo = lo.long()
        hi = torch.minimum(lo + 1, (length - 1).unsqueeze(1))
        lo, hi = lo + start.unsqueeze(1), hi + start.unsqueeze(1)
        x0 = self.V.index_select(0, lo.reshape(-1)).view(n, T, -1)
        x1 = self.V.index_select(0, hi.reshape(-1)).view(n, T, -1)
        x = x0 + a * (x1 - x0)
        if self.age is not None and warp > 0:                   # l'âge se compte en cycles du temps étiré
            from .traj import AGE_SCALE
            x[:, :, self.age] = (t.float() + 1.0) / AGE_SCALE
        rul = back                                              # moteur d'entraînement (jusqu'à la panne) : RUL = recul
        return x, rul, mask


@torch.no_grad()
def predict_engines(model, data, engines, cfg, batch=64):
    """{moteur: prédictions à tous ses cycles}."""
    model.eval()
    out = {}
    engines = np.asarray(engines)
    order = engines[np.argsort(data.length[torch.as_tensor(engines, device=data.V.device)].cpu().numpy())]
    for i in range(0, len(order), batch):
        e = torch.as_tensor(order[i:i + batch], device=data.V.device)
        length = data.length[e]
        T = int(length.max())
        t = torch.arange(T, device=data.V.device)
        pos = data.start[e].unsqueeze(1) + torch.minimum(t.unsqueeze(0), (length - 1).unsqueeze(1))
        x = data.V.index_select(0, pos.reshape(-1)).view(len(e), T, -1)
        p = (model(x)[0] * cfg.cap).float().cpu().numpy()
        for k, eng in enumerate(order[i:i + batch]):
            out[int(eng)] = p[k, :int(length[k])]
    return out


def train(tab, engines, cfg, device="cuda", val=None, log=None):
    """Entraîne sur les moteurs `engines` (numéros). Renvoie (modèle, infos, fonction de prédiction par lignes).

    `val` : lignes dont on suit l'erreur « façon test » (pour information : rien n'est choisi dessus)."""
    set_seed(cfg.seed, device)
    if str(device).startswith("cuda"):
        torch.backends.cudnn.deterministic = False             # longueurs variables : le choix automatique est plus rapide
    data = _Engines(tab, cfg, device)
    model = SeqNet(len(data.names), cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                            fused=str(device).startswith("cuda"))
    engines = np.asarray(engines)
    regime = torch.from_numpy(tab.regime.astype(np.float32)).to(device)
    steps = math.ceil(len(engines) / cfg.batch)
    total, t = steps * cfg.epochs, 0

    def lr_at(t):
        warm = min(1.0, (t + 1) / max(1.0, 0.05 * total))
        return cfg.lr * warm * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t / total))))

    for pg in opt.param_groups:
        pg["lr"] = lr_at(0)
    ema = _Ema(model, cfg.ema) if cfg.ema > 0 else None
    ev = ema.model if ema is not None else model
    gen = np.random.default_rng(cfg.seed)
    length = tab.length
    curve, t0 = [], time.perf_counter()

    def predict(rows, other=None):
        d = data if other is None else _Engines(other, cfg, device)
        tb = tab if other is None else other
        rows = np.asarray(rows)
        per = predict_engines(ev, d, np.unique(tb.engine[rows]), cfg)
        return np.array([per[int(e)][c - 1] for e, c in zip(tb.engine[rows], tb.cycle[rows])], dtype=np.float32)

    if val is not None:
        vm = eval_mask(tab)[val]
        vrows = np.asarray(val)[vm]
        vw = row_weights(tab, np.isin(np.arange(len(tab.rul)), vrows))
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        # moteurs de longueurs voisines dans un même lot (moins de remplissage), ordre des lots tiré au hasard
        noisy = length[engines] * gen.uniform(0.8, 1.25, len(engines))
        ordered = engines[np.argsort(noisy)]
        batches = [ordered[i:i + cfg.batch] for i in range(0, len(ordered), cfg.batch)]
        for b in gen.permutation(len(batches)):
            e = torch.as_tensor(batches[b], device=device)
            x, rul, mask = data.batch(e, cfg.warp)
            if cfg.input_noise > 0:
                x = x + cfg.input_noise * torch.randn_like(x) * data.noisy
            if cfg.bias_noise > 0:
                x = x + cfg.bias_noise * torch.randn(len(e), 1, x.shape[2], device=device) * data.noisy
            if cfg.age_noise > 0 and data.age is not None:
                x = x + cfg.age_noise * torch.randn(len(e), 1, 1, device=device) * (1.0 - data.noisy)
            if cfg.channel_drop > 0:
                keep = (torch.rand(len(e), 1, x.shape[2], device=device) >= cfg.channel_drop).float()
                x = x * torch.maximum(keep, 1.0 - data.noisy)
            out, logit = model(x)
            m = mask.float()
            m[:, :WINDOW - 1] *= 0.25                           # les tout premiers cycles comptent moins
            n = m.sum(1, keepdim=True)
            w = m * (n.mean() / n) ** cfg.engine_weight
            y = torch.clamp(rul, max=float(cfg.cap)) / cfg.cap
            if cfg.loss == "grav":
                err = torch_gravity(out * cfg.cap, y * cfg.cap, cfg.grav_h, cfg.grav_c, cfg.grav_late, cfg.grav_floor)
                if cfg.grav_mix > 0:
                    err = err + cfg.grav_mix * (out - y) ** 2
            else:
                err = (out - y) ** 2
            loss = (err * w).sum() / w.sum()
            if cfg.lam > 0:
                bce = nn.functional.binary_cross_entropy_with_logits(
                    logit, regime[e].unsqueeze(1).expand_as(logit), reduction="none")
                loss = loss + cfg.lam * (bce * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            t += 1
            if ema is not None:
                ema.update()
            lr = lr_at(t)
            for pg in opt.param_groups:
                pg["lr"] = lr
        if val is not None and (epoch % 5 == 0 or epoch == cfg.epochs):
            p = predict(vrows)
            curve.append((epoch, float(np.sqrt((vw * (p - tab.rul[vrows]) ** 2).sum() / vw.sum()))))
            if log:
                log(epoch, curve[-1][1])
    info = {"config": asdict(cfg), "n_params": sum(p.numel() for p in model.parameters()),
            "curve": [(e, round(c, 3)) for e, c in curve], "seconds": round(time.perf_counter() - t0, 1)}
    return ev, info, predict
