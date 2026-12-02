"""Réseau CNN 1D + GRU à deux sorties : RUL (plafonnée, divisée par le plafond) et régime de panne (logit).

Entrée  : (lot, WINDOW, n_features), les fenêtres normalisées de `cmapss.windows`.
Sorties : `rul` (lot,) dans l'unité « RUL / plafond » (multiplier par le plafond pour revenir en cycles) et
          `logit` (lot,) du régime (0 = HPC seul, 1 = deux modes possibles).

La **structure** est fixe pendant l'entraînement ; ce qui évolue, ce sont les poids et les activations.
"""
from dataclasses import dataclass, asdict

import torch
from torch import nn

from .windows import WINDOW


@dataclass
class ModelConfig:
    n_features: int = 20
    channels: tuple = (32, 64)
    kernel: int = 5
    hidden: int = 64
    window: int = WINDOW
    dropout: float = 0.0      # probabilité d'éteindre un neurone pendant l'entraînement (0 = aucun)
    arch: str = "gru"         # voir ARCHS (en bas du fichier)

    def to_dict(self):
        d = asdict(self)
        d["channels"] = list(self.channels)
        return d


class CnnGru(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        c1, c2 = cfg.channels
        # Le dropout, sans paramètre, suit chaque bloc de convolution et précède les têtes ; à 0 il ne fait rien.
        self.conv1 = nn.Sequential(nn.Conv1d(cfg.n_features, c1, cfg.kernel, padding="same"), nn.BatchNorm1d(c1), nn.ReLU(),
                                   nn.Dropout(cfg.dropout))
        self.conv2 = nn.Sequential(nn.Conv1d(c1, c2, cfg.kernel, padding="same"), nn.BatchNorm1d(c2), nn.ReLU(),
                                   nn.Dropout(cfg.dropout))
        self.drop_head = nn.Dropout(cfg.dropout)
        self.gru = nn.GRU(c2, cfg.hidden, batch_first=True)
        self.head_rul = nn.Linear(cfg.hidden, 1)
        self.head_regime = nn.Linear(cfg.hidden, 1)

    def forward(self, x, return_acts=False):
        a1 = self.conv1(x.transpose(1, 2))             # (lot, c1, T)
        a2 = self.conv2(a1)                             # (lot, c2, T)
        _, h = self.gru(a2.transpose(1, 2))             # h : (1, lot, hidden)
        h = self.drop_head(h[-1])
        rul, logit = self.head_rul(h).squeeze(-1), self.head_regime(h).squeeze(-1)
        if return_acts:
            return rul, logit, {"conv1": a1, "conv2": a2, "gru": h}
        return rul, logit


# ---------------------------------------------------------------------------------------------------------------------
# Variantes essayées pendant la campagne du 2026-12-02. Même entrée et mêmes deux sorties que CnnGru.
class _Variant(nn.Module):
    """Base : un extracteur `features(x) -> (lot, dim)` suivi des deux têtes."""

    def _heads(self, dim):
        self.drop_head = nn.Dropout(self.cfg.dropout)
        self.head_rul = nn.Linear(dim, 1)
        self.head_regime = nn.Linear(dim, 1)

    def forward(self, x):
        h = self.drop_head(self.features(x))
        return self.head_rul(h).squeeze(-1), self.head_regime(h).squeeze(-1)


def _block(n_in, n_out, kernel, dropout, dilation=1):
    return nn.Sequential(nn.Conv1d(n_in, n_out, kernel, padding="same", dilation=dilation), nn.BatchNorm1d(n_out), nn.ReLU(),
                         nn.Dropout(dropout))


class CnnRnn(_Variant):
    """CNN puis réseau récurrent : "attn" (GRU + attention sur tous les cycles), "mean" (GRU + moyenne des convolutions),
    "lstm", "gru2" (deux couches de GRU)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c1, c2 = cfg.channels
        self.conv1 = _block(cfg.n_features, c1, cfg.kernel, cfg.dropout)
        self.conv2 = _block(c1, c2, cfg.kernel, cfg.dropout)
        rnn = nn.LSTM if cfg.arch == "lstm" else nn.GRU
        self.gru = rnn(c2, cfg.hidden, batch_first=True, num_layers=2 if cfg.arch == "gru2" else 1)
        extra = {"attn": cfg.hidden, "mean": c2}.get(cfg.arch, 0)
        if cfg.arch == "attn":
            self.score = nn.Linear(cfg.hidden, 1)
        self._heads(cfg.hidden + extra)

    def features(self, x):
        a = self.conv2(self.conv1(x.transpose(1, 2)))
        out, _ = self.gru(a.transpose(1, 2))
        last = out[:, -1]
        if self.cfg.arch == "attn":
            w = torch.softmax(self.score(out), dim=1)
            return torch.cat([last, (w * out).sum(1)], dim=1)
        if self.cfg.arch == "mean":
            return torch.cat([last, a.mean(2)], dim=1)
        return last


class Tcn(_Variant):
    """Convolutions dilatées avec raccourcis (dilatations 1 à 16), puis dernier cycle et moyenne sur le temps."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels[1]
        self.stem = _block(cfg.n_features, c, cfg.kernel, cfg.dropout)
        self.blocks = nn.ModuleList(_block(c, c, cfg.kernel, cfg.dropout, d) for d in (1, 2, 4, 8, 16))
        self._heads(2 * c)

    def features(self, x):
        a = self.stem(x.transpose(1, 2))
        for b in self.blocks:
            a = a + b(a)
        return torch.cat([a[:, :, -1], a.mean(2)], dim=1)


class Cnn(_Variant):
    """Convolutions seules, la longueur divisée par 2 entre deux blocs, puis moyenne et maximum sur le temps."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c1, c2 = cfg.channels
        self.body = nn.Sequential(_block(cfg.n_features, c1, cfg.kernel, cfg.dropout), nn.MaxPool1d(2),
                                  _block(c1, c2, cfg.kernel, cfg.dropout), nn.MaxPool1d(2),
                                  _block(c2, c2, cfg.kernel, cfg.dropout))
        self._heads(3 * c2)

    def features(self, x):
        a = self.body(x.transpose(1, 2))
        return torch.cat([a[:, :, -1], a.mean(2), a.amax(2)], dim=1)


class Transformer(_Variant):
    """Petit Transformer : projection, positions apprises, 2 couches à 4 têtes, dernier cycle et moyenne."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.channels[1]
        self.proj = nn.Linear(cfg.n_features, d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.window, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, cfg.dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self._heads(2 * d)

    def features(self, x):
        h = self.encoder(self.proj(x) + self.pos)
        return torch.cat([h[:, -1], h.mean(1)], dim=1)


ARCHS = {"gru": CnnGru, "attn": CnnRnn, "mean": CnnRnn, "lstm": CnnRnn, "gru2": CnnRnn, "tcn": Tcn, "cnn": Cnn,
         "transformer": Transformer}


def build_model(cfg=None):
    cfg = cfg or ModelConfig()
    if cfg.arch not in ARCHS:
        raise ValueError(f"architecture inconnue : {cfg.arch} (choix : {', '.join(ARCHS)})")
    return ARCHS[cfg.arch](cfg)


# Modules qui portent des poids, dans l'ordre du schéma (nom, module)
def weight_layers(model):
    return [("conv1", model.conv1[0]), ("conv2", model.conv2[0]), ("gru", model.gru),
            ("head_rul", model.head_rul), ("head_regime", model.head_regime)]


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def describe(model):
    """Couches du schéma : nom, type, forme de sortie pour UNE fenêtre, nombre de paramètres (vérifié par les tests)."""
    c = model.cfg
    if c.arch != "gru":                                    # variantes : une ligne par bloc, sans détail des formes
        return [{"name": n, "kind": type(m).__name__, "shape": [], "params": sum(p.numel() for p in m.parameters())}
                for n, m in model.named_children() if any(True for _ in m.parameters())]
    shape = {"conv1": [c.channels[0], c.window], "conv2": [c.channels[1], c.window], "gru": [c.hidden],
             "head_rul": [1], "head_regime": [1]}
    kind = {"conv1": "Conv1d + BatchNorm + ReLU", "conv2": "Conv1d + BatchNorm + ReLU", "gru": "GRU",
            "head_rul": "Linear", "head_regime": "Linear"}
    mods = {"conv1": model.conv1, "conv2": model.conv2, "gru": model.gru,
            "head_rul": model.head_rul, "head_regime": model.head_regime}
    out = [{"name": "input", "kind": "entrée", "shape": [c.window, c.n_features], "params": 0}]
    for name in ("conv1", "conv2", "gru", "head_rul", "head_regime"):
        out.append({"name": name, "kind": kind[name], "shape": shape[name],
                    "params": sum(p.numel() for p in mods[name].parameters())})
    return out
