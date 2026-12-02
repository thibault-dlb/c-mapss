"""Entraînement du réseau : perte multitâche, arrêt précoce, évaluation, journal d'événements.

Perte : MSE(RUL / plafond) + λ · BCE(régime). La RUL est divisée par le plafond : la MSE vaut alors environ 0,03 pour un
RMSE de 24 cycles, donc λ doit rester petit pour que la tête régime ne domine pas.

Validation : fenêtres des moteurs de validation dont la vraie RUL est dans la plage du test, mesurées contre la vraie RUL
**non plafonnée** (comme la baseline, pour pouvoir comparer). L'arrêt précoce se fait sur ce RMSE.

Journal (voir docs/reseau.md) : meta, probe, layers, prediction, batch, epoch, best, early_stop, final, check.
"""
import copy
import math
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
from torch import nn

from .metrics import engine_weights, evaluate, evaluate_by_subset, evaluate_engines
from .model import ModelConfig, build_model, describe, n_params, weight_layers
from . import search
from .windows import WINDOW, cap_rul


@dataclass
class TrainConfig:
    cap: int = 150               # plafond de RUL (choisi par la baseline)
    lam: float = 0.05            # poids de la tête régime
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 50
    patience: int = 8
    clip: float = 1.0
    seed: int = 0
    log_every: int = 50          # un événement `batch` tous les 50 lots
    # Réglages recherchés (voir cmapss/search.py) ; `preset` est le nom du réglage, enregistré dans le journal
    preset: str = "aucune"
    dropout: float = 0.0
    input_noise: float = 0.0     # écart-type du bruit gaussien ajouté aux entrées (entraînement seulement), en unités normalisées
    weight_decay: float = 0.0    # AdamW si > 0, Adam sinon
    channels: tuple = (32, 64)
    hidden: int = 64
    kernel: int = 5
    # Leviers contre le surapprentissage (voir cmapss/search.py) ; tous désactivés par défaut
    bias_noise: float = 0.0      # écart-type d'un décalage constant par fenêtre et par canal (variation d'un moteur à l'autre), entraînement seulement
    sched: str = "none"          # "cosine" : le taux d'apprentissage descend de lr à 1 % de lr sur `sched_epochs` époques, puis reste bas
    sched_epochs: int = 0        # 0 = max_epochs
    ema: float = 0.0             # 0 = désactivé ; sinon décroissance de la moyenne mobile exponentielle des poids (0,99 ; 0,999), utilisée pour valider
    # Leviers de la campagne du 2026-12-02 (docs/amelioration.md) ; tous désactivés par défaut
    hist_crop: float = 0.0       # probabilité, par fenêtre, de raccourcir au hasard l'historique visible (entraînement seulement)
    engine_alpha: float = 0.0    # poids de chaque fenêtre ∝ (fenêtres de son moteur)^-alpha : 1 = chaque moteur pèse autant
    late_weight: float = 1.0     # > 1 : une prédiction trop optimiste (tardive) coûte plus qu'une prédiction prudente
    huber: float = 0.0           # > 0 : perte de Huber (seuil en unités RUL / plafond) à la place de l'erreur quadratique
    arch: str = "gru"            # architecture (voir cmapss/model.py)
    stop_on: str = "rmse"        # mesure de validation de l'arrêt précoce : "rmse" (par fenêtre) ou "rmse_moteur" (façon test)
    log_kernels: bool = True     # écrire les noyaux de la convolution 1 à chaque époque (lourd : désactivé pour les journaux en direct)

    def to_dict(self):
        d = asdict(self)
        d["channels"] = list(self.channels)
        return d


def train_config(overrides=None, preset="", **kw):
    """TrainConfig d'un réglage de `cmapss.search` (dictionnaire d'écarts au défaut) ; `kw` : graine, époques, patience..."""
    f = search.full(overrides)
    channels, hidden = search.SIZES[f["size"]]
    fields = dict(preset=preset, cap=f["cap"], lam=f["lam"], lr=f["lr"], batch_size=f["batch_size"], dropout=f["dropout"],
                  input_noise=f["input_noise"], weight_decay=f["weight_decay"], channels=channels, hidden=hidden,
                  kernel=f["kernel"], bias_noise=f["bias_noise"], sched=f["sched"], sched_epochs=f["sched_epochs"], ema=f["ema"],
                  hist_crop=f["hist_crop"], engine_alpha=f["engine_alpha"], late_weight=f["late_weight"], huber=f["huber"],
                  arch=f["arch"])
    fields.update(kw)                                        # les arguments explicites l'emportent sur le réglage
    return TrainConfig(**fields)


def preset_config(name, **kw):
    """TrainConfig d'un réglage nommé (`search.NAMED`)."""
    if name not in search.NAMED:
        raise ValueError(f"réglage inconnu : {name} (choix : {', '.join(search.NAMED)})")
    return train_config(search.NAMED[name], preset=name, **kw)


@dataclass
class RunData:
    """Tableaux d'un entraînement. `*_va` peut être None (entraînement final, sans validation)."""
    X_tr: np.ndarray
    rul_tr: np.ndarray           # RUL non plafonnée
    reg_tr: np.ndarray
    X_va: np.ndarray = None      # fenêtres de validation DANS la plage du test
    rul_va: np.ndarray = None
    reg_va: np.ndarray = None
    sub_va: np.ndarray = None    # jeu (FD001...) de chaque fenêtre de validation
    probe: dict = None           # moteur de démonstration : X, rul, end_cycle, engine, et X_act (lot pour les activations)
    eng_tr: np.ndarray = None    # identifiant du moteur de chaque fenêtre d'entraînement (nécessaire si engine_alpha > 0)
    eng_va: np.ndarray = None    # idem en validation : donne les métriques « façon test » (chaque moteur pèse autant)


def set_seed(seed, device="cpu"):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def multitask_loss(rul_pred, rul_true, logit, regime, lam, weight=None, late_weight=1.0, huber=0.0):
    """(perte totale, MSE, BCE). rul_pred et rul_true sont déjà divisés par le plafond ; regime vaut 0 ou 1.

    La « MSE » rendue est le terme de RUL de la perte : erreur quadratique, ou Huber si `huber` > 0 (égale à l'erreur
    quadratique sous le seuil) ; `late_weight` > 1 pèse plus les erreurs optimistes (somme des deux poids inchangée) ;
    `weight` : un poids par fenêtre."""
    d = rul_pred - rul_true
    e = d ** 2
    if huber > 0:
        e = torch.where(d.abs() <= huber, e, huber * (2.0 * d.abs() - huber))
    if late_weight != 1.0:
        e = e * torch.where(d > 0, 2.0 * late_weight / (1.0 + late_weight), 2.0 / (1.0 + late_weight))
    if weight is not None:
        e = e * weight
    mse = torch.mean(e)
    bce = nn.functional.binary_cross_entropy_with_logits(logit, regime.float())
    return mse + lam * bce, mse, bce


class EarlyStopping:
    """Arrêt sur une valeur à minimiser. `step(valeur, époque, modèle)` renvoie True quand il faut s'arrêter."""

    def __init__(self, patience):
        self.patience, self.best, self.best_epoch, self.state, self.bad = patience, float("inf"), 0, None, 0

    def step(self, value, epoch, model):
        if value < self.best:
            self.best, self.best_epoch, self.bad = value, epoch, 0
            self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            return False
        self.bad += 1
        return self.bad >= self.patience

    def restore(self, model):
        if self.state is not None:
            model.load_state_dict(self.state)


def predict(model, X, device="cpu", cap=150, batch=2048):
    """(RUL en cycles, logits du régime) pour un tableau de fenêtres."""
    model.eval()
    rs, ls = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch])).to(device)
            r, l = model(xb)
            rs.append(r.cpu().numpy()); ls.append(l.cpu().numpy())
    return np.concatenate(rs) * cap, np.concatenate(ls)


def layer_stats(model, x_act, device="cpu"):
    """Mesures réelles par couche sur un lot fixe : normes de poids, activations, noyaux de la 1ʳᵉ convolution."""
    model.eval()
    with torch.no_grad():
        _, _, acts = model(torch.from_numpy(np.ascontiguousarray(x_act)).to(device), return_acts=True)
        layers = {}
        for name, mod in weight_layers(model):
            w = [p for p in mod.parameters() if p.dim() > 1]
            sq = float(sum((p ** 2).sum() for p in w))
            n = int(sum(p.numel() for p in w))
            layers[name] = {"weight_norm": round(sq ** 0.5, 5), "mean_abs_weight": round(float(sum(p.abs().sum() for p in w)) / n, 6)}
        for name, a in acts.items():
            layers[name]["act_mean"] = round(float(a.mean()), 5)
            layers[name]["act_std"] = round(float(a.std()), 5)
            if a.dim() == 3:      # canaux ReLU : « éteint » = nul sur tout le lot
                layers[name]["dead_fraction"] = round(float((a.amax(dim=(0, 2)) == 0).float().mean()), 4)
        kernels = model.conv1[0].weight.detach().cpu().numpy()
    return layers, np.round(kernels, 3).tolist()


VAL_KEYS = ("val_loss", "val_mse", "val_bce", "rmse", "score", "bias", "late_rate", "regime_acc",
            "rmse_moteur", "score_moteur", "bias_moteur", "late_rate_moteur")


def val_metrics(model, data, cfg, device):
    pred, logit = predict(model, data.X_va, device, cap=cfg.cap)
    m = evaluate(pred, data.rul_va)
    y = torch.from_numpy(cap_rul(data.rul_va, cfg.cap) / cfg.cap).float()
    mse = float(torch.mean((torch.from_numpy(pred / cfg.cap).float() - y) ** 2))
    reg = torch.from_numpy(data.reg_va.astype(np.float32))
    bce = float(nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(logit).float(), reg))
    m["val_loss"] = mse + cfg.lam * bce
    m["val_mse"], m["val_bce"] = mse, bce
    m["regime_acc"] = float(((logit > 0).astype(int) == data.reg_va).mean())
    if data.eng_va is not None:                               # façon test : chaque moteur pèse autant
        e = evaluate_engines(pred, data.rul_va, data.eng_va)
        m.update({f"{k}_moteur": e[k] for k in ("rmse", "score", "bias", "late_rate")})
    return m, pred


def _crop_history(xb, p, min_len=WINDOW):
    """Avec la probabilité `p`, ne garde que les k derniers cycles d'une fenêtre (k au hasard entre `min_len` et la longueur),
    complétés au début en répétant le premier cycle gardé. La longueur du palier de remplissage ne dit alors plus l'âge du
    moteur. Les `min_len` derniers cycles ne changent jamais. Formes fixes : utilisable dans un CUDA Graph."""
    b, t, f = xb.shape
    min_len = min(min_len, t)
    k = torch.randint(min_len, t + 1, (b,), device=xb.device)
    start = torch.where(torch.rand(b, device=xb.device) < p, t - k, torch.zeros_like(k))
    idx = torch.maximum(torch.arange(t, device=xb.device).unsqueeze(0), start.unsqueeze(1))
    return torch.gather(xb, 1, idx.unsqueeze(2).expand(b, t, f))


def _perturb(xb, cfg):
    """Perturbations des entrées, à l'entraînement seulement : historique raccourci au hasard (`hist_crop`), bruit indépendant
    par valeur (`input_noise`), puis décalage constant par fenêtre et par canal (`bias_noise`), qui imite la variation d'un
    moteur à l'autre."""
    if cfg.hist_crop > 0:
        xb = _crop_history(xb, cfg.hist_crop)
    if cfg.input_noise > 0:
        xb = xb + cfg.input_noise * torch.randn_like(xb)
    if cfg.bias_noise > 0:
        xb = xb + cfg.bias_noise * torch.randn(xb.shape[0], 1, xb.shape[2], device=xb.device, dtype=xb.dtype)
    return xb


def _lr_at(cfg, t, horizon):
    """Taux d'apprentissage au pas `t` ; `horizon` = nombre de pas de la décroissance cosinus (jusqu'à 1 % de lr)."""
    if cfg.sched != "cosine":
        return cfg.lr
    f = min(1.0, t / max(horizon, 1))
    return cfg.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * f)))


class _Ema:
    """Moyenne mobile exponentielle des poids et des statistiques BatchNorm (un seul `_foreach_lerp_` par pas). Le modèle
    moyenné sert à valider et à prédire : il lisse le bruit de l'optimisation. Le début de la moyenne est accéléré
    (décroissance min(decay, (1+t)/(10+t)))."""

    def __init__(self, model, decay):
        self.decay, self.steps = decay, 0
        self.model = copy.deepcopy(model)
        if hasattr(self.model, "gru"):
            self.model.gru.flatten_parameters()                  # la copie sépare les poids du GRU : les rassembler de nouveau
        fl = lambda t: t.dtype.is_floating_point
        self.dst = [t for t in list(self.model.parameters()) + list(self.model.buffers()) if fl(t)]
        self.src = [t for t in list(model.parameters()) + list(model.buffers()) if fl(t)]

    @torch.no_grad()
    def update(self):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        torch._foreach_lerp_(self.dst, self.src, 1.0 - d)


class _GraphStep:
    """Avant + arrière + écrêtage d'un lot, capturés une fois dans un CUDA Graph (un seul lancement par lot au lieu de
    dizaines de petits noyaux). Mesuré : environ 3 fois plus vite qu'une boucle ordinaire sur ce réseau minuscule.

    - L'optimiseur reste hors du graphe (Adam fusionné, quasi sans lancement) : c'est la partie la plus fragile à capturer.
    - Tous les lots ont la même taille (tampons statiques) : le dernier lot incomplet de l'époque est abandonné
      (au plus batch_size - 1 fenêtres sur plus de 100 000, tirées au hasard à chaque époque).
    - Les gradients sont des tampons statiques : ne jamais appeler `zero_grad(set_to_none=True)` après la capture.
    - X, y, reg et le modèle doivent rester vivants tant que le graphe existe (le graphe lit leurs adresses mémoire).
    """

    def __init__(self, model, X, y, reg, cfg, w=None):
        dev = X.device
        self.size = cfg.batch_size
        self._keep = (model, X, y, reg, w)
        self.idx = torch.zeros(self.size, dtype=torch.long, device=dev)
        self.sums = torch.zeros(3, device=dev)    # perte, MSE, BCE (× taille du lot), cumulés sur l'époque
        self.run = torch.zeros(2, device=dev)     # MSE, BCE cumulés depuis le dernier événement `batch`

        def step():
            xb = _perturb(X[self.idx], cfg)
            r, l = model(xb)
            loss, mse, bce = multitask_loss(r, y[self.idx], l, reg[self.idx], cfg.lam, None if w is None else w[self.idx],
                                            cfg.late_weight, cfg.huber)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            v = torch.stack([loss.detach(), mse.detach(), bce.detach()])
            self.sums.add_(v * self.size)
            self.run.add_(v[1:])

        saved = {k: v.clone() for k, v in model.state_dict().items()}   # l'échauffement fait avancer les statistiques de BatchNorm
        model.train()
        self._side = torch.cuda.Stream()                         # flux d'échauffement, gardé en vie
        self._side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._side):
            for _ in range(3):                                   # échauffement sans optimiseur : les poids ne bougent pas
                self.idx.copy_(torch.arange(self.size, device=dev))
                model.zero_grad(set_to_none=True)
                step()
        torch.cuda.current_stream().wait_stream(self._side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)                        # les gradients sont alloués par la capture (tampons statiques)
        with torch.cuda.graph(self.graph):
            step()
        model.load_state_dict(saved)                             # remet les statistiques de BatchNorm comme avant l'échauffement
        self.sums.zero_()
        self.run.zero_()

    def batch(self, idx):
        """Calcule les gradients d'un lot (indices `idx`, taille `batch_size`) ; l'appelant applique ensuite `opt.step()`."""
        self.idx.copy_(idx)
        self.graph.replay()


def train_run(data, cfg, journal=None, device="cpu", fixed_epochs=None, model_cfg=None, meta_extra=None, graph=None):
    """Entraîne un réseau. Retourne (résultat, modèle avec les meilleurs poids).

    - Avec validation : arrêt précoce sur le RMSE de validation, meilleurs poids restaurés.
    - `fixed_epochs` : nombre d'époques imposé, sans arrêt précoce (entraînement final).
    - `graph` : pas d'entraînement capturé dans un CUDA Graph (`_GraphStep`). None : actif sur cuda, inactif sur cpu.
    """
    set_seed(cfg.seed, device)
    on_cuda = str(device).startswith("cuda")
    use_graph = on_cuda if graph is None else bool(graph)
    if use_graph and not on_cuda:
        raise ValueError("graph=True demande un GPU CUDA")
    if use_graph and len(data.X_tr) < cfg.batch_size:            # moins d'un lot complet : la boucle ordinaire suffit
        use_graph = False
    n_feat = data.X_tr.shape[2]
    model = build_model(model_cfg or ModelConfig(n_features=n_feat, channels=tuple(cfg.channels), hidden=cfg.hidden,
                                                 kernel=cfg.kernel, dropout=cfg.dropout, arch=cfg.arch,
                                                 window=int(data.X_tr.shape[1]))).to(device)   # longueur réelle de l'historique
    if cfg.weight_decay > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=use_graph)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=use_graph)
    X = torch.from_numpy(np.ascontiguousarray(data.X_tr)).to(device)
    y = torch.from_numpy((cap_rul(data.rul_tr, cfg.cap) / cfg.cap).astype(np.float32)).to(device)
    reg = torch.from_numpy(data.reg_tr.astype(np.int64)).to(device)
    sw = None
    if cfg.engine_alpha > 0:
        if data.eng_tr is None:
            raise ValueError("engine_alpha > 0 demande les identifiants de moteur (RunData.eng_tr)")
        sw = torch.from_numpy(engine_weights(data.eng_tr, cfg.engine_alpha).astype(np.float32)).to(device)
    n = len(X)
    gen = torch.Generator().manual_seed(cfg.seed)            # l'ordre des lots ne dépend que de la graine
    has_val = data.X_va is not None and fixed_epochs is None
    if has_val and cfg.stop_on == "rmse_moteur" and data.eng_va is None:
        raise ValueError("stop_on='rmse_moteur' demande les identifiants de moteur de validation (RunData.eng_va)")
    stopper = EarlyStopping(cfg.patience)
    log = journal.log if journal is not None else (lambda *a, **k: None)
    probe = data.probe
    ema = _Ema(model, cfg.ema) if cfg.ema > 0 else None        # moyenne mobile des poids : c'est elle qui est validée et renvoyée
    ev = ema.model if ema is not None else model

    log("meta", model=model.cfg.to_dict(), layers=describe(model), n_params=n_params(model), config=cfg.to_dict(),
        device=str(device), graph=use_graph, threads=torch.get_num_threads(), n_train=int(n),
        n_val=int(len(data.X_va)) if data.X_va is not None else 0, fixed_epochs=fixed_epochs,
        torch=torch.__version__, **(meta_extra or {}))
    if probe is not None:
        log("probe", engine=str(probe["engine"]), end_cycle=np.asarray(probe["end_cycle"]).tolist(),
            true=np.round(probe["rul"], 1).tolist(), true_capped=np.round(cap_rul(probe["rul"], cfg.cap), 1).tolist(),
            n_act=int(len(probe["X_act"])))

    def snapshot(epoch):
        if probe is None:
            return
        layers, kernels = layer_stats(ev, probe["X_act"], device)
        log("layers", epoch=epoch, layers=layers, **({"kernels": kernels} if cfg.log_kernels else {}))
        p, _ = predict(ev, probe["X"], device, cap=cfg.cap)
        log("prediction", epoch=epoch, pred=np.round(p, 1).tolist())

    snapshot(0)                                              # état initial, avant tout apprentissage
    history, t_start, epoch = [], time.perf_counter(), 0
    total_epochs = fixed_epochs or cfg.max_epochs
    stopped_early = False
    gs = _GraphStep(model, X, y, reg, cfg, sw) if use_graph else None
    # le cosinus s'étale sur max_epochs même quand le nombre d'époques est imposé : l'entraînement final suit le taux validé
    horizon = (cfg.sched_epochs or cfg.max_epochs) * (n // cfg.batch_size if use_graph else -(-n // cfg.batch_size))
    t_step = 0

    def after_step():
        """Après chaque pas d'optimisation : moyenne mobile des poids, puis taux d'apprentissage du pas suivant."""
        nonlocal t_step
        t_step += 1
        if ema is not None:
            ema.update()
        if cfg.sched == "cosine":
            lr = _lr_at(cfg, t_step, horizon)
            for g_ in opt.param_groups:
                g_["lr"] = lr

    if cfg.sched == "cosine":
        for g_ in opt.param_groups:
            g_["lr"] = _lr_at(cfg, 0, horizon)
    for epoch in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen)                  # l'ordre des lots ne dépend que de la graine
        if gs is not None:
            perm = perm.to(device)
            n_batches = n // cfg.batch_size
            gs.sums.zero_(); gs.run.zero_()
            for b in range(n_batches):
                gs.batch(perm[b * cfg.batch_size:(b + 1) * cfg.batch_size])
                opt.step()
                after_step()
                if journal is not None and (b + 1) % cfg.log_every == 0:
                    mv, bv = (gs.run / cfg.log_every).tolist()
                    log("batch", epoch=epoch, batch=b + 1, n_batches=n_batches, mse=round(mv, 6), bce=round(bv, 5))
                    gs.run.zero_()
            tr_loss, tr_mse, tr_bce = (gs.sums / (n_batches * cfg.batch_size)).tolist()
        else:
            sums = np.zeros(3); count = 0
            run_s = np.zeros(2); run_n = 0
            for b, i in enumerate(range(0, n, cfg.batch_size)):
                idx = perm[i:i + cfg.batch_size].to(device)
                xb = _perturb(X[idx], cfg)
                r, l = model(xb)
                loss, mse, bce = multitask_loss(r, y[idx], l, reg[idx], cfg.lam, None if sw is None else sw[idx],
                                                cfg.late_weight, cfg.huber)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                opt.step()
                after_step()
                k = len(idx)
                lv, mv, bv = loss.item(), mse.item(), bce.item()
                sums += np.array([lv, mv, bv]) * k; count += k
                run_s += np.array([mv, bv]); run_n += 1
                if (b + 1) % cfg.log_every == 0:
                    log("batch", epoch=epoch, batch=b + 1, n_batches=(n + cfg.batch_size - 1) // cfg.batch_size,
                        mse=round(run_s[0] / run_n, 6), bce=round(run_s[1] / run_n, 5))
                    run_s[:] = 0; run_n = 0
            tr_loss, tr_mse, tr_bce = (sums / count).tolist()
        row = {"epoch": epoch, "train_loss": tr_loss, "train_mse": tr_mse, "train_bce": tr_bce}
        if has_val:
            m, _ = val_metrics(ev, data, cfg, device)
            row.update({k: m[k] for k in VAL_KEYS if k in m})
        row["seconds"] = round(time.perf_counter() - t0, 2)
        history.append(row)
        log("epoch", **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, lr=cfg.lr)
        snapshot(epoch)
        if has_val:
            was_best = row[cfg.stop_on] < stopper.best
            stop = stopper.step(row[cfg.stop_on], epoch, ev)
            if was_best:
                log("best", epoch=epoch, rmse=round(row["rmse"], 4), score=round(row["score"], 2))
            if stop:
                stopped_early = True
                log("early_stop", epoch=epoch, best_epoch=stopper.best_epoch, patience=cfg.patience)
                break
    if has_val:
        stopper.restore(ev)
    result = {"config": cfg.to_dict(), "n_params": n_params(model), "epochs_run": epoch,
              "best_epoch": stopper.best_epoch if has_val else epoch, "stopped_early": stopped_early,
              "seconds": round(time.perf_counter() - t_start, 1), "device": str(device), "graph": use_graph,
              "threads": torch.get_num_threads(), "history": history}
    if has_val:
        m, pred = val_metrics(ev, data, cfg, device)
        result["val"] = {k: float(m[k]) for k in VAL_KEYS if k in m and k not in ("val_mse", "val_bce")}
        result["val_by_subset"] = evaluate_by_subset(pred, data.rul_va, data.sub_va)
        diff = abs(m[cfg.stop_on] - stopper.best)
        log("final", **result["val"], best_epoch=stopper.best_epoch, epochs_run=epoch, seconds=result["seconds"])
        log("check", name="restored_model_equals_best_epoch", max_abs_diff_rmse=float(diff), ok=bool(diff < 1e-4))
    else:
        log("final", epochs_run=epoch, seconds=result["seconds"])
    if journal is not None:
        journal.close()
    return result, ev


# ---------------------------------------------------------------------------------------------------------------------
def make_probe(fd, seed=0, n_act=256):
    """Moteur de démonstration (premier moteur FD001 de la validation, toutes ses fenêtres) et lot fixe pour les activations."""
    ids = np.asarray(fd.val.engine_id)
    demo = next(x for x in dict.fromkeys(ids) if str(x).startswith("FD001_"))
    idx = np.where(ids == demo)[0]
    idx = idx[np.argsort(fd.val.end_cycle[idx])]
    rng = np.random.default_rng(seed)
    act = rng.choice(len(fd.val.X), size=min(n_act, len(fd.val.X)), replace=False)
    return {"engine": demo, "X": fd.val.X[idx], "rul": fd.val.rul[idx], "end_cycle": fd.val.end_cycle[idx], "X_act": fd.val.X[act]}


def run_data_from_fold(fd, with_probe=True):
    from .loader import subset_of
    m = fd.val_in_range
    return RunData(X_tr=fd.train.X, rul_tr=fd.train.rul, reg_tr=fd.train.regime,
                   X_va=fd.val.X[m], rul_va=fd.val.rul[m], reg_va=fd.val.regime[m],
                   sub_va=subset_of(fd.val.engine_id[m]), probe=make_probe(fd) if with_probe else None,
                   eng_tr=fd.train.engine_id, eng_va=fd.val.engine_id[m])
