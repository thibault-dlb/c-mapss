"""Tests de la perte, de l'arrêt précoce et de la boucle d'entraînement (données synthétiques, quelques secondes)."""
import json

import numpy as np
import pytest
import torch

from cmapss.journal import Journal
from cmapss.model import CnnGru, ModelConfig
from cmapss.train import EarlyStopping, RunData, TrainConfig, multitask_loss, predict, train_run


def test_perte_multitache_calculee_a_la_main():
    r, y = torch.tensor([0.5, 1.0]), torch.tensor([0.0, 1.0])
    logit, reg = torch.tensor([0.0, 0.0]), torch.tensor([0, 1])
    total, mse, bce = multitask_loss(r, y, logit, reg, lam=0.1)
    assert float(mse) == pytest.approx(0.125)                 # (0,25 + 0) / 2
    assert float(bce) == pytest.approx(np.log(2))              # sigmoïde(0) = 0,5 pour les deux
    assert float(total) == pytest.approx(0.125 + 0.1 * np.log(2))


def test_lambda_zero_la_tete_regime_ne_recoit_aucun_gradient():
    m = CnnGru(ModelConfig(n_features=4))
    r, l = m(torch.randn(8, 30, 4))
    loss, _, _ = multitask_loss(r, torch.rand(8), l, torch.randint(0, 2, (8,)), lam=0.0)
    loss.backward()
    assert float(m.head_regime.weight.grad.abs().sum()) == 0.0
    assert float(m.head_rul.weight.grad.abs().sum()) > 0.0


def test_arret_precoce_patience_et_meilleure_epoque_restauree():
    m = CnnGru(ModelConfig(n_features=4))
    es = EarlyStopping(patience=2)
    seq = [5.0, 4.0, 4.5, 4.2]                                 # meilleure valeur à l'époque 2
    stops = []
    for e, v in enumerate(seq, 1):
        if e == 2:
            with torch.no_grad():
                m.head_rul.bias.fill_(7.0)                     # l'état de l'époque 2 est reconnaissable
        if e == 3:
            with torch.no_grad():
                m.head_rul.bias.fill_(-1.0)
        stops.append(es.step(v, e, m))
    assert stops == [False, False, False, True] and es.best_epoch == 2
    es.restore(m)
    assert float(m.head_rul.bias.detach()) == 7.0


def _donnees(n=600, nf=4, seed=0):
    """RUL = une fonction simple de la dernière valeur du canal 0 ; régime = signe du canal 1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 30, nf)).astype(np.float32)
    rul = np.clip(75 + 40 * X[:, -1, 0], 0, 150).astype(np.float32)
    reg = (X[:, :, 1].mean(1) > 0).astype(np.int64)
    return X, rul, reg


def _run_data(with_probe=True):
    X, rul, reg = _donnees()
    Xv, rv, gv = _donnees(n=200, seed=1)
    probe = {"engine": "FD001_1", "X": Xv[:20], "rul": rv[:20], "end_cycle": np.arange(30, 50), "X_act": Xv[:32]} if with_probe else None
    return RunData(X, rul, reg, Xv, rv, gv, np.array(["FD001"] * len(Xv)), probe)


def test_mini_entrainement_fait_baisser_la_perte(tmp_path):
    cfg = TrainConfig(max_epochs=6, patience=6, batch_size=64, seed=0, lam=0.05, log_every=3)
    res, _ = train_run(_run_data(), cfg, journal=Journal(tmp_path / "j.jsonl"))
    h = res["history"]
    assert h[-1]["train_loss"] < h[0]["train_loss"]
    assert res["val"]["rmse"] < 45                             # un modèle constant donnerait environ 40 ; l'ordre de grandeur suffit
    assert 1 <= res["best_epoch"] <= 6


def test_meme_graine_memes_resultats():
    cfg = TrainConfig(max_epochs=3, patience=3, batch_size=64, seed=3)
    a, _ = train_run(_run_data(False), cfg)
    b, _ = train_run(_run_data(False), cfg)
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]


def test_journal_valide_et_ordre_des_evenements(tmp_path):
    p = tmp_path / "j.jsonl"
    cfg = TrainConfig(max_epochs=3, patience=3, batch_size=64, seed=0, log_every=2)
    train_run(_run_data(), cfg, journal=Journal(p))
    ev = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    assert [e["seq"] for e in ev] == list(range(len(ev)))      # contigu
    types = [e["type"] for e in ev]
    assert types[0] == "journal" and types[1] == "meta" and types[2] == "probe" and types[-1] == "end"
    assert types.count("epoch") == 3 and types.count("prediction") == 4 and types.count("layers") == 4   # époque 0 + 3
    assert all(e["ok"] for e in ev if e["type"] == "check")
    first_epoch = types.index("epoch")
    assert all(t in ("layers", "prediction", "probe", "meta", "journal") for t in types[:first_epoch] if t != "batch")
    meta = ev[1]
    assert sum(l["params"] for l in meta["layers"]) == meta["n_params"]
    ep = next(e for e in ev if e["type"] == "epoch")
    assert {"train_loss", "val_loss", "rmse", "score", "regime_acc", "seconds"} <= set(ep)


def test_epoques_imposees_sans_validation():
    X, rul, reg = _donnees()
    data = RunData(X, rul, reg)
    res, model = train_run(data, TrainConfig(batch_size=64), fixed_epochs=2)
    assert res["epochs_run"] == 2 and "val" not in res
    assert predict(model, X[:5])[0].shape == (5,)


def test_train_config_traduit_un_reglage_de_recherche():
    from cmapss.train import preset_config, train_config
    c = train_config({"size": "grand", "kernel": 7, "lr": 3e-3, "cap": 175, "lam": 0.2, "batch_size": 512}, preset="x", seed=3)
    assert (c.channels, c.hidden, c.kernel, c.lr, c.cap, c.lam, c.batch_size, c.seed, c.preset) == ((64, 128), 128, 7, 3e-3, 175, 0.2, 512, 3, "x")
    p = preset_config("combinee")
    assert (p.dropout, p.input_noise, p.weight_decay) == (0.3, 0.1, 1e-2)
    assert preset_config("aucune").to_dict()["channels"] == [32, 64]       # sérialisable dans le journal


def test_le_bruit_change_l_entrainement_et_adamw_tourne():
    from cmapss.train import preset_config
    base = TrainConfig(max_epochs=2, patience=2, batch_size=64, seed=0)
    noisy = preset_config("bruit", max_epochs=2, patience=2, batch_size=64, seed=0)
    a, _ = train_run(_run_data(False), base)
    b, _ = train_run(_run_data(False), noisy)
    assert [h["train_loss"] for h in a["history"]] != [h["train_loss"] for h in b["history"]]   # le bruit modifie bien l'entraînement
    wd = preset_config("poids", max_epochs=2, patience=2, batch_size=64, seed=0)
    c, _ = train_run(_run_data(False), wd)
    assert c["history"][-1]["train_loss"] > 0                  # tourne avec AdamW


def test_entrainement_avec_dropout_et_journal_enregistre_le_reglage(tmp_path):
    from cmapss.train import preset_config
    cfg = preset_config("dropout", max_epochs=2, patience=2, batch_size=64, seed=0)
    p = tmp_path / "j.jsonl"
    train_run(_run_data(), cfg, journal=Journal(p))
    meta = json.loads(p.read_text(encoding="utf-8").splitlines()[1])
    assert meta["config"]["preset"] == "dropout" and meta["config"]["dropout"] == 0.3 and meta["model"]["dropout"] == 0.3


def test_publish_latest_ecrit_le_pointeur_du_dernier_journal(tmp_path):
    from cmapss.journal import publish_latest
    d = tmp_path / "runs"
    publish_latest(d, d / "a.jsonl")
    assert json.loads((d / "latest.json").read_text(encoding="utf-8"))["journal"] == "runs/a.jsonl"
    publish_latest(d, d / "b.jsonl")                           # un nouvel entraînement remplace le pointeur
    assert json.loads((d / "latest.json").read_text(encoding="utf-8"))["journal"] == "runs/b.jsonl"
    publish_latest(d, d / "c.jsonl", name="slot2.json")        # un pointeur par worker
    assert json.loads((d / "slot2.json").read_text(encoding="utf-8"))["journal"] == "runs/c.jsonl"
    assert not list(d.glob("*.tmp"))


def test_les_noyaux_ne_sont_ecrits_que_si_demande(tmp_path):
    from cmapss.train import preset_config
    for flag in (True, False):
        p = tmp_path / f"j{flag}.jsonl"
        cfg = preset_config("aucune", max_epochs=1, patience=1, batch_size=64, seed=0, log_kernels=flag)
        train_run(_run_data(), cfg, journal=Journal(p))
        layers = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if '"type":"layers"' in l]
        assert all(("kernels" in e) == flag for e in layers)


# ---------------------------------------------------------------------------------------------------------------------
# Boucle accélérée (CUDA Graph) : seulement sur GPU
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA indisponible")


def test_graph_demande_un_gpu():
    with pytest.raises(ValueError, match="GPU"):
        train_run(_run_data(False), TrainConfig(max_epochs=1, batch_size=64), device="cpu", graph=True)


@gpu
def test_le_graphe_apprend_comme_la_boucle_ordinaire():
    cfg = TrainConfig(max_epochs=8, patience=99, batch_size=64, seed=1)
    ref, _ = train_run(_run_data(False), cfg, device="cuda", graph=False)
    gra, _ = train_run(_run_data(False), cfg, device="cuda", graph=True)
    assert ref["graph"] is False and gra["graph"] is True
    lg = [h["train_loss"] for h in gra["history"]]
    assert all(np.isfinite(lg)) and lg[-1] < 0.6 * lg[0]                     # la perte baisse nettement
    assert gra["val"]["rmse"] < 1.3 * ref["val"]["rmse"] + 1.0               # qualité équivalente (pas identique : Adam fusionné, dernier lot abandonné)


@gpu
def test_le_graphe_est_reproductible():
    cfg = TrainConfig(max_epochs=3, patience=3, batch_size=64, seed=3)
    a, _ = train_run(_run_data(False), cfg, device="cuda", graph=True)
    b, _ = train_run(_run_data(False), cfg, device="cuda", graph=True)
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]


@gpu
def test_la_capture_ne_modifie_ni_les_poids_ni_batchnorm():
    from cmapss.train import _GraphStep
    cfg = TrainConfig(batch_size=64)
    model = CnnGru(ModelConfig(n_features=4)).to("cuda")
    X, rul, reg = _donnees()
    Xg = torch.from_numpy(X).to("cuda")
    y = torch.from_numpy(rul / 150).to("cuda")
    rg = torch.from_numpy(reg).to("cuda")
    avant = {k: v.clone() for k, v in model.state_dict().items()}
    gs = _GraphStep(model, Xg, y, rg, cfg)
    for k, v in model.state_dict().items():
        assert torch.equal(v, avant[k]), k                                     # poids, moyennes et variances BatchNorm intacts
    gs.batch(torch.arange(64, device="cuda"))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())      # les gradients sont bien produits par le graphe


@gpu
def test_le_graphe_ecrit_les_memes_evenements_de_journal(tmp_path):
    cfg = TrainConfig(max_epochs=2, patience=2, batch_size=64, log_every=3, dropout=0.2, input_noise=0.1, weight_decay=0.01)
    j = Journal(tmp_path / "g.jsonl")
    res, _ = train_run(_run_data(), cfg, journal=j, device="cuda", graph=True)
    ev = [json.loads(l) for l in (tmp_path / "g.jsonl").read_text(encoding="utf-8").splitlines()]
    types = {e["type"] for e in ev}
    assert {"meta", "probe", "layers", "prediction", "batch", "epoch", "final"} <= types
    assert next(e for e in ev if e["type"] == "meta")["graph"] is True
    batches = [e for e in ev if e["type"] == "batch"]
    assert batches and all(np.isfinite(e["mse"]) and np.isfinite(e["bce"]) for e in batches)
    assert all(np.isfinite(h["train_loss"]) for h in res["history"])


# ---------------------------------------------------------------------------------------------------------------------
# Leviers contre le surapprentissage : décroissance du taux, moyenne mobile des poids, décalage par fenêtre
def test_taux_cosinus_et_constant():
    from cmapss.train import _lr_at
    c = TrainConfig(lr=0.01, sched="cosine")
    assert _lr_at(c, 0, 100) == pytest.approx(0.01)
    assert _lr_at(c, 50, 100) == pytest.approx(0.01 * (0.01 + 0.99 * 0.5))
    assert _lr_at(c, 100, 100) == pytest.approx(0.01 * 0.01)                 # descend jusqu'à 1 % du taux
    assert _lr_at(c, 500, 100) == pytest.approx(0.01 * 0.01)                 # puis reste bas
    assert _lr_at(TrainConfig(lr=0.01), 77, 100) == 0.01                     # sans planning : constant


def test_ema_suit_les_poids_avec_la_decroissance_attendue():
    from cmapss.train import _Ema
    model = CnnGru(ModelConfig(n_features=4))
    ema = _Ema(model, 0.99)
    init = [p.detach().clone() for p in ema.model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    assert all(torch.equal(a, b) for a, b in zip(ema.model.parameters(), init))   # indépendante tant qu'on ne la met pas à jour
    ema.update()
    d = min(0.99, 2 / 11)                                                    # début accéléré : (1+t)/(10+t) avec t = 1
    for a, b in zip(ema.model.parameters(), init):
        assert torch.allclose(a, b + (1 - d), atol=1e-6)


def test_decalage_constant_sur_toute_la_fenetre():
    from cmapss.train import _perturb
    x = torch.zeros(8, 30, 4)
    out = _perturb(x, TrainConfig(bias_noise=0.5))
    assert torch.allclose(out.std(dim=1), torch.zeros(8, 4), atol=1e-6)       # constant dans le temps
    assert out[:, 0, :].std() > 0.1                                           # mais différent d'une fenêtre et d'un canal à l'autre
    assert torch.equal(_perturb(x, TrainConfig()), x)                         # rien si désactivé


def test_entrainement_avec_cosinus_ema_et_decalage_cpu():
    cfg = TrainConfig(max_epochs=6, patience=99, batch_size=64, seed=2, sched="cosine", sched_epochs=6, ema=0.99, bias_noise=0.2)
    res, model = train_run(_run_data(False), cfg)
    lg = [h["train_loss"] for h in res["history"]]
    assert all(np.isfinite(lg)) and lg[-1] < lg[0]
    assert np.isfinite(res["val"]["rmse"])
    assert res["val"]["rmse"] == pytest.approx(res["history"][res["best_epoch"] - 1]["rmse"], abs=1e-3)   # le modèle renvoyé est bien le meilleur modèle moyenné


@gpu
def test_graphe_avec_cosinus_ema_et_decalage():
    cfg = TrainConfig(max_epochs=6, patience=99, batch_size=64, seed=2, sched="cosine", sched_epochs=6, ema=0.99, bias_noise=0.2,
                      input_noise=0.05, dropout=0.1, weight_decay=0.01)
    res, _ = train_run(_run_data(False), cfg, device="cuda", graph=True)
    lg = [h["train_loss"] for h in res["history"]]
    assert all(np.isfinite(lg)) and lg[-1] < lg[0] and np.isfinite(res["val"]["rmse"])


def test_epoques_imposees_suivent_le_meme_taux_cosinus_que_la_validation():
    """L'entraînement final (époques imposées) doit refaire exactement le début de l'entraînement validé : le cosinus
    s'étale sur max_epochs, pas sur le nombre d'époques imposé."""
    cfg = TrainConfig(max_epochs=8, patience=99, batch_size=64, seed=3, sched="cosine")
    valide, _ = train_run(_run_data(False), cfg)
    impose, _ = train_run(_run_data(False), cfg, fixed_epochs=3)
    assert [h["train_loss"] for h in impose["history"]] == pytest.approx([h["train_loss"] for h in valide["history"][:3]])
