"""Tests des leviers de la campagne du 2026-12-02 : historique raccourci, perte pondérée, poids par moteur, variantes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cmapss.data import SENSORS_KEPT
from cmapss.loader import DELTA_FEATURES, add_start_delta
from cmapss.model import ARCHS, ModelConfig, build_model, describe, n_params
from cmapss.train import RunData, TrainConfig, _crop_history, multitask_loss, train_run

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="pas de GPU CUDA")


def test_historique_raccourci_garde_les_derniers_cycles_et_complete_avec_le_premier_garde():
    torch.manual_seed(0)
    x = torch.arange(120.0).view(1, 120, 1).repeat(200, 1, 2)       # la valeur = la position
    out = _crop_history(x, 1.0)
    assert out.shape == x.shape and torch.equal(out[:, -30:], x[:, -30:])
    starts = out[:, 0, 0]
    assert starts.min() >= 0 and starts.max() <= 90 and len(starts.unique()) > 20   # des longueurs variées, jamais < 30
    for row, s in zip(out[:20], starts[:20]):
        s = int(s)
        assert torch.equal(row[:s + 1, 0], torch.full((s + 1,), float(s))) and torch.equal(row[s:, 0], torch.arange(s, 120.0))
    assert torch.equal(_crop_history(x, 0.0), x)


def test_perte_cout_du_retard_huber_et_poids():
    y = torch.zeros(2)
    r = torch.tensor([0.5, -0.5])                                    # une erreur tardive, une précoce
    zero, reg = torch.zeros(2), torch.zeros(2)
    base = float(multitask_loss(r, y, zero, reg, 0.0)[1])
    assert base == pytest.approx(0.25)
    assert float(multitask_loss(r, y, zero, reg, 0.0, late_weight=3.0)[1]) == pytest.approx(0.25)     # symétrique ici
    tard = float(multitask_loss(torch.tensor([0.5, 0.5]), y, zero, reg, 0.0, late_weight=3.0)[1])
    tot = float(multitask_loss(torch.tensor([-0.5, -0.5]), y, zero, reg, 0.0, late_weight=3.0)[1])
    assert tard == pytest.approx(3 * tot)
    assert float(multitask_loss(r, y, zero, reg, 0.0, huber=1.0)[1]) == pytest.approx(0.25)           # sous le seuil
    assert float(multitask_loss(r, y, zero, reg, 0.0, huber=0.1)[1]) == pytest.approx(0.1 * (1.0 - 0.1))
    assert float(multitask_loss(r, y, zero, reg, 0.0, weight=torch.tensor([2.0, 0.0]))[1]) == pytest.approx(0.25)


def test_ecart_au_depart_sans_regard_vers_l_avenir():
    n = 6
    df = pd.DataFrame({"engine_id": ["a"] * n + ["b"] * n, "cycle": list(range(1, n + 1)) * 2})
    for s in SENSORS_KEPT:
        df[s] = np.r_[np.arange(n, dtype=float), 100 + np.arange(n, dtype=float)]
    out = add_start_delta(df.sample(frac=1, random_state=0).sort_index(), n0=3)
    a = out[out.engine_id == "a"].sort_values("cycle")[DELTA_FEATURES[0]].to_numpy()
    assert np.allclose(a, [0.0, 0.5, 1.0, 2.0, 3.0, 4.0])           # base : moyenne des cycles connus, puis des 3 premiers
    b = out[out.engine_id == "b"].sort_values("cycle")[DELTA_FEATURES[0]].to_numpy()
    assert np.allclose(a, b)                                          # le niveau propre au moteur disparaît
    court = add_start_delta(df[df.cycle <= 4], n0=3)
    assert np.allclose(court[court.engine_id == "a"][DELTA_FEATURES[0]], a[:4])


@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_chaque_architecture_donne_les_deux_sorties(arch):
    m = build_model(ModelConfig(n_features=5, channels=(8, 16), hidden=16, window=40, arch=arch))
    r, l = m(torch.randn(3, 40, 5))
    assert r.shape == (3,) and l.shape == (3,)
    assert sum(c["params"] for c in describe(m)) == n_params(m) - (m.pos.numel() if arch == "transformer" else 0)


def _data(n=640, nf=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 40, nf)).astype(np.float32)
    rul = np.clip(75 + 40 * X[:, -1, 0], 0, 150).astype(np.float32)
    reg = (X[:, :, 1].mean(1) > 0).astype(np.int64)
    eng = np.array([f"e{i}" for i in rng.integers(0, 20, n)], dtype=object)
    return X, rul, reg, eng


def _run_data():
    X, rul, reg, eng = _data()
    Xv, rv, gv, ev = _data(200, seed=1)
    return RunData(X_tr=X, rul_tr=rul, reg_tr=reg, X_va=Xv, rul_va=rv, reg_va=gv, sub_va=np.array(["FD001"] * len(Xv)),
                   eng_tr=eng, eng_va=ev)


def test_arret_sur_la_mesure_facon_test():
    cfg = TrainConfig(max_epochs=4, patience=99, batch_size=64, engine_alpha=1.0, hist_crop=0.5, stop_on="rmse_moteur")
    res, _ = train_run(_run_data(), cfg)
    suite = [h["rmse_moteur"] for h in res["history"]]
    assert res["best_epoch"] == int(np.argmin(suite)) + 1
    assert res["val"]["rmse_moteur"] == pytest.approx(min(suite), abs=1e-3)
    assert {"bias_moteur", "score_moteur"} <= set(res["val"])


def test_poids_par_moteur_sans_identifiants_refuse():
    d = _run_data()
    d.eng_tr = None
    with pytest.raises(ValueError):
        train_run(d, TrainConfig(max_epochs=1, engine_alpha=1.0))


@gpu
@pytest.mark.parametrize("arch", sorted(ARCHS))
def test_graphe_avec_les_leviers_et_chaque_architecture(arch):
    cfg = TrainConfig(max_epochs=4, patience=99, batch_size=64, hist_crop=0.5, engine_alpha=1.0, late_weight=1.5, huber=0.2,
                      arch=arch, channels=(8, 16), hidden=16, dropout=0.1, lr=3e-3, ema=0.99)
    res, _ = train_run(_run_data(), cfg, device="cuda", graph=True)
    lg = [h["train_loss"] for h in res["history"]]
    assert all(np.isfinite(lg)) and lg[-1] < lg[0] and np.isfinite(res["val"]["rmse_moteur"])
