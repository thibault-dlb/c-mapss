"""Campagne 2 : les fenêtres retrouvées par indices, les variables en tableau et le modèle séquentiel (données synthétiques)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cmapss.baseline import window_features
from cmapss.seqnet import SeqConfig, SeqNet, _Engines
from cmapss.tab import build
from cmapss.traj import AGE_SCALE, COLUMNS, Table
from cmapss.windows import pad_first
from cmapss.wnet import WNetConfig, _Windows


def synthetic(lengths, seed=0):
    rng = np.random.default_rng(seed)
    n = len(lengths)
    length = np.array(lengths)
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    engine = np.repeat(np.arange(n), length)
    cycle = np.arange(length.sum()) - start[engine] + 1
    values = rng.standard_normal((length.sum(), len(COLUMNS))).astype(np.float32)
    values[:, COLUMNS.index("age")] = cycle / AGE_SCALE
    rul = (length[engine] - cycle).astype(np.float32)
    return Table(values=values, columns=list(COLUMNS), engine=engine, engine_id=np.array([f"FD001_{i}" for i in range(n)]),
                 start=start, length=length, cycle=cycle, rul=rul, subset=np.zeros(n, int))


def test_fenetre_par_indices_egale_a_la_fenetre_recopiee():
    tab = synthetic([50, 200, 31])
    cfg = WNetConfig(inputs="base+delta+age", context=120)
    win = _Windows(tab, cfg, "cpu")
    ends = np.array([0, 29, 49, 50, 60, 249, 250, 280])
    got = win.get(torch.as_tensor(ends)).numpy()
    for k, e in enumerate(ends):
        first = tab.start[tab.engine[e]]
        rows = tab.values[max(first, e - 119):e + 1]
        assert np.array_equal(got[k], pad_first(rows, 120)[0])


def test_etirement_de_facteur_1_ne_change_rien():
    tab = synthetic([60, 90])
    win = _Windows(tab, WNetConfig(inputs="base+delta+age", context=40), "cpu")
    end = torch.as_tensor([10, 59, 70, 149])
    assert torch.allclose(win.get_warped(end, torch.ones(4)), win.get(end), atol=1e-6)


def test_variables_des_n_derniers_cycles_egales_a_la_reference():
    tab = synthetic([45, 150])
    X, offset = build(tab, spans=(10, 120), delta=True)
    names = [c for c in COLUMNS if c != "age"]
    V = tab.values[:, tab.cols(names)]
    for e in (0, 20, 44, 45, 100, 194):
        first = tab.start[tab.engine[e]]
        w = pad_first(V[max(first, e - 119):e + 1], 120)[0][None]
        want = np.concatenate([window_features(w[:, -10:]), window_features(w[:, -120:])], axis=1)[0]
        assert np.allclose(X[e], want, atol=1e-4)
    assert len(offset) == X.shape[1]


def test_variables_sans_regard_vers_l_avenir():
    """Couper un moteur ne change rien aux variables des cycles qui restent."""
    full = synthetic([200])
    cut = synthetic([200])
    keep = 90
    cut = Table(values=full.values[:keep], columns=full.columns, engine=full.engine[:keep], engine_id=full.engine_id,
                start=full.start, length=np.array([keep]), cycle=full.cycle[:keep], rul=full.rul[:keep], subset=full.subset)
    groups = ("age", "full", "ewm", "start")
    a, _ = build(full, spans=(10, 60), groups=groups)
    b, _ = build(cut, spans=(10, 60), groups=groups)
    assert np.allclose(a[:keep], b, atol=1e-4)


def test_modele_sequentiel_causal():
    """La prédiction au cycle t ne dépend pas des cycles suivants."""
    torch.manual_seed(0)
    for body in ("gru", "tcn", "attn"):
        m = SeqNet(5, SeqConfig(body=body, channels=8, hidden=8, blocks=3)).eval()
        x = torch.randn(1, 80, 5)
        with torch.no_grad():
            full, _ = m(x)
            cut, _ = m(x[:, :50])
        assert torch.allclose(full[:, :50], cut, atol=1e-5)


def test_lot_de_moteurs_sans_etirement():
    tab = synthetic([40, 70])
    data = _Engines(tab, SeqConfig(inputs="base+delta+age"), "cpu")
    x, rul, mask = data.batch(torch.as_tensor([0, 1]))
    assert x.shape == (2, 70, 35 + 3) or x.shape[:2] == (2, 70)
    assert np.allclose(x[0, :40].numpy(), tab.values[:40], atol=1e-6)
    assert np.allclose(x[1].numpy(), tab.values[40:], atol=1e-6)
    assert mask[0].sum() == 40 and mask[1].sum() == 70
    assert np.array_equal(rul[0, :40].numpy(), tab.rul[:40]) and np.array_equal(rul[1].numpy(), tab.rul[40:])


def test_recherche_du_perceptron_sans_plafond_ecrit():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import campaign2
    import search2
    base = campaign2.experiments()["t_mlp_all"]
    space = search2.SPACES["mlp"]
    rng = np.random.default_rng(0)
    for _ in range(50):                                       # le départ n'écrit pas « params.cap » : pas de plantage
        child = search2.mutate(base, space, rng, 1)
        assert child["cap"] == child["params"]["cap"]
    same = search2.clone(base)
    same["params"]["width"] = 256                             # valeur par défaut écrite : même réglage
    assert search2.canonical(same) == search2.canonical(base)
    same["params"]["width"] = 128
    assert search2.canonical(same) != search2.canonical(base)


def test_lecture_du_test_sur_des_donnees_fabriquees(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import json

    import campaign2

    tab = synthetic([int(x) for x in np.random.default_rng(1).integers(40, 90, 80)])
    tab.subset = np.arange(80) % 4
    last = tab.start + tab.length - 1
    tab.rul = tab.rul + np.repeat(np.random.default_rng(2).integers(6, 140, 80), tab.length).astype(np.float32)
    true = tab.rul[last].astype(float)
    (tmp_path / "final").mkdir()
    for name, off in (("a", 10.0), ("b", -10.0)):
        for sd in (0, 1):                                      # deux graines, symétriques autour de l'erreur voulue
            np.save(tmp_path / "final" / f"{name}__s{sd}.npy", (tab.rul + off + (1 if sd else -1)).astype(np.float32))
    liste = tmp_path / "liste.json"
    liste.write_text(json.dumps({"mélange": {"a": 3, "b": 1}, "seul": {"a": 1}}), encoding="utf-8")
    monkeypatch.setattr(campaign2, "OUT", tmp_path)
    monkeypatch.setattr(campaign2, "table", lambda split, fold: tab)
    monkeypatch.setattr(campaign2, "old_final", lambda engine_id, t: t + 8.0)
    campaign2.test_report(str(liste))
    r = json.loads((tmp_path / "final" / "test_report.json").read_text(encoding="utf-8"))
    assert r["engines"] == 80 and r["seeds"] == {"a": 2, "b": 2}
    mix, alone = r["A"]["mélange"], r["A"]["seul"]
    assert np.isclose(mix["total"], 5.0, atol=1e-4) and np.isclose(alone["total"], 10.0, atol=1e-4)
    assert np.allclose(mix["diff"], -3.0, atol=1e-4) and np.allclose(alone["diff"], 2.0, atol=1e-4)
    assert mix["mae"] == mix["median"] and mix["late"] == 1.0
    assert sum(n for n, _ in mix["by_rul"].values()) == 80 and mix["urgent"] == int((true < 30).sum())
    assert "écart avec l'ancien" in capsys.readouterr().out


def test_melange_ecrit_en_texte():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import campaign2

    assert campaign2.parts("a") == [(1.0, "a")]
    assert campaign2.parts("a+b") == [(1.0, "a"), (1.0, "b")]
    assert campaign2.parts("0.7*a+0.3*b") == [(0.7, "a"), (0.3, "b")]
    assert campaign2.blend({"x": 3, "y": 1}, {"x": 4.0, "y": 0.0}.get) == 3.0
