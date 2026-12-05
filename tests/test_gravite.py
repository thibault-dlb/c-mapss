import numpy as np

from cmapss import gravite as g


def grave(real, said):
    return float(g.gravity(np.array(said, float), np.array(real, float)))


def test_les_exemples_de_la_demande_sortent_dans_l_ordre():
    assert grave(3, 5) > grave(5, 3) > grave(200, 150) > 0
    assert grave(3, 5) > 40 * grave(200, 150)
    assert grave(200, 10) > grave(3, 5)                # la fausse alerte n'est pas gratuite
    assert grave(5, 50) > grave(200, 10)               # la panne manquée reste le pire
    assert grave(7, 7) == 0 and grave(2, -4) == grave(2, 0)


def test_la_gravite_ne_baisse_jamais_quand_on_s_eloigne_de_la_verite():
    said = np.linspace(0, 250, 1001)
    for real in (0.0, 3.0, 30.0, 150.0):
        v = g.gravity(said, real)
        assert np.all(np.diff(v[said <= real]) <= 1e-12) and np.all(np.diff(v[said >= real]) >= -1e-12)


def test_le_recalage_est_croissant_et_baisse_la_gravite():
    rng = np.random.default_rng(0)
    real = rng.uniform(0, 195, 4000)
    said = real + rng.normal(0, 15, 4000)
    w = np.ones(4000)
    f = g.fit_map(said, real, w, bins=40)
    out = f(np.linspace(0, 200, 400))
    assert np.all(np.diff(out) >= -1e-9)
    assert g.gravity(f(said), real).mean() < 0.9 * g.gravity(said, real).mean()
    assert np.mean(f(said)[real < 20]) < np.mean(said[real < 20])      # annonce plus prudemment près de la panne


def test_le_modele_sur_toute_la_vie_accepte_les_deux_fautes():
    from cmapss import seqnet
    from cmapss.traj import AGE_SCALE, COLUMNS, Table

    rng = np.random.default_rng(0)
    length = np.array([45, 60, 52, 48])
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    engine = np.repeat(np.arange(4), length)
    cycle = np.arange(length.sum()) - start[engine] + 1
    values = rng.standard_normal((length.sum(), len(COLUMNS))).astype(np.float32)
    values[:, COLUMNS.index("age")] = cycle / AGE_SCALE
    tab = Table(values=values, columns=list(COLUMNS), engine=engine, engine_id=np.array([f"FD001_{i}" for i in range(4)]),
                start=start, length=length, cycle=cycle, rul=(length[engine] - cycle).astype(np.float32), subset=np.zeros(4, int))
    for loss in ("mse", "grav"):
        cfg = seqnet.SeqConfig(loss=loss, grav_mix=0.5, epochs=1, batch=2, channels=8, hidden=8)
        _, _, predict = seqnet.train(tab, np.arange(4), cfg, device="cpu")
        assert np.isfinite(predict(np.arange(len(tab.rul)))).all()


def test_note_B_en_dessous_de_5_peu_importe():
    f = g.NOTES["B"]
    v = lambda real, said: float(g.gravity(np.array(said, float), np.array(real, float), f))
    assert v(3, 5) == v(5, 2) == v(0, 0) == v(1, 4) == 0
    assert v(3, 12) > 0 and v(200, 3) == v(200, 5) > v(8, 3) > 0
    assert v(8, 3) == v(8, 5)
    assert v(3, 12) == float(g.gravity(12.0, 5.0))                 # comme « 5 réels, 12 annoncés » en A


def test_faute_d_entrainement_coherente_avec_la_note():
    import torch
    rng = np.random.default_rng(1)
    real, said = rng.uniform(0, 170, 500), rng.uniform(0, 170, 500)
    for floor in (0.0, 5.0):
        t = g.torch_gravity(torch.from_numpy(said), torch.from_numpy(real), floor=floor).numpy()
        note = g.gravity(said, real, floor)
        under = (said < floor) & (real > floor)        # voulu : à l'entraînement, annoncer encore plus bas coûte plus
        assert np.allclose(t[~under], note[~under], atol=1e-9) and np.all(t[under] >= note[under] - 1e-12)
    low = torch.tensor([1.0, 1.0], requires_grad=True)             # annonces sous le plancher
    g.torch_gravity(low, torch.tensor([3.0, 40.0]), floor=5.0).sum().backward()
    assert low.grad[0] == 0 and low.grad[1] < 0                    # rien à apprendre / il faut annoncer plus
    grad, hess = g.xgb_objective(np.array([3.0, 40.0]), floor=5.0)(np.array([3.0, 40.0]), np.array([1.0, 1.0]))
    assert grad[0] == 0 and grad[1] < 0 and np.all(hess > 0)


def test_les_recherches_guidees_par_la_note():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import campaign2
    import search2

    rng = np.random.default_rng(0)
    base = campaign2.experiments()["t_mlp_all"]
    for family, metric in (("wnet", "A"), ("attn", "B"), ("mlp", "A"), ("xgb", "B")):
        space = search2.grave_space(family, metric)
        assert any(k.endswith("grav_floor") for k in space) and (family != "xgb" or "params.grav_mix" not in space)
    child = search2.mutate(base, search2.grave_space("mlp", "B"), rng, 3)
    plain = search2.clone(base)
    plain["params"].update(loss="mse", grav_h=30.0)                     # sans effet : même réglage
    assert search2.canonical(plain) == search2.canonical(base)
    plain["params"]["loss"] = "grav"
    assert search2.canonical(plain) != search2.canonical(base) and child["kind"] == "tab"


def test_l_arbitre_corrige_une_moyenne_trop_haute():
    from cmapss import arbitre
    rng = np.random.default_rng(0)
    rul = rng.uniform(0, 160, 6000).astype(np.float32)
    preds = [rul * 1.3 + 8 + rng.normal(0, 5, 6000), rul * 1.3 + 8 + rng.normal(0, 5, 6000)]

    class T:
        start, engine, cycle = np.array([0]), np.zeros(6000, int), np.arange(1, 6001) % 200 + 30

    X, base = arbitre.features(T, preds)
    f = arbitre.fit(X, base, rul, np.ones(6000), np.arange(6000), epochs=15, batch=512)
    out = f(X, base)
    assert g.gravity(out, rul).mean() < 0.3 * g.gravity(base, rul).mean() and out.min() >= 0


def test_objectif_xgboost_avec_poids_par_ligne():
    from cmapss.tab import fit_predict
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 3)).astype(np.float32)
    y = np.clip(60 + 30 * X[:, 0], 0, None).astype(np.float32)
    w = rng.uniform(0.2, 2.0, 400).astype(np.float32)
    params = {"n_estimators": 20, "max_depth": 3, "loss": "grav", "grav_floor": 5.0}
    pred, _, _ = fit_predict(X, y, X[:50], "xgb", params, weight=w, device="cpu")
    assert np.isfinite(pred).all() and params["loss"] == "grav"


def test_lecture_du_test_note_A_sur_des_donnees_fabriquees(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import campaign2
    import campaign3
    from cmapss import traj

    rng = np.random.default_rng(3)
    length = rng.integers(40, 80, 80)
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    engine = np.repeat(np.arange(80), length)
    cycle = np.arange(length.sum()) - start[engine] + 1
    rul = (length[engine] - cycle + np.repeat(rng.integers(6, 150, 80), length)).astype(np.float32)
    tab = traj.Table(values=np.zeros((len(rul), 1), np.float32), columns=["x"], engine=engine, engine_id=np.arange(80).astype(str),
                     start=start, length=length, cycle=cycle, rul=rul, subset=np.arange(80) % 4)
    (tmp_path / "docs").mkdir()
    (tmp_path / "final").mkdir()
    (tmp_path / "docs" / "campagne2_liste_test.json").write_text(json.dumps({campaign3.OFFICIAL: {"vieux": 1}}), encoding="utf-8")
    (tmp_path / "docs" / "liste.json").write_text(json.dumps({"mélange recalé": {"neuf": 2, "vieux": 1}}), encoding="utf-8")
    for name, factor in (("vieux", 1.4), ("neuf", 1.05)):
        np.save(tmp_path / "final" / f"{name}__s0.npy", (rul * factor).astype(np.float32))
    monkeypatch.setattr(traj, "table", lambda split, fold: tab)
    monkeypatch.setattr(campaign2, "OUT", tmp_path)
    monkeypatch.setattr(campaign3, "ROOT", tmp_path)
    monkeypatch.setattr(campaign3, "LIST", tmp_path / "docs" / "liste.json")
    monkeypatch.setattr(campaign3, "final_map", lambda weights: lambda p: p * 0.9)
    campaign3.test_report()
    r = json.loads((tmp_path / "docs" / "campagne3_resultat_test.json").read_text(encoding="utf-8"))["models"]
    true = rul[start + length - 1]
    mix = r["mélange recalé"]
    assert np.isclose(mix["note"], g.note(g.gravity(true * (2 * 1.05 + 1.4) / 3 * 0.9, true)), atol=1e-4)
    assert mix["contre officiel brut"][0] < 0 and mix["contre officiel brut"][2] < 0
    assert np.isclose(r["officiel, recalé"]["rmse"], np.sqrt(np.mean((true * 1.26 - true) ** 2)), atol=1e-3)
    assert "intervenir à 12" in capsys.readouterr().out
