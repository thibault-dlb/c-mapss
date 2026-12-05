r"""Troisième campagne : la note de gravité (cmapss/gravite.py, règle dans docs/amelioration3.md).

    .\.venv\Scripts\python.exe scripts\campaign3.py declare            # écrit les réglages des premiers essais
    .\.venv\Scripts\python.exe scripts\campaign3.py report --split A   # essais de la campagne et mélanges, notes A et B

Les entraînements eux-mêmes passent par `campaign2.py run` (même banc, même rangement des prédictions).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import campaign2 as c2
import select2
from cmapss import gravite as g

OFFICIAL = "campagne 2 : mélange de 8 modèles"


# Premier essai : des modèles du mélange officiel, réentraînés avec la gravité comme faute, pour chacune des deux notes
SOFT = {"grav_h": 40.0, "grav_c": 20.0}
PARENTS = {
    "wnet": ("xwnet_1760a817", {}), "wnet_mix": ("xwnet_1760a817", {"grav_mix": 1.0}), "wnet_doux": ("xwnet_1760a817", SOFT),
    "seq": ("xseq_e60a6ab4", {}), "attn": ("xattn_da200cd8", {}), "mlp": ("xmlp_b613d0ac", {}),
    "xgb": ("xxgb_dda70ddf", {}), "xgb_fin": ("xxgb_dda70ddf", {"min_child_weight": 50}),
}
SCREEN = {f"g{v.lower()}_{n}": (parent, {**extra, **({"grav_floor": f} if f else {})})
          for v, f in g.NOTES.items() for n, (parent, extra) in PARENTS.items()}


def declare():
    """Écrit les réglages des essais de la campagne là où le banc d'essai les lit."""
    base, out = c2.experiments(), {}
    for name, (parent, extra) in SCREEN.items():
        spec = json.loads(json.dumps(base[parent]))
        if spec["kind"] == "tab":
            spec["params"].update(loss="grav", **extra)
        else:
            spec.update(loss="grav", **extra)
        out[name] = spec
    f = c2.OUT / "exps" / "campaign3.json"
    f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(out)} essais écrits dans {f}")


# Courbe d'apprentissage : les meilleurs réglages, avec une partie seulement des moteurs d'entraînement
CURVE = {"xgb": "xxgbga_06e420f1", "mlp": "xmlpga_66095725", "wnet": "xwnetga_2cdff934", "seq": "ga_seq"}
FRACTIONS = (0.125, 0.25, 0.5, 0.75)


def curve_specs():
    """Le nombre de pas d'apprentissage est gardé : moins de moteurs, donc plus de passages."""
    base, out = c2.experiments(), {}
    for key, name in CURVE.items():
        for f in FRACTIONS:
            spec = json.loads(json.dumps(base[name]))
            spec["fraction"] = f
            if spec["kind"] == "wnet":
                horizon = spec.get("horizon", 0) or spec["epochs"]
                spec.update(epochs=round(spec["epochs"] / f), horizon=round(horizon / f))
            elif spec["kind"] == "seq":
                spec["epochs"] = round(spec.get("epochs", 60) / f)
            elif spec["learner"] == "mlp":
                spec["params"]["epochs"] = round(spec["params"].get("epochs", 20) / f)
            out[f"c_{key}_{round(1000 * f)}"] = spec
    return out


def curve_report(split="A"):
    """La note recalée selon le nombre de moteurs appris, et la loi a + b·n^(-c) ajustée (a : avec une infinité de moteurs)."""
    from scipy.optimize import curve_fit
    from cmapss.traj import folds_of
    per_fold = len(folds_of(split)) * 4 / 5
    for version, floor in g.NOTES.items():
        print(f"\nCourbe d'apprentissage, note {version} (annonces recalées)")
        print(f"{'modèle':<8}" + "".join(f"{round(f * per_fold):>9}" for f in (*FRACTIONS, 1.0)) + "   moteurs appris")
        table = []
        for key, name in CURVE.items():
            names = [f"c_{key}_{round(1000 * f)}" for f in FRACTIONS] + [name]
            preds = [c2.oof(n, split) for n in names]
            if any(v is None for v in preds):
                print(f"{key:<8} incomplet")
                continue
            notes = [g.measure(g.recalibrate(v, split, floor), split, floor=floor)["note"] for v in preds]
            table.append(notes)
            print(f"{key:<8}" + "".join(f"{x:>9.2f}" for x in notes))
        n = np.array([f * per_fold for f in (*FRACTIONS, 1.0)])
        mean = np.mean(table, axis=0)
        print(f"{'moyenne':<8}" + "".join(f"{x:>9.2f}" for x in mean))
        law = lambda x, a, b, c: a + b * x ** (-c)
        (a, b, c), cov = curve_fit(law, n, mean, p0=(mean[-1] * 0.8, 50.0, 0.5), bounds=([0, 0, 0.1], [mean[-1], 1e4, 2.0]))
        print(f"loi ajustée : note = {a:.2f} + {b:.1f} × n^(-{c:.2f}) ; avec 2 fois plus de moteurs : {law(2 * n[-1], a, b, c):.2f} ; "
              f"10 fois plus : {law(10 * n[-1], a, b, c):.2f} ; infinité : {a:.2f} (écart-type {np.sqrt(cov[0, 0]):.2f})")


def official(split):
    weights = json.loads((ROOT / "docs" / "campagne2_liste_test.json").read_text(encoding="utf-8"))[OFFICIAL]
    parts = {n: c2.oof(n, split) for n in weights}
    return None if any(v is None for v in parts.values()) else c2.blend(weights, parts.get)


def line(label, pred, split, ref=None, floor=0.0):
    m = g.measure(pred, split, floor=floor)
    r = g.recalibrate(pred, split, floor)
    mr = g.measure(r, split, floor=floor)
    text = (f"{label:<40}{m['note']:>7.2f}{mr['note']:>8.2f} |{mr['mae5']:>7.2f}{100 * mr['missed5']:>7.1f}%{mr['mae6_30']:>7.2f}"
            f"{100 * mr['danger']:>7.1f}%{100 * mr['alarm']:>7.2f}%{m['rmse']:>7.2f}")
    if ref is not None:
        d, lo, hi = g.bootstrap(r, ref, split, floor=floor)
        text += f"  {100 * d:+6.1f} % [{100 * lo:+.1f} ; {100 * hi:+.1f}]"
    print(text, flush=True)
    return r


def header(split, version):
    print(f"\nDécoupage {split}, note {version}")
    print(f"{'modèle':<40}{'note':>7}{'recalé':>8} |{'éc.≤5':>7}{'ratées':>8}{'6-30':>7}{'trop+10':>8}{'fausses':>8}{'RMSE':>7}"
          "  recalé contre l'officiel recalé [IC95]   (colonnes après | : annonces recalées ; RMSE : brut)")


def greedy(split, floor=0.0, rounds=24, names=None):
    """Mélange glouton qui minimise la note parmi les essais complets. Renvoie ({essai: parts}, prédictions)."""
    runs = select2.complete(split)
    names = sorted(n for n in (runs if names is None else names) if not n.startswith("c_"))
    judge = g.Judge(split, floor)
    P = np.stack([judge.take(runs[n][1]) for n in names])
    picks, _ = select2.greedy(judge, P, np.arange(len(names)), rounds)
    weights = {names[j]: picks.count(j) for j in sorted(set(picks), key=picks.count, reverse=True)}
    return weights, c2.blend(weights, lambda n: runs[n][1])


def report(split, versions, only=""):
    runs = select2.complete(split)
    for version in versions:
        floor = g.NOTES[version]
        header(split, version)
        ref = line("modèle officiel (mélange de 8)", official(split), split, floor=floor)
        wanted = [n for n in runs if n.startswith(f"g{version.lower()}_") or (only and n.startswith(only))]
        for n in sorted(wanted, key=lambda n: float(g.fold_notes(runs[n][1], split, floor=floor).mean())):
            line(n, runs[n][1], split, ref, floor)
        weights, mix = greedy(split, floor)
        print("mélange choisi sur la note :", ", ".join(f"{n}×{k}" for n, k in weights.items()))
        line("mélange choisi sur la note", mix, split, ref, floor)


def referee(split, versions, size=12):
    """L'arbitre (cmapss.arbitre) sur les modèles du mélange choisi sur la note, comparé à ce mélange."""
    from cmapss import arbitre
    runs = select2.complete(split)
    for version in versions:
        floor = g.NOTES[version]
        header(split, version)
        ref = line("modèle officiel (mélange de 8)", official(split), split, floor=floor)
        weights, mix = greedy(split, floor)
        line("mélange choisi sur la note", mix, split, ref, floor)
        names = list(weights)[:size]
        line(f"arbitre sur {len(names)} modèles", arbitre.cross([runs[n][1] for n in names], split, floor), split, ref, floor)


# ---------------------------------------------------------------------------------------------------------------------
# Fin de campagne : choix, confirmation, puis lecture unique du test
LIST, MODELS = ROOT / "docs" / "campagne3_liste.json", ROOT / "docs" / "campagne3_modeles.json"


def keep(split="A", drop=()):
    """Fige le mélange choisi sur la note A (`drop` : essais écartés, trop coûteux pour ce qu'ils apportent)."""
    runs = select2.complete(split)
    names = [n for n in runs if n not in drop]
    weights, mix = greedy(split, 0.0, names=names)
    specs = {n: c2.experiments()[n] for n in weights if n not in c2.EXPS}
    MODELS.write_text(json.dumps(specs, indent=1) + "\n", encoding="utf-8", newline="\n")
    entries = {"fin de vie : mélange recalé": weights}
    LIST.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    header(split, "A")
    ref = line("modèle officiel (mélange de 8)", official(split), split)
    line("mélange retenu", mix, split, ref)
    print(json.dumps(weights))


def confirm(splits=("A", "B", "C")):
    """Le mélange retenu, recalé, contre le modèle officiel brut et recalé, sur chaque découpage."""
    weights = next(iter(json.loads(LIST.read_text(encoding="utf-8")).values()))
    for split in splits:
        parts = {n: c2.oof(n, split) for n in weights}
        missing = [n for n, v in parts.items() if v is None]
        if missing:
            print(split, "incomplet :", missing)
            continue
        header(split, "A")
        raw = official(split)
        new = g.recalibrate(c2.blend(weights, parts.get), split)
        for label, p in (("officiel, brut", raw), ("officiel, recalé", g.recalibrate(raw, split)), ("mélange retenu, recalé", new)):
            m = g.measure(p, split)
            text = (f"{label:<26} note {m['note']:6.2f} | écart ≤5 {m['mae5']:.2f}, 6-30 {m['mae6_30']:.2f} | urgences ratées "
                    f"{100 * m['missed5']:.1f}% | trop+10 {100 * m['danger']:.2f}% | fausses {100 * m['alarm']:.2f}% | RMSE {m['rmse']:.2f}")
            if label != "officiel, brut":
                for other, ref in (("brut", raw),) + ((("recalé", g.recalibrate(raw, split)),) if "retenu" in label else ()):
                    d, lo, hi = g.bootstrap(p, ref, split)
                    text += f" | contre officiel {other} {100 * d:+.1f} % [{100 * lo:+.1f} ; {100 * hi:+.1f}]"
            print(text, flush=True)


def final_map(weights, split="A"):
    """La fonction de recalage apprise sur toutes les prédictions de validation d'un mélange."""
    from cmapss.traj import reference, row_weights
    tab = reference()
    mask = g.cycles(tab)
    p = c2.blend(weights, {n: c2.oof(n, split) for n in weights}.get)
    return g.fit_map(p[mask], tab.rul[mask].astype(float), row_weights(tab, mask))


def test_measures(pred, true):
    """Mesures d'une annonce par moteur (le test ne descend pas sous 6 vols restants)."""
    pred, true = np.maximum(np.asarray(pred, float), 0.0), np.asarray(true, float)
    d = np.abs(pred - true)
    out = {"note": g.note(g.gravity(pred, true)), "rmse": float(np.sqrt(np.mean(d ** 2))), "mae": float(d.mean()),
           "median": float(np.median(d))}
    for label, sel in (("6-30", (true >= 6) & (true <= 30)), ("31-100", (true > 30) & (true <= 100)), (">100", true > 100)):
        out["mae " + label] = float(d[sel].mean()) if sel.any() else None
    near = true <= 30
    out.update(engines30=int(near.sum()), too_high=int((near & (pred > true + 10)).sum()),
               false_alarms=int(((true > 100) & (pred < 30)).sum()))
    for s in (12, 20, 30):                                     # intervenir dès que l'annonce est sous s
        urgent = true <= 12
        out[f"urgent_{s}"] = [int((urgent & (pred <= s)).sum()), int(urgent.sum()), int(((true > 30) & (pred <= s)).sum())]
    return out


def ratio_ci(pred, ref, true, sub, n=5000, seed=0):
    """Note(pred) / note(ref) − 1 et son intervalle à 95 % (moteurs retirés au hasard, jeu par jeu)."""
    a, b = g.gravity(np.maximum(pred, 0), true), g.gravity(np.maximum(ref, 0), true)
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(sub == x), (n, int((sub == x).sum()))) for x in np.unique(sub)], axis=1)
    d = np.sqrt(a[idx].mean(1) / b[idx].mean(1)) - 1.0
    return float(np.sqrt(a.mean() / b.mean()) - 1.0), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def test_report():
    """Lecture du test : une seule fois, sur la liste fermée `docs/campagne3_liste.json`."""
    from cmapss.data import SUBSETS
    from cmapss.traj import table
    entries = json.loads(LIST.read_text(encoding="utf-8"))
    official_w = json.loads((ROOT / "docs" / "campagne2_liste_test.json").read_text(encoding="utf-8"))[OFFICIAL]
    tab = table(None, "test")
    last = tab.start + tab.length - 1
    true, sub = tab.rul[last].astype(float), np.array(SUBSETS)[tab.subset]

    def of(name):
        found = sorted((c2.OUT / "final").glob(f"{name}__s*.npy"))
        if not found:
            sys.exit(f"{name} : pas de prédictions de test (lancer d'abord campaign2.py final)")
        return np.mean([np.load(f)[last] for f in found], axis=0).astype(float)

    raw = c2.blend(official_w, of)
    preds = {"officiel, brut": raw, "officiel, recalé": final_map(official_w)(raw)}
    for label, w in entries.items():
        preds[label] = final_map(w)(c2.blend(w, of))
    result = {"engines": int(len(true)), "models": {}}
    print(f"{'modèle':<30}{'note':>7}{'RMSE':>7}{'moy.':>6}{'méd.':>6}{'6-30':>6}{'31-100':>8}{'>100':>7}{'trop+10':>9}{'fausses':>8}")
    for label, p in preds.items():
        m = test_measures(p, true)
        if label != "officiel, brut":
            m["contre officiel brut"] = ratio_ci(p, raw, true, sub)
            m["contre officiel recalé"] = ratio_ci(p, preds["officiel, recalé"], true, sub)
        print(f"{label:<30}{m['note']:>7.2f}{m['rmse']:>7.2f}{m['mae']:>6.1f}{m['median']:>6.1f}{m['mae 6-30']:>6.2f}{m['mae 31-100']:>8.2f}"
              f"{m['mae >100']:>7.1f}{m['too_high']:>5}/{m['engines30']:<3}{m['false_alarms']:>8}")
        for key in ("contre officiel brut", "contre officiel recalé"):
            if key in m and not (key.endswith("recalé") and label.endswith("recalé") and label.startswith("officiel")):
                d, lo, hi = m[key]
                print(f"{'':<30}note {key} : {100 * d:+.1f} % [{100 * lo:+.1f} ; {100 * hi:+.1f}]")
        for s in (12, 20, 30):
            hit, urgent, early = m[f"urgent_{s}"]
            print(f"{'':<30}intervenir à {s} annoncés : {hit}/{urgent} moteurs à 12 vols ou moins repérés, {early} déclenchés avec plus de 30 vols")
        result["models"][label] = m
    (ROOT / "docs" / "campagne3_resultat_test.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------
# Les chiffres du rapport : calculés à partir des prédictions de validation, écrits dans docs/ pour reports/
NUMBERS = ROOT / "docs" / "campagne3_chiffres.json"
BANDS = ((0, 5), (6, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, 195))
STEPS = tuple(range(5, 21))                                     # intervenir dès que l'annonce est ≤ S
FAMILIES = {"fenêtre": "xwnetga_2cdff934", "toute la vie": "ga_seq", "XGBoost": "xxgbga_06e420f1",
            "perceptron": "xmlpga_66095725", "attention": "ga_attn"}


def decisions(pred, split):
    """Écart selon les vols restants, urgences ratées et déclenchements trop tôt selon le seuil d'intervention."""
    from cmapss.traj import reference, row_weights
    tab = reference()
    mask = g.cycles(tab)
    w, r, p = row_weights(tab, mask), tab.rul[mask], np.maximum(np.asarray(pred, float)[mask], 0.0)
    share = lambda hit, among: float(w[among & hit].sum() / w[among].sum())
    out = {"bands": [float(np.average(np.abs(p - r)[(r >= lo) & (r <= hi)], weights=w[(r >= lo) & (r <= hi)])) for lo, hi in BANDS],
           "missed": [share(p > s + 0.5, r <= 5) for s in STEPS], "early": [share(p <= s + 0.5, r > 20) for s in STEPS]}
    out["said"] = {str(x): [float(v) for v in np.quantile(p[r == x], (0.1, 0.5, 0.9))] for x in (0, 3, 5, 8, 12, 20, 50)}
    return out


def limits(split="A"):
    """Jusqu'où peut-on aller : courbe d'apprentissage et ressemblance des erreurs entre familles de modèles."""
    from scipy.optimize import curve_fit
    from cmapss.traj import folds_of, reference, row_weights
    per_fold = len(folds_of(split)) * 4 / 5
    n = np.array([f * per_fold for f in (*FRACTIONS, 1.0)])
    families = {}
    for key, name in CURVE.items():
        preds = [c2.oof(x, split) for x in [f"c_{key}_{round(1000 * f)}" for f in FRACTIONS] + [name]]
        families[key] = [g.measure(g.recalibrate(v, split), split)["note"] for v in preds]
    mean = np.mean(list(families.values()), axis=0)
    law = lambda x, a, b, c: a + b * x ** (-c)
    full, _ = curve_fit(law, n, mean, p0=(mean[-1] * 0.8, 50.0, 0.5), bounds=([0, 0, 0.1], [mean[-1], 1e4, 2.0]))
    shapes = {"ajustée": [float(x) for x in full]}
    for c in (0.5, 0.75, 1.0):                                 # exposant imposé, sans le point à 71 moteurs
        (a, b), _ = curve_fit(lambda x, a, b: a + b * x ** (-c), n[1:], mean[1:])
        shapes[str(c)] = [float(a), float(b), c]
    tab = reference()
    mask = g.cycles(tab)
    w, r = row_weights(tab, mask), tab.rul[mask]
    preds = {k: np.maximum(g.recalibrate(c2.oof(v, split), split)[mask], 0) for k, v in FAMILIES.items()}
    errors = np.stack([(p - r) / (r + g.C) for p in preds.values()])
    corr = []
    for lo, hi in ((0, 30), (31, 195)):
        m = np.corrcoef(errors[:, (r >= lo) & (r <= hi)])
        corr.append(float(m[np.triu_indices(len(m), 1)].mean()))
    s = r <= 5
    miss = np.stack([p[s] > 5.5 for p in preds.values()])
    ws = w[s] / w[s].sum()
    return {"engines": [float(x) for x in n], "families": families, "mean": [float(x) for x in mean], "shapes": shapes,
            "correlation": {"0-30": corr[0], "31-195": corr[1]},
            "missed": {k: float((ws * m).sum()) for k, m in zip(FAMILIES, miss)},
            "missed_all": float((ws * miss.all(0)).sum()), "missed_any": float((ws * miss.any(0)).sum())}


def numbers():
    weights = next(iter(json.loads(LIST.read_text(encoding="utf-8")).values()))
    out = {"bands": [f"{lo}-{hi}" for lo, hi in BANDS], "steps": list(STEPS), "splits": {}}
    for split in ("A", "B", "C"):
        parts = {n: c2.oof(n, split) for n in weights}
        if any(v is None for v in parts.values()):
            print(split, "incomplet")
            continue
        raw = official(split)
        preds = {"officiel, brut": raw, "officiel, recalé": g.recalibrate(raw, split),
                 "fin de vie": g.recalibrate(c2.blend(weights, parts.get), split)}
        out["splits"][split] = {k: {**g.measure(p, split), **decisions(p, split)} for k, p in preds.items()}
        for k in ("officiel, recalé", "fin de vie"):
            out["splits"][split][k]["ratio_raw"] = g.bootstrap(preds[k], raw, split)
        out["splits"][split]["fin de vie"]["ratio"] = g.bootstrap(preds["fin de vie"], preds["officiel, recalé"], split)
    out["limits"] = limits("A")
    NUMBERS.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("écrit :", NUMBERS.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["report", "declare", "arbitre", "courbe", "retenir", "confirmer", "test", "chiffres"])
    ap.add_argument("--drop", default="", help="retenir : essais écartés du mélange")
    ap.add_argument("--notes", default="A,B")
    ap.add_argument("--only", default="", help="préfixe d'essais à montrer en plus de ceux de la campagne")
    ap.add_argument("--split", default="A")
    a = ap.parse_args()
    if a.action == "declare":
        declare()
    elif a.action == "courbe":
        f = c2.OUT / "exps" / "campaign3_curve.json"
        f.write_text(json.dumps(curve_specs(), indent=1), encoding="utf-8")
        todo = list(curve_specs())
        c2.run(todo, [a.split], range(5), [0], "cuda")
        curve_report(a.split)
    elif a.action == "retenir":
        keep(a.split, tuple(x for x in a.drop.split(",") if x))
    elif a.action == "confirmer":
        confirm()
    elif a.action == "test":
        test_report()
    elif a.action == "chiffres":
        numbers()
    elif a.action == "arbitre":
        referee(a.split, a.notes.split(","))
    else:
        report(a.split, a.notes.split(","), a.only)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
