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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["report", "declare", "arbitre", "courbe"])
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
    elif a.action == "arbitre":
        referee(a.split, a.notes.split(","))
    else:
        report(a.split, a.notes.split(","), a.only)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
