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
    names = sorted(runs if names is None else names)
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
    ap.add_argument("action", choices=["report", "declare", "arbitre"])
    ap.add_argument("--notes", default="A,B")
    ap.add_argument("--only", default="", help="préfixe d'essais à montrer en plus de ceux de la campagne")
    ap.add_argument("--split", default="A")
    a = ap.parse_args()
    if a.action == "declare":
        declare()
    elif a.action == "arbitre":
        referee(a.split, a.notes.split(","))
    else:
        report(a.split, a.notes.split(","), a.only)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
