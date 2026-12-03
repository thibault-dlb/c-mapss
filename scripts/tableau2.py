r"""Fige ce que le tableau de bord montre de la deuxième campagne, dans docs/campagne2_tableau.json.

    .\.venv\Scripts\python.exe scripts\tableau2.py

Lit les prédictions de validation (data/processed/campaign2), le résultat du test déjà archivé
(docs/campagne2_resultat_test.json) et la référence de la première campagne. Rien n'est entraîné ni réévalué.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import dashboard
import select2
from campaign2 import OUT, blend, oof
from cmapss.traj import N_FOLDS, score

DOCS = ROOT / "docs"
FAMILIES = {"xwnet_": "Net, 120 flights + age", "xseq_": "Net, whole life", "xattn_": "Attention, whole life",
            "xmlp_": "Small net on summaries", "xxgb_": "XGBoost on summaries"}


def main():
    test = json.loads((DOCS / "campagne2_resultat_test.json").read_text(encoding="utf-8"))["A"]
    liste = json.loads((DOCS / "campagne2_liste_test.json").read_text(encoding="utf-8"))
    label, weights = next(iter(liste.items()))
    runs = select2.complete("A")
    mix = score(blend(weights, {n: oof(n, "A") for n in weights}.get), "A")["rmse"]
    old = score(oof("w_delta+t_gb1", "A"), "A")["rmse"]
    first = dashboard.build()                                     # la première campagne (référence d'origine)
    base_val = first["baselineValidation"]

    def row(i, short, error, long=None):
        return {"id": i, "label": short, "long": long or short, "error": float(error)}

    top = [row("mix", "Team of 8 (final)", mix, "weighted average of 8 models")]
    for prefix, name in FAMILIES.items():
        best = min((n for n in runs if n.startswith(prefix)), key=lambda n: runs[n][0])
        top.append(row(best, name, runs[best][0], best))
    top += [row("ref", "Previous final", old), row("baseline", "Baseline", base_val)]

    done = []
    for n, (rmse, _) in runs.items():
        files = list((OUT / "pred" / "A").glob(f"{n}__f*__s0.npy"))
        if len(files) >= N_FOLDS:
            done.append((sorted(f.stat().st_mtime for f in files)[N_FOLDS - 1], rmse, n))
    history, best = [], old
    for t, rmse, n in sorted(done):
        if rmse < best - 1e-9:
            best = rmse
            history.append({"t": t, "error": rmse, "label": n})
    history.append({"t": max(t for t, _, _ in done) + 60, "error": mix, "label": "team of 8"})

    new, prev = test[label], test["ancien modèle final (campagne 1)"]
    bins = list(new["by_rul"])
    base_life = first["life"]["series"][0]["values"]
    life = {"source": "final test, 707 engines", "bins": bins, "series": [
        {"label": "Original baseline", "kind": "baseline", "values": base_life},
        {"label": "Previous final model", "kind": "other", "values": [prev["by_rul"][b][1] for b in bins]},
        {"label": "Final model", "kind": "best", "values": [new["by_rul"][b][1] for b in bins]}]}
    base_test = first["tiles"]["baseline"]["error"]
    trainings = first["runs"] + sum(1 for _ in (OUT / "pred").glob("*/*.npy")) + sum(1 for _ in (OUT / "final").glob("*.npy"))
    snapshot = {"runs": trainings, "chosen": True, "source": "final test", "life": life, "top": top, "history": history,
                "baselineValidation": base_val, "now": None,
                "tiles": {"best": {"label": "Weighted average of 8 models", "error": new["total"]},
                          "ref": {"label": "Previous final model", "error": prev["total"]},
                          "baseline": {"label": "Original baseline", "error": base_test}},
                "plan": {"steps": [{"name": n, "state": "done"} for n in
                                   ("Engine age", "Searches", "Combination", "Confirmation", "Final test", "Report")]}}
    (DOCS / "campagne2_tableau.json").write_text(json.dumps(snapshot, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"validation : mélange {mix:.2f}, précédent {old:.2f}, référence {base_val:.2f} ; test : {new['total']:.2f} "
          f"(référence {base_test:.2f}) ; {trainings} entraînements, {len(history)} progrès")


if __name__ == "__main__":
    main()
