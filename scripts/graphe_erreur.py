"""Graphe : erreur moyenne (en vols) selon le nombre de vols restants, sur le test, axe des vols restants décroissant.

    .\\.venv\\Scripts\\python.exe scripts\\graphe_erreur.py --model "d_dec08+gb_delta_long" --label "Modèle final"

Lit les prédictions de test enregistrées par `scripts/campaign.py final` (rien n'est entraîné). Écrit l'image dans
reports/figures/ et affiche le tableau des valeurs.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from campaign import OUT, TEST_MAX, test_predictions

EDGES = [6, 26, 46, 66, 86, 106, 126, 146, 196]                 # tranches de vols restants (la dernière : 146 à 195)
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"                             # palette de référence, emplacements 1 et 2


def binned(pred, rul):
    """Erreur absolue moyenne et nombre de moteurs par tranche de RUL réelle."""
    err, count = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (rul >= lo) & (rul < hi)
        err.append(float(np.abs(pred[m] - rul[m]).mean()))
        count.append(int(m.sum()))
    return np.array(err), np.array(count)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="variante finale (mélange : a+b)")
    ap.add_argument("--label", default="Modèle final")
    ap.add_argument("--reference", default="baseline")
    ap.add_argument("--reference-label", default="Méthode de référence de départ")
    ap.add_argument("--clip", action="store_true", help="critère B : plafonner à la plus grande RUL du test de chaque jeu")
    ap.add_argument("--out", default=str(ROOT / "reports" / "figures" / "erreur_selon_vols_restants.png"))
    a = ap.parse_args()
    z = np.load(OUT / "final" / "test.npz")
    rul, sub = z["rul"], z["sub"]
    limit = np.array([TEST_MAX[s] for s in sub], dtype=float)
    series = []
    for name, label, color in ((a.reference, a.reference_label, ORANGE), (a.model, a.label, BLUE)):
        p = np.mean(list(test_predictions(name).values()), axis=0)
        if a.clip:
            p = np.minimum(p, limit)
        series.append((label, color, *binned(p, rul)))
    x = np.array([(lo + min(hi - 1, 195)) / 2 for lo, hi in zip(EDGES[:-1], EDGES[1:])])
    names = [f"{lo}–{hi - 1}" for lo, hi in zip(EDGES[:-1], EDGES[1:])]

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK})
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for label, color, err, count in series:
        ax.plot(x, err, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                label=label, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    top = max(s[2].max() for s in series)
    for i in range(len(x)):                                       # valeurs : le plus haut au-dessus, le plus bas en dessous
        ref, mod = series[0][2][i], series[1][2][i]
        for v, up in ((ref, ref >= mod), (mod, mod > ref)):
            ax.annotate(f"{v:.1f}".replace(".", ","), (x[i], v), textcoords="offset points", xytext=(0, 9 if up else -17), ha="center",
                        fontsize=10, color=INK)
    ax.set_xlim(204, -2)                                          # vols restants décroissants : la panne est à droite
    ax.set_ylim(0, top * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{c} moteurs" for n, c in zip(names, series[0][3])], fontsize=9, color=INK2)
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel("Vols restants avant la panne (réalité) — le moteur sain à gauche, la panne à droite", color=INK2, labelpad=10)
    ax.set_ylabel("Erreur moyenne de la prévision (vols)", color=INK2)
    fig.suptitle("Plus la panne approche, plus la prévision est précise", x=0.065, ha="left", fontsize=15, fontweight="bold")
    note = "Test : 707 moteurs jamais vus, une prévision chacun." + (" Prévisions plafonnées d'après le test (critère B)." if a.clip else "")
    ax.set_title(note, loc="left", fontsize=10, color=INK2, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False, fontsize=10, handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout()
    fig._suptitle.set_x(ax.get_position().x0)                     # titre aligné avec le sous-titre
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor=SURFACE)
    print(f"{'vols restants':<14}{'moteurs':>8}" + "".join(f"{s[0][:26]:>30}" for s in series))
    for i, n in enumerate(names):
        print(f"{n:<14}{series[0][3][i]:>8}" + "".join(f"{s[2][i]:>30.1f}" for s in series))
    print(a.out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
