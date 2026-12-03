r"""Schéma (en français) de l'ancien modèle final (2 décembre) et du nouveau (3 décembre) -> reports/figures/schema_modele.png.

    .\.venv\Scripts\python.exe scripts\schema_modele.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "reports" / "figures" / "schema_modele.png"
INK, MUTED, LINE = "#1F2328", "#555D66", "#8A928A"
NET, LIFE, SUM, FINAL, OLD = "#008FA8", "#6A3BD6", "#C85E0A", "#C2185B", "#6A3BD6"


def box(ax, x, y, w, h, title, lines=(), edge=LINE, fill="#FFFFFF", size=11.5, parts=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=edge, lw=1.6))
    n = 1 + len(lines)
    top = y + h / 2 + (n - 1) * 1.25
    left = x + (w - (8 if parts else 0)) / 2
    ax.text(left, top, title, ha="center", va="center", fontsize=size, fontweight="semibold", color=INK)
    for i, t in enumerate(lines, 1):
        ax.text(left, top - 2.5 * i, t, ha="center", va="center", fontsize=9.6, color=MUTED)
    if parts:
        ax.add_patch(FancyBboxPatch((x + w - 8.6, y + h / 2 - 2.5), 7.4, 5, boxstyle="round,pad=0,rounding_size=1", fc=edge, ec="none"))
        ax.text(x + w - 4.9, y + h / 2, f"×{parts}", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#FFFFFF")


def arrow(ax, a, b, color=LINE):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.3, color=color, shrinkA=0, shrinkB=0))


def disc(ax, x, y, r, color, lines):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none"))
    for i, t in enumerate(lines):
        ax.text(x, y + (len(lines) - 1) * 1.2 - 2.4 * i, t, ha="center", va="center", fontsize=10, fontweight="bold", color="#FFFFFF")


def result(ax, x, y, score, miss, color):
    ax.text(x, y + 4.6, "vols restants", ha="center", fontsize=10.5, color=MUTED)
    ax.text(x, y - 0.8, score, ha="center", va="center", fontsize=27, fontweight="bold", color=color)
    ax.text(x, y - 6.2, "RMSE au test", ha="center", fontsize=9.6, color=MUTED)
    ax.text(x, y - 8.8, miss, ha="center", fontsize=9.6, color=MUTED)


def main():
    plt.rcParams.update({"font.family": "Segoe UI"})
    fig = plt.figure(figsize=(14, 11.2), dpi=130)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(-1.5, 128)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # ---------------- 2 décembre
    ax.text(3, 123.5, "2 décembre (V2) : 2 modèles, moyenne simple", fontsize=16, fontweight="bold", color=INK)
    box(ax, 3, 97, 36, 19, "120 derniers vols", ("17 capteurs + 3 réglages,", "comparés à condition égale,", "+ écart au début de vie"), fill="#EEF3EC")
    box(ax, 55, 108, 62, 9.5, "Réseau de neurones (CNN + GRU)", ("lit les vols un par un (moyenne de 5 entraînements)",), edge=OLD)
    box(ax, 55, 95.5, 62, 9.5, "Arbres de décision (Gradient Boosting)", ("lisent des résumés : 10, 30, 60, 120 vols",), edge=OLD)
    arrow(ax, (39, 108.5), (55, 112.7))
    arrow(ax, (39, 104.5), (55, 100.3))
    disc(ax, 131, 106.5, 6.8, OLD, ("moyenne", "50 / 50"))
    arrow(ax, (117, 112.7), (125, 109))
    arrow(ax, (117, 100.3), (125, 104))
    arrow(ax, (137.8, 106.5), (141.5, 106.5))
    result(ax, 150.5, 107.5, "17,90", "écart moyen 12,2 vols", OLD)
    ax.plot([3, 157], [90.5, 90.5], color="#D9DED6", lw=1.4)

    # ---------------- 3 décembre
    ax.text(3, 85, "3 décembre (modèle final) : 8 modèles, moyenne pondérée", fontsize=16, fontweight="bold", color=INK)
    box(ax, 3, 22, 36, 38, "Historique du moteur", ("depuis son 1er vol", "", "17 capteurs + 3 réglages,", "comparés à condition égale,",
                                                    "+ écart au début de vie", "", "+ ÂGE du moteur", "(nombre de vols faits) : nouveau"), fill="#EEF3EC", size=12.5)
    groups = [
        (61, 80, NET, "Lisent les 120 derniers vols, un par un", "6 parts sur 19",
         [("Réseau CNN + GRU n° 1", "petit : environ 12 000 paramètres", 3), ("Réseau CNN + GRU n° 2", "un peu plus gros : environ 18 000 paramètres", 3)]),
        (40, 59, LIFE, "Lisent TOUTE la vie du moteur : nouveau", "6 parts sur 19",
         [("Réseau à mémoire (convolutions + GRU)", "garde une trace de tout le passé", 3), ("Réseau à attention", "peut revoir n’importe quel vol passé", 3)]),
        (1.5, 38, SUM, "Lisent des résumés : environ 1 050 chiffres par vol", "7 parts sur 19",
         [("Petit réseau (perceptron) n° 1", "résumés sur 5, 15, 40, 100 vols et toute la vie", 2),
          ("Petit réseau (perceptron) n° 2", "résumés sur 10, 30, 60, 120 vols et toute la vie", 2),
          ("Petit réseau (perceptron) n° 3", "mêmes durées que le n° 2, réseau plus gros", 1),
          ("Arbres de décision (XGBoost, 1 500 arbres)", "résumés sur 5, 15, 40, 100 vols et toute la vie", 2)]),
    ]
    mid = 41
    for y0, y1, color, title, share, models in groups:
        ax.add_patch(FancyBboxPatch((50, y0), 72, y1 - y0, boxstyle="round,pad=0,rounding_size=1.4", fc=color, ec="none", alpha=0.08))
        ax.text(52, y1 - 2.6, title, fontsize=11, fontweight="bold", color=color, va="center")
        ax.text(120, y1 - 2.6, share, fontsize=9.6, color=color, va="center", ha="right", fontweight="semibold")
        room = (y1 - y0 - 5.2) / len(models)
        for i, (name, sub, parts) in enumerate(models):
            top = y1 - 5.2 - i * room
            box(ax, 52, top - room + 1.1, 68, room - 1.1, name, (sub,), edge=color, size=11, parts=parts)
        centre = (y0 + y1) / 2
        arrow(ax, (39, mid + (centre - mid) * 0.28), (50, centre))
        arrow(ax, (122, centre), (127.8, mid + (centre - mid) * 0.16), color)
    disc(ax, 134.5, mid, 7.4, FINAL, ("moyenne", "pondérée"))
    arrow(ax, (141.9, mid), (143.5, mid))
    result(ax, 151.8, mid + 1, "15,95", "écart moyen 10,2 vols", FINAL)
    ax.text(3, 17.5, "Le chiffre ×N est le poids du modèle", fontsize=9.6, color=MUTED)
    ax.text(3, 15, "dans la moyenne (total : 19).", fontsize=9.6, color=MUTED)
    ax.text(3, 10.5, "Chaque modèle est entraîné 5 fois", fontsize=9.6, color=MUTED)
    ax.text(3, 8, "et ses 5 réponses sont moyennées :", fontsize=9.6, color=MUTED)
    ax.text(3, 5.5, "8 × 5 = 40 entraînements.", fontsize=9.6, color=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="#FFFFFF")
    print(OUT)


if __name__ == "__main__":
    main()
