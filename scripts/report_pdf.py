"""Rapport non technique en anglais : figures (SVG), puis impression de reports/report/report.html en PDF avec Edge.

Les résultats affichés viennent de docs/amelioration2.md (test de la deuxième campagne), docs/amelioration.md et
docs/reseau.md (test du 2026-12-01), docs/campagne3_chiffres.json (note de fin de vie) ;
les figures sur l'usure sont recalculées à partir de data/raw.

Usage : .venv\\Scripts\\python.exe scripts\\report_pdf.py [--figures-only]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cmapss.data import load_all  # noqa: E402
from cmapss.normalisation import ConditionScaler  # noqa: E402

OUT = ROOT / "reports" / "report"
HTML = OUT / "report.html"
PDF = ROOT / "reports" / "C-MAPSS_report.pdf"
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]

# Couleurs : palette validée (dataviz, mode clair) pour les trois modèles
BASE, V1, FINAL, NEW = "#C85E0A", "#008FA8", "#6A3BD6", "#C2185B"
INK, MUTED, GRID, SAGE, SAGE_L = "#1F2328", "#5A616B", "#E4E7E2", "#5E7F64", "#E6EDE3"

# Test, 707 moteurs (une prédiction par moteur), RMSE en cycles : FD001, FD002, FD003, FD004, total
RMSE = {"base": [15.91, 23.67, 16.61, 23.23, 21.67],
        "v1": [17.50, 19.86, 18.78, 19.56, 19.29],      # résultat publié le 2026-12-01 (19,08 une fois corrigé)
        "final": [14.30, 19.14, 15.94, 18.59, 17.90],      # « version 2 »
        "new": [13.89, 17.57, 13.38, 15.91, 15.951]}
PHM = {"base": 8897, "v1": 8816, "final": 5998, "new": 4852}
# Erreur absolue moyenne par tranche de RUL réelle, du moteur sain au moteur proche de la panne
BINS = ["146–195", "126–145", "106–125", "86–105", "66–85", "46–65", "26–45", "6–25"]
ERR_BASE = [37.7, 15.2, 15.2, 17.6, 19.4, 12.0, 6.8, 4.2]
ERR_FINAL = [26.8, 12.1, 17.4, 15.7, 14.3, 8.1, 4.1, 2.5]
ERR_NEW = [22.6, 11.3, 16.4, 13.4, 10.8, 5.0, 2.8, 2.0]
URGENT, SPOTTED = 157, {"base": 142, "final": 149, "new": 152}


def style():
    plt.rcParams.update({
        "font.family": "Segoe UI", "font.size": 8.5, "svg.fonttype": "none",
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#B7BDB4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "axes.titlesize": 9,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    })


def save(fig, name):
    fig.savefig(OUT / name, format="svg", bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)


def smooth(y, k):
    return pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()


def fig_penalty():
    d = np.linspace(-40, 40, 321)
    pen = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    fig, ax = plt.subplots(figsize=(3.3, 2.25))
    ax.fill_between(d[d >= 0], pen[d >= 0], color=BASE, alpha=.10, lw=0)
    ax.plot(d, pen, color=INK, lw=1.8)
    for x, label, ha in ((-40, "40 flights early\n21 points", "left"), (40, "40 flights late\n54 points", "right")):
        y = np.exp(-x / 13) - 1 if x < 0 else np.exp(x / 10) - 1
        ax.plot([x], [y], "o", ms=6, color=INK, mec="white", mew=1.5, zorder=3)
        ax.annotate(label, (x, y), xytext=(6 if x < 0 else -6, 4), textcoords="offset points", ha=ha, va="bottom",
                    fontsize=8, color=INK)
    ax.set_xlim(-44, 44)
    ax.set_ylim(0, 66)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_xticklabels(["40", "20", "0", "20", "40"])
    ax.set_xlabel("Error (flights)")
    ax.text(0, -.2, "← too early", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=MUTED)
    ax.text(1, -.2, "too late →", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    ax.set_ylabel("Penalty (points)")
    save(fig, "fig_penalty.svg")


def fig_wear(n1):
    fig, ax = plt.subplots(figsize=(6.7, 2.25))
    ax.axvspan(-100, 0, color=SAGE_L, lw=0)
    ids = sorted(n1.engine_id.unique(), key=lambda s: int(s.split("_")[1]))[:10]
    for eid in ids:
        g = n1[n1.engine_id == eid].sort_values("cycle")
        y = smooth(g["s11"].to_numpy(), 7)
        ax.plot(-g["rul"].to_numpy(), y, color=INK, lw=0.9, alpha=.55)
        ax.plot([0], [y[-1]], "o", ms=3.5, color=INK, alpha=.8)
    ax.text(-290, 3.1, "most of the life: flat and noisy", fontsize=8, color=MUTED)
    ax.text(-96, 3.6, "last ~100 flights: wear shows", fontsize=8, color=INK, weight="semibold")
    ax.set_xlim(-300, 6)
    ax.set_ylim(-2.2, 4.2)
    ax.set_xticks([-300, -250, -200, -150, -100, -50, 0])
    ax.set_xticklabels(["300", "250", "200", "150", "100", "50", "failure"])
    ax.set_xlabel("Flights before failure")
    ax.set_ylabel("Sensor reading (scaled)")
    save(fig, "fig_wear.svg")


def fig_conditions(train, scaler):
    e = train[train.engine_id == "FD002_10"].sort_values("cycle")
    c, raw = e["cycle"].to_numpy(), e["s2"].to_numpy()
    norm = scaler.transform(e)["s2"].to_numpy()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.7, 1.7), sharex=True, gridspec_kw={"hspace": .65})
    a1.plot(c, raw, color=MUTED, lw=0.7)
    a1.set_title("Raw reading: jumps with altitude and speed, wear invisible", fontsize=8.5)
    a2.plot(c, norm, color="#9AA19A", lw=0.6)
    a2.plot(c, pd.Series(norm).rolling(15, center=True, min_periods=1).mean(), color=INK, lw=1.6)
    a2.set_title("Same sensor, compared with other flights in the same condition: the slow drift appears", fontsize=8.5)
    a2.set_xlabel("Flight number (one engine of fleet FD002)")
    for a in (a1, a2):
        a.set_yticks([])
        a.grid(False)
        a.spines["left"].set_visible(False)
    save(fig, "fig_conditions.svg")


def fig_offset(n1):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 1.65), sharey=True, gridspec_kw={"wspace": .12})
    for eid in ("FD001_3", "FD001_24", "FD001_57", "FD001_91"):
        g = n1[n1.engine_id == eid].sort_values("cycle")
        y = smooth(g["s11"].to_numpy(), 9)
        x = g["cycle"].to_numpy()
        a1.plot(x, y, color=INK, lw=1.1, alpha=.7)
        a1.plot([x[0]], [y[:20].mean()], "o", ms=5, color=SAGE, mec="white", mew=1)
        a2.plot(x, y - y[:20].mean(), color=FINAL, lw=1.1, alpha=.8)
    a2.plot([1], [0], "o", ms=5, color=SAGE, mec="white", mew=1)
    a1.set_title("Raw: each engine starts at its own level")
    a2.set_title("Minus its own first 20 flights: only wear remains")
    for a in (a1, a2):
        a.set_xlabel("Flight number")
        a.set_xlim(-6, 270)
    a1.set_ylabel("Sensor reading (scaled)")
    save(fig, "fig_offset.svg")


def bars(ax, values, labels, colors, fmt):
    x = np.arange(len(values))
    ax.bar(x, values, width=.62, color=colors, edgecolor="white", linewidth=1)
    for xi, v in zip(x, values):
        ax.text(xi, v, fmt(v), ha="center", va="bottom", fontsize=9, weight="semibold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


def fig_overall():
    keys = ("base", "v1", "final", "new")
    labels = ["Baseline", "Version 1\n(1 Dec)", "Version 2\n(2 Dec)", "Final\n(3 Dec)"]
    colors = [BASE, V1, FINAL, NEW]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 1.75), gridspec_kw={"wspace": .35})
    bars(a1, [RMSE[k][4] for k in keys], labels, colors, lambda v: f"{v:.1f}")
    a1.set_ylim(0, 25)
    a1.set_title("Typical error (flights)")
    bars(a2, [PHM[k] for k in keys], labels, colors, lambda v: f"{v:,.0f}")
    a2.set_ylim(0, 10200)
    a2.set_yticks([0, 2500, 5000, 7500, 10000])
    a2.set_yticklabels(["0", "2,500", "5,000", "7,500", "10,000"])
    a2.set_title("Safety penalty (points)")
    for a in (a1, a2):
        a.tick_params(axis="x", labelsize=7.5)
    save(fig, "fig_overall.svg")


def fig_fleets():
    fleets = ["FD001\n1 condition\n1 failure type", "FD002\n6 conditions\n1 failure type",
              "FD003\n1 condition\n2 failure types", "FD004\n6 conditions\n2 failure types"]
    fig, ax = plt.subplots(figsize=(6.7, 1.8))
    x = np.arange(4)
    w = .2
    for i, (key, name, col) in enumerate((("base", "Baseline", BASE), ("v1", "Version 1 (1 Dec)", V1),
                                          ("final", "Version 2 (2 Dec)", FINAL), ("new", "Final model (3 Dec)", NEW))):
        vals = RMSE[key][:4]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=1, label=name)
        if key == "new":
            for xi, v in zip(x, vals):
                ax.text(xi + 1.5 * w, v + .4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, weight="semibold")
    ax.set_xticks(x)
    ax.set_xticklabels(fleets, fontsize=8)
    ax.set_ylim(0, 27)
    ax.set_ylabel("Typical error (flights)")
    ax.legend(loc="upper left", ncols=4, fontsize=8, bbox_to_anchor=(0, 1.13), handlelength=1, handleheight=1)
    save(fig, "fig_fleets.svg")


def fig_bylife():
    fig, ax = plt.subplots(figsize=(6.7, 1.62))
    x = np.arange(len(BINS))
    ax.axvspan(5.5, 8, color=SAGE_L, lw=0)
    ax.text(6.75, 39, "maintenance\ndecisions", ha="center", va="top", fontsize=8, color=SAGE, weight="semibold")
    ax.plot(x, ERR_BASE, "-o", color=BASE, lw=1.8, ms=5, mec="white", mew=1.2, label="Baseline")
    ax.plot(x, ERR_FINAL, "-o", color=FINAL, lw=1.6, ms=4.5, mec="white", mew=1.2, label="Version 2 (2 Dec)")
    ax.plot(x, ERR_NEW, "-o", color=NEW, lw=2.3, ms=5.5, mec="white", mew=1.2, label="Final model (3 Dec)")
    # Étiquettes aux deux bouts : référence au-dessus, modèle final en dessous
    for xi, ha, dx in ((0, "right", -.16), (7, "left", .16)):
        up = 2.6 if xi == 7 else 0.0
        ax.text(xi + dx, ERR_BASE[xi] + up, f"{ERR_BASE[xi]:.1f}", color=INK, fontsize=8, ha=ha, va="center")
        ax.text(xi + dx, ERR_NEW[xi] - (1.4 if xi == 7 else 1.6), f"{ERR_NEW[xi]:.1f}", color=INK, fontsize=8.5,
                weight="semibold", ha=ha, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels(BINS, fontsize=8)
    ax.set_xlim(-.85, 8)
    ax.set_ylim(0, 40)
    ax.set_xlabel("Real number of flights left   (healthy engine  →  about to fail)")
    ax.set_ylabel("Average error (flights)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, fontsize=8, handlelength=1.8)
    save(fig, "fig_bylife.svg")


def fig_urgent():
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 1.2), gridspec_kw={"wspace": .12})
    cols, rows = 20, 8
    for ax, key, col, title in ((axes[0], "base", BASE, "Baseline"), (axes[1], "new", NEW, "Final model")):
        for i in range(URGENT):
            r, c = divmod(i, cols)
            hit = i < SPOTTED[key]
            ax.plot(c, -r, "o", ms=5.2, color=col if hit else "white", mec=col if hit else "#8A9088", mew=1)
        ax.set_xlim(-.8, cols - .2)
        ax.set_ylim(-rows + .3, .8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title}: {SPOTTED[key]} of {URGENT} spotted in time", fontsize=8.5)
    save(fig, "fig_urgent.svg")


def fig_cover(n1):
    fig, ax = plt.subplots(figsize=(8.27, 3.2))
    ids = sorted(n1.engine_id.unique(), key=lambda s: int(s.split("_")[1]))[:24]
    for eid in ids:
        g = n1[n1.engine_id == eid].sort_values("cycle")
        ax.plot(-g["rul"].to_numpy(), smooth(g["s11"].to_numpy(), 9), color="#2F4A35", lw=0.9, alpha=.28)
    ax.plot([0], [3.0], "o", ms=9, color=BASE)
    ax.set_xlim(-330, 12)
    ax.set_ylim(-1.8, 4.6)
    ax.axis("off")
    save(fig, "fig_cover.svg")


# ---------------------------------------------------------------------------------------------------------------------
# Troisième campagne (note de fin de vie) : chiffres de docs/campagne3_chiffres.json (scripts/campaign3.py chiffres)
END = "#1F6FD0"                                    # modèle « fin de vie » ; l'officiel garde NEW (recalé : tirets)
STYLES = (("officiel, brut", "Final model", NEW, "-"), ("officiel, recalé", "Final model, corrected", NEW, (0, (4, 2))),
          ("fin de vie", "End-of-life model", END, "-"))


def campaign3():
    return json.loads((ROOT / "docs" / "campagne3_chiffres.json").read_text(encoding="utf-8"))


def confirmation(c, key, field):
    """Moyenne des deux découpages de confirmation (B et C), jamais utilisés pour choisir."""
    return np.mean([c["splits"][x][key][field] for x in ("B", "C")], axis=0)


def fig_path(c):
    a = c["splits"]["A"]
    values = [a["officiel, brut"]["note"], a["officiel, recalé"]["note"], 6.32, a["fin de vie"]["note"]]
    labels = ["Final model\n(3 Dec)", "Same model,\nanswers corrected", "Retrained with\nthe new score",
              "After the setting\nsearches"]
    fig, ax = plt.subplots(figsize=(6.7, 1.3))
    bars(ax, values, labels, [NEW, NEW, END, END], lambda v: f"{v:.1f}")
    ax.patches[1].set_alpha(.55)
    ax.patches[2].set_alpha(.55)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("End-of-life score")
    ax.tick_params(axis="x", labelsize=8)
    save(fig, "fig_path.svg")


def fig_near(c):
    """Écart moyen selon les vols réellement restants : près de la panne à droite, échelles propres à chaque volet."""
    names = c["bands"]
    near, far = [3, 2, 1, 0], [6, 5, 4]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 1.68), gridspec_kw={"wspace": .22, "width_ratios": [3, 4]})
    for ax, order, title in ((a1, far, "Further from failure"), (a2, near, "Close to failure")):
        for key, label, col, ls in STYLES:
            v = confirmation(c, key, "bands")[order]
            ax.plot(range(len(order)), v, marker="o", ls=ls, color=col, lw=1.8, ms=4.5, mec="white", mew=1, label=label)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([names[i].replace("-", "–") for i in order], fontsize=8)
        ax.set_xlim(-.25, len(order) - .75)
        ax.set_ylim(0, None)
        ax.set_title(title)
        ax.set_xlabel("Real flights left")
    a1.set_ylabel("Average error (flights)")
    a1.legend(loc="upper right", fontsize=7.5, handlelength=2.2)
    save(fig, "fig_near.svg")


def fig_threshold(c):
    steps = c["steps"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 1.7), gridspec_kw={"wspace": .3})
    for ax, field, title in ((a1, "missed", "Urgent cases missed (%)"), (a2, "early", "Called in too early (%)")):
        for key, label, col, ls in STYLES:
            ax.plot(steps, 100 * confirmation(c, key, field), ls=ls, color=col, lw=1.8, label=label)
        ax.set_xlim(5, 20)
        ax.set_ylim(0, None)
        ax.set_xticks([5, 8, 10, 12, 15, 20])
        ax.set_title(title)
        ax.set_xlabel("Act when the model announces this many flights or fewer", fontsize=7.5)
    a1.legend(loc="upper right", fontsize=7.5, handlelength=2.2)
    save(fig, "fig_threshold.svg")


def fig_learning(c):
    lim = c["limits"]
    n = np.array(lim["engines"])
    fig, ax = plt.subplots(figsize=(6.7, 2.1))
    x = np.geomspace(n[-1], 20000, 80)
    curves = np.stack([a + b * x ** (-e) for a, b, e in lim["shapes"].values()])
    ax.fill_between(x, curves.min(0), curves.max(0), color=END, alpha=.13, lw=0)
    for values in lim["families"].values():
        ax.plot(n, values, color="#A7ADA5", lw=0.9, marker="o", ms=2.8)
    ax.plot(n, lim["mean"], color=END, lw=2.2, marker="o", ms=5, mec="white", mew=1.2)
    team = c["splits"]["A"]["fin de vie"]["note"]
    ax.axhline(team, color=INK, lw=0.9, ls=(0, (2, 2)))
    ax.text(75, team - .15, f"the team of nine today: {team:.1f}", fontsize=8, va="top", color=INK)
    ax.text(150, 9.4, "four kinds of single models (grey) and their average (blue)", fontsize=8, color=MUTED)
    ax.text(20000, curves.max(0)[-1] + .15, f"{curves.min(0)[-1]:.1f} to {curves.max(0)[-1]:.1f} with far more engines?",
            fontsize=8, ha="right", va="bottom", color=END, weight="semibold")
    ax.set_xscale("log")
    ax.set_xlim(62, 21000)
    ax.set_ylim(4, np.ceil(max(max(v) for v in lim["families"].values())))
    ax.set_xticks([*np.round(n).astype(int), 2000, 6000, 20000])
    ax.set_xticklabels([f"{int(round(v)):,}" for v in (*n, 2000, 6000, 20000)])
    ax.minorticks_off()
    ax.set_xlabel("Engines learned from (logarithmic scale)")
    ax.set_ylabel("End-of-life score")
    save(fig, "fig_learning.svg")


def figures():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    train = load_all("train")
    scaler = ConditionScaler().fit(train)
    n1 = scaler.transform(train[train.subset == "FD001"])
    fig_penalty()
    fig_wear(n1)
    fig_conditions(train, scaler)
    fig_offset(n1)
    fig_overall()
    fig_fleets()
    fig_bylife()
    fig_urgent()
    fig_cover(n1)
    c = campaign3()
    fig_path(c)
    fig_near(c)
    fig_threshold(c)
    fig_learning(c)


def print_pdf():
    edge = next((p for p in EDGE if p.exists()), None) or shutil.which("msedge")
    if not edge:
        sys.exit("Microsoft Edge introuvable : ouvrir reports/report/report.html et imprimer en PDF.")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", "--virtual-time-budget=5000", f"--print-to-pdf={PDF}",
                        HTML.as_uri()], check=True, capture_output=True, timeout=120)
    print("PDF :", PDF.relative_to(ROOT), f"({PDF.stat().st_size / 1024:.0f} ko)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    figures()
    if not args.figures_only:
        print_pdf()
