"""Banc d'essai de la campagne d'amélioration du 2026-12-02 (docs/amelioration.md).

    .\\.venv\\Scripts\\python.exe scripts\\campaign.py run --variants ref,crop50 --seeds 0,1 --device cuda
    .\\.venv\\Scripts\\python.exe scripts\\campaign.py report --variants ref,crop50,ref+baseline

Chaque variante est le réglage de référence (g09-09) modifié, entraîné sur les 5 plis. Les prédictions de validation sont
enregistrées (data/processed/campaign/, ignoré par Git) : toutes les mesures sont recalculées au moment du rapport, et on peut
mélanger après coup (`a+b` = moyenne des prédictions de a et de b). **Le jeu de test n'est jamais lu ici.**
Un entraînement déjà fait est sauté (reprise possible).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from cmapss.data import PROCESSED, SUBSETS
from cmapss.metrics import evaluate, evaluate_engines

OUT = PROCESSED / "campaign"
N_FOLDS = 5

# Réglage de référence : le meilleur de la recherche du 2026-12-01 (g09-09)
REF = {"weight_decay": 0.001, "size": "petit", "lr": 0.003, "batch_size": 128, "cap": 175, "bias_noise": 0.4,
       "sched": "cosine", "ema": 0.999}


def v(context=120, delta=False, **changes):
    """Une variante : écarts au réglage de référence, plus les options de données."""
    return {"set": {**REF, **changes}, "context": context, "delta": delta}


VARIANTS = {
    "ref": v(),
    # plafond de RUL
    "cap125": v(cap=125), "cap135": v(cap=135), "cap150": v(cap=150), "cap200": v(cap=200),
    # historique visible
    "h30": v(context=30), "h60": v(context=60), "h90": v(context=90), "h150": v(context=150),
    # raccourcir l'historique au hasard pendant l'entraînement
    "crop25": v(hist_crop=0.25), "crop50": v(hist_crop=0.5), "crop100": v(hist_crop=1.0),
    # chaque moteur pèse autant pendant l'entraînement
    "poids05": v(engine_alpha=0.5), "poids1": v(engine_alpha=1.0), "poids15": v(engine_alpha=1.5),
    # coût plus fort pour les prédictions tardives ; perte de Huber
    "retard15": v(late_weight=1.5), "retard2": v(late_weight=2.0), "huber01": v(huber=0.1), "huber03": v(huber=0.3),
    # tête de régime
    "lam0": v(lam=0.0), "lam02": v(lam=0.2),
    # régularisation autour de la référence
    "sans_decalage": v(bias_noise=0.0), "decalage02": v(bias_noise=0.2), "decalage08": v(bias_noise=0.8),
    "bruit01": v(input_noise=0.1), "dropout02": v(dropout=0.2),
    # entrées : écart de chaque capteur au début de vie du moteur
    "delta": v(delta=True),
    # architectures
    "moyen": v(size="moyen"), "grand": v(size="grand"), "noyau3": v(kernel=3), "noyau9": v(kernel=9),
    "attn": v(arch="attn"), "mean": v(arch="mean"), "lstm": v(arch="lstm"), "gru2": v(arch="gru2"),
    "tcn": v(arch="tcn"), "cnn": v(arch="cnn"), "transformer": v(arch="transformer"),
}
BASELINES = {"baseline": {"cap": 150, "alpha": 0.0}, "baseline175": {"cap": 175, "alpha": 0.0},
             "baseline_poids": {"cap": 150, "alpha": 1.0}}


def run_key(name, fold, seed):
    return f"{name}__fold{fold}__seed{seed}"


def load_index():
    f = OUT / "index.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_index(index):
    tmp = OUT / "index.tmp"
    tmp.write_text(json.dumps(index, indent=1), encoding="utf-8")
    tmp.replace(OUT / "index.json")


def save_run(index, key, pred, truth, info):
    """`truth` : (rul, moteur, dernier cycle) des fenêtres de validation du pli, les mêmes pour toutes les variantes."""
    fold = info["fold"]
    f = OUT / f"fold{fold}.npz"
    if not f.exists():
        np.savez_compressed(f, rul=truth[0], eng=truth[1].astype(str), end=truth[2])
    else:
        z = np.load(f)
        if not (np.array_equal(z["rul"], truth[0]) and np.array_equal(z["end"], truth[2])):
            raise RuntimeError(f"les fenêtres de validation du pli {fold} diffèrent d'une variante à l'autre")
    np.save(OUT / "pred" / f"{key}.npy", np.asarray(pred, dtype=np.float32))
    index[key] = info
    save_index(index)


def run(names, folds, seeds, device, epochs, patience):
    import torch
    from cmapss.baseline import make_regressor, window_features
    from cmapss.data import load_all
    from cmapss.folds import make_folds
    from cmapss.loader import DELTA_FEATURES, fold_data
    from cmapss.metrics import engine_weights
    from cmapss.train import predict, run_data_from_fold, train_config, train_run
    from cmapss.windows import FEATURES, cap_rul

    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    index = load_index()
    todo = []
    for name in names:
        if name not in VARIANTS and name not in BASELINES:
            sys.exit(f"variante inconnue : {name}")
        for k in folds:
            for s in (seeds if name in VARIANTS else [0]):
                if run_key(name, k, s) not in index:
                    todo.append((name, k, s))
    data_of = lambda n: (VARIANTS[n]["context"], VARIANTS[n]["delta"]) if n in VARIANTS else (None, False)
    todo.sort(key=lambda t: (str(data_of(t[0])), t[1], names.index(t[0]), t[2]))    # même préparation de données à la suite
    print(f"{len(todo)} entraînements à faire", flush=True)
    train = load_all("train")
    plis = make_folds(train, n_splits=N_FOLDS)
    cache_key, fd, data, t_start = None, None, None, time.time()
    for i, (name, fold, seed) in enumerate(todo, 1):
        context, delta = data_of(name)
        if cache_key != (context, delta, fold):
            fd = data = None
            fd = fold_data(fold, features=FEATURES + DELTA_FEATURES if delta else FEATURES, train=train, folds=plis, context=context)
            data, cache_key = run_data_from_fold(fd, with_probe=False), (context, delta, fold)
        m = fd.val_in_range
        truth = (fd.val.rul[m], np.asarray(fd.val.engine_id[m]), fd.val.end_cycle[m])
        t0 = time.perf_counter()
        if name in BASELINES:
            b = BASELINES[name]
            w = engine_weights(data.eng_tr, b["alpha"]) if b["alpha"] else None
            reg = make_regressor().fit(window_features(data.X_tr), cap_rul(data.rul_tr, b["cap"]), sample_weight=w)
            pred = reg.predict(window_features(data.X_va))
            info = {"variant": name, "fold": fold, "seed": seed, **b}
        else:
            cfg = train_config(VARIANTS[name]["set"], preset=name, seed=seed, max_epochs=epochs, patience=patience,
                               stop_on="rmse_moteur")
            res, model = train_run(data, cfg, device=device)
            pred, _ = predict(model, data.X_va, device, cap=cfg.cap)
            info = {"variant": name, "fold": fold, "seed": seed, "context": context, "delta": delta, "config": cfg.to_dict(),
                    "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"], "n_params": res["n_params"],
                    "regime_acc": res["val"]["regime_acc"]}
        info["seconds"] = round(time.perf_counter() - t0, 1)
        save_run(index, run_key(name, fold, seed), pred, truth, info)
        e = evaluate_engines(pred, truth[0], truth[1])
        el = time.time() - t_start
        print(f"  [{i}/{len(todo)}] {name} pli {fold} graine {seed} : RMSE façon test {e['rmse']:.2f} (biais {e['bias']:+.1f}), "
              f"{info['seconds']:.0f} s ; reste environ {el / i * (len(todo) - i) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def predictions(name, fold, index):
    """{graine: prédictions} d'une variante sur un pli ; `a+b` mélange les ensembles de graines de a et de b."""
    if "+" in name:
        parts = []
        for p in name.split("+"):
            d = predictions(p, fold, index)
            if not d:
                return {}
            parts.append(np.mean(list(d.values()), axis=0))
        return {0: np.mean(parts, axis=0)}
    return {i["seed"]: np.load(OUT / "pred" / f"{k}.npy") for k, i in index.items() if i["variant"] == name and i["fold"] == fold}


def fold_metrics(name, fold, index, seeds=None):
    """Mesures d'une variante sur un pli, moyennées sur les graines (chaque graine mesurée seule), et celles de l'ensemble."""
    preds = predictions(name, fold, index)
    if seeds is not None and "+" not in name and name in VARIANTS:
        preds = {s: p for s, p in preds.items() if s in seeds}
    if not preds:
        return None
    z = np.load(OUT / f"fold{fold}.npz")
    rul, eng, end = z["rul"], z["eng"], z["end"]
    sub = np.array([e.split("_")[0] for e in eng])
    rows = []
    for p in preds.values():
        e = evaluate_engines(p, rul, eng)
        row = {"rmse_moteur": e["rmse"], "bias_moteur": e["bias"], "late_moteur": e["late_rate"], "score_moteur": e["score"],
               "rmse": evaluate(p, rul)["rmse"]}
        for fd in SUBSETS:
            row[fd] = evaluate_engines(p[sub == fd], rul[sub == fd], eng[sub == fd])["rmse"]
        for label, mask in (("court", end < 120), ("long", end >= 120)):
            x = evaluate_engines(p[mask], rul[mask], eng[mask])
            row[f"rmse_{label}"], row[f"bias_{label}"] = x["rmse"], x["bias"]
        rows.append(row)
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["ensemble"] = evaluate_engines(np.mean(list(preds.values()), axis=0), rul, eng)["rmse"]
    out["seeds"] = len(preds)
    return out


def summary(name, index, folds, seeds=None):
    per = [fold_metrics(name, k, index, seeds) for k in folds]
    if any(p is None for p in per):
        return None
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out["score_moteur"] = float(np.sum([p["score_moteur"] for p in per]))        # total sur tous les moteurs
    out["per_fold"] = [p["rmse_moteur"] for p in per]
    return out


def report(names, folds, ref, seeds=None, subsets=False):
    index = load_index()
    if not names:
        names = list(dict.fromkeys(i["variant"] for i in index.values()))
    rows = {n: summary(n, index, folds, seeds) for n in names}
    base = summary(ref, index, folds, seeds)
    print(f"{'variante':<24}{'RMSE façon test':>16}{'écart à ' + ref:>16}{'plis gagnés':>12}{'biais':>7}{'score':>9}"
          f"{'RMSE fenêtre':>14}{'court : RMSE/biais':>20}{'long : RMSE/biais':>19}")
    for n, r in sorted(((n, r) for n, r in rows.items() if r), key=lambda x: x[1]["rmse_moteur"]):
        d = wins = ""
        if base and n != ref:
            diff = np.array(r["per_fold"]) - np.array(base["per_fold"])
            d, wins = f"{diff.mean():+.2f} ± {diff.std():.2f}", f"{int((diff < 0).sum())}/{len(diff)}"
        print(f"{n:<24}{r['rmse_moteur']:>16.2f}{d:>16}{wins:>12}{r['bias_moteur']:>+7.1f}{r['score_moteur']:>9.0f}{r['rmse']:>14.2f}"
              f"{r['rmse_court']:>12.1f} /{r['bias_court']:>+5.1f}{r['rmse_long']:>11.1f} /{r['bias_long']:>+5.1f}")
        if subsets:
            print(" " * 24 + "  ".join(f"{fd} {r[fd]:.2f}" for fd in SUBSETS) + f"   ensemble des graines {r['ensemble']:.2f}")
    missing = [n for n, r in rows.items() if not r]
    if missing:
        print(f"(incomplètes sur ces plis : {', '.join(missing)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "report", "list"])
    ap.add_argument("--variants", default="", help="noms séparés par des virgules (vide : toutes pour report)")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default=None, help="graines (run : défaut 0 ; report : toutes celles disponibles)")
    ap.add_argument("--ref", default="ref")
    ap.add_argument("--subsets", action="store_true", help="report : détail par jeu et ensemble des graines")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=8)
    a = ap.parse_args()
    names = [x for x in a.variants.split(",") if x]
    folds = [int(x) for x in a.folds.split(",")]
    seeds = None if a.seeds is None else [int(x) for x in a.seeds.split(",")]
    if a.action == "list":
        for n, x in VARIANTS.items():
            print(n, x)
        print("références :", ", ".join(BASELINES))
    elif a.action == "run":
        run(names or list(VARIANTS), folds, seeds or [0], a.device, a.epochs, a.patience)
    else:
        report(names, folds, a.ref, seeds, a.subsets)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")        # sorties redirigées sous Windows : λ, accents
    main()
