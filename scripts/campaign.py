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
    "decalage12": v(bias_noise=1.2), "decalage16": v(bias_noise=1.6), "decalage24": v(bias_noise=2.4),
    "bruit01": v(input_noise=0.1), "dropout02": v(dropout=0.2),
    # entrées : écart de chaque capteur au début de vie du moteur
    "delta": v(delta=True),
    # architectures
    "moyen": v(size="moyen"), "grand": v(size="grand"), "noyau3": v(kernel=3), "noyau9": v(kernel=9),
    "attn": v(arch="attn"), "mean": v(arch="mean"), "lstm": v(arch="lstm"), "gru2": v(arch="gru2"),
    "tcn": v(arch="tcn"), "cnn": v(arch="cnn"), "transformer": v(arch="transformer"),
    # combinaisons autour de l'entrée « écart au début de vie » (le gain le plus net du tri)
    "d_dec02": v(delta=True, bias_noise=0.2), "d_dec08": v(delta=True, bias_noise=0.8), "d_cap150": v(delta=True, cap=150),
    "d_retard2": v(delta=True, late_weight=2.0), "d_gru2": v(delta=True, arch="gru2"), "d_bruit01": v(delta=True, input_noise=0.1),
    "d_h60": v(delta=True, context=60), "d_h90": v(delta=True, context=90), "d_h150": v(delta=True, context=150),
    "d_moyen": v(delta=True, size="moyen"), "d_noyau9": v(delta=True, kernel=9), "d_crop50": v(delta=True, hist_crop=0.5),
    "d_poids05": v(delta=True, engine_alpha=0.5), "d_ema099": v(delta=True, ema=0.99), "d_attn": v(delta=True, arch="attn"),
    # deuxième vague : optimisation
    "lr001": v(lr=0.001), "lr01": v(lr=0.01), "lot64": v(batch_size=64), "lot512": v(batch_size=512),
    "ema0": v(ema=0.0), "ema099": v(ema=0.99), "constant": v(sched="none"), "cos8": v(sched_epochs=8),
    "wd0": v(weight_decay=0.0), "wd01": v(weight_decay=0.01),
}


def b(cap=150, alpha=0.0, context=None, delta=False, spans=(30,), iters=200, lr=0.1):
    """Une variante de la méthode de référence (Gradient Boosting) : statistiques sur les `spans` derniers cycles."""
    return {"cap": cap, "alpha": alpha, "context": context, "delta": delta, "spans": list(spans), "iters": iters, "lr": lr}


LONG = {"context": 120, "spans": (10, 30, 60, 120)}
BASELINES = {
    "baseline": b(), "baseline175": b(cap=175), "baseline_poids": b(alpha=1.0),
    "gb_120": b(context=120, spans=(30, 120)), "gb_multi": b(**LONG), "gb_multi175": b(cap=175, **LONG),
    "gb_multi_delta": b(delta=True, **LONG), "gb_multi_long": b(iters=600, lr=0.04, **LONG),
    "gb_fin": b(context=120, spans=(5, 10, 20, 30, 45, 60, 90, 120), iters=600, lr=0.04),
    "gb_multi135": b(cap=135, **LONG), "gb_multi_poids": b(alpha=1.0, **LONG),
    "gb_delta_long": b(delta=True, iters=600, lr=0.04, **LONG),
    "gb_delta_fin": b(delta=True, context=120, spans=(5, 10, 20, 30, 45, 60, 90, 120), iters=600, lr=0.04),
}
# Plus grande RUL de chaque jeu de test (RUL_FD00x). Information tirée du test : sert uniquement au critère B.
TEST_MAX = {"FD001": 145, "FD002": 195, "FD003": 145, "FD004": 195}


def run_key(name, fold, seed):
    return f"{name}__fold{fold}__seed{seed}"


def load_index():
    """{clé: description} de tous les entraînements faits : un fichier par entraînement (plusieurs processus peuvent écrire
    en même temps), plus l'ancien index unique du début de la campagne."""
    f = OUT / "index.json"
    index = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for m in sorted((OUT / "meta").glob("*.json")):
        index[m.stem] = json.loads(m.read_text(encoding="utf-8"))
    return index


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
    tmp = OUT / "meta" / f"{key}.tmp"
    tmp.write_text(json.dumps(info, indent=1), encoding="utf-8")
    tmp.replace(OUT / "meta" / f"{key}.json")


# ---------------------------------------------------------------------------------------------------------------------
# État de l'entraînement en cours, lu par scripts/dashboard.py
def write_status(**fields):
    try:
        tmp = OUT / "status.tmp"
        tmp.write_text(json.dumps({**fields, "updated": time.time()}), encoding="utf-8")
        tmp.replace(OUT / "status.json")
    except OSError:                     # fichier lu au même instant : le tableau de bord ne doit jamais arrêter un calcul
        pass


class LiveStatus:
    """Se présente comme un journal à `train_run` : note l'erreur de validation après chaque époque."""

    def __init__(self, **fields):
        self.fields = {**fields, "running": True, "epochs": []}
        write_status(**self.fields)

    def log(self, type_, **f):
        if type_ == "epoch" and "rmse_moteur" in f:
            self.fields["epochs"].append(round(float(f["rmse_moteur"]), 3))
            write_status(**self.fields)

    def close(self):
        pass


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
    (OUT / "meta").mkdir(parents=True, exist_ok=True)
    index = load_index()
    todo = []
    for name in names:
        if name not in VARIANTS and name not in BASELINES:
            sys.exit(f"variante inconnue : {name}")
        for k in folds:
            for s in (seeds if name in VARIANTS else [0]):
                if run_key(name, k, s) not in index:
                    todo.append((name, k, s))
    spec = lambda n: VARIANTS[n] if n in VARIANTS else BASELINES[n]
    data_of = lambda n: (spec(n)["context"], spec(n)["delta"])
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
        done = time.time() - t_start
        status = LiveStatus(name=name, fold=fold, seed=seed, i=i, total=len(todo),
                            eta_s=done / (i - 1) * (len(todo) - i + 1) if i > 1 else None)
        if name in BASELINES:
            g = BASELINES[name]
            stats = lambda X: np.concatenate([window_features(X[:, -n:]) for n in g["spans"]], axis=1)
            w = engine_weights(data.eng_tr, g["alpha"]) if g["alpha"] else None
            reg = make_regressor(max_iter=g["iters"], learning_rate=g["lr"])
            reg.fit(stats(data.X_tr), cap_rul(data.rul_tr, g["cap"]), sample_weight=w)
            pred = reg.predict(stats(data.X_va))
            info = {"variant": name, "fold": fold, "seed": seed, **g}
        else:
            cfg = train_config(VARIANTS[name]["set"], preset=name, seed=seed, max_epochs=epochs, patience=patience,
                               stop_on="rmse_moteur")
            res, model = train_run(data, cfg, journal=status, device=device)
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
    write_status(running=False)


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
        limit = np.array([TEST_MAX[s] for s in sub], dtype=float)           # critère B : plages et plafonds du test, par jeu
        keep = rul <= limit
        row["rmse_B"] = evaluate_engines(np.minimum(p, limit)[keep], rul[keep], eng[keep])["rmse"]
        row["bias_B"] = evaluate_engines(np.minimum(p, limit)[keep], rul[keep], eng[keep])["bias"]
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
    out["per_fold_B"] = [p["rmse_B"] for p in per]
    return out


def report(names, folds, ref, seeds=None, subsets=False, criterion="A", limit=0):
    index = load_index()
    if not names:
        names = list(dict.fromkeys(i["variant"] for i in index.values()))
    rows = {n: summary(n, index, folds, seeds) for n in names}
    base = summary(ref, index, folds, seeds)
    main_key, fold_key = ("rmse_moteur", "per_fold") if criterion == "A" else ("rmse_B", "per_fold_B")
    print(f"Classement selon le critère {criterion} (A : validation façon test, neutre ; B : plages et plafonds du test par jeu)")
    print(f"{'variante':<24}{'A':>8}{'écart':>8}{'plis':>6}{'B':>8}{'écart':>8}{'plis':>6}{'biais A':>9}{'score A':>9}"
          f"{'par fenêtre':>13}{'court RMSE/biais':>19}{'long RMSE/biais':>18}")
    ordered = sorted(((n, r) for n, r in rows.items() if r), key=lambda x: x[1][main_key])
    for n, r in ordered[:limit or None]:
        cells = []
        for k, f in (("rmse_moteur", "per_fold"), ("rmse_B", "per_fold_B")):
            d = wins = ""
            if base and n != ref:
                diff = np.array(r[f]) - np.array(base[f])
                d, wins = f"{diff.mean():+.2f}", f"{int((diff < 0).sum())}/{len(diff)}"
            cells.append(f"{r[k]:>8.2f}{d:>8}{wins:>6}")
        print(f"{n:<24}{cells[0]}{cells[1]}{r['bias_moteur']:>+9.1f}{r['score_moteur']:>9.0f}{r['rmse']:>13.2f}"
              f"{r['rmse_court']:>12.1f} /{r['bias_court']:>+5.1f}{r['rmse_long']:>11.1f} /{r['bias_long']:>+5.1f}")
        if subsets:
            print(" " * 24 + "  ".join(f"{fd} {r[fd]:.2f}" for fd in SUBSETS) + f"   ensemble des graines {r['ensemble']:.2f}")
    missing = [n for n, r in rows.items() if not r]
    if missing:
        print(f"(incomplètes sur ces plis : {', '.join(missing)})")


# ---------------------------------------------------------------------------------------------------------------------
# Évaluation finale : entraînement sur toutes les données, test lu une seule fois, à la toute fin de la campagne
def final_epochs(name, index):
    """Nombre d'époques imposé au final : médiane des meilleures époques de tous les entraînements de validation."""
    e = [i["best_epoch"] for i in index.values() if i["variant"] == name]
    if not e:
        sys.exit(f"{name} : aucun entraînement de validation, impossible de fixer le nombre d'époques")
    return int(round(float(np.median(e))))


def final(names, seeds, device, epochs, patience):
    """Entraîne chaque variante sur tout l'entraînement et enregistre ses prédictions de test (final/<nom>__seedS.npy).
    Une prédiction déjà enregistrée n'est jamais refaite."""
    from cmapss.baseline import make_regressor, window_features
    from cmapss.data import load_all
    from cmapss.loader import DELTA_FEATURES, _prepare, load_test_data
    from cmapss.metrics import engine_weights
    from cmapss.normalisation import ConditionScaler
    from cmapss.train import RunData, predict, train_config, train_run
    from cmapss.windows import FEATURES, cap_rul, make_windows

    dest = OUT / "final"
    dest.mkdir(parents=True, exist_ok=True)
    index, train = load_index(), load_all("train")
    for name in names:
        spec = VARIANTS[name] if name in VARIANTS else BASELINES[name]
        todo = [s for s in (seeds if name in VARIANTS else [0]) if not (dest / f"{name}__seed{s}.npy").exists()]
        if not todo:
            print(f"{name} : déjà évalué, rien à refaire", flush=True)
            continue
        feats = FEATURES + DELTA_FEATURES if spec["delta"] else FEATURES
        scaler = ConditionScaler().fit(train)
        w = make_windows(_prepare(train, scaler, feats), "train", features=feats, context=spec["context"])
        td = load_test_data(features=feats, train=train, context=spec["context"])
        np.savez_compressed(dest / "test.npz", rul=td.windows.rul, sub=td.subsets.astype(str),
                            eng=np.asarray(td.windows.engine_id).astype(str))
        for s in todo:
            status = LiveStatus(name=name, fold=4, seed=s, i=1 + sum(1 for _ in dest.glob("*__seed*.npy")),
                                total=sum(len(seeds) if n in VARIANTS else 1 for n in names), eta_s=None)
            if name in BASELINES:
                stats = lambda X: np.concatenate([window_features(X[:, -n:]) for n in spec["spans"]], axis=1)
                wt = engine_weights(w.engine_id, spec["alpha"]) if spec["alpha"] else None
                reg = make_regressor(max_iter=spec["iters"], learning_rate=spec["lr"])
                reg.fit(stats(w.X), cap_rul(w.rul, spec["cap"]), sample_weight=wt)
                pred = reg.predict(stats(td.windows.X))
            else:
                n_ep = final_epochs(name, index)
                cfg = train_config(spec["set"], preset=name, seed=s, max_epochs=epochs, patience=patience, stop_on="rmse_moteur")
                data = RunData(X_tr=w.X, rul_tr=w.rul, reg_tr=w.regime, eng_tr=w.engine_id)
                _, model = train_run(data, cfg, journal=status, device=device, fixed_epochs=n_ep)
                pred, _ = predict(model, td.windows.X, device, cap=cfg.cap)
            np.save(dest / f"{name}__seed{s}.npy", np.asarray(pred, dtype=np.float32))
            print(f"{name} graine {s} : prédictions de test enregistrées", flush=True)
    write_status(running=False)


def test_predictions(name):
    """{graine: prédictions de test} ; `a+b` : moyenne des ensembles de graines de a et de b."""
    if "+" in name:
        return {0: np.mean([np.mean(list(test_predictions(p).values()), axis=0) for p in name.split("+")], axis=0)}
    found = {int(f.stem.split("seed")[1]): np.load(f) for f in sorted((OUT / "final").glob(f"{name}__seed*.npy"))}
    if not found:
        sys.exit(f"{name} : pas de prédictions de test (lancer d'abord `final`)")
    return found


def test_report(names):
    z = np.load(OUT / "final" / "test.npz")
    rul, sub = z["rul"], z["sub"]
    limit = np.array([TEST_MAX[s] for s in sub], dtype=float)
    for criterion in ("A", "B"):
        print(f"\n=== Test, critère {criterion} " + ("(prédictions brutes)" if criterion == "A" else
              "(prédictions plafonnées à la plus grande RUL du test de chaque jeu : information tirée du test)") + " ===")
        print(f"{'variante':<28}{'graines':>8}" + "".join(f"{s:>9}" for s in SUBSETS) + f"{'total':>9}{'score':>9}{'biais':>8}"
              f"{'retards':>9}{'un modèle seul':>17}")
        for name in names:
            preds = test_predictions(name)
            clip = (lambda p: p) if criterion == "A" else (lambda p: np.minimum(p, limit))
            ens = clip(np.mean(list(preds.values()), axis=0))
            tot = evaluate(ens, rul)
            alone = [evaluate(clip(p), rul)["rmse"] for p in preds.values()]
            print(f"{name:<28}{len(preds):>8}" + "".join(f"{evaluate(ens[sub == s], rul[sub == s])['rmse']:>9.2f}" for s in SUBSETS)
                  + f"{tot['rmse']:>9.2f}{tot['score']:>9.0f}{tot['bias']:>+8.2f}{tot['late_rate']:>9.0%}"
                  + (f"{np.mean(alone):>10.2f} ± {np.std(alone):.2f}" if len(preds) > 1 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "report", "list", "final", "test-report"])
    ap.add_argument("--variants", default="", help="noms séparés par des virgules (vide : toutes pour report)")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default=None, help="graines (run : défaut 0 ; report : toutes celles disponibles)")
    ap.add_argument("--ref", default="ref")
    ap.add_argument("--subsets", action="store_true", help="report : détail par jeu et ensemble des graines")
    ap.add_argument("--criterion", choices=["A", "B"], default="A", help="report : critère de classement")
    ap.add_argument("--limit", type=int, default=0, help="report : nombre de lignes (0 = toutes)")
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
    elif a.action == "final":
        final(names, seeds or [0, 1, 2, 3, 4], a.device, a.epochs, a.patience)
    elif a.action == "test-report":
        test_report(names)
    else:
        report(names, folds, a.ref, seeds, a.subsets, a.criterion, a.limit)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")        # sorties redirigées sous Windows : λ, accents
    main()
