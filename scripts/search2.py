"""Recherche de réglages de la deuxième campagne : variantes autour d'un point de départ, tri sur quelques plis, puis les
meilleures sont croisées et modifiées (génération après génération). Reprise possible : un entraînement fait n'est pas refait.

    .\\.venv\\Scripts\\python.exe scripts\\search2.py --family wnet --start w_age --minutes 60

Le tri se fait sur le découpage A seulement ; les finalistes sont confirmés ailleurs (B et C), avec `campaign2.py`.
"""
import argparse
import hashlib
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import campaign2 as c2
from cmapss import gravite, memory
from cmapss.traj import reference, score, val_rows

SPACES = {
    "wnet": {
        "inputs": ["base+delta+age", "base+delta+age", "delta+age"], "context": [60, 90, 120, 160, 200],
        "channels": [[8, 16], [16, 32], [24, 48], [32, 64], [48, 96]], "hidden": [16, 32, 48, 64, 96],
        "kernel": [3, 5, 7, 9], "arch": ["gru", "gru", "attn", "gru2"], "dropout": [0.0, 0.1, 0.2],
        "cap": [150, 175, 200, 225], "lam": [0.0, 0.05, 0.2], "lr": [0.001, 0.002, 0.003, 0.005, 0.008],
        "batch": [64, 128, 256, 512], "epochs": [3, 4, 5, 6, 8, 10, 14], "horizon": [0, 0, 20],
        "weight_decay": [0.0, 0.001, 0.01, 0.05], "bias_noise": [0.2, 0.4, 0.6, 0.8, 1.2],
        "input_noise": [0.0, 0.05, 0.1, 0.2], "ema": [0.99, 0.999], "warp": [0.0, 0.1, 0.2, 0.35],
        "bins": [0, 0, 40, 80], "sigma": [1.0, 1.5, 2.5], "engine_alpha": [0.0, 0.0, 0.5],
        "channel_drop": [0.0, 0.0, 0.05, 0.15], "age_noise": [0.0, 0.0, 0.05, 0.15], "mixup": [0.0, 0.0, 0.2, 0.6],
    },
    "seq": {
        "inputs": ["base+delta+age", "base+delta+age", "delta+age"], "body": ["gru", "gru", "tcn"],
        "channels": [24, 32, 48, 64, 96], "hidden": [24, 32, 48, 64, 96, 128], "layers": [1, 1, 2],
        "kernel": [3, 5, 7], "blocks": [4, 5, 6, 7], "dropout": [0.0, 0.1, 0.2, 0.35], "cap": [150, 175, 200, 225],
        "lam": [0.0, 0.05, 0.2], "lr": [0.001, 0.002, 0.004, 0.008], "batch": [12, 24, 48],
        "epochs": [60, 90, 130, 180, 250], "weight_decay": [0.001, 0.01, 0.05, 0.15],
        "bias_noise": [0.0, 0.2, 0.4, 0.7, 1.0], "input_noise": [0.0, 0.05, 0.15, 0.3], "ema": [0.98, 0.99, 0.995],
        "warp": [0.0, 0.1, 0.15, 0.25, 0.4], "engine_weight": [0.0, 0.5, 1.0],
        "channel_drop": [0.0, 0.0, 0.05, 0.15], "age_noise": [0.0, 0.0, 0.05, 0.15],
    },
}
SPACES["attn"] = {**SPACES["seq"], "body": ["attn"], "hidden": [24, 32, 48, 64, 96], "layers": [1, 2, 3],
                  "lr": [0.0005, 0.001, 0.002, 0.004]}
# Familles « en tableau » : l'espace mêle réglages de la méthode (`params.`) et préparation des variables
_TAB = {"cap": [135, 150, 165, 180], "alpha": [0.0, 0.0, 0.5, 1.0],
        "spans": [[10, 30, 60, 120], [10, 30, 60, 120], [5, 15, 40, 100], [10, 30, 60, 120, 200], [20, 60, 160], [15, 50]],
        "groups": [["age", "full", "ewm", "start"], ["age", "full", "ewm", "start"], ["age", "full"], ["age", "ewm"],
                   ["age"], ["age", "full", "ewm"], ["age", "full", "ewm", "start", "cond"]]}
SPACES["lgb"] = {**_TAB, "params.n_estimators": [800, 1500, 2500, 4000], "params.learning_rate": [0.005, 0.01, 0.015, 0.03],
                 "params.num_leaves": [7, 15, 31, 63], "params.min_child_samples": [50, 200, 500, 1000],
                 "params.colsample_bytree": [0.1, 0.2, 0.3, 0.6], "params.subsample": [0.5, 0.8],
                 "params.reg_lambda": [0.0, 1.0, 5.0, 20.0, 50.0]}
SPACES["xgb"] = {**_TAB, "params.n_estimators": [800, 1500, 2500, 4000], "params.learning_rate": [0.005, 0.01, 0.015, 0.03],
                 "params.max_depth": [3, 4, 5, 6, 8], "params.min_child_weight": [10, 50, 200, 600],
                 "params.colsample_bytree": [0.1, 0.2, 0.3, 0.6], "params.subsample": [0.5, 0.8],
                 "params.reg_lambda": [0.0, 1.0, 5.0, 20.0, 50.0]}
SPACES["cat"] = {**_TAB, "params.iterations": [1500, 3000, 5000, 8000], "params.learning_rate": [0.01, 0.02, 0.03, 0.06],
                 "params.depth": [4, 5, 6, 7, 8], "params.l2_leaf_reg": [1.0, 5.0, 15.0, 40.0],
                 "params.random_strength": [0.5, 1.0, 3.0]}
SPACES["mlp"] = {**_TAB, "params.width": [128, 256, 384], "params.depth": [1, 2, 3, 4],
                 "params.dropout": [0.1, 0.2, 0.3, 0.4], "params.epochs": [5, 8, 12, 18, 25],
                 "params.lr": [0.0005, 0.001, 0.002, 0.004], "params.batch": [512, 1024, 2048],
                 "params.bias_noise": [0.0, 0.05, 0.1, 0.2], "params.input_noise": [0.0, 0.05, 0.15, 0.3], "params.clip_z": [4.0, 8.0, 15.0],
                 "params.cap": [150, 160, 180], "params.weight_decay": [0.01, 0.05, 0.2]}


# valeurs prises quand un réglage n'est pas écrit (voir cmapss/tab.py ; 1.0 est la valeur par défaut de CatBoost)
TAB_DEFAULTS = {"mlp": {"width": 256, "depth": 3, "dropout": 0.2, "epochs": 20, "lr": 0.002, "batch": 1024, "cap": 160,
                        "bias_noise": 0.0, "input_noise": 0.05, "clip_z": 8.0, "weight_decay": 0.05, "ema": 0.995},
                "cat": {"random_strength": 1.0}}


# Deuxième tour : les meilleurs réglages du premier touchaient ces bords de grille
WIDER = {"wnet": {"lr": [0.0005], "input_noise": [0.3, 0.4], "engine_alpha": [1.0]},
         "seq": {"epochs": [350], "batch": [6], "kernel": [2]},
         "mlp": {"params.lr": [0.008], "params.depth": [5, 6], "params.width": [512, 768], "params.bias_noise": [0.3, 0.4],
                 "params.input_noise": [0.5], "params.clip_z": [2.5, 3.0], "params.weight_decay": [0.001, 0.003],
                 "params.dropout": [0.0, 0.05]}}


# Recherches guidées par une note de gravité : la faute d'entraînement et ses réglages entrent dans l'espace
_GRAV = {"loss": ["grav", "grav", "grav", "mse"], "grav_h": [10.0, 20.0, 30.0, 50.0], "grav_c": [5.0, 10.0, 20.0, 40.0],
         "grav_late": [1.0, 1.5, 2.0, 3.0], "grav_mix": [0.0, 0.0, 0.3, 1.0, 3.0]}
_FLOOR = {"A": [0.0, 0.0, 0.0, 2.0], "B": [5.0, 5.0, 5.0, 3.0, 8.0]}


def grave_space(family, metric):
    space = dict(SPACES[family])
    tab = family in ("lgb", "xgb", "cat", "mlp")
    extra = {**_GRAV, "grav_floor": _FLOOR[metric]}
    if family == "xgb":
        extra.pop("grav_mix")
    space.update({("params." + k if tab else k): v for k, v in extra.items()})
    space["cap"] = [100, 125, 150, 175, 200] if not tab else [100, 120, 135, 150, 170]
    if "params.cap" in space:                                  # le perceptron impose son plafond : mêmes choix
        space["params.cap"] = space["cap"]
    return space


def get(spec, key):
    if key.startswith("params."):
        return spec["params"].get(key[7:])
    return spec.get(key)


def put(spec, key, value):
    if key.startswith("params."):
        spec["params"][key[7:]] = value
    else:
        spec[key] = value


def clone(spec):
    return json.loads(json.dumps(spec))


def mutate(spec, space, rng, n_changes):
    out = clone(spec)
    for key in rng.choice(list(space), size=min(n_changes, len(space)), replace=False):
        put(out, str(key), space[str(key)][rng.integers(len(space[str(key)]))])
    if out.get("kind") == "tab" and "params.cap" in space:
        out["cap"] = out["params"].setdefault("cap", out["cap"])   # le perceptron lit son plafond dans ses réglages
    return out


def cross(a, b, space, rng):
    out = clone(a)
    for key in space:
        if rng.random() < 0.5 and get(b, key) is not None:
            put(out, key, clone(get(b, key)))
    return out


def ident(family, spec):
    return f"x{family}_{hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]}"


def canonical(spec):
    """Le réglage tel que le modèle le lit (valeurs par défaut écrites, réglages sans effet retirés), pour ne pas
    entraîner deux fois la même chose sous deux noms."""
    spec = clone(spec)
    kind = spec.pop("kind", None)
    if kind in ("seq", "wnet"):
        if kind == "seq":
            from cmapss.seqnet import SeqConfig as Config
        else:
            from cmapss.wnet import WNetConfig as Config
        spec = {**asdict(Config()), **spec}
        if kind == "seq":
            spec.pop("layers" if spec["body"] == "tcn" else "blocks")
        else:
            spec["horizon"] = spec["horizon"] or spec["epochs"]
            if not spec["bins"]:
                spec.pop("sigma")
    if kind == "tab":
        spec["params"] = {**TAB_DEFAULTS.get(spec["learner"], {}), **spec["params"]}
        if spec["params"].get("loss") != "grav":
            spec["params"] = {k: v for k, v in spec["params"].items() if k != "loss" and not k.startswith("grav_")}
    elif kind in ("seq", "wnet") and spec["loss"] != "grav":
        spec = {k: v for k, v in spec.items() if k != "loss" and not k.startswith("grav_")}
    return json.dumps({"kind": kind, **spec}, sort_keys=True)


def best_distinct(scores, specs, n):
    """Les `n` meilleurs essais réussis, un seul par réglage réellement différent."""
    out, seen = [], set()
    for name in sorted(scores, key=scores.get):
        key = canonical(specs[name])
        if np.isfinite(scores[name]) and key not in seen:
            out.append(name)
            seen.add(key)
        if len(out) == n:
            break
    return out


def evaluate(name, spec, folds, device, metric="rmse"):
    """Erreur moyenne sur les plis (entraîne ce qui manque) : RMSE « façon test », ou note de gravité A ou B des annonces
    recalées (la fonction de chaque pli apprise sur les autres)."""
    values, whole = [], np.full(len(reference().rul), np.nan)
    for k in folds:
        out = c2.path_of("A", name, k, 0)
        if not out.exists():
            pred, info, _ = c2.fit(spec, "A", k, 0, device)
            full = np.full(len(reference().rul), np.nan, dtype=np.float32)
            full[val_rows("A", k)] = pred
            m = score(full, "A", folds=[k])
            info.update(spec=spec, split="A", fold=k, seed=0, rmse=m["rmse"], rmse_125=m["rmse_125"], bias=m["bias"])
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, np.asarray(pred, dtype=np.float32))
            out.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
        values.append(json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["rmse"])
        whole[val_rows("A", k)] = np.load(out)
    if metric == "rmse":
        return float(np.mean(values))
    floor = gravite.NOTES[metric]
    folds = list(folds)
    return float(gravite.fold_notes(gravite.recalibrate(whole, "A", floor, folds), "A", folds, floor).mean())


def say(text):
    print(f"{time.strftime('%H:%M')} {text}", flush=True)


def search(family, start, minutes, folds, population, elite, device, seed, top, wider=False, metric="rmse"):
    space = dict(SPACES[family]) if metric == "rmse" else grave_space(family, metric)
    tag = "" if metric == "rmse" else "g" + metric.lower()
    if wider:
        for key, values in WIDER[family].items():
            space[key] = space[key] + values
    exps = c2.experiments()
    base = [clone(exps[n]) for n in start]
    store = c2.OUT / "exps" / f"search_{family}{'_' + tag if tag else ''}.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    known = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    log = c2.OUT / "logs" / f"search_{family}{'_' + tag if tag else ''}.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, len(known)])               # à la reprise, d'autres tirages
    spent = 0.0                                                  # secondes déjà dépensées avant une interruption
    if log.exists():
        spent = sum(float(line.split(";")[3]) for line in log.read_text(encoding="utf-8").splitlines() if line)
    scores, failures, idle = {}, [], []
    memory.limit_gpu(device)

    def run_one(name, spec, origin):
        known[name] = spec
        store.write_text(json.dumps(known, indent=0), encoding="utf-8")
        t0 = time.perf_counter()
        try:
            r, waited = memory.patiently(lambda: evaluate(name, spec, folds, device, metric), log=say)
        except Exception:                                        # réglage impossible (mémoire...) : on passe
            traceback.print_exc()
            print(f"ECHEC {name}", flush=True)
            scores[name] = float("inf")
            failures.append(name)
            if len(failures) >= 6:                               # tout échoue : l'état du processus est en cause
                raise SystemExit("6 échecs de suite : à relancer (reprise automatique)")
            return
        failures.clear()
        idle.append(waited)
        scores[name] = r
        best = min(scores.values())
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{name};{r:.4f};{origin};{time.perf_counter() - t0 - waited:.0f};{json.dumps(spec)}\n")
        print(f"{len(scores):4d} {name} {r:.3f} (meilleur {best:.3f}) {origin}{memory.report()}", flush=True)

    t_end = time.time() + max(0.0, minutes * 60 - spent)
    if spent:
        say(f"reprise : {spent / 60:.0f} min déjà faites sur {minutes:.0f}")
    for n, spec in zip(start, base):
        run_one(n, spec, "départ")
    for name, spec in list(known.items()):                       # reprise : les réglages déjà essayés
        if name not in scores and all(c2.path_of("A", name, k, 0).exists() for k in folds):
            scores[name] = evaluate(name, spec, folds, device, metric)
    allspecs = {**{n: s for n, s in zip(start, base)}, **known}
    tried = {canonical(s) for s in allspecs.values()}
    while time.time() < t_end + sum(idle):                       # l'attente de mémoire ne compte pas
        ranked = best_distinct(scores, allspecs, elite)
        for _ in range(200):
            if len(scores) - len(base) < population:                 # premières variantes : autour des points de départ
                parent = base[rng.integers(len(base))]
                child, origin = mutate(parent, space, rng, int(rng.integers(1, 5))), "autour"
            elif rng.random() < 0.5 and len(ranked) > 1:
                i, j = rng.choice(len(ranked), 2, replace=False)
                child = mutate(cross(allspecs[ranked[i]], allspecs[ranked[j]], space, rng), space, rng, int(rng.integers(0, 3)))
                origin = "croisement"
            else:
                parent = allspecs[ranked[int(rng.integers(len(ranked)) * rng.random())]]
                child, origin = mutate(parent, space, rng, int(rng.integers(1, 4))), "mutation"
            if canonical(child) not in tried:
                break
        tried.add(canonical(child))
        name = ident(family + tag, child)
        allspecs[name] = child
        run_one(name, child, origin)
    finalists = best_distinct(scores, allspecs, top)
    print(f"\nFinalistes sur les plis {folds} : " + ", ".join(f"{n} {scores[n]:.3f}" for n in finalists), flush=True)
    for n in finalists:                                          # les meilleurs sur les 5 plis
        r, _ = memory.patiently(lambda: evaluate(n, allspecs[n], range(5), device, metric), log=say)
        print(f"5 plis : {n} {r:.3f}  {json.dumps(allspecs[n])}{memory.report()}", flush=True)
    print("TERMINE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=list(SPACES), required=True)
    ap.add_argument("--start", required=True, help="essais de départ, séparés par des virgules")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--population", type=int, default=30, help="variantes tirées autour du départ avant de croiser")
    ap.add_argument("--elite", type=int, default=8)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wider", action="store_true", help="grille élargie (deuxième tour)")
    ap.add_argument("--metric", choices=["rmse", "A", "B"], default="rmse", help="note qui guide la recherche")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    search(a.family, a.start.split(","), a.minutes, [int(x) for x in a.folds.split(",")], a.population, a.elite,
           a.device, a.seed, a.top, a.wider, a.metric)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
