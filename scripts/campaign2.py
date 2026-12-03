"""Banc d'essai de la deuxième campagne d'amélioration (docs/amelioration2.md).

    .\\.venv\\Scripts\\python.exe scripts\\campaign2.py run --exps w_delta,t_gb1 --splits A
    .\\.venv\\Scripts\\python.exe scripts\\campaign2.py report --split A --ref ref

Chaque essai enregistre ses prédictions à tous les cycles des moteurs de validation (data/processed/campaign2/, ignoré par
Git). Un entraînement déjà fait est sauté : on peut interrompre et reprendre. **Le jeu de test n'est jamais lu**, sauf par
les actions `final` et `test-report`, réservées à la toute fin.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from cmapss import memory
from cmapss.data import PROCESSED, SUBSETS
from cmapss.metrics import phm_penalty
from cmapss.traj import BINS, N_FOLDS, bootstrap_diff, reference, score, table, train_ends, val_rows

OUT = PROCESSED / "campaign2"
SPANS = [10, 30, 60, 120]


def w(**p):
    """Réseau à fenêtre (cmapss.wnet.WNetConfig)."""
    return {"kind": "wnet", **p}


def s(**p):
    """Modèle séquentiel sur toute la vie (cmapss.seqnet.SeqConfig)."""
    return {"kind": "seq", **p}


def sim(**p):
    """Méthode par ressemblance (cmapss.similarity)."""
    return {"kind": "sim", **p}


def t(learner, params, spans=SPANS, delta=True, groups=(), cap=150, alpha=0.0):
    """Méthode « en tableau » (cmapss.tab)."""
    return {"kind": "tab", "learner": learner, "params": params, "spans": list(spans), "delta": delta,
            "groups": list(groups), "cap": cap, "alpha": alpha}


HGB = {"max_iter": 600, "learning_rate": 0.04}
LGB = {"n_estimators": 1500, "learning_rate": 0.015, "num_leaves": 31, "min_child_samples": 200, "colsample_bytree": 0.3,
       "subsample": 0.8, "subsample_freq": 1, "reg_lambda": 5.0}
XGB = {"n_estimators": 1500, "learning_rate": 0.015, "max_depth": 6, "min_child_weight": 50, "colsample_bytree": 0.3,
       "subsample": 0.8, "reg_lambda": 5.0}
CAT = {"iterations": 3000, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 5.0}

EXPS = {
    # reproductions de la première campagne (même réglage ; 4 passages sur un cosinus de 20, comme son modèle final)
    "w_delta": w(inputs="base+delta", epochs=4, horizon=20),
    "t_gb1": t("hgb", HGB),
    # l'âge du moteur
    "w_age": w(inputs="base+delta+age", epochs=4, horizon=20),
    "t_gb1_age": t("hgb", HGB, groups=["age"]),
    # cosinus étalé exactement sur les passages
    "w_e8": w(inputs="base+delta", epochs=8),
    "w_age_e8": w(inputs="base+delta+age", epochs=8),
    # autres méthodes à arbres, puis plus de variables
    "t_lgb_age": t("lgb", LGB, groups=["age"]),
    "t_lgb_all": t("lgb", LGB, groups=["age", "full", "ewm", "start"]),
    "t_xgb_all": t("xgb", XGB, groups=["age", "full", "ewm", "start"]),
    "t_cat_all": t("cat", CAT, groups=["age", "full", "ewm", "start"]),
    "t_mlp_all": t("mlp", {"epochs": 8, "bias_noise": 0.1}, groups=["age", "full", "ewm", "start"]),
    # part des vols faits dans chaque condition (autre information tirée de l'historique)
    "t_xgb_cond": t("xgb", XGB, groups=["age", "full", "ewm", "start", "cond"]),
    # modèles séquentiels sur toute la vie
    "s_gru": s(),
    "s_tcn": s(body="tcn"),
    "s_gru_noage": s(inputs="base+delta"),
    # le modèle séquentiel progressait encore à 60 passages
    "s_gru_e120": s(epochs=120), "s_gru_e220": s(epochs=220), "s_tcn_e150": s(body="tcn", epochs=150),
    # attention causale sur toute la vie
    "s_attn": s(body="attn", epochs=100, hidden=64, layers=2, kernel=3, dropout=0.2, lr=2e-3),
    "s_attn_b12": s(body="attn", epochs=150, hidden=48, layers=1, kernel=3, dropout=0.2, lr=3e-3, batch=12),
    # par ressemblance
    "r_base": sim(),
    "r_k30": sim(k=30), "r_k300": sim(k=300), "r_l30": sim(length=30), "r_l120": sim(length=120, stride=5),
    "r_age0": sim(age_weight=0.0), "r_age3": sim(age_weight=3.0), "r_h1": sim(n_extra=0), "r_h5": sim(n_extra=4),
}


def experiments():
    """Les essais déclarés ici, ceux retenus à la fin (docs/campagne2_modeles.json) et ceux des recherches automatiques
    (data/processed/campaign2/exps/*.json)."""
    out = dict(EXPS)
    kept = ROOT / "docs" / "campagne2_modeles.json"
    for f in ([kept] if kept.exists() else []) + sorted((OUT / "exps").glob("*.json")):
        out.update(json.loads(f.read_text(encoding="utf-8")))
    return out


# ---------------------------------------------------------------------------------------------------------------------
def path_of(split, name, fold, seed):
    return OUT / "pred" / split / f"{name}__f{fold}__s{seed}.npy"


class _Features:
    """Variables en tableau : une seule préparation gardée en mémoire à la fois (plusieurs centaines de Mo)."""

    def __init__(self):
        self.key = self.value = None

    def get(self, split, fold, spec):
        from cmapss.tab import build
        key = (split, str(fold), tuple(spec["spans"]), spec["delta"], tuple(spec["groups"]))
        if key != self.key:
            self.value = None
            self.value = build(table(split, fold), spec["spans"], spec["delta"], spec["groups"])
            self.key = key
        return self.value


FEATURES = _Features()


def fit(spec, split, fold, seed, device):
    """Entraîne un essai sur les moteurs hors du pli. Renvoie (prédictions de validation, infos, fonction `autre table`)."""
    tab = table(split, fold)
    ends = train_ends(tab, split, fold)
    rows = None if fold == "all" else val_rows(split, fold)
    spec = dict(spec)
    kind = spec.pop("kind")
    fraction = spec.pop("fraction", 1.0)                     # courbe d'apprentissage : une partie des moteurs seulement
    if fraction < 1:
        engines = np.unique(tab.engine[ends])
        keep = np.random.default_rng([seed, 99]).choice(engines, int(round(fraction * len(engines))), replace=False)
        ends = ends[np.isin(tab.engine[ends], keep)]
    if kind == "wnet":
        from cmapss.wnet import WNetConfig, train
        cfg = WNetConfig(**{**spec, "seed": seed, "channels": tuple(spec.get("channels", (16, 32)))})
        _, info, predict = train(tab, ends, cfg, device=device, val=rows)
        pred = None if rows is None else predict(rows)
        return pred, info, lambda other: predict(np.arange(len(other.rul)), other)
    if kind == "seq":
        from cmapss.seqnet import SeqConfig, train
        cfg = SeqConfig(**{**spec, "seed": seed})
        engines = np.unique(tab.engine[ends])
        _, info, predict = train(tab, engines, cfg, device=device, val=rows)
        pred = None if rows is None else predict(rows)
        return pred, info, lambda other: predict(np.arange(len(other.rul)), other)
    if kind == "tab":
        from cmapss.metrics import engine_weights
        from cmapss.tab import build, fit_predict
        X, offset = FEATURES.get(split, fold, spec)
        y = np.minimum(tab.rul[ends], spec["cap"])
        weight = engine_weights(tab.engine[ends], spec["alpha"]) if spec["alpha"] else None
        Xtr = X[ends]
        Xva = X[rows] if rows is not None else X[:1]
        pred, predict, info = fit_predict(Xtr, y, Xva, spec["learner"], spec["params"], seed=seed, weight=weight,
                                          device=device, offset_col=offset)
        del Xtr

        def other(tb):
            Z, _ = build(tb, spec["spans"], spec["delta"], spec["groups"])
            return np.asarray(predict(Z), dtype=np.float32)

        return (None if rows is None else pred), info, other
    if kind == "sim":
        from cmapss.similarity import predict
        pred, info = (None, {"seconds": 0.0}) if rows is None else predict(tab, ends, rows, device=device, **spec)

        def other(tb):
            return predict(tab, ends, np.arange(len(tb.rul)), query=tb, device=device, **spec)[0]

        return pred, info, other
    raise ValueError(f"genre d'essai inconnu : {kind}")


def run(names, splits, folds, seeds, device):
    exps = experiments()
    unknown = [n for n in names if n not in exps]
    if unknown:
        sys.exit(f"essais inconnus : {unknown}")
    todo = [(sp, k, n, sd) for sp in splits for n in names for k in folds for sd in seeds
            if not path_of(sp, n, k, sd).exists()]
    # par pli et par préparation de variables, pour ne pas refaire le même tableau
    order = {n: i for i, n in enumerate(names)}
    key = lambda x: (x[0], str((exps[x[2]].get("spans"), exps[x[2]].get("delta"), exps[x[2]].get("groups"))), x[1], order[x[2]], x[3])
    if all(exps[n]["kind"] == "tab" for n in names):
        todo.sort(key=key)
    print(f"{len(todo)} entraînements à faire", flush=True)
    memory.limit_gpu(device)
    start, failed = time.time(), set()
    for i, (sp, k, n, sd) in enumerate(todo, 1):
        if n in failed:
            continue
        try:
            (pred, info, _), _ = memory.patiently(lambda: fit(exps[n], sp, k, sd, device))
        except Exception:                                    # un essai qui plante ne doit pas arrêter la file
            traceback.print_exc()
            print(f"ECHEC {n} ({sp}, pli {k})", flush=True)
            failed.add(n)
            continue
        out = path_of(sp, n, k, sd)
        out.parent.mkdir(parents=True, exist_ok=True)
        tab, rows = reference(), val_rows(sp, k)
        full = np.full(len(tab.rul), np.nan, dtype=np.float32)
        full[rows] = pred
        m = score(full, sp, folds=[k])
        info.update(spec=exps[n], split=sp, fold=k, seed=sd, rmse=m["rmse"], rmse_125=m["rmse_125"], bias=m["bias"])
        np.save(out, np.asarray(pred, dtype=np.float32))
        out.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
        el = time.time() - start
        print(f"[{i}/{len(todo)}] {sp} {n} pli {k} graine {sd} : RMSE {m['rmse']:.2f} (6-125 : {m['rmse_125']:.2f}, "
              f"biais {m['bias']:+.1f}), {info['seconds']:.0f} s, reste ~{el / i * (len(todo) - i) / 60:.0f} min{memory.report()}", flush=True)
    print("TERMINE", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def seeds_of(split, name, folds):
    found = [{int(f.stem.rsplit("__s", 1)[1]) for f in (OUT / "pred" / split).glob(f"{name}__f{k}__s*.npy")} for k in folds]
    return sorted(set.intersection(*found)) if found else []


def parts(name):
    """`a`, `a+b` ou `0.7*a+0.3*b` -> [(poids, essai)]."""
    out = []
    for part in name.split("+"):
        wgt, _, base = part.rpartition("*")
        out.append((float(wgt) if wgt else 1.0, base))
    return out


def blend(weights, pred_of):
    """Moyenne pondérée d'un mélange {essai: poids} ; `pred_of(essai)` donne ses prédictions."""
    return sum(w * pred_of(n) for n, w in weights.items()) / sum(weights.values())


def oof(name, split, folds=range(N_FOLDS), seeds=None):
    """Prédictions hors pli d'un essai (moyenne des graines communes aux plis), ou None s'il est incomplet.

    `a+b` : moyenne ; `0.7*a+0.3*b` : moyenne pondérée."""
    folds = list(folds)
    if "+" in name or "*" in name:
        total, weights = None, 0.0
        for wgt, base in parts(name):
            p = oof(base, split, folds, seeds)
            if p is None:
                return None
            total = wgt * p if total is None else total + wgt * p
            weights += wgt
        return total / weights
    use = seeds_of(split, name, folds)
    if seeds is not None:
        use = [x for x in use if x in seeds]
    if not use:
        return None
    full = np.full(len(reference().rul), np.nan, dtype=np.float64)
    for k in folds:
        full[val_rows(split, k)] = np.mean([np.load(path_of(split, name, k, x)) for x in use], axis=0)
    return full


def report(names, split, ref, folds, subsets=False, bins=False, limit=0, boot=False, seeds=None):
    if not names:
        names = sorted({f.stem.split("__f")[0] for f in (OUT / "pred" / split).glob("*.npy")})
    rows = []
    for n in names:
        p = oof(n, split, folds, seeds)
        if p is None:
            continue
        m = score(p, split, folds)
        m.update(name=n, pred=p, seeds=len(seeds_of(split, n, folds)) if "+" not in n else 0)
        rows.append(m)
    base_p = oof(ref, split, folds, seeds) if ref else None
    base = score(base_p, split, folds) if base_p is not None else None
    print(f"Découpage {split}, plis {list(folds)} : RMSE « façon test » ; écarts contre {ref}")
    print(f"{'essai':<44}{'graines':>8}{'RMSE':>8}{'écart':>8}{'plis':>6}{'6-125':>8}{'écart':>8}{'biais':>7}{'PHM':>8}")
    for m in sorted(rows, key=lambda m: m["rmse"])[:limit or None]:
        d = wins = d125 = ""
        if base is not None and m["name"] != ref:
            diff = np.array(m["per_fold"]) - np.array(base["per_fold"])
            d, wins = f"{diff.mean():+.2f}", f"{int((diff < 0).sum())}/{len(diff)}"
            d125 = f"{m['rmse_125'] - base['rmse_125']:+.2f}"
        line = (f"{m['name']:<44}{m['seeds'] or '-':>8}{m['rmse']:>8.2f}{d:>8}{wins:>6}{m['rmse_125']:>8.2f}{d125:>8}"
                f"{m['bias']:>+7.1f}{m['phm']:>8.0f}")
        if boot and base is not None and m["name"] != ref and len(folds) == N_FOLDS:
            _, lo, hi = bootstrap_diff(m["pred"], base_p, split)
            line += f"   IC95 [{lo:+.2f} ; {hi:+.2f}]"
        print(line)
        if subsets:
            print(" " * 8 + "  ".join(f"{x} {m[x]:.2f}" for x in SUBSETS))
        if bins:
            print(" " * 8 + "  ".join(f"{k[3:]}+:{v:.1f}" for k, v in m.items() if k.startswith("bin")))


# ---------------------------------------------------------------------------------------------------------------------
# Évaluation finale : entraînement sur toutes les données, test lu une seule fois, à la toute fin de la campagne
def final(names, seeds, device):
    """Entraîne chaque essai sur tout l'entraînement et enregistre ses prédictions à tous les cycles de test."""
    exps = experiments()
    dest = OUT / "final"
    dest.mkdir(parents=True, exist_ok=True)
    memory.limit_gpu(device)
    for n in names:
        for sd in seeds:
            out = dest / f"{n}__s{sd}.npy"
            if out.exists():
                print(f"{n} graine {sd} : déjà fait", flush=True)
                continue
            def job():
                _, info, other = fit(exps[n], "A", "all", sd, device)
                return info, other(table(None, "test"))

            (info, pred), _ = memory.patiently(job)
            np.save(out, np.asarray(pred, dtype=np.float32))
            out.with_suffix(".json").write_text(json.dumps({**info, "spec": exps[n]}), encoding="utf-8")
            print(f"{n} graine {sd} : prédictions de test enregistrées ({info['seconds']:.0f} s)", flush=True)
    print("TERMINE", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Lecture du test : une seule fois, sur une liste fermée {libellé: {essai: poids}} écrite et commitée avant
OLD_FINAL = "ancien modèle final (campagne 1)"
TEST_MAX = {"FD001": 145, "FD002": 195, "FD003": 145, "FD004": 195}      # critère B : plus grande RUL du test de chaque jeu


def test_metrics(pred, true, sub):
    """Mesures d'une prédiction par moteur."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    d, urgent = pred - true, true < 30
    out = {x: float(np.sqrt(np.mean(d[sub == x] ** 2))) for x in SUBSETS}
    out.update(total=float(np.sqrt(np.mean(d ** 2))), score=float(phm_penalty(d).sum()), bias=float(d.mean()),
               late=float((d > 0).mean()), mae=float(np.abs(d).mean()), median=float(np.median(np.abs(d))),
               urgent=int(urgent.sum()), caught30=int((urgent & (pred < 30)).sum()),
               caught45=int((urgent & (pred < 45)).sum()), false_alarms=int(((true > 60) & (pred < 30)).sum()),
               worst_late=float(d[urgent].max()) if urgent.any() else 0.0)
    out["by_rul"] = {}
    for lo, hi in BINS:
        sel = (true >= lo) & (true <= hi)
        if sel.any():
            out["by_rul"][f"{lo}-{hi}"] = [int(sel.sum()), float(np.abs(d[sel]).mean())]
    return out


def paired_ci(pred, ref, true, sub, n=5000, seed=0):
    """RMSE(pred) − RMSE(ref) sur les mêmes moteurs, et intervalle à 95 % (moteurs retirés au hasard, jeu par jeu)."""
    a, b = (np.asarray(pred, float) - true) ** 2, (np.asarray(ref, float) - true) ** 2
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(sub == x), (n, int((sub == x).sum()))) for x in np.unique(sub)], axis=1)
    d = np.sqrt(a[idx].mean(1)) - np.sqrt(b[idx].mean(1))
    return float(np.sqrt(a.mean()) - np.sqrt(b.mean())), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def old_final(engine_id, true):
    """Prédictions de test du modèle officiel de la première campagne, remises dans l'ordre des moteurs."""
    base = PROCESSED / "campaign" / "final"
    z = np.load(base / "test.npz")
    order = {str(e): i for i, e in enumerate(z["eng"])}
    take = np.array([order[str(e)] for e in engine_id])
    if not np.allclose(z["rul"][take], true):
        raise RuntimeError("les moteurs de test ne correspondent pas à ceux de la première campagne")
    halves = [np.mean([np.load(f) for f in sorted(base.glob(f"{n}__seed*.npy"))], axis=0) for n in ("delta", "gb_delta_long")]
    return np.mean(halves, axis=0)[take]


def test_report(path):
    """Mesure sur le test les modèles de la liste fermée `path`, à côté du modèle officiel de la première campagne."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    tab = table(None, "test")
    last = tab.start + tab.length - 1                            # le test : une prédiction par moteur, au dernier vol connu
    true, sub = tab.rul[last].astype(float), np.array(SUBSETS)[tab.subset]
    seeds = {}

    def of(name):
        found = sorted((OUT / "final").glob(f"{name}__s*.npy"))
        if not found:
            sys.exit(f"{name} : pas de prédictions de test (lancer d'abord `final`)")
        seeds[name] = len(found)
        return np.mean([np.load(f)[last] for f in found], axis=0).astype(float)

    preds = {label: blend(w, of) for label, w in entries.items()}
    preds[OLD_FINAL] = old_final(tab.engine_id, true)
    limit = np.array([TEST_MAX[x] for x in sub], dtype=float)
    result = {"seeds": seeds, "engines": int(len(true))}
    for criterion in ("A", "B"):
        print(f"\n=== Test, critère {criterion} " + ("(prédictions brutes)" if criterion == "A" else
              "(plafonnées à la plus grande RUL du test de chaque jeu : information tirée du test)") + " ===")
        print(f"{'modèle':<36}" + "".join(f"{x:>8}" for x in SUBSETS) + f"{'total':>8}{'score':>8}{'biais':>7}{'moy.':>7}{'méd.':>7}"
              "   écart avec l'ancien [IC95]")
        old = preds[OLD_FINAL] if criterion == "A" else np.minimum(preds[OLD_FINAL], limit)
        for label, p in preds.items():
            p = p if criterion == "A" else np.minimum(p, limit)
            m = test_metrics(p, true, sub)
            line = (f"{label:<36}" + "".join(f"{m[x]:>8.2f}" for x in SUBSETS) + f"{m['total']:>8.2f}{m['score']:>8.0f}"
                    f"{m['bias']:>+7.1f}{m['mae']:>7.1f}{m['median']:>7.1f}")
            if label != OLD_FINAL:
                m["diff"] = paired_ci(p, old, true, sub)
                line += "   {:+.2f} [{:+.2f} ; {:+.2f}]".format(*m["diff"])
            print(line)
            result.setdefault(criterion, {})[label] = m
    print("\nÉcart moyen selon la RUL réelle (critère A) et moteurs urgents (moins de 30 vols) :")
    for label, m in result["A"].items():
        print(f"{label:<36}" + "  ".join(f"{k} ({n}) {v:.1f}" for k, (n, v) in m["by_rul"].items()))
        print(f"{'':<36}urgents {m['urgent']} : annoncés < 30 : {m['caught30']}, < 45 : {m['caught45']} ; "
              f"fausses alertes {m['false_alarms']} ; pire retard +{m['worst_late']:.0f}")
    (OUT / "final" / "test_report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "report", "list", "final", "test-report"])
    ap.add_argument("--list", dest="liste", default="", help="final, test-report : fichier JSON {libellé: {essai: poids}}")
    ap.add_argument("--exps", default="", help="noms séparés par des virgules")
    ap.add_argument("--splits", default="A")
    ap.add_argument("--split", default="A")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--ref", default="ref")
    ap.add_argument("--subsets", action="store_true")
    ap.add_argument("--bins", action="store_true")
    ap.add_argument("--boot", action="store_true", help="report : intervalle à 95 % de l'écart")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    names = [x for x in a.exps.split(",") if x]
    if a.action == "final" and a.liste:
        names = list(dict.fromkeys(n for w in json.loads(Path(a.liste).read_text(encoding="utf-8")).values() for n in w))
    folds = [int(x) for x in a.folds.split(",")]
    seeds = None if a.seeds is None else [int(x) for x in a.seeds.split(",")]
    if a.action == "list":
        for n, x in experiments().items():
            print(n, x)
    elif a.action == "run":
        run(names, a.splits.split(","), folds, seeds or [0], a.device)
    elif a.action == "final":
        final(names, seeds or [0, 1, 2, 3, 4], a.device)
    elif a.action == "test-report":
        test_report(a.liste)
    else:
        report(names, a.split, a.ref, folds, a.subsets, a.bins, a.limit, a.boot, seeds)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    main()
