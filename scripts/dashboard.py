"""Live dashboard of the experiments (English UI): http://localhost:8765/dashboard/

    .\\.venv\\Scripts\\python.exe scripts\\dashboard.py [--port 8765] [--no-browser]

Serves viz/ and builds /dashboard/data.json on request from data/processed/campaign (written by scripts/campaign.py).
It only reads: nothing is trained and the test set is never opened.
"""
import argparse
import functools
import http.server
import json
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from campaign import BASELINES, OUT, REF, VARIANTS, load_index
from cmapss.metrics import engine_weights

VIZ = ROOT / "viz"
FOLDS = range(5)
EDGES = [6, 26, 46, 66, 86, 106, 126, 146, 196]           # bins of cycles left before failure
_PRED, _FOLD = {}, {}

TREES = {
    "baseline": "Original baseline", "baseline175": "Baseline, limit 175", "baseline_poids": "Baseline, engine-weighted",
    "gb_120": "Trees: 30 and 120 cycles", "gb_multi": "Trees: 4 windows", "gb_multi175": "Trees: 4 windows, limit 175",
    "gb_multi135": "Trees: 4 windows, limit 135", "gb_multi_poids": "Trees: 4 windows, engine-weighted",
    "gb_multi_long": "Trees: 4 windows, longer fit", "gb_multi_delta": "Trees: 4 windows, start offsets",
    "gb_delta_long": "Trees: 4 windows, start offsets, longer fit", "gb_fin": "Trees: 8 windows",
    "gb_delta_fin": "Trees: 8 windows, start offsets",
}
ARCH = {"attn": "attention", "mean": "mean pooling", "lstm": "LSTM", "gru2": "2-layer GRU", "tcn": "dilated CNN",
        "cnn": "CNN only", "transformer": "Transformer"}
WORDS = {
    "cap": "limit {}", "bias_noise": "offset noise {}", "hist_crop": "random history cut {}", "engine_alpha": "engine weighting {}",
    "late_weight": "late penalty x{}", "huber": "Huber loss {}", "lam": "failure-mode weight {}", "input_noise": "input noise {}",
    "dropout": "dropout {}", "kernel": "kernel {}", "lr": "learning rate {}", "batch_size": "batch {}", "ema": "weight averaging {}",
    "sched": "constant rate", "sched_epochs": "cosine over {} epochs", "weight_decay": "weight decay {}",
}


def label(name):
    """Plain English name of an experiment (`a+b` is the average of two models)."""
    if "+" in name:
        def part(p):
            text = label(p)
            if text == "Reference network":
                return "network"
            head, _, rest = text.partition(": ")
            return f"{head.lower()} ({rest})" if rest else text.lower()
        return "Blend: " + " & ".join(part(p) for p in name.split("+"))
    if name in TREES:
        return TREES[name]
    if name == "ref":
        return "Reference network"
    spec = VARIANTS.get(name)
    if spec is None:
        return name
    words = ["start offsets"] if spec["delta"] else []
    if spec["context"] != 120:
        words.append(f"history {spec['context']}")
    for k, v in spec["set"].items():
        if REF.get(k) == v:
            continue
        if k == "arch":
            words.append(ARCH.get(v, v))
        elif k == "size":
            words.append({"moyen": "medium size", "grand": "large size"}.get(v, v))
        elif k == "bias_noise" and v == 0:
            words.append("no offset noise")
        elif k == "ema" and v == 0:
            words.append("no weight averaging")
        else:
            words.append(WORDS.get(k, k + " {}").format(v))
    return "Network: " + (", ".join(words) if words else name)


def kind(name):
    if "+" in name:
        return "blend"
    if name in ("ref", "baseline"):
        return name
    return "trees" if name in BASELINES else "network"


def fold_data(k):
    if k not in _FOLD:
        z = np.load(OUT / f"fold{k}.npz")
        _FOLD[k] = (z["rul"].astype(float), engine_weights(z["eng"]))
    return _FOLD[k]


def prediction(key):
    if key not in _PRED:
        _PRED[key] = np.load(OUT / "pred" / f"{key}.npy").astype(float)
    return _PRED[key]


def members(name, runs):
    """{fold: [predictions]} of an experiment; a blend averages the seed ensembles of its parts."""
    if "+" in name:
        parts = [members(p, runs) for p in name.split("+")]
        common = set(parts[0]).intersection(*parts[1:])
        return {k: [np.mean([np.mean(p[k], axis=0) for p in parts], axis=0)] for k in common}
    return {k: [prediction(x) for x in keys] for k, keys in runs.get(name, {}).items()}


def errors(name, runs):
    """{fold: error in cycles}, every engine weighing the same (one random moment per engine, like the real test)."""
    out = {}
    for k, preds in members(name, runs).items():
        rul, w = fold_data(k)
        out[k] = float(np.mean([np.sqrt((w * (p - rul) ** 2).sum() / w.sum()) for p in preds]))
    return out


def row(name, runs, ref):
    e = errors(name, runs)
    common = [k for k in e if k in ref]
    if not common:
        return None
    return {"id": name, "label": label(name), "kind": kind(name), "folds": sorted(e),
            "error": float(np.mean(list(e.values()))), "change": float(np.mean([e[k] - ref[k] for k in common]))}


def by_life(name, runs):
    """Mean absolute error (cycles) per bin of cycles left, over the five folds."""
    m = members(name, runs)
    rul = np.concatenate([fold_data(k)[0] for k in FOLDS])
    w = np.concatenate([fold_data(k)[1] for k in FOLDS])
    err = np.concatenate([np.mean([np.abs(p - fold_data(k)[0]) for p in m[k]], axis=0) for k in FOLDS])
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = (rul >= lo) & (rul < hi)
        out.append(float((w[s] * err[s]).sum() / w[s].sum()))
    return out


def short(name):
    """Very short English name, for the charts."""
    if "+" in name:
        return " & ".join(short(p) for p in name.split("+"))
    if name == "ref":
        return "Yesterday's net"
    if name == "baseline":
        return "Baseline"
    if name in BASELINES:
        g = BASELINES[name]
        return "Trees+offsets" if g["delta"] else ("Trees" if len(g["spans"]) < 2 else "Trees, long view")
    spec = VARIANTS.get(name)
    if spec is None:
        return name
    extra = [w for w in label(name).replace("Network: ", "").split(", ") if w != "start offsets"]
    return ("Net+offsets" if spec["delta"] else "Net") + (f" ({extra[0]})" if extra else "")


def read_json(name, default):
    try:
        return json.loads((OUT / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def now_status():
    s = read_json("status.json", None)
    if not s or not s.get("running") or time.time() - s.get("updated", 0) > 180:
        return None
    s["short"] = short(s["name"])
    return s


def finished_at(name, runs):
    """Moment where an experiment first had its five folds (a blend: the last of its parts)."""
    if "+" in name:
        return max(finished_at(p, runs) for p in name.split("+"))
    return max(min((OUT / "pred" / f"{key}.npy").stat().st_mtime for key in runs[name][k]) for k in FOLDS)


def history(full, runs):
    """Steps of the best error over time: [{t, error, label}], one point per improvement."""
    out, best = [], float("inf")
    for t, r in sorted(((finished_at(r["id"], runs), r) for r in full), key=lambda x: x[0]):
        if r["error"] < best - 1e-9:
            best = r["error"]
            out.append({"t": t, "error": r["error"], "label": short(r["id"])})
    return out


def test_prediction(name):
    """Mean test prediction of a model saved by `campaign.py final` (None while it is missing)."""
    if "+" in name:
        parts = [test_prediction(p) for p in name.split("+")]
        return None if any(p is None for p in parts) else np.mean(parts, axis=0)
    files = list((OUT / "final").glob(f"{name}__seed*.npy"))
    return np.mean([np.load(f) for f in files], axis=0) if files else None


def test_tiles(name, tiles):
    """The three headline errors measured on the final test, once the chosen model has been evaluated."""
    if not (OUT / "final" / "test.npz").exists() or test_prediction(name) is None:
        return None
    rul = np.load(OUT / "final" / "test.npz")["rul"]
    out = {}
    for key, n in (("best", name), ("ref", "ref"), ("baseline", "baseline")):
        p = test_prediction(n)
        if p is None:
            return None
        out[key] = {**tiles[key], "error": float(np.sqrt(np.mean((p - rul) ** 2)))}
    return out


def final_life(name):
    """Mean absolute error per bin on the final test, once `campaign.py final` has saved the predictions."""
    dest = OUT / "final"
    if not name or not (dest / "test.npz").exists():
        return None
    rul = np.load(dest / "test.npz")["rul"]

    series = []
    for n, text, k in (("baseline", "Original baseline", "baseline"), (name, "Final model", "best")):
        p = test_prediction(n)
        if p is None:
            return None
        series.append({"label": text, "kind": k, "values": [float(np.abs(p - rul)[(rul >= lo) & (rul < hi)].mean())
                                                            for lo, hi in zip(EDGES[:-1], EDGES[1:])]})
    return {"source": "final test, 707 engines", "bins": [f"{lo}-{hi - 1}" for lo, hi in zip(EDGES[:-1], EDGES[1:])], "series": series}


def build():
    index = load_index()
    runs = {}
    for key, i in index.items():
        runs.setdefault(i["variant"], {}).setdefault(i["fold"], []).append(key)
    plan = read_json("plan.json", {"steps": []})
    status = now_status()
    for step in plan.get("steps", []):
        if step.get("state") == "active" and status:
            step["progress"] = (status["i"] - 1) / status["total"]
    if "ref" not in runs:
        return {"runs": len(index), "plan": plan, "now": status}
    ref = errors("ref", runs)
    singles = [r for r in (row(n, runs, ref) for n in runs) if r]
    full = [r for r in singles if len(r["folds"]) == len(FOLDS)]
    nets = sorted((r for r in full if r["kind"] in ("network", "ref")), key=lambda r: r["error"])[:5]
    trees = sorted((r for r in full if r["kind"] == "trees"), key=lambda r: r["error"])[:3]
    full += [row(f"{a['id']}+{b['id']}", runs, ref) for a in nets for b in trees]
    full.sort(key=lambda r: r["error"])
    pick = {r["id"]: r for r in full}
    best = full[0]
    chosen = plan.get("final_model")                          # once chosen, the page sticks to it: no more jumping
    if chosen:
        best = pick.get(chosen) or row(chosen, runs, ref)
    best_of = {}                                              # une seule ligne par nom court : la meilleure
    for r in full:
        best_of.setdefault(short(r["id"]), r)
    shown = list(best_of.values())[:6]
    shown += [pick[n] for n in ("ref", "baseline") if n in pick and pick[n] not in shown]
    top = [{"id": r["id"], "label": short(r["id"]), "long": r["label"], "error": r["error"]} for r in shown]
    life = final_life(plan.get("final_model"))
    if life is None and "baseline" in pick:
        life = {"source": "validation", "bins": [f"{lo}-{hi - 1}" for lo, hi in zip(EDGES[:-1], EDGES[1:])],
                "series": [{"label": "Original baseline", "kind": "baseline", "values": by_life("baseline", runs)},
                           {"label": "Final model" if chosen else "Best model so far", "kind": "best",
                            "values": by_life(best["id"], runs)}]}
    ui = max(f.stat().st_mtime for f in (VIZ / "dashboard").glob("*.*"))      # la page se recharge si elle a changé
    tiles = {"best": best, "ref": pick.get("ref"), "baseline": pick.get("baseline")}
    measured = test_tiles(chosen, tiles) if chosen else None
    return {"ui": ui, "runs": len(index), "plan": plan, "now": status, "top": top, "chosen": bool(chosen),
            "source": "final test" if measured else "validation", "life": life, "history": history(full, runs),
            "tiles": measured or tiles, "baselineValidation": pick["baseline"]["error"]}


def latest():
    """Le résultat de la deuxième campagne s'il est figé (scripts/tableau2.py), sinon la première en direct."""
    snapshot = ROOT / "docs" / "campagne2_tableau.json"
    ui = max(f.stat().st_mtime for f in (VIZ / "dashboard").glob("*.*"))
    if snapshot.exists():
        return {**json.loads(snapshot.read_text(encoding="utf-8")), "ui": ui}
    return build()


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] != "/dashboard/data.json":
            return super().do_GET()
        try:
            body, code = json.dumps(latest()).encode("utf-8"), 200
        except Exception as err:                              # a file being written: the page retries a few seconds later
            body, code = json.dumps({"error": str(err)}).encode("utf-8"), 503
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    handler = functools.partial(Handler, directory=str(VIZ))
    with http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler) as httpd:
        url = f"http://localhost:{a.port}/dashboard/"
        print(f"Dashboard: {url}", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
