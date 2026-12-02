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


def now_status():
    try:
        s = json.loads((OUT / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not s.get("running") or time.time() - s.get("updated", 0) > 180:
        return None
    s["label"] = label(s["name"])
    return s


def latest(index, n=6):
    files = sorted((OUT / "meta").glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:n]
    out = []
    for f in files:
        i = index.get(f.stem)
        if i:
            rul, w = fold_data(i["fold"])
            p = prediction(f.stem)
            out.append({"label": label(i["variant"]), "fold": i["fold"], "when": f.stat().st_mtime,
                        "error": float(np.sqrt((w * (p - rul) ** 2).sum() / w.sum()))})
    return out


def build():
    index = load_index()
    runs = {}
    for key, i in index.items():
        runs.setdefault(i["variant"], {}).setdefault(i["fold"], []).append(key)
    if "ref" not in runs:
        return {"rows": [], "runs": len(index)}
    ref = errors("ref", runs)
    singles = [r for r in (row(n, runs, ref) for n in runs) if r and len(r["folds"]) >= 2]
    nets = sorted((r for r in singles if r["kind"] in ("network", "ref")), key=lambda r: r["change"])[:4]
    trees = sorted((r for r in singles if r["kind"] == "trees"), key=lambda r: r["change"])[:2]
    blends = [r for r in (row(f"{a['id']}+{b['id']}", runs, ref) for a in nets for b in trees) if r and len(r["folds"]) >= 2]
    rows = sorted(singles + blends, key=lambda r: r["change"])
    full = [r for r in rows if len(r["folds"]) == len(FOLDS)]
    best = min(full, key=lambda r: r["error"]) if full else None
    pick = {r["id"]: r for r in rows}
    life = None
    if best and "baseline" in pick and len(pick["baseline"]["folds"]) == len(FOLDS):
        life = {"bins": [f"{lo}-{hi - 1}" for lo, hi in zip(EDGES[:-1], EDGES[1:])],
                "series": [{"label": "Original baseline", "kind": "baseline", "values": by_life("baseline", runs)},
                           {"label": "Best model", "kind": "best", "values": by_life(best["id"], runs)}]}
    return {"updated": time.time(), "runs": len(index), "experiments": len(runs), "rows": rows,
            "tiles": {"best": best, "ref": pick.get("ref"), "baseline": pick.get("baseline")},
            "now": now_status(), "latest": latest(index), "life": life}


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] != "/dashboard/data.json":
            return super().do_GET()
        try:
            body, code = json.dumps(build()).encode("utf-8"), 200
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
