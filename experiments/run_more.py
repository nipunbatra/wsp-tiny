#!/usr/bin/env python3
"""The same contest on two new datasets: handwritten lowercase a, b, c, d (EMNIST) and four kinds of clothing
(Fashion-MNIST), both shrunk to 8x8. Linear model from zeros, 10 shots and 3 shots. Writes docs/data/more.json.
LLM replies are cached in experiments/cache/ like the digit runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import datasets as DS
import wsp_lib as L

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "docs" / "data" / "more.json"
CACHE = ROOT / "cache"

TASKS = {
    "edigits": ("edigits", ("3", "5", "8"), "handwritten digits"),
    "letters": ("letters", DS.LETTERS, "handwritten lowercase letters"),
    "fashion": ("fashion", ("top", "trouser", "sneaker", "boot"),
                "pictures of clothing (top = T-shirt, trouser = trousers, sneaker = trainer shoe, boot = ankle boot)"),
}
SETTINGS = [("letters-10", "letters", 10), ("letters-3", "letters", 3), ("fashion-10", "fashion", 10), ("fashion-3", "fashion", 3)]
LAMS = (0.1, 1.0, 10.0)


def use(task):
    name, classes, desc = TASKS[task]
    X, Y = DS.build(name)
    keep = np.isin(Y, classes)
    L.set_task(X[keep], Y[keep], classes, desc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--only", default="", help="run just this setting to fill the cache (one process per setting); writes nothing")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    from openai import OpenAI
    client = OpenAI()

    out = {"settings": {}, "tasks": {}}
    # wsp_lib keeps the task in module globals, so parallel runs use one process each (--only), then one plain run
    # reads everything back from the cache and writes the file.
    for sid, task, shots in SETTINGS:
        if a.only and sid != a.only:
            continue
        use(task)
        sp = L.make_split(shots)
        net0 = L.Net("linear", np.zeros((L.K, L.D)), np.zeros(L.K))
        calls, tok = L.run_agent(sid, net0, sp, a.model, a.budget, CACHE, client, log)
        Xtr, ytr = sp.train
        ev = lambda n: {"train": n.acc(Xtr, ytr), "val": n.acc(*sp.val), "test": n.acc(*sp.test)}
        hist = L.run_gd(net0, Xtr, ytr, 300)
        vals = [n.acc(*sp.val) for n in hist]
        gd = hist[int(np.argmax(vals))]
        rf = {lam: L.ridge_head(net0, Xtr, ytr, lam) for lam in LAMS}
        lam = max(LAMS, key=lambda l: rf[l].acc(*sp.val))
        full = L.run_gd(net0, *sp.pool, 300)
        fv = [n.acc(*sp.val) for n in full]
        best = max(calls, key=lambda c: c["val_acc"])
        W = {"gd": gd.W2, "ridge": rf[lam].W2, "agent": best["net"].W2}
        cos = lambda p, q: float(np.mean([p[k] @ q[k] / np.linalg.norm(p[k]) / np.linalg.norm(q[k]) for k in range(L.K)]))
        out["settings"][sid] = {
            "task": task, "shots": shots, "n_val": len(sp.val[1]), "n_test": len(sp.test[1]),
            "train_X": np.rint(Xtr * 16).astype(int).tolist(), "train_y": ytr.tolist(),
            "test_X": np.rint(sp.test[0] * 16).astype(int).tolist(), "test_y": sp.test[1].tolist(),
            "methods": {
                "gd": {"final": ev(gd), "net": gd.to_json(), "best_step": int(np.argmax(vals))},
                "ridge": {"final": ev(rf[lam]), "net": rf[lam].to_json(), "lam": lam},
                "full": {"final": ev(full[int(np.argmax(fv))]), "n_train": len(sp.pool[1])},
                "agent": {"final": ev(best["net"]), "net": best["net"].to_json(), "submitted": best["call"], "tokens": tok,
                          "calls": [{"call": c["call"], "notes": c["notes"], "val": c["val_acc"], "train": c["train_acc"],
                                     "test": c["net"].acc(*sp.test)} for c in calls]},
            },
            "similarity": {"gd_ridge": cos(W["gd"], W["ridge"]), "gd_agent": cos(W["gd"], W["agent"]), "ridge_agent": cos(W["ridge"], W["agent"])},
        }
        out["tasks"][task] = {"classes": list(L.NEW), "desc": L.DESC}
        m = out["settings"][sid]["methods"]
        log(f"{sid:11s} test: GD {m['gd']['final']['test']:.3f} | ridge {m['ridge']['final']['test']:.3f} | "
            f"agent {m['agent']['final']['test']:.3f} (first {m['agent']['calls'][0]['test']:.3f}) | full {m['full']['final']['test']:.3f} | tokens {tok}")
    if a.only:
        return
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    log(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
