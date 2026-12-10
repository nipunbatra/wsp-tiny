#!/usr/bin/env python3
"""Runs every setting and writes docs/data/results.json for the web article.
LLM replies are cached in experiments/cache/, so re-running is free unless a prompt changes.
Usage: python run_experiments.py [--model gpt-6.2-astra] [--budget 12] [--only pre-3,scratch-10]
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import wsp_lib as L

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "docs" / "data" / "results.json"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

SETTINGS = [
    # id, model kind, shots, wrong labels per class, title
    ("scratch-10", "linear", 10, 0, "From scratch · 10 shots"),
    ("scratch-3", "linear", 3, 0, "From scratch · 3 shots"),
    ("scratch-10-noisy", "linear", 10, 2, "From scratch · 10 shots, 20% wrong labels"),
    ("pre-10", "mlp", 10, 0, "Pretrained · 10 shots"),
    ("pre-3", "mlp", 3, 0, "Pretrained · 3 shots"),
    ("pre-10-noisy", "mlp", 10, 2, "Pretrained · 10 shots, 20% wrong labels"),
]
GD_STEPS = 300
LAMS = (0.1, 1.0, 10.0)


def gd_frames(n):  # which GD steps to export (all early ones, then log-spaced)
    return sorted(set(list(range(0, 21)) + np.unique(np.geomspace(1, n, 40).astype(int)).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    lock = threading.Lock()
    log = lambda s: (lock.acquire(), print(s, flush=True), lock.release())

    W1, b1, pre_acc = L.pretrain_mlp()
    log(f"pretrained hidden layer: accuracy {pre_acc:.3f} on digits {L.OLD}")

    from openai import OpenAI
    client = OpenAI()

    def start_net(kind):
        if kind == "linear":
            return L.Net("linear", np.zeros((L.K, L.D)), np.zeros(L.K))
        return L.Net("mlp", np.zeros((L.K, L.H)), np.zeros(L.K), W1.copy(), b1.copy())

    todo = [s for s in SETTINGS if not a.only or s[0] in a.only.split(",")]
    with ThreadPoolExecutor(len(todo)) as ex:
        futs = {sid: ex.submit(L.run_agent, sid, start_net(kind), L.make_split(shots, noise), a.model, a.budget, CACHE, client, log)
                for sid, kind, shots, noise, _ in todo}
        agents = {sid: f.result() for sid, f in futs.items()}

    results = json.loads(OUT.read_text()) if OUT.exists() else {"settings": {}}
    tokens_total = {"in": 0, "out": 0}
    for sid, kind, shots, noise, title in todo:
        sp = L.make_split(shots, noise)
        net0 = start_net(kind)
        Xtr, ytr = sp.train
        ev = lambda n: {"train": n.acc(Xtr, ytr), "train_clean": n.acc(Xtr, sp.train_clean_y), "val": n.acc(*sp.val), "test": n.acc(*sp.test)}

        def gd_pack(hist):
            vals = [n.acc(*sp.val) for n in hist]
            best = int(np.argmax(vals))  # checkpoint chosen on validation, as in the article
            fr = gd_frames(len(hist) - 1)
            return {"frames": [{"step": s, "net": hist[s].to_json(), "train": hist[s].acc(Xtr, ytr), "val": vals[s],
                                "loss": L.ce(hist[s], Xtr, ytr)} for s in fr],
                    "val_curve": [round(v, 4) for v in vals], "train_curve": [round(n.acc(Xtr, ytr), 4) for n in hist],
                    "best_step": best, "final": ev(hist[best]), "net": hist[best].to_json()}

        methods = {"start": {"final": ev(net0), "net": net0.to_json()}}
        methods["gd"] = gd_pack(L.run_gd(net0, Xtr, ytr, GD_STEPS, lr=1.0 if kind == "linear" else 0.5))
        if kind == "mlp":
            methods["gd_head"] = gd_pack(L.run_gd(net0, Xtr, ytr, GD_STEPS, lr=1.0, train=("W2", "b2")))
        rfits = {lam: L.ridge_head(net0, Xtr, ytr, lam) for lam in LAMS}
        lam = max(LAMS, key=lambda l: rfits[l].acc(*sp.val))
        methods["ridge"] = {"lam": lam, "final": ev(rfits[lam]), "net": rfits[lam].to_json(), "calls": len(LAMS)}
        full = L.run_gd(net0, *sp.pool, GD_STEPS, lr=1.0 if kind == "linear" else 0.5)
        fv = [n.acc(*sp.val) for n in full]
        methods["full"] = {"final": ev(full[int(np.argmax(fv))]), "n_train": len(sp.pool[1])}

        calls, tok = agents[sid]
        for k in tok:
            tokens_total[k] += tok[k]
        best = max(calls, key=lambda c: c["val_acc"])
        methods["agent"] = {
            "model": a.model, "tokens": tok, "submitted": best["call"], "final": ev(best["net"]), "net": best["net"].to_json(),
            "calls": [{"call": c["call"], "net": c["net"].to_json(), "notes": c["notes"], "edited_units": c["edited_units"],
                       "train": c["train_acc"], "val": c["val_acc"], "test": c["net"].acc(*sp.test),
                       "train_pred": c["train_pred"]} for c in calls]}
        results["settings"][sid] = {
            "title": title, "kind": kind, "shots": shots, "noise": noise,
            "train_X": np.rint(Xtr * 16).astype(int).tolist(), "train_y": ytr.tolist(), "train_y_clean": sp.train_clean_y.tolist(),
            "flipped": sp.flipped, "n_val": len(sp.val[1]), "n_test": len(sp.test[1]),
            "val_X": np.rint(sp.val[0] * 16).astype(int).tolist(), "val_y": sp.val[1].tolist(),
            "test_X": np.rint(sp.test[0] * 16).astype(int).tolist(), "test_y": sp.test[1].tolist(),
            "methods": methods,
        }
        m = methods
        log(f"{sid:18s} test: start {m['start']['final']['test']:.3f} | GD {m['gd']['final']['test']:.3f} | "
            + (f"GD-head {m['gd_head']['final']['test']:.3f} | " if 'gd_head' in m else "")
            + f"ridge {m['ridge']['final']['test']:.3f} | agent {m['agent']['final']['test']:.3f} | full {m['full']['final']['test']:.3f}")

    results.update({"classes": list(L.NEW), "old_classes": list(L.OLD), "hidden": L.H, "pretrain_acc": pre_acc,
                    "pretrained": {"W1": np.round(W1, 3).tolist(), "b1": np.round(b1, 3).tolist()},
                    "budget": a.budget, "gd_steps": GD_STEPS})
    results.setdefault("tokens", {})[a.model] = tokens_total
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, separators=(",", ":")))
    log(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB); tokens this run: {tokens_total}")


if __name__ == "__main__":
    main()
