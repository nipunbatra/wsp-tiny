#!/usr/bin/env python3
"""Repeat the three-example contest on other random draws of the training images (seeds), for digits, letters and clothes.
One process per (task, seed), since wsp_lib keeps the task in module globals:
    python run_seeds.py --task letters --seed 1        # one run, saved to seeds/letters-3-s1.json
    python run_seeds.py --merge                        # collects seeds/*.json (plus the seed-0 runs) into docs/data/seeds.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import wsp_lib as L

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "seeds"
CACHE = ROOT / "cache"
LAMS = (0.1, 1.0, 10.0)


def one(task, seed, model="gpt-6.2-astra", budget=12):
    if task != "digits":
        import run_more
        run_more.use(task)
    sp = L.make_split(3, seed=seed)
    net0 = L.Net("linear", np.zeros((L.K, L.D)), np.zeros(L.K))
    from openai import OpenAI
    name = ("scratch-3" if task == "digits" else f"{task}-3") + f"-s{seed}"
    calls, tok = L.run_agent(name, net0, sp, model, budget, CACHE, OpenAI(), print)
    Xtr, ytr = sp.train
    hist = L.run_gd(net0, Xtr, ytr, 300)
    gd = hist[int(np.argmax([n.acc(*sp.val) for n in hist]))]
    rf = {lam: L.ridge_head(net0, Xtr, ytr, lam) for lam in LAMS}
    lam = max(LAMS, key=lambda l: rf[l].acc(*sp.val))
    best = max(calls, key=lambda c: c["val_acc"])
    out = {"task": task, "seed": seed, "gd": gd.acc(*sp.test), "ridge": rf[lam].acc(*sp.test), "agent": best["net"].acc(*sp.test),
           "agent_first": calls[0]["net"].acc(*sp.test), "tokens": tok}
    OUTDIR.mkdir(exist_ok=True)
    (OUTDIR / f"{task}-3-s{seed}.json").write_text(json.dumps(out, indent=1))
    print(out)


def merge():
    rows = [json.loads(f.read_text()) for f in sorted(OUTDIR.glob("*.json"))]
    docs = ROOT.parent / "docs" / "data"
    R = json.loads((docs / "results.json").read_text())["settings"]["scratch-3"]["methods"]
    Mo = json.loads((docs / "more.json").read_text())["settings"]
    seed0 = [{"task": "digits", "seed": 0, "gd": R["gd"]["final"]["test"], "ridge": R["ridge"]["final"]["test"], "agent": R["agent"]["final"]["test"],
              "agent_first": R["agent"]["calls"][0]["test"]}]
    for t in ("letters", "fashion"):
        m = Mo[f"{t}-3"]["methods"]
        seed0.append({"task": t, "seed": 0, "gd": m["gd"]["final"]["test"], "ridge": m["ridge"]["final"]["test"], "agent": m["agent"]["final"]["test"],
                      "agent_first": m["agent"]["calls"][0]["test"]})
    allr = seed0 + rows
    (docs / "seeds.json").write_text(json.dumps(allr, indent=1))
    for r in sorted(allr, key=lambda r: (r["task"], r["seed"])):
        print(f"{r['task']:8s} seed {r['seed']}: GD {r['gd']:.3f} ridge {r['ridge']:.3f} agent {r['agent']:.3f} first {r['agent_first']:.3f}  diff {100 * (r['agent'] - r['gd']):+.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["digits", "edigits", "letters", "fashion"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge() if a.merge else one(a.task, a.seed)
