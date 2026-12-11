#!/usr/bin/env python3
"""Who should do which job in a concept bottleneck network? No API calls: uses the saved plans and builder runs.

  plan+GD      the planner's concepts and presence table, detectors and head fitted by gradient descent
               (concept loss against the table + class loss), random starts
  built+GD     start from the language model's own finished network (planner + check run) and polish it with the same loss
  cnn_gd       same architecture, no concepts at all (from the earlier runs)
Best validation checkpoint for each, as everywhere else. Scores: test accuracy, and averaged over one-pixel shifts.
"""
import json
from pathlib import Path

import numpy as np

import run_zoo
import wsp_lib as L
import zoo as Z

ROOT = Path(__file__).resolve().parent


def concept_gd(plan, X, y, Xv, yv, init=None, steps=1500, lr=0.3, lam=1.0, inits=3):
    T = np.array([[c["present"][k] for c in plan] for k in Z.cls()])  # (K, M) expected presence
    Pt, n, Mc = Z.patches(X), len(y), len(plan)
    tgt = T[y]
    best = (-1, None)
    for seed in range(1 if init is not None else inits):
        rng = np.random.default_rng(seed)
        if init is None:
            S, d = rng.normal(0, 0.3, (Mc, Z.WIN * Z.WIN)), np.zeros(Mc)
            U, b = T.copy() * 2 - 0.5, np.zeros(L.K)                     # head starts from the planner's table
        else:
            S, d, U, b = (np.array(init[k], dtype=float) for k in ("S", "d", "U", "b"))
        for t in range(steps + 1):
            if t % 10 == 0:
                net = Z.CBM(S.copy(), d.copy(), U.copy(), b.copy(), [c["name"] for c in plan])
                v = net.acc(Xv, yv)
                if v > best[0]:
                    best = (v, net)
            z = Pt @ S.T + d
            a = np.maximum(z, 0)
            idx = a.argmax(1)
            c = a.max(1)
            p = Z.softmax(c @ U.T + b)
            p[np.arange(n), y] -= 1
            p /= n
            gU, gb = p.T @ c, p.sum(0)
            # concept loss: present -> value at least 1, absent -> value 0 ('sometimes' is ignored)
            dcon = (tgt >= 0.75) * 2 * np.minimum(c - 1, 0) + (tgt <= 0.25) * 2 * c
            dc = p @ U + lam * dcon / n
            zs = z[np.arange(n)[:, None], idx, np.arange(Mc)[None]]
            dz = dc * (zs > 0)
            ps = Pt[np.arange(n)[:, None], idx]
            S -= lr * np.einsum("nm,nmp->mp", dz, ps)
            d -= lr * dz.sum(0)
            U -= lr * gU
            b -= lr * gb
    return best[1]


def best_lr(fit, lrs, sp):
    """Learning rate chosen on validation, like every other setting here."""
    return max((fit(lr) for lr in lrs), key=lambda net: net.acc(*sp.val))


rows = []
for task in ("digits", "letters"):
    for s in (0, 1, 2):
        sp = run_zoo.setup(task, s)
        r = json.loads((ROOT / f"zoo/cbm_plancheck-{task}-s{s}.json").read_text())
        plan = r["plan"]
        h1 = best_lr(lambda lr: concept_gd(plan, *sp.train, *sp.val, lr=lr), (0.1, 0.05, 0.02), sp)
        h2 = best_lr(lambda lr: concept_gd(plan, *sp.train, *sp.val, init=r["agent"]["net"], lr=lr), (0.01, 0.003, 0.001), sp)
        cnn = best_lr(lambda lr: Z.cnn_gd(*sp.train, *sp.val, lr=lr), (0.5, 0.1, 0.05, 0.02), sp)
        row = {"task": task, "seed": s, "plan_gd": run_zoo.score(h1.predict, sp), "built_gd": run_zoo.score(h2.predict, sp),
               "llm": r["agent"]["final"], "cnn_gd": run_zoo.score(cnn.predict, sp), "cnn_gd_lr05": r["baselines"]["cnn_gd"],
               "n_concepts": len(plan)}
        rows.append(row)
        print(f"{task:7s} s{s} ({len(plan)} concepts)  " + "  ".join(f"{k} {row[k]['test']:.3f}/{row[k]['shift']:.3f}" for k in ("llm", "plan_gd", "built_gd", "cnn_gd", "cnn_gd_lr05")), flush=True)
(ROOT / "zoo_hybrid.json").write_text(json.dumps(rows, indent=1))
for task in ("digits", "letters"):
    rr = [r for r in rows if r["task"] == task]
    print(task, "mean test/shift:", "  ".join(f"{k} {np.mean([r[k]['test'] for r in rr]):.3f}/{np.mean([r[k]['shift'] for r in rr]):.3f}" for k in ("llm", "plan_gd", "built_gd", "cnn_gd", "cnn_gd_lr05")))
