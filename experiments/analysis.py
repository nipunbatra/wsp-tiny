#!/usr/bin/env python3
"""Extra analyses over docs/data/results.json -> docs/data/analysis.json (no API calls).
  * robustness: test accuracy when every test digit is shifted by one pixel (4 directions) or gets pixel noise
  * weight statistics: sparsity, size
  * the agent's first call vs its best call vs gradient descent
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/data/results.json").read_text())
relu = lambda z: np.maximum(z, 0)


def net_of(j):
    return {k: (None if j[k] is None else np.array(j[k])) for k in ("W2", "b2", "W1", "b1")} | {"kind": j["kind"]}


def predict(n, X):
    h = X if n["kind"] == "linear" else relu(X @ n["W1"].T + n["b1"])
    return (h @ n["W2"].T + n["b2"]).argmax(1)


def shift(X, dx, dy):
    I = X.reshape(-1, 8, 8)
    out = np.zeros_like(I)
    ys, yd = (slice(0, 8 - dy), slice(dy, 8)) if dy >= 0 else (slice(-dy, 8), slice(0, 8 + dy))
    xs, xd = (slice(0, 8 - dx), slice(dx, 8)) if dx >= 0 else (slice(-dx, 8), slice(0, 8 + dx))
    out[:, yd, xd] = I[:, ys, xs]
    return out.reshape(-1, 64)


rng = np.random.default_rng(0)
out = {"settings": {}}
for sid, s in R["settings"].items():
    Xt, yt = np.array(s["test_X"]) / 16, np.array(s["test_y"])
    noisy = [np.clip(Xt + rng.normal(0, 0.25, Xt.shape), 0, 1) for _ in range(5)]
    M = s["methods"]
    nets = {k: net_of(M[k]["net"]) for k in ("gd", "gd_head", "ridge", "agent") if k in M}
    rob = {}
    for k, n in nets.items():
        acc = lambda X: float((predict(n, X) == yt).mean())
        rob[k] = {"clean": acc(Xt),
                  "shift": float(np.mean([acc(shift(Xt, dx, dy)) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))])),
                  "noise": float(np.mean([acc(X) for X in noisy]))}
    wstats = {}
    for k, n in nets.items():
        W = n["W2"] if s["kind"] == "linear" else n["W1"]
        a = np.abs(W)
        wstats[k] = {"near_zero": float((a < 0.05 * a.max()).mean()), "max_abs": float(a.max())}
    calls = M["agent"]["calls"]
    out["settings"][sid] = {
        "robust": rob, "weights": wstats,
        "agent_first_val": calls[0]["val"], "agent_first_test": calls[0]["test"], "agent_best_val": max(c["val"] for c in calls),
        "gd_val": M["gd"]["final"]["val"], "gd_test": M["gd"]["final"]["test"], "ridge_test": M["ridge"]["final"]["test"],
        "agent_test": M["agent"]["final"]["test"], "full_test": M["full"]["final"]["test"],
        "agent_calls_better_than_first": sum(c["val"] > calls[0]["val"] + 1e-9 for c in calls[1:]),
    }
(ROOT / "docs/data/analysis.json").write_text(json.dumps(out, indent=1))
for sid, a in out["settings"].items():
    r = a["robust"]
    print(f"{sid:17s} first-call test {a['agent_first_test']:.3f} (val {a['agent_first_val']:.3f}) | final agent {a['agent_test']:.3f} GD {a['gd_test']:.3f}")
    print("   shift:", {k: round(v['shift'], 3) for k, v in r.items()}, " noise:", {k: round(v['noise'], 3) for k, v in r.items()})
    print("   near-zero weights:", {k: round(v['near_zero'], 2) for k, v in a["weights"].items()}, " max|w|:", {k: round(v['max_abs'], 1) for k, v in a["weights"].items()})

# ---- run cost (wall-clock seconds and tokens per agent run, from the cache) and template similarity
for sid in out["settings"]:
    c = json.loads((ROOT / "experiments/cache" / f"{sid}__gpt-6.2-astra.json").read_text())
    out["settings"][sid]["run_secs"] = round(sum(v.get("secs") or 0 for v in c.values()), 1)
    out["settings"][sid]["run_tokens"] = {"in": sum(v["usage"]["in"] for v in c.values()), "out": sum(v["usage"]["out"] for v in c.values())}
    M = R["settings"][sid]["methods"]
    if R["settings"][sid]["kind"] == "linear":
        W = {k: np.array(M[k]["net"]["W2"]) for k in ("gd", "ridge", "agent")}
        cos = lambda a, b: float(np.mean([a[k] @ b[k] / np.linalg.norm(a[k]) / np.linalg.norm(b[k]) for k in range(3)]))
        out["settings"][sid]["similarity"] = {"gd_ridge": cos(W["gd"], W["ridge"]), "gd_agent": cos(W["gd"], W["agent"]), "ridge_agent": cos(W["ridge"], W["agent"])}
(ROOT / "docs/data/analysis.json").write_text(json.dumps(out, indent=1))
print({k: (v["run_secs"], v["run_tokens"]["in"], v.get("similarity")) for k, v in out["settings"].items()})
