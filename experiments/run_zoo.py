#!/usr/bin/env python3
"""Weight-space program a kernel machine ('proto') or a concept bottleneck network ('cbm') with three examples per class.
    python run_zoo.py --kind cbm --task digits --seed 0      # one agent run -> zoo/cbm-digits-s0.json
    python run_zoo.py --baselines --task digits --seed 0     # usual-way baselines only, no API calls
    python run_zoo.py --merge                                # table of everything in zoo/
Scores: test accuracy, and test accuracy averaged over one-pixel shifts in four directions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import wsp_lib as L
import zoo as Z

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "zoo"
CACHE = ROOT / "cache"
LAMS = (0.1, 1.0, 10.0)


def setup(task, seed):
    if task == "digits":  # restore scikit-learn's digits, in case another task was loaded earlier in this process
        from sklearn.datasets import load_digits
        dg = load_digits()
        L.set_task(dg.data / 16.0, dg.target, (3, 5, 8), "digits")
    else:
        import run_more
        run_more.use(task)
    return L.make_split(3, seed=seed)


def score(predict, sp):
    Xt, yt = sp.test
    return {"test": float((predict(Xt) == yt).mean()), "shift": Z.shift_acc(predict, Xt, yt)}


def baselines(sp):
    Xtr, ytr = sp.train
    net0 = L.Net("linear", np.zeros((L.K, L.D)), np.zeros(L.K))
    hist = L.run_gd(net0, Xtr, ytr, 300)
    gd = hist[int(np.argmax([n.acc(*sp.val) for n in hist]))]
    rf = {lam: L.ridge_head(net0, Xtr, ytr, lam) for lam in LAMS}
    ridge = rf[max(LAMS, key=lambda l: rf[l].acc(*sp.val))]
    rbf, lin, hp = Z.svc_fit(Xtr, ytr, *sp.val)
    cnn = Z.cnn_gd(Xtr, ytr, *sp.val)
    return {"linear_gd": score(gd.predict, sp), "ridge": score(ridge.predict, sp), "svm_linear": score(lin.predict, sp),
            "svm_rbf": score(rbf.predict, sp), "cnn_gd": score(cnn.predict, sp), "svm_params": hp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["proto", "cbm", "proto2"])
    ap.add_argument("--task", choices=["digits", "letters", "fashion", "edigits"], default="digits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--variant", choices=["plan", "plancheck", "v3"], help="concept network with a separate planner call (and a concept check)")
    ap.add_argument("--plan-only", action="store_true", help="just make (and print) the concept plan")
    a = ap.parse_args()
    if a.merge:
        rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]
        for r in rows:
            b, g = r["baselines"], r["agent"]
            print(f"{r['kind']:5s} {r['task']:7s} s{r['seed']}  agent {g['final']['test']:.3f} (first {g['first']['test']:.3f}, shifted {g['final']['shift']:.3f}) | "
                  + " ".join(f"{k} {v['test']:.3f}/{v['shift']:.3f}" for k, v in b.items() if isinstance(v, dict) and "test" in v))
        (ROOT.parent / "docs" / "data" / "zoo.json").write_text(json.dumps(rows, separators=(",", ":")))
        return
    sp = setup(a.task, a.seed)
    if a.variant == "v3":
        import zoo_v3 as ZV
        from openai import OpenAI
        calls, tok, plans = ZV.run_v3(f"zoo-cbmv3-{a.task}-s{a.seed}", sp, a.model, 12, CACHE, OpenAI(), print)
        base = json.loads((OUT / f"cbm-{a.task}-s{a.seed}.json").read_text())["baselines"]
        best = max(calls, key=lambda c: c["val_acc"])
        out = {"kind": "cbm_v3", "task": a.task, "seed": a.seed, "classes": [str(c) for c in L.NEW], "tokens": tok, "plans": plans,
               "train_X": np.rint(sp.train[0] * 16).astype(int).tolist(), "train_y": sp.train[1].tolist(),
               "agent": {"first": score(calls[0]["net"].predict, sp), "final": score(best["net"].predict, sp), "submitted": best["call"],
                         "net": best["net"].to_json(), "first_net": calls[0]["net"].to_json(),
                         "calls": [{"call": c["call"], "val": c["val_acc"], "notes": c["notes"], **score(c["net"].predict, sp)} for c in calls]},
               "baselines": base}
        (OUT / f"cbm_v3-{a.task}-s{a.seed}.json").write_text(json.dumps(out, indent=1))
        print("DONE", out["kind"], a.task, a.seed, out["agent"]["final"], "first", out["agent"]["first"])
        return
    if a.kind == "proto2":
        import zoo_kernel as ZK
        from openai import OpenAI
        base = json.loads((OUT / f"proto-{a.task}-s{a.seed}.json").read_text())["baselines"]
        base["svm_rbf_shiftaug"] = score(ZK.svm_shift_aug(*sp.train, *sp.val).predict, sp)
        calls, tok = ZK.run_agent(f"zoo-proto2-{a.task}-s{a.seed}", sp, a.model, 12, CACHE, OpenAI(), print)
        best = max(calls, key=lambda c: c["val_acc"])
        out = {"kind": "proto2", "task": a.task, "seed": a.seed, "classes": [str(c) for c in L.NEW], "tokens": tok,
               "train_X": np.rint(sp.train[0] * 16).astype(int).tolist(), "train_y": sp.train[1].tolist(),
               "agent": {"first": score(calls[0]["net"].predict, sp), "final": score(best["net"].predict, sp), "submitted": best["call"],
                         "net": best["net"].to_json(), "first_net": calls[0]["net"].to_json(),
                         "calls": [{"call": c["call"], "val": c["val_acc"], "notes": c["notes"], "shifts": c["net"].shifts, **score(c["net"].predict, sp)} for c in calls]},
               "baselines": base}
        (OUT / f"proto2-{a.task}-s{a.seed}.json").write_text(json.dumps(out, indent=1))
        print("DONE", out["kind"], a.task, a.seed, out["agent"]["final"], "first", out["agent"]["first"], "svm-shiftaug", base["svm_rbf_shiftaug"])
        return
    if a.variant or a.plan_only:
        import zoo_plan as ZP
        from openai import OpenAI
        client = OpenAI()
        plan, pnotes, pusage = ZP.make_plan(f"zoo-plan-{a.task}-s{a.seed}", sp, a.model, CACHE, client)
        print(ZP.plan_text(plan))
        if a.plan_only:
            return
        prev = OUT / f"cbm-{a.task}-s{a.seed}.json"
        base = json.loads(prev.read_text())["baselines"] if prev.exists() else baselines(sp)
        name = f"zoo-cbm{a.variant}-{a.task}-s{a.seed}"
        calls, tok = ZP.run_builder(name, sp, plan, a.variant == "plancheck", a.model, 12, CACHE, client, print)
        tok = {k: tok[k] + pusage[k] for k in tok}
        best = max(calls, key=lambda c: c["val_acc"])
        out = {"kind": f"cbm_{a.variant}", "task": a.task, "seed": a.seed, "classes": [str(c) for c in L.NEW], "tokens": tok,
               "plan": plan, "plan_notes": pnotes,
               "train_X": np.rint(sp.train[0] * 16).astype(int).tolist(), "train_y": sp.train[1].tolist(),
               "agent": {"first": score(calls[0]["net"].predict, sp), "final": score(best["net"].predict, sp), "submitted": best["call"],
                         "net": best["net"].to_json(), "first_net": calls[0]["net"].to_json(),
                         "calls": [{"call": c["call"], "val": c["val_acc"], "notes": c["notes"], **score(c["net"].predict, sp)} for c in calls]},
               "baselines": base}
        OUT.mkdir(exist_ok=True)
        (OUT / f"cbm_{a.variant}-{a.task}-s{a.seed}.json").write_text(json.dumps(out, indent=1))
        print("DONE", out["kind"], a.task, a.seed, out["agent"]["final"], "first", out["agent"]["first"])
        return
    base = baselines(sp)
    if a.baselines:
        print(a.task, a.seed, {k: v for k, v in base.items()})
        return
    from openai import OpenAI
    name = f"zoo-{a.kind}-{a.task}-s{a.seed}"
    calls, tok = Z.run_agent(name, a.kind, sp, a.model, 12, CACHE, OpenAI(), print)
    best = max(calls, key=lambda c: c["val_acc"])
    out = {"kind": a.kind, "task": a.task, "seed": a.seed, "classes": [str(c) for c in L.NEW], "tokens": tok,
           "train_X": np.rint(sp.train[0] * 16).astype(int).tolist(), "train_y": sp.train[1].tolist(),
           "agent": {"first": score(calls[0]["net"].predict, sp), "final": score(best["net"].predict, sp), "submitted": best["call"],
                     "net": best["net"].to_json(), "first_net": calls[0]["net"].to_json(),
                     "calls": [{"call": c["call"], "val": c["val_acc"], "notes": c["notes"], **score(c["net"].predict, sp)} for c in calls]},
           "baselines": base}
    OUT.mkdir(exist_ok=True)
    (OUT / f"{a.kind}-{a.task}-s{a.seed}.json").write_text(json.dumps(out, indent=1))
    print("DONE", a.kind, a.task, a.seed, out["agent"]["final"], "first", out["agent"]["first"])


if __name__ == "__main__":
    main()
