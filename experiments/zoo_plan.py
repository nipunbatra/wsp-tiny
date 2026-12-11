"""Concept bottleneck network in two stages.

  1. Planner: ONE separate language-model call sees the task and the training images and decides which concepts the network
     needs (names, what each pattern looks like inside a 5x5 window, and which classes should have it).
  2. Builder: the usual weight-space programming loop (12 forward calls), but the concepts are fixed by the plan; the builder
     only writes each concept's stencil and the concept-to-class weights.
  Optional concept check: each forward call also reports, per concept, how it fires on training images of classes that should
  have it vs classes that should not (the plan's table used as rough concept labels). Training images only, as before.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

import wsp_lib as L
import zoo as Z
from zoo import CBM, M, WIN, cls, img9


# ----------------------------------------------------------------------------- stage 1: the planner
def planner_prompts(split):
    Xtr, ytr = split.train
    sysmsg = (
        f"You are planning a concept bottleneck classifier for 8x8 grayscale {L.DESC} (pixels shown as integers 0..9). "
        f"Classes: {cls()}.\n"
        "A later step will implement each concept as a 5x5 stencil slid over the 8x8 image; the concept's value is the best match "
        "over all 16 positions. So every concept must be a LOCAL stroke pattern that fits inside a 5x5 window (about two thirds of "
        "the image) and can be recognised wherever it appears: for example 'closed loop', 'horizontal bar with a stem dropping from "
        "its left end', 'curve open to the left'. Avoid concepts that depend on absolute position in the image.\n"
        f"Choose at most {M} concepts that together separate every class, especially the most confusable pairs. Prefer concepts "
        "that are present in one or two classes and clearly absent in the others.\n"
        'Reply with JSON only: {"notes": "<=60 words: your reasoning about the confusable pairs", "concepts": [{"name": "short '
        'name", "description": "one sentence: what the pattern looks like inside a 5x5 window", "present": {"<class>": 1 if '
        'usually present, 0.5 if sometimes, 0 if absent, ...}}, ...]}'
    )
    user = "TRAINING IMAGES (with their labels):\n\n" + "\n\n".join(
        f"image {i} (label {cls()[ytr[i]]}):\n" + img9(Xtr[i]) for i in range(len(ytr))) + "\n\nWrite the concept plan."
    return sysmsg, user


def parse_plan(txt):
    j = json.loads(txt)
    plan = []
    for c in j["concepts"][:M]:
        pres = {k: float(c["present"][k]) for k in cls()}
        plan.append({"name": str(c["name"])[:60], "description": str(c.get("description", ""))[:200], "present": pres})
    assert plan
    return plan, str(j.get("notes", ""))[:400]


def make_plan(name, split, model_name, cache_dir: Path, client=None):
    f = cache_dir / f"{name}__{model_name}.json"
    sysmsg, user = planner_prompts(split)
    sha = hashlib.sha1((sysmsg + user).encode()).hexdigest()[:12]
    cache = json.loads(f.read_text()) if f.exists() else {}
    if cache.get("sha") != sha:
        t0 = time.time()
        for _ in range(4):
            r = client.chat.completions.create(model=model_name, response_format={"type": "json_object"},
                                               messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": user}])
            txt = r.choices[0].message.content
            try:
                parse_plan(txt)
                break
            except Exception:
                continue
        cache = {"sha": sha, "reply": txt, "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}, "secs": round(time.time() - t0, 1)}
        f.write_text(json.dumps(cache, indent=1))
    plan, notes = parse_plan(cache["reply"])
    return plan, notes, cache["usage"]


def plan_text(plan):
    return "\n".join(f"concept {m} \"{c['name']}\": {c['description']} Expected presence: "
                     + ", ".join(f"{k}={v:g}" for k, v in c["present"].items()) for m, c in enumerate(plan))


# ----------------------------------------------------------------------------- stage 2: the builder
def builder_system(plan, check):
    return Z.system_prompt("cbm") + (
        f"\nThe concepts have already been chosen by a planner. Implement exactly these {len(plan)} concepts, in this order, keeping "
        "their names: for each, write a stencil and bias so that its value is high on images that contain the pattern and near zero "
        "on images that do not. Then set U and b; the expected-presence table is a good starting point for U.\n"
        "CONCEPT PLAN:\n" + plan_text(plan)
        + ("\nEach forward call also gives a CONCEPT CHECK on the training images: for every concept, its mean value on images of "
           "classes where it should be present versus absent, and how well it separates them (1.00 = perfectly)." if check else "")
    )


def concept_check(net, plan, Xtr, ytr):
    C = net.concepts(Xtr)
    out = []
    for m, c in enumerate(plan):
        exp = np.array([c["present"][k] for k in cls()])[ytr]
        pos, neg = np.where(exp >= 0.75)[0], np.where(exp <= 0.25)[0]
        if m >= C.shape[1] or not len(pos) or not len(neg):
            continue
        a, b = C[pos, m], C[neg, m]
        sep = float(((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])).mean())
        lo, hi = pos[np.argmin(a)], neg[np.argmax(b)]
        out.append(f"concept {m} \"{c['name']}\": mean {a.mean():.2f} where expected vs {b.mean():.2f} where not, separation {sep:.2f}; "
                   f"weakest where expected: image {lo} ({C[lo, m]:.2f}); strongest where not expected: image {hi} ({C[hi, m]:.2f})")
    return "CONCEPT CHECK (training images):\n" + "\n".join(out)


def run_builder(name, split, plan, check, model_name, budget, cache_dir: Path, client=None, log=print):
    cache_file = cache_dir / f"{name}__{model_name}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    sysmsg = builder_system(plan, check)
    Xtr, ytr = split.train
    net, last, history, calls, tokens = CBM(), None, [], [], {"in": 0, "out": 0}

    def parse(txt):
        n, notes = CBM.parse(txt)
        assert len(n.S) == len(plan), f"expected {len(plan)} concepts, got {len(n.S)}"
        n.names = [c["name"] for c in plan]
        return n, notes

    for call in range(1, budget + 1):
        msg = Z.user_prompt(net, split, last, history, budget - call + 1)
        if check and last:
            msg = msg.replace("\n\nWrite the next complete model.", "\n\n" + concept_check(net, plan, Xtr, ytr) + "\n\nWrite the next complete model.")
        sha = hashlib.sha1((sysmsg + msg).encode()).hexdigest()[:12]
        if str(call) in cache and cache[str(call)]["sha"] == sha:
            txt, usage = cache[str(call)]["reply"], cache[str(call)]["usage"]
        else:
            t0 = time.time()
            for attempt in range(4):
                r = client.chat.completions.create(model=model_name, response_format={"type": "json_object"},
                                                   messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": msg}])
                txt = r.choices[0].message.content
                try:
                    parse(txt)
                    break
                except Exception as e:
                    log(f"[{name}] call {call}: malformed reply ({e}), retry {attempt + 1}")
            usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
            cache[str(call)] = {"sha": sha, "reply": txt, "usage": usage, "secs": round(time.time() - t0, 1)}
            cache_file.write_text(json.dumps(cache, indent=1))
        net, notes = parse(txt)
        for k in tokens:
            tokens[k] += usage[k]
        pred = net.predict(Xtr)
        last = {"train_pred": pred.tolist(), "train_acc": float((pred == ytr).mean()), "val_acc": net.acc(*split.val)}
        history.append({"call": call, "val_acc": last["val_acc"], "notes": notes})
        calls.append({"call": call, "net": net, "notes": notes, **last})
        log(f"[{name}] call {call:2d} val {last['val_acc']:.3f} train {last['train_acc']:.3f} | {notes[:90]}")
    return calls, tokens
