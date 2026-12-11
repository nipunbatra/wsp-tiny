"""Concept bottleneck network, version 3: richer plans, coarse location, and a planner that revises its plan halfway.

Changes from zoo_plan.py:
  * The planner must give exactly 8 concepts, at least two for every confusable pair it names, and a 'where' for each.
  * 'where' restricts the windows a concept may match in. The regions overlap so a one-pixel shift keeps a pattern inside:
        anywhere: all 16 windows; top: window rows 0-2; bottom: rows 1-3; left: window columns 0-2; right: columns 1-3.
  * After half the forward calls, a second planner call sees the concept check, the training mistakes and the validation history,
    and may replace up to 3 concepts. The builder then continues with the revised plan.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

import wsp_lib as L
import zoo as Z
from zoo import CBM, WIN, cls, img9
from zoo_plan import concept_check

NCON = 8
_r, _c = np.divmod(np.arange(16), 4)
REGIONS = {"anywhere": np.ones(16, bool), "top": _r <= 2, "bottom": _r >= 1, "left": _c <= 2, "right": _c >= 1}


class CBMR(CBM):
    def __init__(self, S=None, d=None, U=None, b=None, names=None, where=None):
        super().__init__(S, d, U, b, names or [])
        self.where = where or ["anywhere"] * len(self.S)

    def concepts(self, X, Pt=None):
        if len(self.S) == 0:
            return np.zeros((len(X), 0))
        Pt = Z.patches(X) if Pt is None else Pt
        a = np.maximum(Pt @ self.S.T + self.d, 0)                        # (n, 16, M)
        mask = np.stack([REGIONS[w] for w in self.where], 1)             # (16, M)
        return (a * mask[None]).max(1)

    def to_json(self):
        return {**super().to_json(), "kind": "cbm_v3", "where": self.where}

    def describe(self, Xtr=None):
        txt = super().describe(Xtr)
        for m, w in enumerate(self.where):
            txt = txt.replace(f'concept {m} "{self.names[m]}" (bias', f'concept {m} "{self.names[m]}" [where: {w}] (bias', 1)
        return txt


# ----------------------------------------------------------------------------- planner
WHERE_TXT = ("'where' limits the positions a concept may match: anywhere, top (upper part of the image), bottom, left or right. "
             "The regions overlap, so a pattern shifted by one pixel stays inside its region.")


def plan_system():
    return (
        f"You are planning a concept bottleneck classifier for 8x8 grayscale {L.DESC} (pixels shown as integers 0..9). Classes: {cls()}.\n"
        "A later step implements each concept as a 5x5 stencil slid over the image; the concept's value is the best match over the "
        f"allowed positions. {WHERE_TXT}\n"
        "So every concept must be a LOCAL stroke pattern that fits in a 5x5 window (about two thirds of the image).\n"
        "First name the pairs of classes most likely to be confused. Then choose EXACTLY 8 concepts: at least two different concepts "
        "that separate each confusable pair, and enough in total that every class is recognised by more than one concept. Prefer "
        "concepts present in one or two classes and clearly absent in the others. Different concepts should look for different "
        "evidence, not the same stroke twice.\n"
        'Reply with JSON only: {"pairs": ["x vs y", ...], "notes": "<=60 words", "concepts": [{"name": "short name", '
        '"description": "one sentence: the pattern inside a 5x5 window", "where": "anywhere|top|bottom|left|right", '
        '"present": {"<class>": 1 if usually present, 0.5 if sometimes, 0 if absent, ...}}, ... exactly 8]}'
    )


def revise_system():
    return plan_system() + (
        "\nYou are now REVISING an existing plan halfway through. A builder has implemented it; you see how each concept performs on "
        "the training images, which training images are still misclassified, and the validation accuracy so far. Replace AT MOST 3 "
        "concepts that are weak (low separation), redundant, or not helping with the confusions that remain. Keep every other concept "
        'exactly as it is, at the same index. Reply with the full plan of 8 in the same JSON format, plus "replaced": [indices].'
    )


def train_text(split):
    Xtr, ytr = split.train
    return "TRAINING IMAGES (with their labels):\n\n" + "\n\n".join(f"image {i} (label {cls()[ytr[i]]}):\n" + img9(Xtr[i]) for i in range(len(ytr)))


def parse_plan(txt):
    j = json.loads(txt)
    cs = j["concepts"]
    assert len(cs) == NCON, f"need exactly {NCON} concepts, got {len(cs)}"
    plan = []
    for c in cs:
        w = str(c.get("where", "anywhere")).lower()
        assert w in REGIONS, f"bad where {w}"
        plan.append({"name": str(c["name"])[:60], "description": str(c.get("description", ""))[:200], "where": w,
                     "present": {k: float(c["present"][k]) for k in cls()}})
    return plan, {"notes": str(j.get("notes", ""))[:400], "pairs": j.get("pairs", []), "replaced": j.get("replaced", [])}


def plan_text(plan):
    return "\n".join(f"concept {m} \"{c['name']}\" [where: {c['where']}]: {c['description']} Expected presence: "
                     + ", ".join(f"{k}={v:g}" for k, v in c["present"].items()) for m, c in enumerate(plan))


def llm_json(sysmsg, user, parse, cache, key, client, model_name, cache_file, log, name):
    sha = hashlib.sha1((sysmsg + user).encode()).hexdigest()[:12]
    if key in cache and cache[key]["sha"] == sha:
        return cache[key]["reply"], cache[key]["usage"]
    t0 = time.time()
    for attempt in range(4):
        r = client.chat.completions.create(model=model_name, response_format={"type": "json_object"},
                                           messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": user}])
        txt = r.choices[0].message.content
        try:
            parse(txt)
            break
        except Exception as e:
            log(f"[{name}] {key}: malformed reply ({e}), retry {attempt + 1}")
    usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
    cache[key] = {"sha": sha, "reply": txt, "usage": usage, "secs": round(time.time() - t0, 1)}
    cache_file.write_text(json.dumps(cache, indent=1))
    return txt, usage


# ----------------------------------------------------------------------------- builder
def builder_system(plan):
    return (
        Z.common()
        + "Model: a concept bottleneck network. Concept m has a 5x5 stencil S[m], a bias d[m] and a region; the stencil is slid over "
        "the 5x5 windows of the 8x8 image that lie in its region, and c[m] = max over those windows of relu(sum S[m] * window + d[m]). "
        f"{WHERE_TXT} Then score[k] = b[k] + sum_m U[k][m] * c[m].\n"
        f"The concepts have been chosen by a planner. Implement exactly these {NCON} concepts, in this order, with these names and "
        "regions: for each, write a stencil and bias so that its value is high on images that contain the pattern and near zero on "
        "images that do not. Then set U and b; the expected-presence table is a good starting point for U.\n"
        "CONCEPT PLAN:\n" + plan_text(plan)
        + "\nEach forward call also gives a CONCEPT CHECK on the training images: for every concept, its mean value on images of classes "
        "where it should be present versus absent, and how well it separates them (1.00 = perfectly).\n"
        'Reply with JSON only: {"notes": "<=60 words: what you changed and why", "concepts": [{"name": "...", "stencil": [[5 numbers] x 5 '
        f'rows], "bias": number}}, ... exactly {NCON}], "U": {{"{cls()[0]}": [{NCON} numbers], ...}}, "b": {{"{cls()[0]}": number, ...}}}}'
    )


def run_v3(name, split, model_name, budget, cache_dir: Path, client=None, log=print, revise_at=None):
    cache_file = cache_dir / f"{name}__{model_name}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    tokens = {"in": 0, "out": 0}
    add = lambda u: [tokens.__setitem__(k, tokens[k] + u[k]) for k in tokens]
    txt, u = llm_json(plan_system(), train_text(split) + "\n\nWrite the concept plan.", parse_plan, cache, "plan", client, model_name, cache_file, log, name)
    add(u)
    plan, pinfo = parse_plan(txt)
    plans = [{"after_call": 0, "plan": plan, **pinfo}]
    log(f"[{name}] plan: pairs {pinfo['pairs']} | " + "; ".join(f"{c['name']} ({c['where']})" for c in plan))
    Xtr, ytr = split.train
    revise_at = revise_at or budget // 2
    net, last, history, calls = CBMR(), None, [], []

    def parse(t):
        n, notes = CBM.parse(t)
        assert len(n.S) == NCON, f"expected {NCON} concepts, got {len(n.S)}"
        return CBMR(n.S, n.d, n.U, n.b, [c["name"] for c in plan], [c["where"] for c in plan]), notes

    for call in range(1, budget + 1):
        if call == revise_at + 1:
            wrong = [i for i, p in enumerate(last["train_pred"]) if p != ytr[i]]
            user = (train_text(split) + "\n\nCURRENT PLAN:\n" + plan_text(plan) + "\n\n" + concept_check(net, plan, Xtr, ytr)
                    + f"\n\nTraining images still misclassified: " + (", ".join(f"{i} (label {cls()[ytr[i]]}, predicted {cls()[last['train_pred'][i]]})" for i in wrong) or "none")
                    + "\nVALIDATION HISTORY (call: accuracy | builder's notes):\n" + "\n".join(f"{h['call']}: {h['val_acc']:.3f} | {h['notes']}" for h in history)
                    + "\n\nRevise the plan.")
            txt, u = llm_json(revise_system(), user, parse_plan, cache, "revise", client, model_name, cache_file, log, name)
            add(u)
            plan, pinfo = parse_plan(txt)
            plans.append({"after_call": revise_at, "plan": plan, **pinfo})
            net.names, net.where = [c["name"] for c in plan], [c["where"] for c in plan]
            log(f"[{name}] revised, replaced {pinfo['replaced']}: " + "; ".join(f"{c['name']} ({c['where']})" for c in plan))
        sysmsg = builder_system(plan)
        msg = Z.user_prompt(net, split, last, history, budget - call + 1)
        if last:
            msg = msg.replace("\n\nWrite the next complete model.", "\n\n" + concept_check(net, plan, Xtr, ytr) + "\n\nWrite the next complete model.")
        txt, u = llm_json(sysmsg, msg, parse, cache, str(call), client, model_name, cache_file, log, name)
        add(u)
        net, notes = parse(txt)
        pred = net.predict(Xtr)
        last = {"train_pred": pred.tolist(), "train_acc": float((pred == ytr).mean()), "val_acc": net.acc(*split.val)}
        history.append({"call": call, "val_acc": last["val_acc"], "notes": notes})
        calls.append({"call": call, "net": net, "notes": notes, **last})
        log(f"[{name}] call {call:2d} val {last['val_acc']:.3f} train {last['train_acc']:.3f} | {notes[:90]}")
    return calls, tokens, plans
