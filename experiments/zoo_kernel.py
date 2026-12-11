"""Kernel machine, version 2: the language model also programs the kernel.

    score[k](x) = b[k] + sum_j a[j][k] * max over allowed shifts s of exp(-gamma[j] * sum_p m[p] * (shift(x, s)[p] - P[j][p])^2)

New parameters it writes: a pixel mask m (where to look; 64 non-negative weights), the set of allowed one-pixel shifts (which moves
count as 'the same picture'), and a width gamma per prototype. Prototypes and votes as before.
Usual ways to fit it: an RBF SVM, and an RBF SVM trained on shifted copies of the training images (the standard way to teach an
SVM shift invariance).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

import wsp_lib as L
import zoo as Z
from zoo import MAXP, cls, img9

SHIFTS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


class Proto2:
    def __init__(self, P=None, A=None, gam=None, b=None, labels=None, mask=None, shifts=None):
        self.P = np.zeros((0, 64)) if P is None else P
        self.A = np.zeros((0, L.K)) if A is None else A
        self.gam = np.zeros(0) if gam is None else gam
        self.b = np.zeros(L.K) if b is None else b
        self.labels = labels or []
        self.mask = np.ones(64) if mask is None else mask
        self.shifts = shifts or [(0, 0)]

    def scores(self, X):
        if len(self.P) == 0:
            return np.tile(self.b, (len(X), 1))
        best = None
        for dx, dy in self.shifts:
            Xs = Z.shift(X, dx, dy) if (dx or dy) else X
            d = (((Xs[:, None, :] - self.P[None]) ** 2) * self.mask).sum(2)          # (n, J)
            k = np.exp(-self.gam[None] * d)
            best = k if best is None else np.maximum(best, k)
        return best @ self.A + self.b

    def predict(self, X):
        return self.scores(X).argmax(1)

    def acc(self, X, y):
        return float((self.predict(X) == y).mean())

    def to_json(self):
        return {"kind": "proto2", "P": np.round(self.P, 3).tolist(), "A": np.round(self.A, 3).tolist(), "gamma": np.round(self.gam, 4).tolist(),
                "b": np.round(self.b, 3).tolist(), "labels": self.labels, "mask": np.round(self.mask, 3).tolist(), "shifts": self.shifts}

    def describe(self):
        head = (f"CURRENT KERNEL: allowed shifts {[list(s) for s in self.shifts]}; pixel mask:\n"
                + "\n".join(" ".join(f"{v:.1f}" for v in self.mask[r * 8:(r + 1) * 8]) for r in range(8))
                + f"\noffsets b={dict(zip(cls(), np.round(self.b, 2).tolist()))}")
        if len(self.P) == 0:
            return head + "\nno prototypes yet"
        return head + "\n\n" + "\n\n".join(
            f"prototype {j} ({self.labels[j]}), gamma {self.gam[j]:.3f}, votes {dict(zip(cls(), np.round(self.A[j], 2).tolist()))}:\n" + img9(self.P[j])
            for j in range(len(self.P)))

    @staticmethod
    def parse(txt):
        j = json.loads(txt)
        ps = j["prototypes"][:MAXP]
        P = np.array([np.clip(np.array(p["image"], dtype=float).reshape(64) / 9, 0, 1) for p in ps]).reshape(-1, 64)
        A = np.array([[float(p["a"].get(c, 0)) for c in cls()] for p in ps]).reshape(-1, L.K)  # a vote left out means 0
        gam = np.array([float(p.get("gamma", j.get("gamma", 0.2))) for p in ps])
        b = np.array([float(j["b"][c]) for c in cls()])
        mask = np.clip(np.array(j["mask"], dtype=float).reshape(64), 0, 5)
        shifts = sorted({(int(s[0]), int(s[1])) for s in j["shifts"]} | {(0, 0)})
        assert all(s in SHIFTS for s in shifts), "shifts must be within one pixel"
        assert (gam > 0).all() and np.isfinite(A).all() and np.isfinite(b).all()
        return Proto2(P, A, gam, b, [str(p.get("label", ""))[:40] for p in ps], mask, shifts), str(j.get("notes", ""))[:400]


def system_prompt():
    k0 = cls()[0]
    return Z.common() + (
        "Model: a kernel machine, like an RBF support vector machine, where you also design the kernel.\n"
        "score[k](x) = b[k] + sum_j a[j][k] * max over allowed shifts s of exp(-gamma[j] * sum_p m[p] * (shift(x, s)[p] - P[j][p])^2), "
        "with x and P[j] in [0, 1].\n"
        f"You choose: up to {MAXP} prototypes P[j] (8x8 images you draw, integers 0..9 meaning value/9, or copies of training images), "
        "each prototype's votes a[j][k] and width gamma[j] > 0; the offsets b; a pixel mask m (8x8 non-negative weights, 0 = ignore "
        "this pixel, 1 = normal, up to 5 = extra important); and the allowed shifts: a list of [dx, dy] with dx, dy in {-1, 0, 1} "
        "(the image is moved by that many pixels, right/down positive, before comparing; [0, 0] is always included). A shift makes "
        "a prototype match the same shape one pixel away, at the cost of also matching more loosely.\n"
        'Reply with JSON only: {"notes": "<=60 words: what you changed and why", "shifts": [[0, 0], ...], "mask": [[8 numbers] x 8 rows], '
        f'"prototypes": [{{"label": "short description", "gamma": number, "image": [[8 integers 0..9] x 8 rows], "a": {{"{k0}": number, ...}}}}, ...], '
        f'"b": {{"{k0}": number, ...}}}}'
    )


def run_agent(name, split, model_name, budget, cache_dir: Path, client=None, log=print):
    cache_file = cache_dir / f"{name}__{model_name}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    sysmsg = system_prompt()
    net, last, history, calls, tokens = Proto2(), None, [], [], {"in": 0, "out": 0}
    Xtr, ytr = split.train
    for call in range(1, budget + 1):
        msg = Z.user_prompt(net, split, last, history, budget - call + 1)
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
                    Proto2.parse(txt)
                    break
                except Exception as e:
                    log(f"[{name}] call {call}: malformed reply ({e}), retry {attempt + 1}")
            usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
            cache[str(call)] = {"sha": sha, "reply": txt, "usage": usage, "secs": round(time.time() - t0, 1)}
            cache_file.write_text(json.dumps(cache, indent=1))
        net, notes = Proto2.parse(txt)
        for k in tokens:
            tokens[k] += usage[k]
        pred = net.predict(Xtr)
        last = {"train_pred": pred.tolist(), "train_acc": float((pred == ytr).mean()), "val_acc": net.acc(*split.val)}
        history.append({"call": call, "val_acc": last["val_acc"], "notes": notes})
        calls.append({"call": call, "net": net, "notes": notes, **last})
        log(f"[{name}] call {call:2d} val {last['val_acc']:.3f} train {last['train_acc']:.3f} shifts {len(net.shifts)} | {notes[:80]}")
    return calls, tokens


def svm_shift_aug(X, y, Xv, yv):
    """RBF SVM trained on the training images plus all eight one-pixel shifts of each, C and gamma chosen on validation."""
    from sklearn.svm import SVC
    Xa = np.vstack([Z.shift(X, dx, dy) if (dx or dy) else X for dx, dy in SHIFTS])
    ya = np.tile(y, len(SHIFTS))
    C, g = max(((C, g) for C in (0.1, 1, 10, 100) for g in (0.01, 0.03, 0.1, 0.3, 1)),
               key=lambda cg: SVC(C=cg[0], gamma=cg[1]).fit(Xa, ya).score(Xv, yv))
    return SVC(C=C, gamma=g).fit(Xa, ya)
