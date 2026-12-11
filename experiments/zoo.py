"""Two more model families to weight-space program, on the same data, rules and forward-call budget as the linear runs.

  * Proto: a kernel machine, like an RBF support vector machine.
        score[k](x) = b[k] + sum_j A[j][k] * exp(-gamma * ||x - P[j]||^2)
    The parameters are prototype images P[j], their votes A[j], the width gamma and the offsets b.
    Usual way to fit it: an SVM solver (scikit-learn SVC).

  * CBM: a concept bottleneck network with shift-tolerant concepts.
        c[m](x) = max over the 16 5x5 windows w of relu(S[m] . w + d[m])     (is this pattern anywhere?)
        score[k](x) = b[k] + sum_m U[k][m] * c[m](x)
    The language model names every concept. Usual way to fit the same network: gradient descent (a tiny CNN).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import wsp_lib as L

MAXP, M, WIN = 12, 8, 5
NPOS = (8 - WIN + 1) ** 2


# ----------------------------------------------------------------------------- helpers
def shift(X, dx, dy):
    I = X.reshape(-1, 8, 8)
    out = np.zeros_like(I)
    ys, yd = (slice(0, 8 - dy), slice(dy, 8)) if dy >= 0 else (slice(-dy, 8), slice(0, 8 + dy))
    xs, xd = (slice(0, 8 - dx), slice(dx, 8)) if dx >= 0 else (slice(-dx, 8), slice(0, 8 + dx))
    out[:, yd, xd] = I[:, ys, xs]
    return out.reshape(-1, 64)


def shift_acc(predict, X, y):
    return float(np.mean([(predict(shift(X, dx, dy)) == y).mean() for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]))


def patches(X):
    I = X.reshape(-1, 8, 8)
    n = 8 - WIN + 1
    return np.stack([I[:, r:r + WIN, c:c + WIN].reshape(len(X), WIN * WIN) for r in range(n) for c in range(n)], 1)  # (N, 16, 25)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


f2 = lambda v: f"{v:+.2f}"
img9 = lambda v: L.grid(np.clip(np.rint(np.asarray(v) * 9), 0, 9).astype(int), str)
cls = lambda: [str(c) for c in L.NEW]


# ----------------------------------------------------------------------------- the two models
@dataclass
class Proto:
    gamma: float = 0.2
    P: np.ndarray = field(default_factory=lambda: np.zeros((0, 64)))
    A: np.ndarray = None
    b: np.ndarray = None
    labels: list = field(default_factory=list)

    def __post_init__(self):
        if self.A is None:
            self.A = np.zeros((0, L.K))
        if self.b is None:
            self.b = np.zeros(L.K)

    def scores(self, X):
        if len(self.P) == 0:
            return np.tile(self.b, (len(X), 1))
        d = ((X[:, None, :] - self.P[None]) ** 2).sum(2)
        return np.exp(-self.gamma * d) @ self.A + self.b

    def predict(self, X):
        return self.scores(X).argmax(1)

    def acc(self, X, y):
        return float((self.predict(X) == y).mean())

    def to_json(self):
        return {"kind": "proto", "gamma": round(float(self.gamma), 4), "P": np.round(self.P, 3).tolist(), "A": np.round(self.A, 3).tolist(),
                "b": np.round(self.b, 3).tolist(), "labels": self.labels}

    def describe(self):
        if len(self.P) == 0:
            return f"CURRENT MODEL: no prototypes yet; gamma={self.gamma}; b={dict(zip(cls(), np.round(self.b, 2).tolist()))}"
        parts = [f"CURRENT MODEL: gamma={self.gamma:.3f}, b={dict(zip(cls(), np.round(self.b, 2).tolist()))}"]
        for j in range(len(self.P)):
            parts.append(f"prototype {j} ({self.labels[j]}), votes {dict(zip(cls(), np.round(self.A[j], 2).tolist()))}:\n" + img9(self.P[j]))
        return "\n\n".join(parts)

    @staticmethod
    def parse(txt):
        j = json.loads(txt)
        ps = j["prototypes"][:MAXP]
        P = np.array([np.clip(np.array(p["image"], dtype=float).reshape(64) / 9, 0, 1) for p in ps]).reshape(-1, 64)
        A = np.array([[float(p["a"][c]) for c in cls()] for p in ps]).reshape(-1, L.K)
        b = np.array([float(j["b"][c]) for c in cls()])
        g = float(j["gamma"])
        assert g > 0 and np.isfinite(A).all() and np.isfinite(b).all()
        return Proto(g, P, A, b, [str(p.get("label", ""))[:40] for p in ps]), str(j.get("notes", ""))[:400]


@dataclass
class CBM:
    S: np.ndarray = None
    d: np.ndarray = None
    U: np.ndarray = None
    b: np.ndarray = None
    names: list = field(default_factory=list)

    def __post_init__(self):
        if self.S is None:
            self.S, self.d, self.U, self.b = np.zeros((0, WIN * WIN)), np.zeros(0), np.zeros((L.K, 0)), np.zeros(L.K)

    def concepts(self, X, Pt=None):
        if len(self.S) == 0:
            return np.zeros((len(X), 0))
        Pt = patches(X) if Pt is None else Pt
        return np.maximum(Pt @ self.S.T + self.d, 0).max(1)

    def scores(self, X):
        return self.concepts(X) @ self.U.T + self.b

    def predict(self, X):
        return self.scores(X).argmax(1)

    def acc(self, X, y):
        return float((self.predict(X) == y).mean())

    def to_json(self):
        return {"kind": "cbm", "S": np.round(self.S, 3).tolist(), "d": np.round(self.d, 3).tolist(), "U": np.round(self.U, 3).tolist(),
                "b": np.round(self.b, 3).tolist(), "names": self.names}

    def describe(self, Xtr=None):
        if len(self.S) == 0:
            return "CURRENT MODEL: no concepts yet; every score is its offset b = " + str(dict(zip(cls(), np.round(self.b, 2).tolist())))
        parts = ["CURRENT CONCEPTS:"]
        for m in range(len(self.S)):
            parts.append(f"concept {m} \"{self.names[m]}\" (bias {self.d[m]:+.2f}), 5x5 stencil:\n" +
                         "\n".join(" ".join(f2(v) for v in self.S[m][r * WIN:(r + 1) * WIN]) for r in range(WIN)))
        parts.append("CONCEPT-TO-CLASS WEIGHTS:\n" + "\n".join(f"U[{c}] = [{', '.join(f2(v) for v in self.U[k])}], b={self.b[k]:+.2f}"
                                                              for k, c in enumerate(cls())))
        if Xtr is not None:
            C = self.concepts(Xtr)
            parts.append("CONCEPT VALUES on the training images (current model):\n" +
                         "\n".join(f"image {i}: [{', '.join(f'{v:.2f}' for v in C[i])}]" for i in range(len(C))))
        return "\n\n".join(parts)

    @staticmethod
    def parse(txt):
        j = json.loads(txt)
        cs = j["concepts"][:M]
        S = np.array([np.array(c["stencil"], dtype=float).reshape(WIN * WIN) for c in cs]).reshape(-1, WIN * WIN)
        d = np.array([float(c.get("bias", 0)) for c in cs])
        U = np.array([np.array(j["U"][c], dtype=float).reshape(len(cs)) for c in cls()]).reshape(L.K, len(cs))
        b = np.array([float(j["b"][c]) for c in cls()])
        for a in (S, d, U, b):
            assert np.isfinite(a).all()
        return CBM(S, d, U, b, [str(c.get("name", ""))[:60] for c in cs]), str(j.get("notes", ""))[:400]


# ----------------------------------------------------------------------------- prompts
def common():
    return (
        "You are doing weight-space programming: you set a model's parameters directly, by reasoning, with no gradients, no solver "
        f"and no training loop. Images are 8x8 grayscale {L.DESC}; pixels x are in [0, 1] (shown below scaled to integers 0..9). "
        f"Classes, in order: {cls()}. prediction = argmax_k score[k].\n"
        "A forward service tests your parameters: it returns predictions on every training image, but on a private, correctly "
        "labelled validation set it returns ONLY the accuracy. You have a limited budget of forward calls: make every call a "
        "well-chosen experiment. Validation accuracy is what counts: do not memorise the training images.\n"
    )


def system_prompt(kind):
    k0 = cls()[0]
    if kind == "proto":
        return common() + (
            "Model: a kernel machine, like an RBF support vector machine. "
            "score[k](x) = b[k] + sum_j a[j][k] * exp(-gamma * sum_p (x[p] - P[j][p])^2), with x and P[j] in [0, 1]. "
            f"You choose up to {MAXP} prototypes P[j]: 8x8 images you draw yourself (integers 0..9, meaning value/9) or copy from the "
            "training images; each prototype's vote a[j][k] for every class; gamma > 0; and the offsets b.\n"
            'Reply with JSON only: {"notes": "<=60 words: what you changed and why", "gamma": number, '
            f'"prototypes": [{{"label": "short description", "image": [[8 integers 0..9] x 8 rows], "a": {{"{k0}": number, ...}}}}, ...], '
            f'"b": {{"{k0}": number, ...}}}}'
        )
    return common() + (
        f"Model: a concept bottleneck network. First, up to {M} concepts that you name. Concept m has a 5x5 stencil S[m] and a "
        "bias d[m]; the stencil is slid over all 16 positions of a 5x5 window in the 8x8 image, and the concept's value is "
        "c[m] = max over positions of relu(sum S[m] * window + d[m]). So a concept answers 'is this pattern anywhere in the image?'. "
        "Then score[k] = b[k] + sum_m U[k][m] * c[m].\n"
        'Reply with JSON only: {"notes": "<=60 words: what you changed and why", "concepts": [{"name": "short human-readable '
        'description", "stencil": [[5 numbers] x 5 rows], "bias": number}, ...], '
        f'"U": {{"{k0}": [one number per concept], ...}}, "b": {{"{k0}": number, ...}}}}'
    )


def user_prompt(model, split, last, history, calls_left):
    Xtr, ytr = split.train
    imgs = "\n\n".join(f"image {i} (label {cls()[ytr[i]]}):\n" + img9(Xtr[i]) for i in range(len(ytr)))
    parts = [f"Forward calls remaining: {calls_left}.", "TRAINING IMAGES (with their labels):\n" + imgs,
             model.describe(Xtr) if isinstance(model, CBM) else model.describe()]
    if last:
        wrong = [i for i, p in enumerate(last["train_pred"]) if p != ytr[i]]
        parts.append(f"LAST FORWARD CALL: training accuracy {last['train_acc']:.3f}, validation accuracy {last['val_acc']:.3f}. "
                     "Training images predicted wrongly: " + (", ".join(f"{i} (label {cls()[ytr[i]]}, predicted {cls()[last['train_pred'][i]]})" for i in wrong) or "none"))
    if history:
        parts.append("HISTORY (call: validation accuracy | your notes):\n" + "\n".join(f"{h['call']}: {h['val_acc']:.3f} | {h['notes']}" for h in history))
    parts.append("Write the next complete model.")
    return "\n\n".join(parts)


def run_agent(name, kind, split, model_name, budget, cache_dir: Path, client=None, log=print):
    cache_file = cache_dir / f"{name}__{model_name}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    Cls = Proto if kind == "proto" else CBM
    sysmsg = system_prompt(kind)
    net, last, history, calls, tokens = Cls(), None, [], [], {"in": 0, "out": 0}
    Xtr, ytr = split.train
    for call in range(1, budget + 1):
        msg = user_prompt(net, split, last, history, budget - call + 1)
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
                    Cls.parse(txt)
                    break
                except Exception as e:
                    log(f"[{name}] call {call}: malformed reply ({e}), retry {attempt + 1}")
            usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
            cache[str(call)] = {"sha": sha, "reply": txt, "usage": usage, "secs": round(time.time() - t0, 1)}
            cache_file.write_text(json.dumps(cache, indent=1))
        net, notes = Cls.parse(txt)
        for k in tokens:
            tokens[k] += usage[k]
        pred = net.predict(Xtr)
        last = {"train_pred": pred.tolist(), "train_acc": float((pred == ytr).mean()), "val_acc": net.acc(*split.val)}
        history.append({"call": call, "val_acc": last["val_acc"], "notes": notes})
        calls.append({"call": call, "net": net, "notes": notes, **last})
        log(f"[{name}] call {call:2d} val {last['val_acc']:.3f} train {last['train_acc']:.3f} | {notes[:90]}")
    return calls, tokens


# ----------------------------------------------------------------------------- the usual ways
def cnn_gd(X, y, Xv, yv, steps=1500, lr=0.5, inits=3):
    """The CBM architecture trained by gradient descent from random starts (a tiny CNN, no concept labels).
    Keeps the best validation checkpoint over all steps and starts."""
    Pt, n = patches(X), len(y)
    best = (-1, None)
    for seed in range(inits):
        rng = np.random.default_rng(seed)
        S, d = rng.normal(0, 0.3, (M, WIN * WIN)), np.zeros(M)
        U, b = rng.normal(0, 0.3, (L.K, M)), np.zeros(L.K)
        for t in range(steps + 1):
            if t % 10 == 0:
                net = CBM(S.copy(), d.copy(), U.copy(), b.copy(), [f"unit {m}" for m in range(M)])
                v = net.acc(Xv, yv)
                if v > best[0]:
                    best = (v, net)
            z = Pt @ S.T + d                       # (n, 16, M)
            a = np.maximum(z, 0)
            idx = a.argmax(1)                      # (n, M)
            c = a.max(1)
            p = softmax(c @ U.T + b)
            p[np.arange(n), y] -= 1
            p /= n
            gU, gb = p.T @ c, p.sum(0)
            dc = p @ U                             # (n, M)
            zs = z[np.arange(n)[:, None], idx, np.arange(M)[None]]
            dz = dc * (zs > 0)
            ps = Pt[np.arange(n)[:, None], idx]    # (n, M, 25)
            S -= lr * np.einsum("nm,nmp->mp", dz, ps)
            d -= lr * dz.sum(0)
            U -= lr * gU
            b -= lr * gb
    return best[1]


def svc_fit(X, y, Xv, yv):
    from sklearn.svm import SVC, LinearSVC
    rbf = max(((C, g) for C in (0.1, 1, 10, 100) for g in (0.01, 0.03, 0.1, 0.3, 1)),
              key=lambda cg: SVC(C=cg[0], gamma=cg[1]).fit(X, y).score(Xv, yv))
    lin = max((0.01, 0.1, 1, 10), key=lambda C: LinearSVC(C=C, max_iter=20000).fit(X, y).score(Xv, yv))
    return SVC(C=rbf[0], gamma=rbf[1]).fit(X, y), LinearSVC(C=lin, max_iter=20000).fit(X, y), {"rbf_C": rbf[0], "rbf_gamma": rbf[1], "lin_C": lin}
