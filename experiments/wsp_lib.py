"""Tiny weight-space-programming experiments: gradient descent vs an LLM that edits weights directly.

Two models on scikit-learn's 8x8 digits:
  * "scratch": linear classifier W (K x 64) + b, starting from zeros.
  * "pretrained": MLP 64 -> 16 (ReLU) -> K. The hidden layer is pretrained on the OTHER seven digits; the new head starts at zero.
Settings vary the number of shots and add label noise to the training set (validation and test labels stay clean).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

NEW = (3, 5, 8)
OLD = (0, 1, 2, 4, 6, 7, 9)
K, D, H = 3, 64, 16

_digits = load_digits()
X_ALL = _digits.data / 16.0
Y_ALL = _digits.target
DESC = "digits"  # how the system prompt names the images


def set_task(X, Y, classes, desc):
    """Point every function below at another dataset (used for letters and clothing; the digits are the default)."""
    global X_ALL, Y_ALL, NEW, K, DESC
    X_ALL, Y_ALL, NEW, K, DESC = X, Y, tuple(classes), len(classes), desc


# ----------------------------------------------------------------------------- data
@dataclass
class Split:
    train: tuple
    train_clean_y: np.ndarray
    val: tuple
    test: tuple
    pool: tuple
    flipped: list = field(default_factory=list)


def make_split(shots: int, noise: int = 0, seed: int = 0) -> Split:
    """`shots` labelled images per class; `noise` of them per class get a wrong label (a different class among NEW)."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": [], "pool": []}
    for c in NEW:
        ids = rng.permutation(np.where(Y_ALL == c)[0])
        n_test = int(0.4 * len(ids))
        parts["test"] += list(ids[:n_test])
        parts["val"] += list(ids[n_test:n_test + 30])
        pool = ids[n_test + 30:]
        parts["pool"] += list(pool)
        parts["train"] += list(pool[:shots])
    remap = {c: k for k, c in enumerate(NEW)}
    xy = {s: (X_ALL[i], np.array([remap[t] for t in Y_ALL[i]])) for s, i in parts.items()}
    Xtr, ytr = xy["train"]
    clean = ytr.copy()
    noisy = ytr.copy()
    flipped = []
    for k in range(K):
        idx = np.where(clean == k)[0][:noise]
        for i in idx:
            noisy[i] = (k + 1 + rng.integers(0, K - 1)) % K
            flipped.append(int(i))
    return Split((Xtr, noisy), clean, xy["val"], xy["test"], xy["pool"], flipped)


# ----------------------------------------------------------------------------- models
relu = lambda z: np.maximum(z, 0)


@dataclass
class Net:
    """kind 'linear': W2 (K x 64), b2. kind 'mlp': W1 (H x 64), b1, W2 (K x H), b2."""
    kind: str
    W2: np.ndarray
    b2: np.ndarray
    W1: np.ndarray | None = None
    b1: np.ndarray | None = None

    def copy(self):
        c = lambda a: None if a is None else a.copy()
        return Net(self.kind, c(self.W2), c(self.b2), c(self.W1), c(self.b1))

    def hidden(self, X):
        return X if self.kind == "linear" else relu(X @ self.W1.T + self.b1)

    def logits(self, X):
        return self.hidden(X) @ self.W2.T + self.b2

    def predict(self, X):
        return self.logits(X).argmax(1)

    def acc(self, X, y):
        return float((self.predict(X) == y).mean())

    def flat(self):
        parts = [self.W2.ravel(), self.b2] + ([] if self.kind == "linear" else [self.W1.ravel(), self.b1])
        return np.concatenate(parts)

    def to_json(self, nd=3):
        r = lambda a: None if a is None else np.round(a, nd).tolist()
        return {"kind": self.kind, "W2": r(self.W2), "b2": r(self.b2), "W1": r(self.W1), "b1": r(self.b1)}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ce(net, X, y):
    p = softmax(net.logits(X))
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def grads(net, X, y):
    h = net.hidden(X)
    p = softmax(h @ net.W2.T + net.b2)
    p[np.arange(len(y)), y] -= 1
    p /= len(y)
    g = {"W2": p.T @ h, "b2": p.sum(0)}
    if net.kind == "mlp":
        dh = (p @ net.W2) * (h > 0)
        g["W1"], g["b1"] = dh.T @ X, dh.sum(0)
    return g


def run_gd(net0: Net, X, y, steps=300, lr=1.0, train=("W2", "b2", "W1", "b1")):
    net = net0.copy()
    hist = [net.copy()]
    for _ in range(steps):
        g = grads(net, X, y)
        for k in g:
            if k in train:
                setattr(net, k, getattr(net, k) - lr * g[k])
        hist.append(net.copy())
    return hist


def pretrain_mlp(seed=0, steps=3000, lr=0.5):
    """Hidden layer learned on the OTHER seven digits (all their images). Returns (W1, b1, accuracy on those digits)."""
    rng = np.random.default_rng(seed)
    mask = np.isin(Y_ALL, OLD)
    X, y = X_ALL[mask], np.array([OLD.index(t) for t in Y_ALL[mask]])
    net = Net("mlp", rng.normal(0, 0.1, (len(OLD), H)), np.zeros(len(OLD)), rng.normal(0, 0.3, (H, D)), np.zeros(H))
    for _ in range(steps):
        g = grads(net, X, y)
        for k in g:
            setattr(net, k, getattr(net, k) - lr * g[k])
    return net.W1, net.b1, net.acc(X, y)


def ridge_head(net0: Net, X, y, lam):
    h = net0.hidden(X)
    ha = np.hstack([h, np.ones((len(h), 1))])
    Y = np.eye(K)[y] * 2 - 1
    A = np.linalg.solve(ha.T @ ha + lam * np.eye(ha.shape[1]), ha.T @ Y)
    out = net0.copy()
    out.W2, out.b2 = A[:-1].T, A[-1]
    return out


# ----------------------------------------------------------------------------- the agent
def grid(v, fmt):
    return "\n".join(" ".join(fmt(x) for x in v[r * 8:(r + 1) * 8]) for r in range(8))


f2 = lambda x: f"{x:+.2f}"


def system_prompt(kind, n_val):
    common = (
        "You are doing weight-space programming: you change a neural network's weights directly, by reasoning, with no "
        f"gradients and no training loop. Images are 8x8 grayscale {DESC}; pixels x are in [0, 1] (shown below scaled to "
        f"integers 0..9). Classes, in order: {list(NEW)}. prediction = argmax_k logits[k].\n"
        "A forward service tests your weights: it returns predictions on every training image, but on a private, correctly "
        f"labelled validation set ({n_val} images) it returns ONLY the accuracy. You have a limited budget of forward calls: "
        "make every call a well-chosen experiment. Validation accuracy is what counts: do not memorise the training images. "
        "Some training labels MAY be wrong; judge for yourself.\n"
    )
    if kind == "linear":
        return common + (
            "Network: logits[k] = sum_p W[k][p] * x[p] + b[k]. W[k] is shown as an 8x8 grid.\n"
            'Reply with JSON only: {"notes": "<=60 words: what you changed and why", '
            f'"W": {{"{NEW[0]}": [[8 numbers] x 8 rows], ...}}, "b": {{"{NEW[0]}": number, ...}}}}'
        )
    return common + (
        f"Network: h[j] = relu(sum_p W1[j][p] * x[p] + b1[j]) for {H} hidden units, then logits[k] = sum_j W2[k][j] * h[j] + b2[k].\n"
        "The hidden layer was pretrained on OTHER digits (0,1,2,4,6,7,9); it was never trained on 3, 5 or 8. The head W2 is new.\n"
        "Each hidden unit's weights W1[j] are shown as an 8x8 grid. You also see every training image's hidden activations.\n"
        'Reply with JSON only: {"notes": "<=60 words: what you changed and why", '
        f'"W2": {{"{NEW[0]}": [{H} numbers], ...}}, "b2": {{"{NEW[0]}": number, ...}}, '
        '"hidden_edits": [ {"unit": j, "W1": [[8 numbers] x 8 rows], "b1": number}, ... ]}  '
        "(hidden_edits may be an empty list; list only the hidden units you rewrite)."
    )


def user_prompt(net: Net, split: Split, last, history, calls_left):
    Xtr, ytr = split.train
    imgs = "\n\n".join(f"image {i} (label {NEW[ytr[i]]}):\n" + grid(np.rint(Xtr[i] * 9).astype(int), str) for i in range(len(ytr)))
    parts = [f"Forward calls remaining: {calls_left}.", "TRAINING IMAGES (with their given labels):\n" + imgs]
    if net.kind == "linear":
        parts.append("CURRENT WEIGHTS:\n" + "\n\n".join(f"W[{c}] (b={net.b2[k]:.2f}):\n" + grid(net.W2[k], f2) for k, c in enumerate(NEW)))
    else:
        parts.append("HIDDEN UNITS (pretrained, current):\n" + "\n\n".join(f"W1[{j}] (b1={net.b1[j]:.2f}):\n" + grid(net.W1[j], f2) for j in range(H)))
        parts.append("CURRENT HEAD:\n" + "\n".join(f"W2[{c}] = [{', '.join(f2(v) for v in net.W2[k])}], b2={net.b2[k]:.2f}" for k, c in enumerate(NEW)))
        hs = net.hidden(Xtr)
        parts.append("HIDDEN ACTIVATIONS of training images (current hidden layer):\n" +
                     "\n".join(f"image {i}: [{', '.join(f'{v:.1f}' for v in hs[i])}]" for i in range(len(ytr))))
    if last:
        wrong = [i for i, p in enumerate(last["train_pred"]) if p != ytr[i]]
        parts.append(f"LAST FORWARD CALL: training accuracy (vs the given labels) {last['train_acc']:.3f}, validation accuracy "
                     f"{last['val_acc']:.3f}. Training images whose prediction differs from the given label: "
                     + (", ".join(f"{i} (label {NEW[ytr[i]]}, predicted {NEW[last['train_pred'][i]]})" for i in wrong) or "none"))
    if history:
        parts.append("HISTORY (call: validation accuracy | your notes):\n" + "\n".join(f"{h['call']}: {h['val_acc']:.3f} | {h['notes']}" for h in history))
    parts.append("Write the next candidate weights.")
    return "\n\n".join(parts)


def parse_reply(txt, net: Net) -> tuple[Net, str, list]:
    j = json.loads(txt)
    out = net.copy()
    edited = []
    if net.kind == "linear":
        out.W2 = np.array([np.array(j["W"][str(c)], dtype=float).reshape(D) for c in NEW])
        out.b2 = np.array([float(j["b"][str(c)]) for c in NEW])
    else:
        out.W2 = np.array([np.array(j["W2"][str(c)], dtype=float).reshape(H) for c in NEW])
        out.b2 = np.array([float(j["b2"][str(c)]) for c in NEW])
        for e in j.get("hidden_edits") or []:
            u = int(e["unit"])
            assert 0 <= u < H
            out.W1[u] = np.array(e["W1"], dtype=float).reshape(D)
            if "b1" in e:
                out.b1[u] = float(e["b1"])
            edited.append(u)
    for a in (out.W2, out.b2, out.W1, out.b1):
        if a is not None:
            assert np.isfinite(a).all()
    return out, str(j.get("notes", ""))[:400], edited


def run_agent(name, net0: Net, split: Split, model, budget, cache_dir: Path, client=None, log=print):
    cache_file = cache_dir / f"{name}__{model}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    sysmsg = system_prompt(net0.kind, len(split.val[1]))
    net, last, history, calls, tokens = net0.copy(), None, [], [], {"in": 0, "out": 0}
    Xtr, ytr = split.train
    for call in range(1, budget + 1):
        msg = user_prompt(net, split, last, history, budget - call + 1)
        sha = hashlib.sha1((sysmsg + msg).encode()).hexdigest()[:12]
        if str(call) in cache and cache[str(call)]["sha"] == sha:
            txt, usage = cache[str(call)]["reply"], cache[str(call)]["usage"]
        else:
            t0 = time.time()
            for attempt in range(4):
                r = client.chat.completions.create(model=model, response_format={"type": "json_object"},
                                                   messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": msg}])
                txt = r.choices[0].message.content
                try:
                    parse_reply(txt, net)
                    break
                except Exception as e:  # malformed: ask again, no forward call spent
                    log(f"[{name}] call {call}: malformed reply ({e}), retry {attempt + 1}")
            usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
            cache[str(call)] = {"sha": sha, "reply": txt, "usage": usage, "secs": round(time.time() - t0, 1)}
            cache_file.write_text(json.dumps(cache, indent=1))
        net, notes, edited = parse_reply(txt, net)
        for k in tokens:
            tokens[k] += usage[k]
        pred = net.predict(Xtr)
        last = {"train_pred": pred.tolist(), "train_acc": float((pred == ytr).mean()), "val_acc": net.acc(*split.val)}
        history.append({"call": call, "val_acc": last["val_acc"], "notes": notes})
        calls.append({"call": call, "net": net.copy(), "notes": notes, "edited_units": edited, **last})
        log(f"[{name}] call {call:2d} val {last['val_acc']:.3f} train {last['train_acc']:.3f} | {notes[:90]}")
    return calls, tokens
