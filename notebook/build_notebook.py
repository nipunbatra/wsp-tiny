#!/usr/bin/env python3
"""Builds wsp_tiny.ipynb (run: .venv/bin/python build_notebook.py). Edit cells here, not in the .ipynb."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Weight-space programming vs gradient descent, on a network small enough to see

A toy, from-scratch version of the setup in Roboflow Labs' *Weight-Space Programming shows promise for recursive vision
improvement* (Dec 2026), shrunk until **every weight fits on screen**.

* **Data**: scikit-learn's built-in 8×8 handwritten digits (an MNIST-like set, no download). Three easily confused classes: 3, 5, 8.
* **Model**: a linear classifier, `logits = W x + b`, with `W` of shape 3 × 64. That is **3·64 + 3 = 195 weights**,
  and each class's 64 weights can be drawn as an 8×8 image.
* **Ten-shot**: 10 labelled images per class, like the article.
* **Two ways to change the weights**
  1. **Gradient descent** on cross-entropy (a smooth stand-in for accuracy). Every step changes every weight a little.
  2. **Weight-space programming (WSP)**: a language model (`gpt-6.2-astra` by default) reads the weights and the training images as
     numbers, and *writes* new weights. No gradients, no training loop. It may test a candidate only through a **forward service**:
     one call returns predictions on every training image, but only **one number** (accuracy) on the private validation set.
     It has a budget of `CALL_BUDGET` calls.
* **Baselines**: a closed-form **ridge** fit (the article's "one linear layer" check) and gradient descent on **all** training data.

Every LLM reply is cached in `cache/`, so re-running the notebook replays the same run for free. Set `REPLAY = False` to spend
new calls.
""")

code(r"""
import json, time, hashlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from sklearn.datasets import load_digits

MODEL = "gpt-6.2-astra"      # any OpenAI chat model your key can use, e.g. "gpt-5.4-mini" for a cheaper run
CALL_BUDGET = 12             # forward calls the agent may spend (the article used 32 on a far larger model)
CLASSES = (3, 5, 8)          # three digits that are easy to confuse
SHOTS = 10                   # labelled training images per class
SEED = 0
REPLAY = True                # True: reuse cached LLM replies when present; False: always ask the model again
CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
COL = {"gd": "#E8772E", "wsp": "#14A38B", "ridge": "#D9468E", "full": "#7C5CD6", "val": "#2E86DE"}
""")

md("## 1 · Data: ten-shot training set, a private validation set, a held-out test set")
code(r"""
digits = load_digits()
X_all = digits.data / 16.0            # 8x8 pixels in [0, 1], flattened to 64
y_all = digits.target
rng = np.random.default_rng(SEED)
K, D = len(CLASSES), 64

idx = {"train": [], "pool": [], "val": [], "test": []}
for k, c in enumerate(CLASSES):
    ids = rng.permutation(np.where(y_all == c)[0])
    n_test = int(0.4 * len(ids))
    idx["test"] += list(ids[:n_test])
    idx["val"] += list(ids[n_test:n_test + 30])
    pool = ids[n_test + 30:]
    idx["pool"] += list(pool)           # "full data" = the whole training pool
    idx["train"] += list(pool[:SHOTS])  # ten-shot = the first 10 of the pool
remap = {c: k for k, c in enumerate(CLASSES)}
split = {s: (X_all[i], np.array([remap[t] for t in y_all[i]])) for s, i in idx.items()}
for s, (X, y) in split.items():
    print(f"{s:5s}: {len(y):4d} images")

fig, axes = plt.subplots(K, SHOTS, figsize=(SHOTS * 0.9, K * 0.95))
Xtr, ytr = split["train"]
for k in range(K):
    for j, i in enumerate(np.where(ytr == k)[0]):
        axes[k, j].imshow(Xtr[i].reshape(8, 8), cmap="gray_r"); axes[k, j].axis("off")
    axes[k, 0].set_title(f"class '{CLASSES[k]}'", fontsize=8, loc="left")
fig.suptitle("the entire training set: 10 labelled images per class", y=1.02); plt.show()
""")

md("## 2 · The model, and a forward service that only reveals validation *accuracy*")
code(r"""
def logits(W, b, X): return X @ W.T + b
def predict(W, b, X): return logits(W, b, X).argmax(1)
def acc(W, b, X, y): return float((predict(W, b, X) == y).mean())
def ce_loss(W, b, X, y):
    z = logits(W, b, X); z = z - z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

class ForwardService:
    '''One call = run the FIXED model once on every training and validation image.
    Returns full detail for training images, a single number for validation (images and labels stay private).'''
    def __init__(self, budget): self.budget, self.used, self.log = budget, 0, []
    def __call__(self, W, b, who):
        if self.used >= self.budget: raise RuntimeError("forward-call budget exhausted")
        self.used += 1
        Xtr, ytr = split["train"]; Xv, yv = split["val"]
        out = {"call": self.used, "train_pred": predict(W, b, Xtr).tolist(), "train_acc": acc(W, b, Xtr, ytr),
               "val_acc": acc(W, b, Xv, yv)}
        self.log.append({**out, "who": who, "W": W.copy(), "b": b.copy()})
        return out

W0, b0 = np.zeros((K, D)), np.zeros(K)       # both methods start from the same blank network
print("weights:", W0.size + b0.size, "| start: val acc", acc(W0, b0, *split["val"]), "(all ties -> class 0)")
""")

md(r"""
## 3 · Gradient descent: every step nudges every weight

Full-batch gradient descent on the cross-entropy of the 30 training images. We keep **all 195 weights at every step**.
""")
code(r"""
def softmax_grad(W, b, X, y):
    z = logits(W, b, X); z = z - z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1
    return p.T @ X / len(y), p.mean(0)

def run_gd(X, y, steps=300, lr=1.0, l2=0.0):
    W, b = W0.copy(), b0.copy(); hist = [(W.copy(), b.copy())]
    for _ in range(steps):
        gW, gb = softmax_grad(W, b, X, y)
        W -= lr * (gW + l2 * W); b -= lr * gb
        hist.append((W.copy(), b.copy()))
    return hist

gd_hist = run_gd(*split["train"])
full_hist = run_gd(*split["pool"])
curve = lambda hist, s: [acc(W, b, *split[s]) for W, b in hist]
gd_train, gd_val, gd_test = curve(gd_hist, "train"), curve(gd_hist, "val"), curve(gd_hist, "test")
full_val = curve(full_hist, "val")
print(f"ten-shot GD : train {gd_train[-1]:.2f}  val {gd_val[-1]:.2f}  test {gd_test[-1]:.2f}  (after {len(gd_hist)-1} steps)")
print(f"full-data GD: val {full_val[-1]:.2f}  test {acc(*full_hist[-1], *split['test']):.2f}  ({len(split['pool'][1])} training images)")
""")

md(r"""
## 4 · A sober baseline: ridge regression in closed form

The article's check: how much does **one linear fit** explain? Fit `W` to one-hot targets by ridge regression, in one calculation.
Choosing the penalty costs 3 forward calls (one per λ), as in the article.
""")
code(r"""
def ridge(X, y, lam):
    Xa = np.hstack([X, np.ones((len(X), 1))]); Y = np.eye(K)[y] * 2 - 1
    A = np.linalg.solve(Xa.T @ Xa + lam * np.eye(D + 1), Xa.T @ Y)
    return A[:D].T, A[D]

ridge_svc = ForwardService(3)
ridge_fits = {lam: ridge(*split["train"], lam) for lam in (0.1, 1.0, 10.0)}
ridge_res = {lam: ridge_svc(*wb, "ridge")["val_acc"] for lam, wb in ridge_fits.items()}
lam_best = max(ridge_res, key=ridge_res.get)
W_r, b_r = ridge_fits[lam_best]
print("ridge val acc by λ:", ridge_res, "-> λ =", lam_best, "| test", round(acc(W_r, b_r, *split["test"]), 3))
""")

md(r"""
## 5 · Weight-space programming: the language model reads and writes the weights

Each round the model sees, **as plain numbers**: the task, the 30 training images (pixels scaled 0–9), their labels,
the current weights (one 8×8 grid per class), the last forward call's training predictions, and the history of
validation accuracies. It replies with JSON: short notes on what it is doing, and the full new `W` and `b`.
Its reply is checked for shape; a malformed reply does not cost a forward call.
""")
code(r"""
from openai import OpenAI
client = OpenAI()   # reads OPENAI_API_KEY from the environment

def grid(v, fmt):  # 64 numbers -> 8 lines
    return "\n".join(" ".join(fmt(x) for x in v[r * 8:(r + 1) * 8]) for r in range(8))

def image_block():
    Xtr, ytr = split["train"]
    return "\n\n".join(f"image {i} (label {CLASSES[ytr[i]]}):\n" + grid(np.rint(Xtr[i] * 9).astype(int), str) for i in range(len(ytr)))

SYSTEM = f'''You are doing weight-space programming: you edit the weights of a neural network directly, by reasoning, with no
gradients and no training loop. The network is a linear classifier for 8x8 grayscale digit images:
logits[k] = sum_p W[k][p] * x[p] + b[k], prediction = argmax_k logits[k], for classes {list(CLASSES)} (in that order).
Pixels x are in [0, 1]; in the images below they are shown scaled to integers 0..9. W[k] is shown as an 8x8 grid (row by row).
You will see the 30 labelled training images. A forward service tests your weights: it returns predictions on every
training image, but on a private validation set ({len(split['val'][1])} images) it returns ONLY the accuracy.
You have a limited budget of forward calls, so make every call a well-chosen experiment. Validation accuracy is what counts:
do not memorise the 30 training images. You may compute things in your head (e.g. class averages, differences between
classes) and write any values you like.
Reply with JSON only: {{"notes": "<=60 words: what you changed and why", "W": {{"{CLASSES[0]}": [[8 numbers] x 8 rows], ...}}, "b": {{"{CLASSES[0]}": number, ...}}}}'''

def user_msg(W, b, last, history, calls_left):
    parts = [f"Forward calls remaining: {calls_left}.", "TRAINING IMAGES:\n" + image_block(),
             "CURRENT WEIGHTS:\n" + "\n\n".join(f"W[{c}] (b={b[k]:.2f}):\n" + grid(W[k], lambda x: f"{x:+.2f}") for k, c in enumerate(CLASSES))]
    if last:
        wrong = [i for i, p in enumerate(last["train_pred"]) if p != split["train"][1][i]]
        parts.append(f"LAST FORWARD CALL: training accuracy {last['train_acc']:.3f}, validation accuracy {last['val_acc']:.3f}. "
                     f"Misclassified training images: " + (", ".join(f"{i} (label {CLASSES[split['train'][1][i]]}, predicted {CLASSES[last['train_pred'][i]]})" for i in wrong) or "none"))
    if history:
        parts.append("HISTORY (call: validation accuracy | your notes):\n" + "\n".join(f"{h['call']}: {h['val_acc']:.3f} | {h['notes']}" for h in history))
    parts.append("Write the next candidate weights.")
    return "\n\n".join(parts)

def parse(txt):
    j = json.loads(txt)
    W = np.array([np.array(j["W"][str(c)], dtype=float).reshape(64) for c in CLASSES])
    b = np.array([float(j["b"][str(c)]) for c in CLASSES])
    assert W.shape == (K, D) and np.isfinite(W).all() and np.isfinite(b).all()
    return W, b, str(j.get("notes", ""))[:400]

cache_file = CACHE / f"{MODEL}_{'-'.join(map(str, CLASSES))}_s{SEED}_shots{SHOTS}.json"
cache = json.loads(cache_file.read_text()) if (REPLAY and cache_file.exists()) else {}

def ask(call_no, msg):
    key = str(call_no)
    if key in cache and cache[key]["prompt_sha"] == hashlib.sha1(msg.encode()).hexdigest()[:12]:
        return cache[key]["reply"], cache[key]["usage"], True
    for attempt in range(3):
        r = client.chat.completions.create(model=MODEL, response_format={"type": "json_object"},
                                           messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}])
        txt = r.choices[0].message.content
        try:
            parse(txt); break
        except Exception as e:
            print(f"  malformed reply ({e}); asking again (no forward call spent)")
    usage = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}
    cache[key] = {"prompt_sha": hashlib.sha1(msg.encode()).hexdigest()[:12], "reply": txt, "usage": usage}
    cache_file.write_text(json.dumps(cache, indent=1))
    return txt, usage, False
""")
code(r"""
svc = ForwardService(CALL_BUDGET)
W, b = W0.copy(), b0.copy()
last, history, wsp_steps, tokens = None, [], [(W0.copy(), b0.copy())], {"in": 0, "out": 0}
for call in range(1, CALL_BUDGET + 1):
    t0 = time.time()
    txt, usage, cached = ask(call, user_msg(W, b, last, history, CALL_BUDGET - call + 1))
    W, b, notes = parse(txt)
    for k in tokens: tokens[k] += usage[k]
    last = svc(W, b, "wsp")
    history.append({"call": call, "val_acc": last["val_acc"], "notes": notes})
    wsp_steps.append((W.copy(), b.copy()))
    print(f"call {call:2d}  val {last['val_acc']:.3f}  train {last['train_acc']:.3f}  "
          f"{'(cached)' if cached else f'{time.time()-t0:4.0f}s'}  | {notes}")
print("tokens:", tokens)

best = max(svc.log, key=lambda r: r["val_acc"])          # hand in the best-validated weights, as the agents did
W_w, b_w = best["W"], best["b"]
print(f"submitted call {best['call']}: val {best['val_acc']:.3f}, held-out test {acc(W_w, b_w, *split['test']):.3f}")
""")

md("## 6 · The two learning curves")
code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.3, 1]})
a1.plot(gd_train, color=COL["gd"], alpha=.45, label="ten-shot GD · training acc")
a1.plot(gd_val, color=COL["gd"], lw=2.5, label="ten-shot GD · validation acc")
a1.plot(full_val, color=COL["full"], lw=2, ls="--", label="full-data GD · validation acc")
a1.axhline(ridge_res[lam_best], color=COL["ridge"], ls=":", lw=2, label=f"ridge (closed form) · val")
a1.set(xlabel="gradient step (log scale)", ylabel="accuracy", ylim=(0, 1.02), xscale="symlog", title="gradient descent")
a1.legend(fontsize=8, loc="lower right")

vals = [r["val_acc"] for r in svc.log]; best_so_far = np.maximum.accumulate(vals)
calls = np.arange(1, len(vals) + 1)
a2.step(calls, best_so_far, where="post", color=COL["wsp"], alpha=.6, label="best so far")
for c, v, bs in zip(calls, vals, best_so_far):
    new = v >= bs - 1e-12 and (c == 1 or v > best_so_far[c - 2])
    a2.scatter(c, v, s=60, color=COL["wsp"] if new else "white", edgecolor=COL["wsp"] if new else "gray", zorder=3)
a2.plot(calls, [r["train_acc"] for r in svc.log], color=COL["wsp"], alpha=.35, lw=1, label="training acc")
a2.scatter([best["call"]], [best["val_acc"]], s=260, facecolor="none", edgecolor="green", lw=2, label="submitted")
a2.axhline(gd_val[-1], color=COL["gd"], ls="--", label="ten-shot GD (final)")
a2.axhline(ridge_res[lam_best], color=COL["ridge"], ls=":", lw=2, label="ridge")
a2.set(xlabel="forward call (filled = new best, hollow = tried, not better)", ylabel="validation accuracy",
       ylim=(0, 1.02), xticks=calls, title=f"weight-space programming ({MODEL})")
a2.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.show()
""")

md("## 7 · Every weight, at every iteration")
code(r"""
def weight_strip(steps, labels, title, per_column=False):
    vmax = max(np.abs(W).max() for W, _ in steps) or 1
    fig, axes = plt.subplots(K, len(steps), figsize=(1.15 * len(steps), 1.25 * K), squeeze=False)
    for j, (W, b) in enumerate(steps):
        for k in range(K):
            v = (np.abs(W).max() or 1) if per_column else vmax
            ax = axes[k, j]; ax.imshow(W[k].reshape(8, 8), cmap="RdBu_r", vmin=-v, vmax=v); ax.set_xticks([]); ax.set_yticks([])
            if k == 0: ax.set_title(labels[j], fontsize=8)
            if j == 0: ax.set_ylabel(f"W['{CLASSES[k]}']", fontsize=8)
    fig.suptitle(title + "   (red = positive weight, blue = negative)", y=1.02); plt.show()

gd_show = [0, 1, 2, 5, 10, 30, 100, 300]
weight_strip([gd_hist[s] for s in gd_show], [f"step {s}" for s in gd_show], "gradient descent: weights drift smoothly")
weight_strip(wsp_steps, ["start"] + [f"call {c}" for c in range(1, len(wsp_steps))], "weight-space programming: weights are rewritten")
weight_strip([gd_hist[-1], (W_r, b_r), (W_w, b_w), full_hist[-1]], ["ten-shot GD", "ridge", "WSP (submitted)", "full-data GD"],
             "final weights, each column scaled to its own max (only the argmax matters)", per_column=True)
""")

md(r"""
## 8 · How much changes per update?

Gradient descent nudges every weight whose pixel has ink in some training image: about three quarters of them. The
border pixels of these 8×8 digits are blank in every training image, so their gradient is exactly zero. The agent
rewrites most weights on its first call, then makes small, targeted edits.
""")
code(r"""
def deltas(steps):
    out = []
    for (Wa, ba), (Wb, bb) in zip(steps[:-1], steps[1:]):
        d = np.concatenate([(Wb - Wa).ravel(), bb - ba])
        out.append(((np.abs(d) > 1e-3).mean(), np.linalg.norm(d)))
    return np.array(out)
dg, dw = deltas(gd_hist), deltas(wsp_steps)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.3))
a1.plot(dg[:, 0] * 100, color=COL["gd"], label="GD step"); a1.plot(np.arange(1, len(dw) + 1), dw[:, 0] * 100, "o-", color=COL["wsp"], label="WSP call")
a1.set(ylabel="% of weights changed (|Δ| > 0.001)", xlabel="update", ylim=(0, 105), xscale="log", title="how many weights change")
a2.plot(dg[:, 1], color=COL["gd"], label="GD step"); a2.plot(np.arange(1, len(dw) + 1), dw[:, 1], "o-", color=COL["wsp"], label="WSP call")
a2.set(ylabel="size of the update ‖Δw‖", xlabel="update", xscale="log", yscale="log", title="how big each change is")
for a in (a1, a2): a.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 9 · Why not just optimise accuracy with gradients?

Nudge one weight and watch both scores. Accuracy is a **step function** (flat, then jumps): its gradient is zero almost
everywhere. Cross-entropy is smooth, which is why gradient descent optimises it as a stand-in. The agent, instead,
measures the real accuracy directly with forward calls.
""")
code(r"""
Wg, bg = gd_hist[-1]; k_, p_ = 0, int(np.abs(Wg[0]).argmax())
ts = np.linspace(-6, 6, 400); va, lo = [], []
for t in ts:
    Wt = Wg.copy(); Wt[k_, p_] += t
    va.append(acc(Wt, bg, *split["val"])); lo.append(ce_loss(Wt, bg, *split["val"]))
fig, a1 = plt.subplots(figsize=(8, 3.2)); a2 = a1.twinx()
a1.plot(ts, va, color=COL["val"], lw=2.5, drawstyle="steps-mid", label="validation accuracy (what we care about)")
a2.plot(ts, lo, color=COL["gd"], lw=2, label="cross-entropy (smooth stand-in)")
a1.set(xlabel=f"change added to one weight W['{CLASSES[k_]}'][{p_}]", ylabel="accuracy"); a2.set_ylabel("loss")
fig.legend(loc="upper center", fontsize=8, ncol=2); plt.show()
""")

md("## 10 · Held-out test accuracy")
code(r"""
res = {"blank start": acc(W0, b0, *split["test"]), "ten-shot GD": gd_test[-1], "ridge (closed form)": acc(W_r, b_r, *split["test"]),
       f"WSP ({MODEL})": acc(W_w, b_w, *split["test"]), "full-data GD": acc(*full_hist[-1], *split["test"])}
cols = ["gray", COL["gd"], COL["ridge"], COL["wsp"], COL["full"]]
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.barh(list(res)[::-1], list(res.values())[::-1], color=cols[::-1])
for i, v in enumerate(list(res.values())[::-1]): ax.text(v + .01, i, f"{v:.3f}", va="center", fontsize=9)
ax.set(xlim=(0, 1.1), xlabel=f"accuracy on {len(split['test'][1])} held-out test images"); plt.show()
""")

md("## 11 · An animation to scrub through (saved as `wsp_vs_gd.gif`)")
code(r"""
n = max(len(wsp_steps), 1); gd_frames = np.unique(np.geomspace(1, len(gd_hist) - 1, 24).astype(int))
frames = [("gd", s) for s in [0, *gd_frames]] + [("wsp", c) for c in range(n)]
vmax = max(np.abs(W).max() for W, _ in [*gd_hist[::10], *wsp_steps])
fig, axes = plt.subplots(1, K, figsize=(2.4 * K, 2.8))
ims = [ax.imshow(np.zeros((8, 8)), cmap="RdBu_r", vmin=-vmax, vmax=vmax) for ax in axes]
for ax, c in zip(axes, CLASSES): ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"W['{c}']")
title = fig.suptitle("")
def draw(f):
    kind, s = f; W, b = (gd_hist if kind == "gd" else wsp_steps)[s]
    for k in range(K): ims[k].set_data(W[k].reshape(8, 8))
    title.set_text(f"gradient descent · step {s} · val {acc(W, b, *split['val']):.2f}" if kind == "gd"
                   else f"WSP · call {s} · val {acc(W, b, *split['val']):.2f}")
    title.set_color(COL["gd"] if kind == "gd" else COL["wsp"]); return ims
anim = animation.FuncAnimation(fig, draw, frames=frames, interval=350)
anim.save("wsp_vs_gd.gif", writer=animation.PillowWriter(fps=3)); plt.close(fig)
print("saved wsp_vs_gd.gif")

try:   # interactive scrubber when running in Jupyter
    import ipywidgets as w
    @w.interact(gd_step=w.IntSlider(0, 0, len(gd_hist) - 1), wsp_call=w.IntSlider(0, 0, len(wsp_steps) - 1))
    def show(gd_step=0, wsp_call=0):
        weight_strip([gd_hist[gd_step], wsp_steps[wsp_call]], [f"GD step {gd_step}", f"WSP call {wsp_call}"], "scrub")
except Exception as e:
    print("ipywidgets not active:", e)
""")

md(r"""
## 12 · Things to try next

1. **Read, don't write.** Train three GD models on *hidden* class triples, give the model only the weights, and ask
   which digits each was trained on (Takehi et al.'s Experiment 1, in miniature).
2. **Start from a "pretrained" network.** Train on digits {0, 1, 2, 4, 6, 7, 9} first, then ask both methods to adapt to
   {3, 5, 8} with ten shots: closer to the article's setting, where the agent edits a pretrained detector.
3. **Add a hidden layer** (64 → 8 → 3). Can the model still say what each hidden unit detects?
4. **Same budget, blind search.** Random search or evolution strategies with the same 12 forward calls: is reasoning
   better than trying things?
5. **Change the budget and the model** (`CALL_BUDGET`, `MODEL`): the article found most of the gain came early, and that
   weaker models often memorised the training images (training accuracy high, validation flat).
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "wsp_tiny.ipynb"); print("wrote wsp_tiny.ipynb with", len(cells), "cells")
