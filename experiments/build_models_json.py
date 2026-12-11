#!/usr/bin/env python3
"""Collects the 'other kinds of network' results into docs/data/models.json for the article (no API calls).
Three examples per class, three draws, digits and letters; scores on normal and one-pixel-shifted test images."""
import json
from pathlib import Path

import numpy as np

import run_zoo

ROOT = Path(__file__).resolve().parent
Z = lambda kind, task, s: json.loads((ROOT / f"zoo/{kind}-{task}-s{s}.json").read_text())
LIN = json.loads((ROOT / "zoo_linear.json").read_text())
HYB = {(r["task"], r["seed"]): r for r in json.loads((ROOT / "zoo_hybrid.json").read_text())}
AUG = json.loads((ROOT / "zoo_cnn_aug.json").read_text())

# (id, family, who, label, getter(task, seed) -> {"test", "shift"})
ROWS = [
    ("lin_gd", "Weight grid (as above)", "usual", "gradient descent", lambda t, s: dict(zip(("test", "shift"), LIN[f"{t}:{s}"]["gd"]))),
    ("lin_lm", "Weight grid (as above)", "lm", "the language model", lambda t, s: dict(zip(("test", "shift"), LIN[f"{t}:{s}"]["agent"]))),
    ("svm", "Kernel machine", "usual", "SVM solver", lambda t, s: Z("proto", t, s)["baselines"]["svm_rbf"]),
    ("svm_aug", "Kernel machine", "usual", "SVM, plus nudged copies of the examples", lambda t, s: Z("proto2", t, s)["baselines"]["svm_rbf_shiftaug"]),
    ("proto", "Kernel machine", "lm", "language model draws prototypes", lambda t, s: Z("proto", t, s)["agent"]["final"]),
    ("proto2", "Kernel machine", "lm", "…and designs the kernel", lambda t, s: Z("proto2", t, s)["agent"]["final"]),
    ("cnn", "Concept network", "usual", "tiny CNN, gradient descent", lambda t, s: HYB[(t, s)]["cnn_gd"]),
    ("cnn_aug", "Concept network", "usual", "tiny CNN, plus nudged copies", lambda t, s: AUG[f"{t}:{s}"]),
    ("cbm", "Concept network", "lm", "language model picks and builds concepts", lambda t, s: Z("cbm", t, s)["agent"]["final"]),
    ("cbm_v3", "Concept network", "lm", "…with a planner that revises", lambda t, s: Z("cbm_v3", t, s)["agent"]["final"]),
]

out = {"rows": [], "show": {}, "tokens": {}}
for rid, fam, who, label, get in ROWS:
    row = {"id": rid, "family": fam, "who": who, "label": label}
    for t in ("digits", "letters"):
        v = [get(t, s) for s in (0, 1, 2)]
        row[t] = {"test": [round(x["test"], 4) for x in v], "shift": [round(x["shift"], 4) for x in v]}
    out["rows"].append(row)

for t in ("digits", "letters"):
    sp = run_zoo.setup(t, 0)
    k2, c3 = Z("proto2", t, 0), Z("cbm_v3", t, 0)
    out["show"][t] = {"classes": k2["classes"], "test_X": np.rint(sp.test[0] * 16).astype(int).tolist(), "test_y": sp.test[1].tolist(),
                      "proto2": k2["agent"]["net"], "proto": Z("proto", t, 0)["agent"]["net"],
                      "cbm_v3": c3["agent"]["net"], "plans": c3["plans"],
                      "notes": {"proto2": k2["agent"]["calls"][k2["agent"]["submitted"] - 1]["notes"],
                                "cbm_v3": c3["agent"]["calls"][c3["agent"]["submitted"] - 1]["notes"]}}
# the usual-way artifacts for the overview diagrams (first draw): which training images the SVM keeps, and the CNN's filters
from sklearn.svm import SVC
import zoo as ZZ
import hybrid_lr
for t in ("digits", "letters"):
    sp = run_zoo.setup(t, 0)
    hp = Z("proto", t, 0)["baselines"]["svm_params"]
    svm = SVC(C=hp["rbf_C"], gamma=hp["rbf_gamma"]).fit(*sp.train)
    coef = np.abs(svm.dual_coef_).sum(0)
    out["show"][t]["svm_sv"] = [int(i) for i in svm.support_]
    out["show"][t]["svm_w"] = [round(float(c), 3) for c in coef]
    cnn = hybrid_lr.best_cnn(sp)
    out["show"][t]["cnn"] = cnn.to_json()

for kind in ("proto", "proto2", "cbm", "cbm_plancheck", "cbm_v3"):
    tok = [Z(kind, t, s)["tokens"] for t in ("digits", "letters") for s in (0, 1, 2)]
    out["tokens"][kind] = {"in": sum(x["in"] for x in tok), "out": sum(x["out"] for x in tok)}

(ROOT.parent / "docs/data/models.json").write_text(json.dumps(out, separators=(",", ":")))
for r in out["rows"]:
    print(f"{r['id']:8s} " + "  ".join(f"{t} {np.mean(r[t]['test']):.3f}/{np.mean(r[t]['shift']):.3f}" for t in ("digits", "letters")))
print(out["tokens"])
