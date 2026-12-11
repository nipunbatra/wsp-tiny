"""8x8 versions of handwritten lowercase letters (EMNIST byclass) and clothing (Fashion-MNIST), made to look like
scikit-learn's digits: about 180 images per class, pixels in [0, 1].

The raw 28x28 IDX files are read once from RAW and the small 8x8 result is saved to data/<name>.npz, which is
committed, so nobody else needs the raw files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = Path.home() / "git/llm-weight-forensics/data"
PER_CLASS = 180

LETTERS = ("a", "b", "c", "d")
FASHION = {0: "top", 1: "trouser", 3: "dress", 5: "sandal", 7: "sneaker", 8: "bag", 9: "boot", 2: "pullover", 4: "coat", 6: "shirt"}


def idx(path):
    b = path.read_bytes()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)


def to8(img28, crop):
    """crop: pixels removed from each side before pooling down to 8x8 (2 for EMNIST: 24/3; -2 pads Fashion to 32/4)."""
    a = img28.astype(float) / 255
    a = a[crop:28 - crop, crop:28 - crop] if crop > 0 else np.pad(a, -crop)
    s = a.shape[0] // 8
    return a.reshape(8, s, 8, s).mean((1, 3))


def build(name):
    out = HERE / "data" / f"{name}.npz"
    if out.exists():
        z = np.load(out)
        return z["X"], z["y"]
    rng = np.random.default_rng(0)
    if name == "edigits":  # handwritten digits from EMNIST, prepared exactly like the letters
        X = idx(RAW / "EMNIST/raw/emnist-digits-test-images-idx3-ubyte").transpose(0, 2, 1)
        Y = idx(RAW / "EMNIST/raw/emnist-digits-test-labels-idx1-ubyte")
        codes = {d: str(d) for d in (3, 5, 8)}
        crop = 2
    elif name == "letters":
        X = idx(RAW / "EMNIST/raw/emnist-byclass-test-images-idx3-ubyte").transpose(0, 2, 1)  # EMNIST is stored transposed
        Y = idx(RAW / "EMNIST/raw/emnist-byclass-test-labels-idx1-ubyte")
        codes = {36 + ord(c) - ord("a"): c for c in LETTERS}  # byclass: 0-9 digits, 10-35 A-Z, 36-61 a-z
        crop = 2
    else:
        X = idx(RAW / "FashionMNIST/raw/t10k-images-idx3-ubyte")
        Y = idx(RAW / "FashionMNIST/raw/t10k-labels-idx1-ubyte")
        codes = FASHION
        crop = -2
    xs, ys = [], []
    for code, lab in codes.items():
        ids = rng.permutation(np.where(Y == code)[0])[:PER_CLASS]
        for i in ids:
            v = to8(X[i], crop)
            xs.append((v / max(v.max(), 1e-9)).ravel())  # each image scaled so its brightest pixel is 1, like the digits
            ys.append(lab)
    X8, y8 = np.round(np.array(xs), 4), np.array(ys)
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, X=X8, y=y8)
    return X8, y8


if __name__ == "__main__":
    for n in ("letters", "fashion", "edigits"):
        X, y = build(n)
        print(n, X.shape, {c: int((y == c).sum()) for c in np.unique(y)})
