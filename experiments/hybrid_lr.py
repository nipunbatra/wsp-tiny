"""The tiny CNN fitted the usual way, learning rate chosen on validation (as in hybrid.py)."""
import zoo as Z


def best_cnn(sp, lrs=(0.5, 0.1, 0.05, 0.02)):
    return max((Z.cnn_gd(*sp.train, *sp.val, lr=lr) for lr in lrs), key=lambda n: n.acc(*sp.val))
