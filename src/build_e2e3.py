"""Assemble the three single-cause datasets into one end-to-end training set.

Block layout of the 16-dim input, identical for training and for the seven test
configurations:

    [b1_type(3), b2_type(3), b1_state(2), b2_state(2), heat_flag(2), c, h, W, H]

with state/flag pairs written as [active, inactive].
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR

OUT_X = os.path.join(CACHE_DIR, "e2e3_X.npy")
OUT_Y = os.path.join(CACHE_DIR, "e2e3_y.npy")
OUT_M = os.path.join(CACHE_DIR, "e2e3_meta.npz")

H_ON = np.array([1.0, 0.0], np.float32)
H_OFF = np.array([0.0, 1.0], np.float32)


def main():
    h = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)
    b = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)
    d = np.load(os.path.join(SIM_DIR, "dataset_direct.npz"), allow_pickle=True)
    al = np.load(os.path.join(CACHE_DIR, "align.npz"))
    j1, j2 = al["j1"], al["j2"]

    n = len(d["X"])
    hx = np.asarray(h["X"], np.float32)          # (n,10): b1(3), b2(3), c,h,W,H
    bx = np.asarray(b["X"], np.float32)          # (2n,12): active(3), ref(3), c,h,W,H, ...
    hy = h["y"]
    by = b["y"]
    dy = d["y"]

    X = np.zeros((3 * n, 16), np.float32)
    y = np.zeros((3 * n, 100, 100), np.float32)

    # block 0: source only (both edges homogeneous)
    X[:n, 0:3] = hx[:, 0:3]
    X[:n, 3:6] = hx[:, 3:6]
    X[:n, 6:8] = H_OFF
    X[:n, 8:10] = H_OFF
    X[:n, 10:12] = H_ON
    X[:n, 12:16] = hx[:, 6:10]
    y[:n] = hy

    # block 1: edge 1 active, edge 2 homogeneous, no source
    # boundary_reb X layout: direction(2) + active_type(3) + ref_type(3) + c,h,W,H
    X[n:2*n, 0:3] = bx[j1, 2:5]
    X[n:2*n, 3:6] = bx[j1, 5:8]
    X[n:2*n, 6:8] = H_ON
    X[n:2*n, 8:10] = H_OFF
    X[n:2*n, 10:12] = H_OFF
    X[n:2*n, 12:16] = bx[j1, 8:12]
    y[n:2*n] = by[j1]

    # block 2: edge 2 active, edge 1 homogeneous, no source
    X[2*n:, 0:3] = bx[j2, 5:8]
    X[2*n:, 3:6] = bx[j2, 2:5]
    X[2*n:, 6:8] = H_OFF
    X[2*n:, 8:10] = H_ON
    X[2*n:, 10:12] = H_OFF
    X[2*n:, 12:16] = bx[j2, 8:12]
    y[2*n:] = by[j2]

    tr = np.concatenate([d["train_idx"], d["train_idx"] + n, d["train_idx"] + 2 * n])
    va = np.concatenate([d["val_idx"], d["val_idx"] + n, d["val_idx"] + 2 * n])

    np.save(OUT_X, X)
    np.save(OUT_Y, y)
    np.savez(OUT_M, train_idx=tr, val_idx=va, combo=d["combo"], n=n)
    print("saved", OUT_X, X.shape, "train", len(tr), "val", len(va))

    # ---- self-checks
    s = np.asarray(hy, np.float32)
    r1 = np.asarray(by[j1], np.float32)
    r2 = np.asarray(by[j2], np.float32)
    res = s + r1 + r2 - np.asarray(dy, np.float32)
    print("closure  S+R1+R2 - direct : std %.4f mK   max %.4f mK"
          % (res.std() * 1e3, np.abs(res).max() * 1e3))
    print("flag columns 6:12 of block0 / block1 / block2:")
    for k in (0, n, 2 * n):
        print("   ", X[k, 6:12])
    # types must match the direct encoding for the same condition
    print("type match block0 vs direct (b1,b2):",
          np.allclose(X[:n, 0:6], np.asarray(d["X"], np.float32)[:, 0:6]))
    dx = np.asarray(d["X"], np.float32)
    print("type match block1 vs direct:", np.allclose(X[n:2*n, 0:6], dx[:, 0:6]))
    print("type match block2 vs direct:", np.allclose(X[2*n:, 0:6], dx[:, 0:6]))
    print("chwh match block1 vs direct:", np.allclose(X[n:2*n, 12:16], dx[:, 12:16]))
    print("chwh match block2 vs direct:", np.allclose(X[2*n:, 12:16], dx[:, 12:16]))
    print("c,h ranges  block0: c %.3f-%.3f h %.3f-%.3f"
          % (X[:n, 12].min(), X[:n, 12].max(), X[:n, 13].min(), X[:n, 13].max()))


if __name__ == "__main__":
    main()
