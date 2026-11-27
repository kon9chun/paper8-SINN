"""Build the row-level correspondence:
    direct condition i  ==  heatwb row i  +  boundary_reb row j1 (reb1)  +  row j2 (reb2)

Verified numerically; writes cache/align.npz with j1/j2 for all 30,368 conditions
so the FNO-SINN can be trained on exactly the paper's split.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR, load_direct

HALF = 30368


def key(cb, c, h, w, hh):
    return (cb, round(float(c), 3), round(float(h), 2),
            round(float(w), 5), round(float(hh), 5))


def main():
    H = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)
    B = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)
    HX, HY = H["X"], H["y"]
    BX, BY = B["X"], B["y"]
    load_direct()  # materialize cache/direct_*.npy on first run
    DY = np.load(os.path.join(CACHE_DIR, "direct_y.npy"), mmap_mode="r")
    print("loaded", HX.shape, BX.shape, flush=True)

    m1, m2 = {}, {}
    for i in range(HALF):
        r = BX[i]
        m1.setdefault(key(B["combo"][i], r[8], r[9], r[10], r[11]), i)
    for i in range(HALF, 2 * HALF):
        r = BX[i]
        m2.setdefault(key(B["combo"][i], r[8], r[9], r[10], r[11]), i)
    kh = [key(H["combo"][i], H["c"][i], H["h"][i], H["W"][i], H["H"][i])
          for i in range(len(H["c"]))]
    print("keys H %d reb1 %d reb2 %d  hit1 %d hit2 %d"
          % (len(set(kh)), len(m1), len(m2),
             len(set(kh) & set(m1)), len(set(kh) & set(m2))), flush=True)

    j1 = np.array([m1[k] for k in kh], np.int64)
    j2 = np.array([m2[k] for k in kh], np.int64)

    rng = np.random.default_rng(0)
    test = rng.choice(len(DY), 60, replace=False)
    errs = []
    for i in test:
        s = HY[i] + BY[j1[i]] + BY[j2[i]]
        e = np.asarray(DY[i], np.float32) - s
        errs.append(float(np.sqrt((e.astype(np.float64) ** 2).mean()) * 1000))
    print("three-term residual mK: median %.4f  p90 %.4f  max %.4f"
          % (np.median(errs), np.percentile(errs, 90), max(errs)), flush=True)

    np.savez(os.path.join(CACHE_DIR, "align.npz"), j1=j1, j2=j2)
    print("saved cache/align.npz")


if __name__ == "__main__":
    main()
