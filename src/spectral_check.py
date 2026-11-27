"""Spectral diagnostic: how much of the target-field energy does an FNO with a
20x20 mode cut-off actually see, for the total field vs the three subfields?

If the subfields are smoother than the total field, decomposition makes the FNO's
spectral truncation less lossy -- that is a mechanism by which an FNO backbone
could beat the FNO direct baseline. If they are not, the backbone swap should be
neutral.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR, load_direct

M = 20


def energy_capture(fields, m=M):
    """Fraction of AC energy inside the top-left m x m mode block (as FNO uses)."""
    n = len(fields)
    acc = []
    for s in range(0, n, 400):
        f = np.asarray(fields[s:s + 400], np.float64)
        f = f - f.mean(axis=(1, 2), keepdims=True)
        Fm = np.fft.fft2(f, norm="ortho")
        P = np.abs(Fm) ** 2
        tot = P.sum(axis=(1, 2))
        keep = P[:, :m, :m].sum(axis=(1, 2)) + P[:, :m, -m + 1:].sum(axis=(1, 2))
        acc.append(keep / (tot + 1e-30))
    return float(np.mean(np.concatenate(acc)))


def main():
    X, y, tr, va, combo = load_direct()
    al = np.load(os.path.join(CACHE_DIR, "align.npz"))
    j1, j2 = al["j1"], al["j2"]
    H = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)
    B = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)
    sub = va[:600]

    total = np.asarray(y[sub], np.float32)
    src = np.asarray(H["y"][sub], np.float32)
    r1 = np.asarray(B["y"][j1[sub]], np.float32)
    r2 = np.asarray(B["y"][j2[sub]], np.float32)

    print(f"20x20 mode block, fraction of AC energy retained (600 val fields)")
    for name, f in [("total (what FNO-direct sees)", total),
                    ("T_source", src), ("dT_reb1", r1), ("dT_reb2", r2)]:
        print(f"  {name:<30} {energy_capture(f)*100:6.2f} %")

    # spatial gradient magnitude: a proxy for boundary-layer sharpness
    for name, f in [("total", total), ("T_source", src), ("dT_reb1", r1)]:
        gy, gx = np.gradient(np.asarray(f, np.float64), axis=(1, 2))
        g = np.sqrt(gy ** 2 + gx ** 2)
        print(f"  |grad| {name:<8} mean {g.mean()*1e3:7.3f}  p99 {np.percentile(g,99)*1e3:8.3f} K/px")

    # amplitude split: how much of the total field is source vs boundary
    print(f"  field std: total {total.std():.4f}  source {src.std():.4f}  "
          f"reb1 {r1.std():.4f}  reb2 {r2.std():.4f}")


if __name__ == "__main__":
    main()
