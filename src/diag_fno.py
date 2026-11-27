"""Where does the FNO error live: boundary layer vs spectrum truncation."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR, load_direct

X, y, tr, va, combo = load_direct()
Y = np.asarray(y[va], np.float32)
P = np.load(os.path.join(CACHE_DIR, "fno_sinn_pred_val.npy")).astype(np.float32)
S = np.load(os.path.join(CACHE_DIR, "sinn_pred_val.npy")).astype(np.float32)

print("== 1. error localisation (mean |err| in mK by distance to the 4 edges) ==")
for name, Q in [("SINN", S), ("FNO-SINN", P)]:
    e = np.abs(Q - Y).mean(0) * 1e3          # (100,100) mean over samples
    bands = {"d=0-2 px": [], "d=3-5": [], "d=6-10": [], "d=11-20": [], "interior(d>20)": []}
    idx = np.arange(100)
    d = np.minimum(np.minimum(idx, 99 - idx)[:, None], np.minimum(idx, 99 - idx)[None, :])
    for k, m in [("d=0-2 px", d <= 2), ("d=3-5", (d >= 3) & (d <= 5)), ("d=6-10", (d >= 6) & (d <= 10)),
                 ("d=11-20", (d >= 11) & (d <= 20)), ("interior(d>20)", d > 20)]:
        bands[k] = e[m].mean()
    tot = sum(v * (1 if 1 else 1) for v in bands.values())
    print(f"  {name:9s} " + "  ".join(f"{k}:{v:6.2f}" for k, v in bands.items()))
    # share of total squared error in the 5-px rim
    sq = (Q - Y).astype(np.float64) ** 2
    rim = (d <= 5)
    print(f"            squared-error share in 5-px rim: {sq[:, rim].sum()/sq.sum()*100:5.1f}% "
          f"(area share {rim.mean()*100:.1f}%)")

print("\n== 2. spectral content: energy fraction above the 20x20 mode box ==")
def frac_hi(A, m=20):
    F = np.fft.rfft2(A.astype(np.float64), axes=(-2, -1)) ** 2
    tot = F.sum()
    ky = np.abs(np.fft.fftfreq(A.shape[-2]))[:, None]
    kx = np.abs(np.fft.rfftfreq(A.shape[-1]))[None, :]
    hi = (ky * A.shape[-2] > m) | (kx * A.shape[-1] > m)
    return F[:, hi].sum() / tot * 100, F, hi

f_tot, _, _ = frac_hi(Y, 20)
print(f"  target total field      : {f_tot:5.2f}% of energy outside 20x20")
err = (P - Y)
f_err, Fe, hi = frac_hi(err, 20)
print(f"  FNO-SINN error field    : {f_err:5.2f}% of squared error outside 20x20")
errS = (S - Y)
f_errS, _, _ = frac_hi(errS, 20)
print(f"  SINN error field        : {f_errS:5.2f}% of squared error outside 20x20")

print("\n  cumulative energy vs mode box (target):")
for m in (8, 12, 20, 30, 40, 50):
    f, _, _ = frac_hi(Y, m)
    print(f"    modes<={m:2d}: {100-f:6.2f}% captured")
