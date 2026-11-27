"""Figure 3: RMSE per boundary-condition combination, four architectures, log colour."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR, load_direct

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7})

X, y, tr, va, combo = load_direct()
al = np.load(os.path.join(CACHE_DIR, "align.npz")); j1, j2 = al["j1"], al["j2"]
HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
g = lambda A, idx: np.stack([A[i] for i in idx]).astype(np.float32)
cv = combo[va]
cls = sorted(set(cv))
models = [("FNO60", "FNO-5P"), ("p26_pod", "POD"), ("p26_cnn", "CNN"), ("p26_deeponet", "DeepONet")]
ts, t1, t2 = g(HY, va), g(BY, [j1[i] for i in va]), g(BY, [j2[i] for i in va])

M_src = np.zeros((4, 9)); M_bnd = np.zeros((4, 9))
for r, (m, _) in enumerate(models):
    ps = np.load(os.path.join(CACHE_DIR, "pred_%s_src.npy" % m))
    p1 = np.load(os.path.join(CACHE_DIR, "pred_%s_reb1.npy" % m))
    p2 = np.load(os.path.join(CACHE_DIR, "pred_%s_reb2.npy" % m))
    for c_i, c in enumerate(cls):
        k = cv == c
        M_src[r, c_i] = np.sqrt(((ps[k] - ts[k]).astype(np.float64) ** 2).mean()) * 1e3
        e = np.concatenate([(p1[k] - t1[k]).ravel(), (p2[k] - t2[k]).ravel()]).astype(np.float64)
        M_bnd[r, c_i] = np.sqrt((e ** 2).mean()) * 1e3

fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.95))
for ax, M, title in [(axes[0], M_src, "(a) SourceNet"), (axes[1], M_bnd, "(b) BoundaryNet")]:
    im = ax.imshow(M, cmap="magma_r", norm=LogNorm(vmin=0.15, vmax=150), aspect="auto")
    ax.set_xticks(range(9)); ax.set_xticklabels(cls, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(4))
    ax.set_yticklabels([n for _, n in models] if ax is axes[0] else [], fontsize=6.5)
    ax.set_title(title, fontsize=7.5, loc="left")
    for i in range(4):
        for j in range(9):
            v = M[i, j]
            ax.text(j, i, ("%.1f" % v) if v < 10 else ("%.0f" % v),
                    ha="center", va="center", fontsize=5,
                    color="white" if v > 8 else "black")
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    ax.tick_params(length=1.5, width=0.4)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
cb.set_label("RMSE (mK)", fontsize=6.5)
cb.ax.tick_params(labelsize=5.5, width=0.4, length=2)
out = os.path.join(CACHE_DIR, "..", "fig_class.pdf")
fig.savefig(out, bbox_inches="tight"); print("wrote", out)
