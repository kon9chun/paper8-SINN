"""Figures 2 and 3: ECDF of the per-sample error and one error field.

    cache/ps_{CNN,POD,DeepONet,FNO60}_{src,bnd}.npy   per-sample RMSE in mK
    cache/sample_f60.npz                              one source-case sample
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})

C_CNN = "#B2532A"
C_POD = "#7F7F7F"
C_DON = "#6A3D9A"
C_FNO = "#1F4E79"


def ecdf(a):
    x = np.sort(a)
    return x, np.arange(1, len(x) + 1) / len(x)


def fig_ecdf():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35))
    series = [("CNN", C_CNN, "-", "CNN decoder"),
              ("POD", C_POD, "--", "POD, 24 modes"),
              ("DeepONet", C_DON, ":", "DeepONet"),
              ("FNO60", C_FNO, "-", "FNO-5P")]
    for ax, key, title in [(axes[0], "src", "(a) SourceNet"),
                           (axes[1], "bnd", "(b) BoundaryNet")]:
        for name, c, ls, lab in series:
            p = os.path.join(CACHE_DIR, f"ps_{name}_{key}.npy")
            if not os.path.exists(p):
                continue
            x, y = ecdf(np.load(p))
            ax.plot(x, y * 100, ls, color=c, lw=1.1, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("per-sample RMSE (mK)")
        ax.set_ylabel("samples below (%)" if key == "src" else "")
        ax.set_title(title, fontsize=8, loc="left")
        ax.grid(alpha=0.25, lw=0.4, which="both")
        ax.set_ylim(0, 101)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "fig_ecdf.pdf")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


def fig_errfield():
    p = os.path.join(CACHE_DIR, "sample_f60.npz")
    if not os.path.exists(p):
        print("no sample file, skip"); return
    d = np.load(p, allow_pickle=True)
    yt = d["y_true"]
    models = [("CNN", d["pred_cnn"]), ("POD", d["pred_pod"]),
              ("DeepONet", d["pred_deeponet"]), ("FNO-5P", d["pred_fno"])]
    vmax_t = float(yt.max() * 1e3)
    vmax_e = float(max(np.abs(pr - yt).max() for _, pr in models) * 1e3)

    fig = plt.figure(figsize=(6.9, 3.05))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055],
                          wspace=0.09, hspace=0.16,
                          left=0.005, right=0.955, bottom=0.02, top=0.89)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(5)] for r in range(2)]
    cax0 = fig.add_subplot(gs[0, 5])
    cax1 = fig.add_subplot(gs[1, 5])

    # upper row: ground truth and the four predictions
    im0 = ax[0][0].imshow(yt * 1e3, cmap="inferno", origin="lower", vmin=0, vmax=vmax_t)
    ax[0][0].set_title("truth", fontsize=7.5, loc="left")
    for j, (name, pr) in enumerate(models, start=1):
        ax[0][j].imshow(pr * 1e3, cmap="inferno", origin="lower", vmin=0, vmax=vmax_t)
        ax[0][j].set_title(name, fontsize=7.5, loc="left")

    # lower row: signed error on a symmetric log scale, so that the sign change
    # appears as a smooth transition rather than as a dark zero contour
    ax[1][0].axis("off")
    ax[1][0].text(0.0, 0.5, "signed error\n(symlog)", fontsize=7, va="center")
    norm = SymLogNorm(linthresh=0.5, linscale=0.6, vmin=-vmax_e, vmax=vmax_e, base=10)
    for j, (name, pr) in enumerate(models, start=1):
        im1 = ax[1][j].imshow((pr - yt) * 1e3, cmap="RdBu_r", origin="lower", norm=norm)

    for r in range(2):
        for c in range(5):
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])

    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.ax.tick_params(labelsize=5, width=0.3, length=1.8, pad=1.5)
    cb0.set_label(r"$\Delta T$ (mK)", fontsize=6.5, labelpad=1.5)
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_ticks([-100, -10, 0, 10, 100])
    cb1.minorticks_off()
    cb1.ax.tick_params(labelsize=5, width=0.3, length=1.8, pad=1.5)
    cb1.set_label("mK", fontsize=6.5, labelpad=1.5)

    out = os.path.join(OUT_DIR, "fig_errfield.pdf")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_ecdf()
    fig_errfield()
