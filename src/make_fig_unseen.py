"""Figure: one validation sample of an unseen load state (S+R1).

Upper row: ground truth and the four predictions (mK).
Lower row: absolute errors on a logarithmic scale.
The sample is the one whose SINN error is the median over the validation set.
"""
import os
import sys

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


def main():
    X, y, tr, va, combo = load_direct()
    al = np.load(os.path.join(CACHE_DIR, "align.npz")); j1 = al["j1"]
    HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
    BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
    g = lambda A, idx: np.stack([A[i] for i in idx]).astype(np.float32)
    ts, t1 = g(HY, va), g(BY, [j1[i] for i in va])
    truth = ts + t1

    ps = np.load(os.path.join(CACHE_DIR, "pred_FNO60_src.npy"))
    p1 = np.load(os.path.join(CACHE_DIR, "pred_FNO60_reb1.npy"))
    models = [("SINN", ps + p1)]
    for key, name in (("fno", "FNO-5P"), ("cnn", "CNN"), ("pod", "POD")):
        models.append((name, np.load(os.path.join(CACHE_DIR, "pred_e2e3_%s_S_R1.npy" % key))))

    # sample with the median SINN error, so the figure is representative
    err = np.sqrt(((models[0][1] - truth) ** 2).reshape(len(truth), -1).mean(1))
    k = int(np.argsort(err)[len(err) // 2])
    print("sample index %d, SINN RMSE %.3f mK" % (k, err[k] * 1e3))
    for name, p in models:
        e = np.abs(p[k] - truth[k]) * 1e3
        print("  %-20s RMSE %8.3f  max %9.2f" % (name, np.sqrt(((p[k]-truth[k])**2).mean())*1e3, e.max()))

    fig = plt.figure(figsize=(6.9, 3.25))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1, 0.055],
                          wspace=0.09, hspace=0.13,
                          left=0.005, right=0.955, bottom=0.02, top=0.87)
    ax = [[fig.add_subplot(gs[r, c]) for c in range(5)] for r in range(2)]
    cax0 = fig.add_subplot(gs[0, 5])
    cax1 = fig.add_subplot(gs[1, 5])

    vmax_t = float(truth[k].max() * 1e3)
    im0 = ax[0][0].imshow(truth[k] * 1e3, cmap="inferno", origin="lower", vmin=0, vmax=vmax_t)
    ax[0][0].set_title("truth", fontsize=7.5, loc="left")
    for j, (name, p) in enumerate(models, start=1):
        ax[0][j].imshow(p[k] * 1e3, cmap="inferno", origin="lower", vmin=0, vmax=vmax_t)
        ax[0][j].set_title(name, fontsize=7.5, loc="left")

    emax = max(float(np.abs(p[k] - truth[k]).max() * 1e3) for _, p in models)
    norm = LogNorm(vmin=0.5, vmax=emax * 1.15)
    ax[1][0].axis("off")
    ax[1][0].text(0.0, 0.5, "abs. error\n(log scale)", fontsize=7, va="center")
    for j, (name, p) in enumerate(models, start=1):
        im1 = ax[1][j].imshow(np.abs(p[k] - truth[k]) * 1e3, cmap="magma",
                              origin="lower", norm=norm)

    for r in range(2):
        for c in range(5):
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])

    cb0 = fig.colorbar(im0, cax=cax0)
    cb0.ax.tick_params(labelsize=5, width=0.3, length=1.8, pad=1.5)
    cb0.set_label(r"$\Delta T$ (mK)", fontsize=6.5, labelpad=1.5)
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.ax.tick_params(labelsize=5, width=0.3, length=1.8, pad=1.5)
    cb1.set_label("mK", fontsize=6.5, labelpad=1.5)

    # group label over the three end-to-end columns
    x0 = ax[0][2].get_position().x0
    x1 = ax[0][4].get_position().x1
    fig.text((x0 + x1) / 2, ax[0][2].get_position().y1 + 0.055, "end-to-end",
             ha="center", va="bottom", fontsize=7)

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fig_unseen.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
