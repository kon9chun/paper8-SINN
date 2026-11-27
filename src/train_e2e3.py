"""End-to-end baseline on the three single-cause datasets (S, R1, R2).

Same architecture, width, modes and schedule as the SINN subnetworks; the only
difference is that one network maps the condition to the total field instead of
three subnetworks being summed.  At test time the seven flag patterns are fed in,
four of which never occur in training.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, SIM_DIR, load_direct
import fno_sinn as FS
import subfield_baselines as SB

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BS = 48
LR = 1e-3
WD = 1e-4
TAG = "e2e3"
PATIENCE = 15
ARCH = "fno"


def prep():
    X = np.load(os.path.join(CACHE_DIR, "e2e3_X.npy"), mmap_mode="r")
    Y = np.load(os.path.join(CACHE_DIR, "e2e3_y.npy"), mmap_mode="r")
    m = np.load(os.path.join(CACHE_DIR, "e2e3_meta.npz"))
    tr, va = m["train_idx"], m["val_idx"]
    Xtr = np.asarray(X[tr], np.float32)
    ch = np.asarray(X[:, 12:16], np.float32)
    lo, hi = ch.min(0), ch.max(0)
    Xtr[:, 12:16] = (Xtr[:, 12:16] - lo) / (hi - lo + 1e-8)
    Xva = np.asarray(X[va], np.float32)
    Xva[:, 12:16] = (Xva[:, 12:16] - lo) / (hi - lo + 1e-8)
    fm, fs = Xtr.mean(0), Xtr.std(0)
    fs = np.where(fs < 1e-6, 1.0, fs)
    Ytr = np.asarray(Y[tr], np.float32)
    Yva = np.asarray(Y[va], np.float32)
    ym, ys = float(Ytr.mean()), float(Ytr.std())
    Xtr = torch.from_numpy(((Xtr - fm) / fs).astype(np.float32)).to(DEV)
    Xva = torch.from_numpy(((Xva - fm) / fs).astype(np.float32)).to(DEV)
    Ytr = torch.from_numpy(((Ytr - ym) / ys)).to(DEV)
    Yva = torch.from_numpy(((Yva - ym) / ys)).to(DEV)
    return Xtr, Ytr, Xva, Yva, (lo, hi, fm, fs, ym, ys)


def train(epochs, smoke=False):
    FS.NCOORD = 5
    FS.COORD_MODE = "five"
    FS.CF = FS.coord_feats(DEV)
    Xtr, Ytr, Xva, Yva, stats = prep()
    if smoke:
        Xtr, Ytr = Xtr[:2000], Ytr[:2000]
        Xva, Yva = Xva[:512], Yva[:512]
    if ARCH == "fno":
        model = FS.FNO(16 + 5).to(DEV)
        fwd = lambda x: model(FS.to_img(x))
    elif ARCH == "cnn":
        model = SB.CNN(16).to(DEV)
        fwd = lambda x: model(x)
    else:
        mean = torch.zeros(10000, device=DEV)
        for i in range(0, len(Ytr), 4096):
            mean += Ytr[i:i + 4096].reshape(-1, 10000).sum(0)
        mean /= len(Ytr)
        k = min(len(Ytr), 24000)
        g = torch.Generator(device="cpu").manual_seed(0)
        idx = torch.randperm(len(Ytr), generator=g)[:k].to(DEV)
        A = Ytr[idx].reshape(len(idx), 10000) - mean
        U, S, V = torch.svd_lowrank(A, q=40, niter=4)
        basis = V[:, :24].T.contiguous().cpu().numpy()
        print("[e2e3/pod] basis from %d fields, sv[0:3]=%s" % (k, S[:3].tolist()), flush=True)
        model = SB.PODNet(16, basis, mean.cpu().numpy(), 24).to(DEV)
        fwd = lambda x: model(x)
    npar = sum(p.numel() for p in model.parameters())
    real = sum((2 if torch.is_complex(p) else 1) * p.numel() for p in model.parameters())
    print("[e2e3/%s] params %.2f M numel / %.2f M real  train %d val %d"
          % (ARCH, npar / 1e6, real / 1e6, len(Xtr), len(Xva)), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.MSELoss()
    best, state, pat, t0 = 1e9, None, 0, time.time()
    ep = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        tot = 0.0
        bs = 24 if ARCH == "cnn" else BS
        for s in range(0, len(perm), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            loss = lossf(fwd(Xtr[j]), Ytr[j])
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(lossf(fwd(Xva[i:i + 64]), Yva[i:i + 64]).item()
                     * len(Xva[i:i + 64]) for i in range(0, len(Xva), 64)) / len(Xva)
        star = ""
        if vl < best - 1e-7:
            best, pat = vl, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
            star = " *"
        else:
            pat += 1
        print("  ep %3d train %.6f val %.6f best %.6f (%ds)%s"
              % (ep, tot / len(Xtr), vl, best, time.time() - t0, star), flush=True)
        if pat >= PATIENCE:
            print("  stop at %d (patience)" % ep, flush=True)
            break
    model.load_state_dict(state)
    torch.save({"model_state": model.state_dict(), "stats": stats, "epochs": ep,
                "params": npar}, os.path.join(CACHE_DIR, "%s_%s.pt" % (TAG, ARCH)))
    print("[e2e3] done ep %d best val %.3e in %.0f s" % (ep, best, time.time() - t0))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arch", default="fno", choices=["fno", "cnn", "pod"])
    a = ap.parse_args()
    ARCH = a.arch
    train(1 if a.smoke else a.epochs, smoke=a.smoke)
