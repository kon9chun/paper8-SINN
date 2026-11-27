"""Subfield baselines for the backbone comparison (Section 5.2).

Each baseline replaces the Fourier block stack inside the same decomposition:
    SourceNet   : (b1 type, b2 type, c,h,W,H)                -> T_source
    BoundaryNet : (direction, active type, ref type, c,h,W,H) -> dT_reb
No position planes are given to any of them, matching the "CNN without position
features" convention already used in the paper; the Fourier backbone receives
five position planes because without any spatially varying input its output is
constant (see the ablation in Section 5.2).

Usage:  python subfield_baselines.py --model pod --stage source
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, agg_metrics
import fno_sinn as FS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BS = 48
LR = 1e-3
WD = 1e-4
PATIENCE = 15
H = W = 100


# ------------------------------------------------------------------ models
class MLP(nn.Module):
    def __init__(self, d, width=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.SiLU(),
            nn.Linear(1024, 2048), nn.LayerNorm(2048), nn.SiLU(),
            nn.Linear(2048, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, H * W),
        )

    def forward(self, x):
        return self.net(x).view(-1, H, W)


class CNN(nn.Module):
    """The paper's encoder-decoder, without coordinate channels."""

    def __init__(self, d, latent=2720):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(1024, latent), nn.LayerNorm(latent), nn.SiLU())
        self.to_map = nn.Linear(latent, 128 * 8 * 8)
        self.block1 = self._block(128, 128)
        self.block2 = self._block(128, 96)
        self.block3 = self._block(96, 64)
        self.block4 = self._block(64, 32)
        self.head = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(16, 1, 1))

    @staticmethod
    def _block(i, o):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
            nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())

    def forward(self, x):
        z = self.encoder(x)
        h = self.to_map(z).view(-1, 128, 8, 8)
        h = self.block1(h); h = self.block2(h); h = self.block3(h); h = self.block4(h)
        return F.interpolate(self.head(h), size=(H, W), mode="bilinear",
                             align_corners=False).squeeze(1)


class DeepONet(nn.Module):
    def __init__(self, d, p=2560, hid=2560):
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(d, hid), nn.Tanh(),
                                    nn.Linear(hid, hid), nn.Tanh(),
                                    nn.Linear(hid, p))
        self.trunk = nn.Sequential(nn.Linear(2, hid), nn.Tanh(),
                                   nn.Linear(hid, hid), nn.Tanh(),
                                   nn.Linear(hid, p))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W),
                                indexing="ij")
        self.register_buffer("grid", torch.stack([xx, yy], -1).reshape(-1, 2))

    def forward(self, x):
        return (self.branch(x) @ self.trunk(self.grid).T).view(-1, H, W)


class PODNet(nn.Module):
    """POD basis with an MLP map from the condition to the coefficients."""

    def __init__(self, d, basis, mean, r):
        super().__init__()
        self.register_buffer("basis", torch.from_numpy(basis).float())   # (r, 10000)
        self.register_buffer("mean", torch.from_numpy(mean).float())     # (10000,)
        self.coef = nn.Sequential(nn.Linear(d, 256), nn.SiLU(),
                                  nn.Linear(256, 256), nn.SiLU(),
                                  nn.Linear(256, r))

    def forward(self, x):
        a = self.coef(x)                                                 # (B, r)
        return (a @ self.basis + self.mean).view(-1, H, W)


# ------------------------------------------------------------------ data
def build():
    D = FS.build_arrays()
    out = {}
    for tag in ("source", "boundary"):
        pass
    return D


def prep(D, stage):
    tr, va = D["tr"], D["va"]
    if stage == "source":
        F, Y = D["Fs"], D["HY"]
        ytr = np.stack([Y[i] for i in tr]).astype(np.float32)
        yva = np.stack([Y[i] for i in va]).astype(np.float32)
        fm, fs = F[tr].mean(0), F[tr].std(0)
    else:
        j1, j2, Y = D["j1"], D["j2"], D["BY"]
        F1, F2 = D["Fb1"], D["Fb2"]
        st = np.concatenate([F1[tr], F2[tr]])
        fm, fs = st.mean(0), st.std(0)
        ytr = np.concatenate([np.stack([Y[j1[i]] for i in tr]),
                              np.stack([Y[j2[i]] for i in tr])]).astype(np.float32)
        yva = np.concatenate([np.stack([Y[j1[i]] for i in va]),
                              np.stack([Y[j2[i]] for i in va])]).astype(np.float32)
        F = np.concatenate([F1, F2])
    fs = np.where(fs < 1e-6, 1.0, fs)
    ym, ys = float(ytr.mean()), float(ytr.std())
    if stage == "boundary":
        Xtr = torch.from_numpy(np.concatenate([((F1[tr] - fm) / fs), ((F2[tr] - fm) / fs)]
                                              ).astype(np.float32))
        Xva = torch.from_numpy(np.concatenate([((F1[va] - fm) / fs), ((F2[va] - fm) / fs)]
                                              ).astype(np.float32))
    else:
        Xtr = torch.from_numpy(((F[tr] - fm) / fs).astype(np.float32))
        Xva = torch.from_numpy(((F[va] - fm) / fs).astype(np.float32))
    Ytr = torch.from_numpy((ytr - ym) / ys)
    Yva = torch.from_numpy((yva - ym) / ys)
    return Xtr, Ytr, Xva, Yva, ym, ys, ytr


def make_model(name, d, ytr, r=24, width=None):
    if name == "mlp":
        return MLP(d, width or 2048)
    if name == "cnn":
        return CNN(d, latent=width or 2720)
    if name == "deeponet":
        return DeepONet(d, p=width or 2560, hid=width or 2560)
    if name == "pod":
        A = ytr.reshape(len(ytr), -1).astype(np.float64)
        mean = A.mean(0)
        U, S, Vt = np.linalg.svd(A - mean, full_matrices=False)
        basis = Vt[:r]
        # least-squares coefficients of the training set
        return PODNet(d, basis, mean, r)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mlp", "cnn", "deeponet", "pod"])
    ap.add_argument("--stage", required=True, choices=["source", "boundary"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tag", default="p26_")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--bs", type=int, default=0)
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=0.0)
    a = ap.parse_args()

    FS.NCOORD = 5
    FS.COORD_MODE = "five"
    FS.CF = FS.coord_feats(DEV)
    D = FS.build_arrays()
    d = 10 if a.stage == "source" else 12
    Xtr, Ytr, Xva, Yva, ym, ys, ytr = prep(D, a.stage)
    Xtr, Ytr, Xva, Yva = Xtr.to(DEV), Ytr.to(DEV), Xva.to(DEV), Yva.to(DEV)

    model = make_model(a.model, d, ((ytr - ym) / ys).astype(np.float32),
                       width=(a.width or None)).to(DEV)
    if a.init:
        ck0 = torch.load(os.path.join(CACHE_DIR, f"{a.init}{a.model}_{a.stage}.pt"),
                         map_location=DEV, weights_only=False)
        model.load_state_dict(ck0["model_state"])
        print(f"[{a.model}/{a.stage}] warm start from {a.init}{a.model}_{a.stage}.pt", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{a.model}/{a.stage}] params {npar/1e6:.2f}M  train {len(Xtr)} val {len(Xva)}",
          flush=True)

    lr = a.lr if a.lr else (4e-4 if a.model == "deeponet" else LR)
    clip = 1.0 if a.model == "deeponet" else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    lossf = nn.MSELoss()
    best, state, pat, t0 = 1e9, None, 0, time.time()
    ep = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        tot = 0.0
        bs = a.bs if a.bs else (16 if a.model == 'cnn' else BS)
        for s in range(0, len(perm), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr[j]), Ytr[j])
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.item() * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = sum(lossf(model(Xva[i:i + 64]), Yva[i:i + 64]).item() * len(Xva[i:i + 64])
                     for i in range(0, len(Xva), 64)) / len(Xva)
        star = ""
        if vl < best - 1e-7:
            best, pat = vl, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
            star = " *"
        else:
            pat += 1
        print(f"  ep {ep:3d} train {tot/len(Xtr):.6f} val {vl:.6f} best {best:.6f} "
              f"({time.time()-t0:.0f}s){star}", flush=True)
        if pat >= PATIENCE:
            print(f"  stop at {ep} (patience)", flush=True)
            break
    model.load_state_dict(state)

    tag = a.tag or "c5_"
    torch.save({"model_state": model.state_dict(), "fm": FM_(D, a.stage)[0],
                "fs": FM_(D, a.stage)[1], "ym": ym, "ys": ys, "params": npar,
                "epochs": ep, "model": a.model, "stage": a.stage},
               os.path.join(CACHE_DIR, f"{tag}{a.model}_{a.stage}.pt"))

    model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(Xva[i:i + 256]).cpu().numpy()
                               for i in range(0, len(Xva), 256)])
    pred = pred * ys + ym
    truth = Yva.cpu().numpy() * ys + ym
    e = pred - truth
    res = dict(model=a.model, stage=a.stage, params=npar, epochs=ep,
               rmse=float(np.sqrt((e.astype(np.float64) ** 2).mean()) * 1e3),
               mae=float(np.abs(e).mean() * 1e3),
               max_err=float(np.abs(e).max() * 1e3),
               p999=float(np.percentile(np.abs(e), 99.9) * 1e3))
    print(f"[{a.model}/{a.stage}] RMSE {res['rmse']:.3f}  p99.9 {res['p999']:.2f}  "
          f"max {res['max_err']:.2f}  params {npar/1e6:.2f}M", flush=True)
    res["tag"] = tag
    json.dump(res, open(os.path.join(OUT_DIR, f"bl_{tag}{a.model}_{a.stage}.json"), "w"), indent=2)


def FM_(D, stage):
    """Training-set feature statistics, recomputed the same way as in prep()."""
    tr = D["tr"]
    if stage == "source":
        F = D["Fs"]
        return F[tr].mean(0), np.where(F[tr].std(0) < 1e-6, 1.0, F[tr].std(0))
    st = np.concatenate([D["Fb1"][tr], D["Fb2"][tr]])
    return st.mean(0), np.where(st.std(0) < 1e-6, 1.0, st.std(0))


if __name__ == "__main__":
    main()
