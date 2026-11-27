"""Variant: SINN with an FNO backbone instead of the MLP-encoder + CoordConv decoder.

The superposition structure is kept exactly as in the paper:
    SourceNet  : (b1 type, b2 type, c, h, W, H)        -> T_source
    BoundaryNet: (direction, active type, ref type, c, h, W, H) -> dT_reb
    T          = T_source + dT_reb1 + dT_reb2

Only the backbone changes: each subnet becomes an FNO (the same one used in the
FNO baseline: 4 spectral-conv blocks, width 64, 20x20 modes), with the parameter
vector broadcast to 100x100 and concatenated with the six coordinate features.

Training conditions and the validation split are identical to every other entry
in this folder (dataset_direct train_idx / val_idx), so the comparison is exact.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, SIM_DIR, agg_metrics, dump, load_direct, per_sample_rmse

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BS = 48
LR = 1e-3
WD = 1e-4
PATIENCE = 10
HALF = 30368


# ------------------------------------------------------------------ FNO backbone
class SConv(nn.Module):
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        s = 1.0 / (cin * cout)
        self.m1, self.m2 = m1, m2
        self.w1 = nn.Parameter(s * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(s * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x, norm="ortho")
        out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :self.m1, :self.m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, :self.m1, :self.m2], self.w1)
        out[:, :, -self.m1:, :self.m2] = torch.einsum(
            "bixy,ioxy->boxy", xf[:, :, -self.m1:, :self.m2], self.w2)
        return torch.fft.irfft2(out, s=(H, W), norm="ortho")


class FNO(nn.Module):
    def __init__(self, cin, width=64, m=20, nlayers=4):
        super().__init__()
        self.lift = nn.Conv2d(cin, width, 1)
        self.sc = nn.ModuleList([SConv(width, width, m, m) for _ in range(nlayers)])
        self.w = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(nlayers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, x):
        h = self.lift(x)
        for sc, w in zip(self.sc, self.w):
            h = F.gelu(sc(h) + w(h)) + h
        return self.proj(h).squeeze(1)


COORD_MODE = "full"
NCOORD = 6
TAG = ""
INIT = ""          # checkpoint tag to warm-start from ("" = train from scratch)


def coord_feats(device):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 100, device=device),
                            torch.linspace(-1, 1, 100, device=device), indexing="ij")
    if COORD_MODE == "xy":
        return torch.stack([xx, yy], 0)
    if COORD_MODE == "five":
        return torch.stack([xx, yy, xx ** 2, yy ** 2, xx * yy], 0)
    if COORD_MODE == "hf":
        import math
        k = 32.0 * math.pi
        return torch.stack([xx, yy, xx ** 2, yy ** 2, xx * yy, torch.ones_like(xx),
                            torch.sin(k * xx), torch.cos(k * xx),
                            torch.sin(k * yy), torch.cos(k * yy)], 0)
    return torch.stack([xx, yy, xx ** 2, yy ** 2, xx * yy, torch.ones_like(xx)], 0)


CF = None


def to_img(P):
    return torch.cat([P[:, :, None, None].expand(-1, -1, 100, 100),
                      CF.unsqueeze(0).expand(len(P), -1, -1, -1)], 1)


# ------------------------------------------------------------------ data
def build_arrays():
    """Return feature matrices and target stacks for both subnets, split like the paper."""
    X, y, tr, va, combo = load_direct()
    X = np.asarray(X, np.float32)
    al = np.load(os.path.join(CACHE_DIR, "align.npz"))
    j1, j2 = al["j1"], al["j2"]

    H = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)
    HY = H["y"]
    B = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)
    BY = B["y"]

    # --- inputs, exactly the encodings the paper's two subnets receive
    chwh = X[:, 12:16]
    lo, hi = chwh.min(0), chwh.max(0)
    s_ch = (chwh - lo) / (hi - lo + 1e-8)
    b1, b2 = X[:, 0:3], X[:, 3:6]
    Fs = np.concatenate([b1, b2, s_ch], 1)                    # (N,10)
    d1 = np.zeros((len(X), 2), np.float32)
    d1[:, 0] = 1.0
    d2 = np.zeros((len(X), 2), np.float32)
    d2[:, 1] = 1.0
    Fb1 = np.concatenate([d1, b1, b2, s_ch], 1)               # (N,12) reb1
    Fb2 = np.concatenate([d2, b2, b1, s_ch], 1)               # (N,12) reb2

    out = dict(tr=tr, va=va, combo=combo, Fs=Fs, Fb1=Fb1, Fb2=Fb2,
               HY=HY, BY=BY, j1=j1, j2=j2)
    return out


def stage_source(D, epochs, cap_s):
    t0 = time.time()
    Fs, HY, tr, va = D["Fs"], D["HY"], D["tr"], D["va"]
    fm, fs = Fs[tr].mean(0), Fs[tr].std(0)
    fs = np.where(fs < 1e-6, 1.0, fs)
    ytr = np.stack([HY[i] for i in tr]).astype(np.float32)     # (nt,100,100)
    yva = np.stack([HY[i] for i in va]).astype(np.float32)
    ym, ys = float(ytr.mean()), float(ytr.std())
    Xtr = torch.from_numpy(((Fs[tr] - fm) / fs).astype(np.float32)).to(DEV)
    Xva = torch.from_numpy(((Fs[va] - fm) / fs).astype(np.float32)).to(DEV)
    Ytr = torch.from_numpy(((ytr - ym) / ys)).to(DEV)
    Yva = torch.from_numpy(((yva - ym) / ys)).to(DEV)

    model = FNO(10 + NCOORD).to(DEV)
    if INIT:
        ck0 = torch.load(os.path.join(CACHE_DIR, INIT + "fno_sinn_source.pt"),
                         map_location=DEV, weights_only=False)
        model.load_state_dict(ck0["model_state"])
        print(f"[source] warm start from {INIT}fno_sinn_source.pt "
              f"(prev best val {ck0.get('epochs')} ep)", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.MSELoss()
    print(f"[source] params {npar/1e6:.2f}M  modes 20x20 width 64  "
          f"train {len(tr)} val {len(va)}", flush=True)

    best, best_state, pat, ep = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        p = torch.randperm(len(Xtr), device=DEV)
        tot = 0.0
        for s in range(0, len(p), BS):
            j = p[s:s + BS]
            opt.zero_grad()
            loss = lossf(model(to_img(Xtr[j])), Ytr[j])
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
            if s and s % (BS * 300) == 0:
                print(f"    [{s}/{len(p)}] loss {tot/(s+len(j)):.6f} ({time.time()-t0:.0f}s)",
                      flush=True)
        sched.step()
        model.eval()
        with torch.no_grad():
            pr = torch.cat([model(to_img(Xva[s:s + 64])) for s in range(0, len(Xva), 64)], 0)
            vl = lossf(pr, Yva).item()
        tag = ""
        if vl < best - 1e-7:
            best, pat = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            tag = " *"
        else:
            pat += 1
        print(f"  ep {ep:3d} train {tot/len(Xtr):.6f} val {vl:.6f} best {best:.6f} "
              f"({time.time()-t0:.0f}s){tag}", flush=True)
        if pat >= PATIENCE or time.time() - t0 > cap_s:
            print(f"  stop at {ep} (patience/time)", flush=True)
            break

    model.load_state_dict(best_state)
    torch.save({"model_state": model.state_dict(), "fm": fm, "fs": fs, "ym": ym, "ys": ys,
                "epochs": ep, "params": npar, "train_s": time.time() - t0},
               os.path.join(CACHE_DIR, TAG + "fno_sinn_source.pt"))
    print(f"[source] done ep={ep} best_val={best:.6f} in {time.time()-t0:.0f}s", flush=True)
    return model, (fm, fs, ym, ys)


def stage_boundary(D, epochs, cap_s):
    t0 = time.time()
    Fb1, Fb2, BY, tr, va = D["Fb1"], D["Fb2"], D["BY"], D["tr"], D["va"]
    j1, j2 = D["j1"], D["j2"]
    # statistics over BOTH directions: each of Fb1/Fb2 has one constant
    # direction column on its own, so per-matrix stats would divide by zero
    _stack = np.concatenate([Fb1[tr], Fb2[tr]])
    fm, fs = _stack.mean(0), _stack.std(0)
    fs = np.where(fs < 1e-6, 1.0, fs)
    ytr = np.concatenate([np.stack([BY[j1[i]] for i in tr]),
                          np.stack([BY[j2[i]] for i in tr])]).astype(np.float32)
    yva = np.concatenate([np.stack([BY[j1[i]] for i in va]),
                          np.stack([BY[j2[i]] for i in va])]).astype(np.float32)
    ym, ys = float(ytr.mean()), float(ytr.std())
    Xtr = torch.from_numpy(np.concatenate([((Fb1[tr] - fm) / fs), ((Fb2[tr] - fm) / fs)]
                                          ).astype(np.float32)).to(DEV)
    Xva = torch.from_numpy(np.concatenate([((Fb1[va] - fm) / fs), ((Fb2[va] - fm) / fs)]
                                          ).astype(np.float32)).to(DEV)
    Ytr = torch.from_numpy(((ytr - ym) / ys)).to(DEV)
    Yva = torch.from_numpy(((yva - ym) / ys)).to(DEV)
    print(f"[boundary] train {len(Xtr)} val {len(Xva)}  y mean {ym:.4f} std {ys:.4f}", flush=True)

    model = FNO(12 + NCOORD).to(DEV)
    if INIT:
        ck0 = torch.load(os.path.join(CACHE_DIR, INIT + "fno_sinn_boundary.pt"),
                         map_location=DEV, weights_only=False)
        model.load_state_dict(ck0["model_state"])
        print(f"[boundary] warm start from {INIT}fno_sinn_boundary.pt", flush=True)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.MSELoss()
    print(f"[boundary] params {npar/1e6:.2f}M", flush=True)

    best, best_state, pat, ep = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        p = torch.randperm(len(Xtr), device=DEV)
        tot = 0.0
        for s in range(0, len(p), BS):
            j = p[s:s + BS]
            opt.zero_grad()
            loss = lossf(model(to_img(Xtr[j])), Ytr[j])
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            pr = torch.cat([model(to_img(Xva[s:s + 64])) for s in range(0, len(Xva), 64)], 0)
            vl = lossf(pr, Yva).item()
        tag = ""
        if vl < best - 1e-7:
            best, pat = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            tag = " *"
        else:
            pat += 1
        print(f"  ep {ep:3d} train {tot/len(Xtr):.6f} val {vl:.6f} best {best:.6f} "
              f"({time.time()-t0:.0f}s){tag}", flush=True)
        if pat >= PATIENCE or time.time() - t0 > cap_s:
            print(f"  stop at {ep} (patience/time)", flush=True)
            break

    model.load_state_dict(best_state)
    torch.save({"model_state": model.state_dict(), "fm": fm, "fs": fs, "ym": ym, "ys": ys,
                "epochs": ep, "params": npar, "train_s": time.time() - t0},
               os.path.join(CACHE_DIR, TAG + "fno_sinn_boundary.pt"))
    print(f"[boundary] done ep={ep} best_val={best:.6f} in {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ evaluation
def load_sub(name):
    ck = torch.load(os.path.join(CACHE_DIR, TAG + name), map_location=DEV, weights_only=False)
    dim = 10 if "source" in name else 12
    m = FNO(dim + NCOORD).to(DEV)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, ck


def stage_eval():
    X, y, tr, va, combo = load_direct()
    X = np.asarray(X, np.float32)
    al = np.load(os.path.join(CACHE_DIR, "align.npz"))
    j1, j2 = al["j1"], al["j2"]
    chwh = X[:, 12:16]
    lo, hi = chwh.min(0), chwh.max(0)
    s_ch = (chwh - lo) / (hi - lo + 1e-8)
    b1, b2 = X[:, 0:3], X[:, 3:6]
    Fs = np.concatenate([b1, b2, s_ch], 1)
    d1 = np.zeros((len(X), 2), np.float32)
    d1[:, 0] = 1.0
    d2 = np.zeros((len(X), 2), np.float32)
    d2[:, 1] = 1.0
    Fb1 = np.concatenate([d1, b1, b2, s_ch], 1)
    Fb2 = np.concatenate([d2, b2, b1, s_ch], 1)

    ms, cks = load_sub("fno_sinn_source.pt")
    mb, ckb = load_sub("fno_sinn_boundary.pt")
    n = len(va)

    def norm(F, ck):
        return torch.from_numpy(((F[va] - ck["fm"]) / ck["fs"]).astype(np.float32)).to(DEV)

    t0 = time.time()
    with torch.no_grad():
        a = norm(Fs, cks)
        s_pred = np.concatenate([ms(to_img(a[i:i + 64])).cpu().numpy()
                                 for i in range(0, n, 64)]) * cks["ys"] + cks["ym"]
        b_1 = norm(Fb1, ckb)
        p1 = np.concatenate([mb(to_img(b_1[i:i + 64])).cpu().numpy()
                             for i in range(0, n, 64)]) * ckb["ys"] + ckb["ym"]
        b_2 = norm(Fb2, ckb)
        p2 = np.concatenate([mb(to_img(b_2[i:i + 64])).cpu().numpy()
                             for i in range(0, n, 64)]) * ckb["ys"] + ckb["ym"]
    torch.cuda.synchronize()
    infer_s = (time.time() - t0) / (3 * n) * 1e3

    truth = np.asarray(y[va], np.float32)
    total = s_pred + p1 + p2
    res = {}
    for name, pred in [("FNO_SINN", total), ("source_only", s_pred),
                       ("reb1_only", p1), ("reb2_only", p2)]:
        res[name] = agg_metrics(pred, truth)
        m = res[name]
        print(f"{name:<12} RMSE={m['rmse']*1e3:8.3f} mK  MAE={m['mae']*1e3:7.3f}  "
              f"max={m['max_err']*1e3:8.2f}  R2={m['r2']:.8f}", flush=True)

    # per-combo
    per = {}
    for c in np.unique(combo[va]):
        msk = combo[va] == c
        e = per_sample_rmse(total[msk], truth[msk])
        per[str(c)] = dict(rmse=float(np.sqrt((e ** 2).mean())), max=float(e.max()), n=int(msk.sum()))
    print("per-combo RMSE (mK):", {k: round(v["rmse"] * 1e3, 2) for k, v in per.items()}, flush=True)

    # three-term closure of the FNO subfields themselves
    resid = total - truth
    print(f"closure rmse {np.sqrt((resid.astype(np.float64)**2).mean())*1e3:.3f} mK", flush=True)

    out = dict(metrics=res, per_combo=per,
               params=cks["params"] + ckb["params"],
               params_source=cks["params"], params_boundary=ckb["params"],
               epochs_source=cks["epochs"], epochs_boundary=ckb["epochs"],
               train_s_source=cks["train_s"], train_s_boundary=ckb["train_s"],
               latency_ms=infer_s)
    dump("06_fno_sinn" if not TAG else "11_fno_sinn_" + TAG, out)
    np.save(os.path.join(CACHE_DIR, TAG + "fno_sinn_pred_val.npy"), total.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["source", "boundary", "eval", "all"])
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--cap_s", type=float, default=2.0 * 3600)
    ap.add_argument("--coord", default="full", choices=["full", "xy", "five", "hf"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=0.0)
    a = ap.parse_args()

    global CF, COORD_MODE, NCOORD, TAG, PATIENCE, INIT, LR
    COORD_MODE = a.coord
    NCOORD = {"xy": 2, "five": 5, "full": 6, "hf": 10}[a.coord]
    TAG = a.tag
    INIT = a.init
    if a.lr:
        LR = a.lr
    if a.patience:
        PATIENCE = a.patience
    CF = coord_feats(DEV)
    if a.stage in ("source", "boundary", "all"):
        D = build_arrays()
    if a.stage in ("source", "all"):
        stage_source(D, a.epochs, a.cap_s)
        del D
    if a.stage in ("boundary", "all"):
        if a.stage == "all":
            D = build_arrays()
        stage_boundary(D, a.epochs, a.cap_s)
    if a.stage in ("eval", "all"):
        stage_eval()


if __name__ == "__main__":
    main()
