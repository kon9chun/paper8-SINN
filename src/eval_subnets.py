"""Per-subnetwork metrics for the paper, for the SINN and FNO families.

Reports, for each backbone, the three predicted subfields against their own
ground truth on the 3,040 validation conditions:
    SourceNet   -> heatwb.y[i]
    BoundaryNet -> boundary_reb.y[j1[i]] (reb1) and y[j2[i]] (reb2)
and dumps per-sample RMSE arrays plus one sample's fields, which is what the
ECDF and error-field figures need.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CACHE_DIR, OUT_DIR, SIM_DIR, load_ckpt, load_direct,
                    n_params, per_sample_rmse)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAG = "v2"


def inputs(X):
    ch = X[:, 12:16]
    lo, hi = ch.min(0), ch.max(0)
    s = (ch - lo) / (hi - lo + 1e-8)
    b1, b2 = X[:, 0:3], X[:, 3:6]
    d1 = np.zeros((len(X), 2), np.float32); d1[:, 0] = 1
    d2 = np.zeros((len(X), 2), np.float32); d2[:, 1] = 1
    return (np.concatenate([b1, b2, s], 1),
            np.concatenate([d1, b1, b2, s], 1),
            np.concatenate([d2, b2, b1, s], 1))


def sinn_preds(X, va):
    ck_hw = torch.load(os.path.join(SIM_DIR, "networks", "model_heatwb_best.pth"),
                       map_location="cpu", weights_only=False)
    ck_bn = torch.load(os.path.join(SIM_DIR, "networks", "boundary-net-v2", "model_best.pth"),
                       map_location="cpu", weights_only=False)
    m_hw, _ = load_ckpt(os.path.join(SIM_DIR, "networks", "model_heatwb_best.pth"), 10, DEV)
    m_bn, _ = load_ckpt(os.path.join(SIM_DIR, "networks", "boundary-net-v2", "model_best.pth"), 12, DEV)
    xmin_hw, xmax_hw = np.asarray(ck_hw["x_min"]), np.asarray(ck_hw["x_max"])
    xmin_bn, xmax_bn = np.asarray(ck_bn["x_min"]), np.asarray(ck_bn["x_max"])
    n = len(va)
    Xh = np.zeros((n, 10), np.float32)
    X1 = np.zeros((n, 12), np.float32)
    X2 = np.zeros((n, 12), np.float32)
    for i, idx in enumerate(va):
        r = X[idx]
        b1, b2, ch = r[0:3], r[3:6], r[12:16]
        Xh[i, 0:3], Xh[i, 3:6] = b1, b2
        Xh[i, 6:10] = (ch - xmin_hw) / (xmax_hw - xmin_hw + 1e-8)
        X1[i, 0], X1[i, 1] = 1.0, 0.0
        X1[i, 2:5], X1[i, 5:8] = b1, b2
        X1[i, 8:12] = (ch - xmin_bn) / (xmax_bn - xmin_bn + 1e-8)
        X2[i, 0], X2[i, 1] = 0.0, 1.0
        X2[i, 2:5], X2[i, 5:8] = b2, b1
        X2[i, 8:12] = X1[i, 8:12]

    def run(m, A):
        o = np.zeros((n, 100, 100), np.float32)
        with torch.no_grad():
            for s in range(0, n, 64):
                o[s:s + 64] = m(torch.from_numpy(A[s:s + 64]).to(DEV)).cpu().numpy()
        return o

    return (run(m_hw, Xh) * ck_hw["y_std"] + ck_hw["y_mean"],
            run(m_bn, X1) * ck_bn["y_std"] + ck_bn["y_mean"],
            run(m_bn, X2) * ck_bn["y_std"] + ck_bn["y_mean"],
            n_params(m_hw) + n_params(m_bn))


def fno_preds(X, va, tag):
    import fno_sinn2 as F2
    F2.CFG.update(tag=tag)
    Fs, F1, F2_ = inputs(X)
    n = len(va)

    def load(kind, din, dcond):
        ck = torch.load(os.path.join(CACHE_DIR, f"fno2_{tag}_{kind}.pt"),
                        map_location=DEV, weights_only=False)
        c = ck.get("cfg", F2.CFG)
        m = F2.FNO2(din + (6 if c.get("coord") else 0), dcond, width=c["width"], m=c["modes"],
                    nlayers=c["nlayers"], local=c["local"], film=c.get("film", True)).to(DEV)
        m.load_state_dict(ck["model_state"]); m.eval()
        return m, ck

    ms, cs = load("source", 10, 10)
    mb, cb = load("boundary", 12, 12)

    def run(m, ck, F):
        A = torch.from_numpy(((F[va] - ck["fm"]) / ck["fs"]).astype(np.float32)).to(DEV)
        with torch.no_grad():
            o = np.concatenate([m(F2.to_img(A[i:i + 64]), A[i:i + 64]).cpu().numpy()
                                for i in range(0, n, 64)])
        return o * ck["ys"] + ck["ym"]

    real = 0
    for ck in (cs, cb):
        sd = ck["model_state"]
        real += sum((2 if torch.is_complex(v) else 1) * v.numel() for v in sd.values())
    return run(ms, cs, Fs), run(mb, cb, F1), run(mb, cb, F2_), real


def stats(pred, truth):
    e = np.abs(pred - truth)
    ps = per_sample_rmse(pred, truth) * 1e3
    ss = ((truth - truth.mean()) ** 2).sum()
    return dict(rmse=float(np.sqrt(((pred - truth).astype(np.float64) ** 2).mean()) * 1e3),
                mae=float(e.mean() * 1e3), max_err=float(e.max() * 1e3),
                r2=float(1 - ((pred - truth).astype(np.float64) ** 2).sum() / ss),
                ps_median=float(np.median(ps)),
                ps_p90=float(np.percentile(ps, 90)),
                frac_lt_05=float((ps < 0.5).mean() * 100),
                frac_lt_1=float((ps < 1.0).mean() * 100)), ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    X, y, tr, va, combo = load_direct()
    X = np.asarray(X, np.float32)
    al = np.load(os.path.join(CACHE_DIR, "align.npz"))
    j1, j2 = al["j1"], al["j2"]
    HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
    BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
    truth = dict(src=np.asarray(HY[va], np.float32),
                 reb1=np.stack([BY[j1[i]] for i in va]).astype(np.float32),
                 reb2=np.stack([BY[j2[i]] for i in va]).astype(np.float32))

    out = {}
    store = {}
    for name, fn in [("SINN", lambda: sinn_preds(X, va)),
                     ("FNO", lambda: fno_preds(X, va, a.tag))]:
        s, b1, b2, par = fn()
        store[name] = (s, b1, b2)
        out[name] = dict(params_numel=par)
        for k, p in [("src", s), ("reb1", b1), ("reb2", b2)]:
            st, ps = stats(p, truth[k])
            out[name][k] = st
            np.save(os.path.join(CACHE_DIR, f"ps_{name}_{k}.npy"), ps)
        pooled_pred = np.concatenate([b1, b2]); pooled_true = np.concatenate([truth["reb1"], truth["reb2"]])
        st, ps = stats(pooled_pred, pooled_true)
        out[name]["bnd"] = st
        np.save(os.path.join(CACHE_DIR, f"ps_{name}_bnd.npy"), ps)
        np.save(os.path.join(CACHE_DIR, f"pred_{name}_src.npy"), s.astype(np.float32))
        np.save(os.path.join(CACHE_DIR, f"pred_{name}_reb1.npy"), b1.astype(np.float32))
        np.save(os.path.join(CACHE_DIR, f"pred_{name}_reb2.npy"), b2.astype(np.float32))
        print(f"{name:5s} params {par:,}")
        for k in ("src", "reb1", "bnd"):
            d = out[name][k]
            print(f"   {k:4s} RMSE {d['rmse']:7.3f}  max {d['max_err']:8.2f}  R2 {d['r2']:.7f} "
                  f"med {d['ps_median']:6.3f}  <0.5mK {d['frac_lt_05']:5.1f}%  <1mK {d['frac_lt_1']:5.1f}%")

    # one validation sample for the error-field figure (source case, b1b1)
    idx = int(np.where(combo[va] == "b1b1")[0][0])
    np.savez(os.path.join(CACHE_DIR, f"sample_{a.tag}.npz"),
             y_true=truth["src"][idx],
             pred_sinn=store["SINN"][0][idx],
             pred_fno=store["FNO"][0][idx],
             sample_idx=va[idx], combo=combo[va][idx], split="val")
    json.dump(out, open(os.path.join(OUT_DIR, f"metrics_subnets_{a.tag}.json"), "w"), indent=2)
    print("saved metrics_subnets_%s.json" % a.tag)


if __name__ == "__main__":
    main()
