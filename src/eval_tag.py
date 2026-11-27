"""Metrics for the 60-epoch Fourier rerun (tag f60_), keeping c5_ artifacts intact."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, SIM_DIR, load_direct
import eval_subnets as ES
import fno_sinn as FS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAG = sys.argv[1] if len(sys.argv) > 1 else "f60_"
PFX = "FNO60" if TAG == "f60_" else "FNO_" + TAG.strip("_")
FS.NCOORD = 5
FS.TAG = TAG
FS.COORD_MODE = "five"
FS.CF = FS.coord_feats(DEV)


def run_all(X, va):
    Fs, F1, F2 = ES.inputs(X)
    ms, cs = FS.load_sub("fno_sinn_source.pt")
    mb, cb = FS.load_sub("fno_sinn_boundary.pt")
    n = len(va)

    def run(m, ck, F):
        A = torch.from_numpy(((F[va] - ck["fm"]) / ck["fs"]).astype(np.float32)).to(DEV)
        with torch.no_grad():
            o = np.concatenate([m(FS.to_img(A[i:i + 64])).cpu().numpy()
                                for i in range(0, n, 64)])
        return o * ck["ys"] + ck["ym"]

    real = sum((2 if torch.is_complex(v) else 1) * v.numel()
               for ck in (cs, cb) for v in ck["model_state"].values())
    return run(ms, cs, Fs), run(mb, cb, F1), run(mb, cb, F2), real


def main():
    X, y, tr, va, combo = load_direct()
    X = np.asarray(X, np.float32)
    al = np.load(os.path.join(CACHE_DIR, "align.npz"))
    j1, j2 = al["j1"], al["j2"]
    HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
    BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
    g = lambda A, idx: np.stack([A[i] for i in idx]).astype(np.float32)
    truth = dict(src=g(HY, va), reb1=g(BY, [j1[i] for i in va]),
                 reb2=g(BY, [j2[i] for i in va]))

    s, b1, b2, par = run_all(X, va)
    out = dict(params_numel=par)
    for k, p in [("src", s), ("reb1", b1), ("reb2", b2)]:
        st, _ = ES.stats(p, truth[k])
        out[k] = st
    st, _ = ES.stats(np.concatenate([b1, b2]), np.concatenate([truth["reb1"], truth["reb2"]]))
    out["bnd"] = st

    for k, a in [("src", s), ("reb1", b1), ("reb2", b2)]:
        np.save(os.path.join(CACHE_DIR, f"pred_{PFX}_{k}.npy"), a.astype(np.float32))

    Y = g(y, va)
    tot = s + b1 + b2
    e = tot - Y
    out["composite"] = dict(
        rmse=float(np.sqrt((e.astype(np.float64) ** 2).mean()) * 1e3),
        max_err=float(np.abs(e).max() * 1e3),
        p999=float(np.percentile(np.abs(e), 99.9) * 1e3))

    truth2 = g(HY, va) + g(BY, [j1[i] for i in va])
    d = (s + b1) - truth2
    out["unseen"] = dict(rmse=float(np.sqrt((d.astype(np.float64) ** 2).mean()) * 1e3),
                         max_err=float(np.abs(d).max() * 1e3))

    print(f"[{TAG}] params {par:,}")
    for k in ("src", "reb1", "reb2", "bnd"):
        q = out[k]
        print(f"  {k:4s} RMSE {q['rmse']:7.3f}  p99.9 {q.get('p999', float('nan')):7.2f}  "
              f"max {q['max_err']:8.2f}  med {q['ps_median']:6.3f}")
    print(f"  composite RMSE {out['composite']['rmse']:.3f}  max {out['composite']['max_err']:.2f}")
    print(f"  unseen-load   RMSE {out['unseen']['rmse']:.3f}  max {out['unseen']['max_err']:.1f}")
    json.dump(out, open(os.path.join(OUT_DIR, f"metrics_subnets_{TAG.strip('_')}.json"), "w"),
              indent=2)
    print("saved")


if __name__ == "__main__":
    main()
