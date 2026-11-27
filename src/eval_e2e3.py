"""Evaluate the seven load configurations for the end-to-end baseline and SINN."""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, SIM_DIR, load_direct
import fno_sinn as FS
import subfield_baselines as SB

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H_ON = [1.0, 0.0]
H_OFF = [0.0, 1.0]

CONFIGS = [
    ("S",        H_ON,  H_OFF, H_OFF),
    ("R1",       H_OFF, H_ON,  H_OFF),
    ("R2",       H_OFF, H_OFF, H_ON),
    ("S+R1",     H_ON,  H_ON,  H_OFF),
    ("S+R2",     H_ON,  H_OFF, H_ON),
    ("R1+R2",    H_OFF, H_ON,  H_ON),
    ("S+R1+R2",  H_ON,  H_ON,  H_ON),
]


def build_X(base, flags):
    heat, b1s, b2s = flags
    X = np.zeros((len(base), 16), np.float32)
    X[:, 0:6] = base[:, 0:6]
    X[:, 6:8] = b1s
    X[:, 8:10] = b2s
    X[:, 10:12] = heat
    X[:, 12:16] = base[:, 12:16]
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="fno", choices=["fno", "cnn", "pod"])
    a = ap.parse_args()
    arch = a.arch

    X, y, tr, va, combo = load_direct()
    base = np.asarray(X, np.float32)
    al = np.load(os.path.join(CACHE_DIR, "align.npz")); j1, j2 = al["j1"], al["j2"]
    HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
    BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
    g = lambda A, idx: np.stack([A[i] for i in idx]).astype(np.float32)
    ts, t1, t2 = g(HY, va), g(BY, [j1[i] for i in va]), g(BY, [j2[i] for i in va])
    td = g(y, va)
    truth = {"S": ts, "R1": t1, "R2": t2, "S+R1": ts + t1, "S+R2": ts + t2,
             "R1+R2": t1 + t2, "S+R1+R2": td}
    truth_src = {"S": "COMSOL", "R1": "COMSOL", "R2": "COMSOL", "S+R1": "sum",
                 "S+R2": "sum", "R1+R2": "sum", "S+R1+R2": "COMSOL"}

    # ---- end-to-end model
    FS.NCOORD = 5; FS.COORD_MODE = "five"; FS.CF = FS.coord_feats(DEV)
    ck = torch.load(os.path.join(CACHE_DIR, "e2e3_%s.pt" % arch),
                    map_location=DEV, weights_only=False)
    sd = ck["model_state"]
    if arch == "fno":
        model = FS.FNO(21).to(DEV)
        fwd = lambda A: model(FS.to_img(A))
    elif arch == "cnn":
        model = SB.CNN(16).to(DEV)
        fwd = lambda A: model(A)
    else:
        r = sd["basis"].shape[0]
        model = SB.PODNet(16, sd["basis"].cpu().numpy(), sd["mean"].cpu().numpy(), r).to(DEV)
        fwd = lambda A: model(A)
    model.load_state_dict(sd); model.eval()
    lo, hi, fm, fs, ym, ys = ck["stats"]

    # ---- SINN subfield predictions (already stored)
    ps = np.load(os.path.join(CACHE_DIR, "pred_FNO60_src.npy"))
    p1 = np.load(os.path.join(CACHE_DIR, "pred_FNO60_reb1.npy"))
    p2 = np.load(os.path.join(CACHE_DIR, "pred_FNO60_reb2.npy"))
    sinn = {"S": ps, "R1": p1, "R2": p2, "S+R1": ps + p1, "S+R2": ps + p2,
            "R1+R2": p1 + p2, "S+R1+R2": ps + p1 + p2}

    res = {}
    print("%-9s %8s %8s | %9s %9s | %s" % ("config", "SINN", "max", "e2e-" + arch, "max", "truth"))
    for name, heat, b1s, b2s in CONFIGS:
        Xi = build_X(base[va], (heat, b1s, b2s))
        Xi[:, 12:16] = (Xi[:, 12:16] - lo) / (hi - lo + 1e-8)
        A = torch.from_numpy(((Xi - fm) / fs).astype(np.float32)).to(DEV)
        with torch.no_grad():
            out = torch.cat([fwd(A[i:i + 128]) for i in range(0, len(A), 128)], 0)
        pred = out.cpu().numpy() * ys + ym
        e = pred - truth[name]
        e2 = sinn[name] - truth[name]
        res[name] = dict(
            sinn_rmse=float(np.sqrt((e2.astype(np.float64) ** 2).mean()) * 1e3),
            sinn_max=float(np.abs(e2).max() * 1e3),
            e2e_rmse=float(np.sqrt((e.astype(np.float64) ** 2).mean()) * 1e3),
            e2e_max=float(np.abs(e).max() * 1e3),
            truth=truth_src[name])
        np.save(os.path.join(CACHE_DIR, "pred_e2e3_%s_%s.npy" % (arch, name.replace("+", "_"))),
                pred.astype(np.float32))
        print("%-9s %8.3f %8.1f | %9.3f %9.1f | %s"
              % (name, res[name]["sinn_rmse"], res[name]["sinn_max"],
                 res[name]["e2e_rmse"], res[name]["e2e_max"], truth_src[name]))

    json.dump(res, open(os.path.join(OUT_DIR, "result_12_e2e3_%s.json" % arch), "w"), indent=2)
    print("saved result_12_e2e3_%s.json" % arch)


if __name__ == "__main__":
    main()
