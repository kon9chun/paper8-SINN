"""Authoritative latency benchmark for Section 5.4.

All cells are measured in one process, in one GPU clock state, with a long
warm-up (300 iterations) and 201 timed repetitions, median reported.

Protocol
    SINN, one field     : SourceNet (1 pass) + BoundaryNet (batch of 2, one pass)
    SINN, N fields      : the same two passes, batched over N operator configurations
    end-to-end, one     : one pass
    end-to-end, N       : one pass with batch N
    CPU                 : same code paths on the CPU, 7 repetitions after 3 warm-ups
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, load_direct
import fno_sinn as FS
import eval_subnets as ES

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WARM, REPS = 300, 201


def timeit(fn, reps=REPS, warm=WARM):
    for _ in range(warm):
        fn()
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts))


def main():
    X, y, tr, va, combo = load_direct()
    X = np.asarray(X, np.float32)
    FS.TAG = "f60_"
    FS.NCOORD = 5
    FS.COORD_MODE = "five"
    FS.CF = FS.coord_feats(DEV)

    ms, cs = FS.load_sub("fno_sinn_source.pt")
    mb, cb = FS.load_sub("fno_sinn_boundary.pt")
    Fs, F1, F2 = ES.inputs(X)

    def prep(ck, F, n):
        return torch.from_numpy(((F[va][:n] - ck["fm"]) / ck["fs"]).astype(np.float32)).to(DEV)

    res = {}
    for n in (1, 256):
        As = prep(cs, Fs, n)
        A1 = prep(cb, F1, n)
        A2 = prep(cb, F2, n)
        Ab = torch.cat([A1, A2], 0)

        def sinn(n=n, As=As, Ab=Ab):
            with torch.no_grad():
                ms(FS.to_img(As))
                mb(FS.to_img(Ab))

        t = timeit(sinn)
        res["sinn_gpu_n%d" % n] = t
        res["sinn_gpu_n%d_per" % n] = t / n
        print("SINN  %3d fields: %7.3f ms total  %6.3f ms/field" % (n, t, t / n), flush=True)

    ck = torch.load(os.path.join(CACHE_DIR, "e2e3_fno.pt"), map_location=DEV, weights_only=False)
    lo, hi, fm, fs, ym, ys = ck["stats"]
    x = X[va][:1].copy()
    x[:, 6:8] = [1, 0]
    x[:, 8:10] = [0, 1]
    x[:, 10:12] = [1, 0]
    x[:, 12:16] = (x[:, 12:16] - lo) / (hi - lo + 1e-8)
    A = torch.from_numpy(((x - fm) / fs).astype(np.float32)).to(DEV)
    model = FS.FNO(21).to(DEV)
    model.load_state_dict(ck["model_state"])
    model.eval()

    for n in (1, 7, 256):
        An = A.repeat(n, 1)

        def e2e(An=An):
            with torch.no_grad():
                model(FS.to_img(An))

        t = timeit(e2e)
        res["e2e_gpu_n%d" % n] = t
        res["e2e_gpu_n%d_per" % n] = t / n
        print("e2e   %3d fields: %7.3f ms total  %6.3f ms/field" % (n, t, t / n), flush=True)

    # CPU
    ms.cpu(); mb.cpu(); model.cpu()
    FS.CF = FS.coord_feats(torch.device("cpu"))
    As, A1, A2 = As.cpu(), A1.cpu(), A2.cpu()
    Ab = torch.cat([A1, A2], 0)
    A_c = A.cpu()

    def sinn_cpu():
        with torch.no_grad():
            ms(FS.to_img(As))
            mb(FS.to_img(Ab))

    def e2e_cpu():
        with torch.no_grad():
            model(FS.to_img(A_c))

    res["sinn_cpu"] = timeit(sinn_cpu, reps=7, warm=3)
    res["e2e_cpu"] = timeit(e2e_cpu, reps=7, warm=3)
    print("CPU: SINN %.1f ms   e2e %.1f ms" % (res["sinn_cpu"], res["e2e_cpu"]), flush=True)

    json.dump(res, open(os.path.join(OUT_DIR, "result_14_latency_all.json"), "w"), indent=2)
    print("saved result_14_latency_all.json")


if __name__ == "__main__":
    main()
