"""Latency of the end-to-end FNO-5P under the protocol used in Section 5.4.

Same machine, same measurement: median of 51 runs after 10 warm-up passes with
CUDA synchronisation, and median of 5 runs on the CPU.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, OUT_DIR, SIM_DIR, load_direct
import fno_sinn as FS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REPS = 51


def timeit(fn, reps=REPS, warm=10):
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
    FS.NCOORD = 5
    FS.COORD_MODE = "five"
    FS.CF = FS.coord_feats(DEV)

    X, y, tr, va, combo = load_direct()
    base = np.asarray(X, np.float32)
    ck = torch.load(os.path.join(CACHE_DIR, "e2e3_fno.pt"), map_location=DEV,
                    weights_only=False)
    lo, hi, fm, fs, ym, ys = ck["stats"]

    x = base[va][:1].copy()
    x[:, 6:8] = [1.0, 0.0]   # boundary 1 active
    x[:, 8:10] = [0.0, 1.0]  # boundary 2 homogeneous
    x[:, 10:12] = [1.0, 0.0]  # source on
    x[:, 12:16] = (x[:, 12:16] - lo) / (hi - lo + 1e-8)
    A = torch.from_numpy(((x - fm) / fs).astype(np.float32)).to(DEV)

    model = FS.FNO(21).to(DEV)
    model.load_state_dict(ck["model_state"])
    model.eval()

    def one():
        with torch.no_grad():
            model(FS.to_img(A))

    Ab = A.repeat(256, 1)

    def bat():
        with torch.no_grad():
            model(FS.to_img(Ab))

    t1 = timeit(one)
    t256 = timeit(bat) / 256

    model.cpu()
    FS.CF = FS.coord_feats(torch.device("cpu"))
    A_c = A.cpu()

    def cpu():
        with torch.no_grad():
            model(FS.to_img(A_c))

    t_cpu = timeit(cpu, reps=5, warm=2)

    r = dict(e2e_gpu_ms=t1, e2e_gpu_batch256_ms=t256, e2e_cpu_ms=t_cpu,
             params=int(ck["params"]))
    print(r)
    json.dump(r, open(os.path.join(OUT_DIR, "result_13_latency_e2e.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
