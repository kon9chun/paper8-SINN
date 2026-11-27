"""Per-sample RMSE arrays and one sample field for the paper figures (60-epoch models)."""
import numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR, load_direct

X, y, tr, va, combo = load_direct()
al = np.load(os.path.join(CACHE_DIR, "align.npz")); j1, j2 = al["j1"], al["j2"]
HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
g = lambda A, idx: np.stack([A[i] for i in idx]).astype(np.float32)
ts, t1, t2 = g(HY, va), g(BY, [j1[i] for i in va]), g(BY, [j2[i] for i in va])

pfx = {"CNN": "p26_cnn", "FNO60": "FNO60", "POD": "p26_pod", "DeepONet": "p26_deeponet"}
for name, pre in pfx.items():
    src = np.load(os.path.join(CACHE_DIR, "pred_%s_src.npy" % pre))
    b1 = np.load(os.path.join(CACHE_DIR, "pred_%s_reb1.npy" % pre))
    b2 = np.load(os.path.join(CACHE_DIR, "pred_%s_reb2.npy" % pre))
    np.save(os.path.join(CACHE_DIR, "ps_%s_src.npy" % name),
            (np.sqrt(((src - ts) ** 2).reshape(len(ts), -1).mean(1)) * 1e3).astype(np.float32))
    np.save(os.path.join(CACHE_DIR, "ps_%s_bnd.npy" % name),
            (np.sqrt(((np.concatenate([b1, b2]) - np.concatenate([t1, t2])) ** 2)
                     .reshape(2 * len(ts), -1).mean(1)) * 1e3).astype(np.float32))
    print("saved ps_%s_*" % name)

# one source-case sample (b1b1) for the error-field figure
i = int(np.where(combo[va] == "b1b1")[0][0])
np.savez(os.path.join(CACHE_DIR, "sample_f60.npz"),
         y_true=ts[i],
         pred_cnn=np.load(os.path.join(CACHE_DIR, "pred_p26_cnn_src.npy"))[i],
         pred_pod=np.load(os.path.join(CACHE_DIR, "pred_p26_pod_src.npy"))[i],
         pred_deeponet=np.load(os.path.join(CACHE_DIR, "pred_p26_deeponet_src.npy"))[i],
         pred_fno=np.load(os.path.join(CACHE_DIR, "pred_FNO60_src.npy"))[i],
         combo=combo[va][i])
print("saved sample_f60.npz", combo[va][i])
