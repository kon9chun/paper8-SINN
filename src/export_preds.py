"""Export per-subfield predictions of the four 60-epoch baselines (p26_) for figures."""
import numpy as np, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE_DIR, SIM_DIR, load_direct
import subfield_baselines as SB

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FS = SB.FS; FS.NCOORD = 5; FS.COORD_MODE = "five"; FS.CF = FS.coord_feats(DEV)
X, y, tr, va, combo = load_direct(); X = np.asarray(X, np.float32)
al = np.load(os.path.join(CACHE_DIR, "align.npz")); j1, j2 = al["j1"], al["j2"]
HY = np.load(os.path.join(SIM_DIR, "dataset_heatwb.npz"), allow_pickle=True)["y"]
BY = np.load(os.path.join(SIM_DIR, "dataset_boundary_reb.npz"), allow_pickle=True)["y"]
g = lambda A, idx: np.stack([A[i] for i in idx]).astype(np.float32)
ts, t1, t2 = g(HY, va), g(BY, [j1[i] for i in va]), g(BY, [j2[i] for i in va])
Y = g(y, va)

ch = X[:, 12:16]; lo, hi = ch.min(0), ch.max(0); s = (ch - lo) / (hi - lo + 1e-8)
b1, b2 = X[:, 0:3], X[:, 3:6]
d1 = np.zeros((len(X), 2), np.float32); d1[:, 0] = 1
d2 = np.zeros((len(X), 2), np.float32); d2[:, 1] = 1
Fs = np.concatenate([b1, b2, s], 1)
F1 = np.concatenate([d1, b1, b2, s], 1)
F2 = np.concatenate([d2, b2, b1, s], 1)


def build(model, d, ck):
    if model == "pod":
        sd = ck["model_state"]
        return SB.PODNet(d, sd["basis"].cpu().numpy(), sd["mean"].cpu().numpy(),
                         sd["basis"].shape[0]).to(DEV)
    if model == "mlp":
        return SB.MLP(d, width=2048).to(DEV)
    if model == "cnn":
        return SB.CNN(d, latent=2720).to(DEV)
    if model == "deeponet":
        return SB.DeepONet(d, p=2560, hid=2560).to(DEV)
    raise ValueError(model)


def pred(model, kind, d, F):
    ck = torch.load(os.path.join(CACHE_DIR, "p26_%s_%s.pt" % (model, kind)),
                    map_location=DEV, weights_only=False)
    m = build(model, d, ck)
    m.load_state_dict(ck["model_state"]); m.eval()
    A = torch.from_numpy(((F[va] - ck["fm"]) / ck["fs"]).astype(np.float32)).to(DEV)
    out = []
    with torch.no_grad():
        for i in range(0, len(A), 256):
            out.append(m(A[i:i + 256]).cpu().numpy())
    return np.concatenate(out) * ck["ys"] + ck["ym"]


def ps(p, t):
    return np.sqrt(((p - t) ** 2).reshape(len(t), -1).mean(1)) * 1e3


idx = np.arange(100)
dd = np.minimum(np.minimum(idx, 99 - idx)[:, None], np.minimum(idx, 99 - idx)[None, :])
rim = dd <= 5

for model in ("cnn", "pod", "deeponet"):
    p = dict(src=pred(model, "source", 10, Fs),
             reb1=pred(model, "boundary", 12, F1),
             reb2=pred(model, "boundary", 12, F2))
    for k in p:
        np.save(os.path.join(CACHE_DIR, "pred_p26_%s_%s.npy" % (model, k)), p[k].astype(np.float32))
    a = ps(p["src"], ts)
    b = ps(np.concatenate([p["reb1"], p["reb2"]]), np.concatenate([t1, t2]))
    tot = p["src"] + p["reb1"] + p["reb2"]
    e = np.abs(tot - Y); sq = (tot - Y) ** 2
    print("%-9s src med %.3f <0.5 %.1f%% | bnd med %.3f <1 %.1f%% | rim %.1f%% rim %.2f int %.2f | comp %.3f"
          % (model, np.median(a), (a < 0.5).mean() * 100, np.median(b), (b < 1).mean() * 100,
             sq[:, rim].sum() / sq.sum() * 100, e[:, rim].mean() * 1e3, e[:, ~rim].mean() * 1e3,
             np.sqrt((((tot - Y).astype(np.float64)) ** 2).mean()) * 1e3))

P = {k: np.load(os.path.join(CACHE_DIR, "pred_FNO60_%s.npy" % k)) for k in ("src", "reb1", "reb2")}
a = ps(P["src"], ts); b = ps(np.concatenate([P["reb1"], P["reb2"]]), np.concatenate([t1, t2]))
tot = P["src"] + P["reb1"] + P["reb2"]; e = np.abs(tot - Y); sq = (tot - Y) ** 2
print("%-9s src med %.3f <0.5 %.1f%% | bnd med %.3f <1 %.1f%% | rim %.1f%% rim %.2f int %.2f | comp %.3f"
      % ("FNO60", np.median(a), (a < 0.5).mean() * 100, np.median(b), (b < 1).mean() * 100,
         sq[:, rim].sum() / sq.sum() * 100, e[:, rim].mean() * 1e3, e[:, ~rim].mean() * 1e3,
         np.sqrt((((tot - Y).astype(np.float64)) ** 2).mean()) * 1e3))
