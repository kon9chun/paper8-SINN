"""Shared utilities for the baseline benchmark (SINN vs POD / DeepONet / FNO / cached FEM).

Task: predict the steady-state temperature-rise field (K) on a 100x100 grid from a
16-dimensional parameter vector, using the paper's own split
(dataset_direct.npz: 27,328 train / 3,040 validation conditions).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Datasets live in <repo>/datasets; override with SINN_DATA for a different location.
SIM_DIR = os.environ.get("SINN_DATA", os.path.join(REPO_ROOT, "datasets"))
OUT_DIR = os.path.join(REPO_ROOT, "results")
CACHE_DIR = os.path.join(REPO_ROOT, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

H = W = 100
IN_DIM = 16


# ----------------------------------------------------------------------------- data
def load_direct():
    """Return X (N,16), y (N,100,100) float32, train_idx, val_idx, combo."""
    fx = os.path.join(CACHE_DIR, "direct_X.npy")
    fy = os.path.join(CACHE_DIR, "direct_y.npy")
    meta = os.path.join(CACHE_DIR, "direct_meta.npz")
    if not (os.path.exists(fx) and os.path.exists(fy) and os.path.exists(meta)):
        d = np.load(os.path.join(SIM_DIR, "dataset_direct.npz"), allow_pickle=True)
        np.save(fx, d["X"].astype(np.float32))
        np.save(fy, d["y"].astype(np.float32))
        np.savez(meta, train_idx=d["train_idx"], val_idx=d["val_idx"], combo=d["combo"])
    X = np.load(fx, mmap_mode="r")
    y = np.load(fy, mmap_mode="r")
    m = np.load(meta, allow_pickle=True)
    return X, y, m["train_idx"].astype(np.int64), m["val_idx"].astype(np.int64), m["combo"]


def feature_matrix(X):
    """Raw 16-d input: one-hot blocks are already 0/1; columns 12:16 are physical
    (c ratio, h, W in m, H in m) and are min-max scaled over the whole dataset,
    exactly as DirectNet's checkpoints do."""
    Xu = np.asarray(X, dtype=np.float32)
    lo = Xu[:, 12:16].min(axis=0)
    hi = Xu[:, 12:16].max(axis=0)
    out = Xu.copy()
    out[:, 12:16] = (Xu[:, 12:16] - lo) / (hi - lo + 1e-8)
    return out, lo, hi


# ----------------------------------------------------------------------------- metrics
def agg_metrics(pred, true):
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mx = float(np.max(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))
    return dict(rmse=rmse, mae=mae, max_err=mx, r2=r2, n=int(np.prod(true.shape[:-2])) if true.ndim > 2 else int(true.shape[0]))


def per_sample_rmse(pred, true):
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return np.sqrt(np.mean(err ** 2, axis=(1, 2)))


# ----------------------------------------------------------------------------- models (paper's backbones)
class EncDec(nn.Module):
    """The exact encoder/decoder used for HeatWbNet, BoundaryNet and DirectNet."""

    def __init__(self, input_dim, latent_dim=2048):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(512, 1024), nn.LayerNorm(1024), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(1024, latent_dim), nn.LayerNorm(latent_dim), nn.SiLU(),
        )
        self.to_map = nn.Linear(latent_dim, 128 * 8 * 8)
        self.block1 = self._block(128 + 2, 128)
        self.block2 = self._block(128 + 2, 96)
        self.block3 = self._block(96 + 2, 64)
        self.block4 = self._block(64 + 2, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32 + 2, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1))

    @staticmethod
    def _block(inc, outc):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(inc, outc, 3, padding=1), nn.GroupNorm(8, outc), nn.SiLU(),
            nn.Conv2d(outc, outc, 3, padding=1), nn.GroupNorm(8, outc), nn.SiLU(),
        )

    @staticmethod
    def _coords(b, h, w, device):
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=device),
                                torch.linspace(-1, 1, w, device=device), indexing="ij")
        return torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)

    def _add(self, x):
        b, _, h, w = x.shape
        return torch.cat([x, self._coords(b, h, w, x.device)], dim=1)

    def forward(self, x):
        z = self.encoder(x)
        h = self.to_map(z).view(x.size(0), 128, 8, 8)
        h = self.block1(self._add(h))
        h = self.block2(self._add(h))
        h = self.block3(self._add(h))
        h = self.block4(self._add(h))
        h = F.interpolate(h, size=(100, 100), mode="bilinear", align_corners=False)
        return self.head(self._add(h)).squeeze(1)


def load_ckpt(path, input_dim, device):
    m = EncDec(input_dim=input_dim).to(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    m.load_state_dict(ck["model_state"])
    m.eval()
    return m, ck


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- result io
def dump(name, obj):
    p = os.path.join(OUT_DIR, f"result_{name}.json")
    with open(p, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[saved] {p}")
