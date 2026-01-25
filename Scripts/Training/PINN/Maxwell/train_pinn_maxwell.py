"""
train_pinn_maxwell_o3_ifjump.py

Maxwell-only PINN (frequency-domain phasors) with Fourier-feature inputs.

This version implements your concrete tweak list:

1) IF_PDE sampling is "two-sided" only:
   - Enforce Maxwell PDE at x_if ± δ n (small offsets along the interface normal)
   - Never enforce PDE exactly at x_if (on the discontinuity surface)

2) IF_BAND shrunk:
   - Reduces straddling/jump contamination and makes "bulk" truly bulk.

3) Split physics weights:
   - w_bulk_pde, w_if_pde, w_jump (jump/BC is NOT capped by PDE/data ratio)

4) Raise w_jump:
   - Default LAMBDA_JUMP_MAX = 1.0 (tunable 0.5–2.0)

5) Enforce interface continuity:
   - Tangential E and H continuity
   - Normal D=εE and B=μH continuity (assumes no free surface charge/current)
   - Already present; kept and made higher-impact via w_jump

6) Warm-start LR kick:
   - Resume from best.pt, run lr=1e-4 for ~100 epochs, then drop back to LR_WARMSTART.

Existing fixes retained from your prior O3 script:
- IF divergence is not evaluated/enforced (curl-only in IF eval, curl-only in IF_PDE train by default)
- Discontinuity-aware eps_local/mu_local injection for generated IF/BC points
- BC pairing tightened (BC_DELTA bounds)
- PDE/data cap applies ONLY to PDE terms (bulk+if), never to jump/BC
- Deterministic validation sets (bulk idx capped + generated IF/BC points)
"""

from __future__ import annotations

import os
import math
import json
import time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# PATHS (robust)
# =========================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _p(*parts: str) -> str:
    """Join paths relative to this script file."""
    return os.path.normpath(os.path.join(SCRIPT_DIR, *parts))


def _resolve_path(p: Optional[str]) -> Optional[str]:
    """Resolve a user-provided path: absolute stays absolute, relative becomes script-relative."""
    if not p:
        return p
    if os.path.isabs(p):
        return os.path.normpath(p)
    return _p(p)


# =========================
# CONFIG
# =========================

DATA_DIR = _p("dataset_final_enriched")
TRAIN_CSV = os.path.join(DATA_DIR, "fields_train_enriched.csv")
VAL_CSV   = os.path.join(DATA_DIR, "fields_val_enriched.csv")

OUT_DIR = _p("pinn_runs", "maxwell_o5_ifjump")

SEED = 1337

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32


# ---- Warm-start (optional) ----
INIT_FROM_CKPT = "./pinn_runs/maxwell_o4_ifjump/best.pt"
INIT_FROM_STDS = "./pinn_runs/maxwell_o4_ifjump/standardizers.json"
WARM_START_WEIGHTS_ONLY = True
ALLOW_PARTIAL_WARMSTART = False
AUTO_REDUCE_WARMUP_IF_INIT = True
INIT_WARMUP_EPOCHS = 0


# ---- Training schedule ----
EPOCHS = 1200
WARMUP_EPOCHS = 0
BATCH_SIZE = 1024

LR_WARMUP = 1e-3
LR_AFTER_WARMUP = 3e-4

LR_WARMSTART = 2e-5
WEIGHT_DECAY_WARMSTART = 0.0

WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0

# ---- Warm-start LR kick (escape local min) ----
WARMSTART_LR_BOOST = 1e-4
WARMSTART_LR_BOOST_EPOCHS = 100  # 50–150 per your request

# ---- Warm-start LR decay ----
ENABLE_WARMSTART_LR_DECAY = True
LR_DECAY_START = 400
LR_MIN = 1e-5


# ---- Early stopping ----
EARLY_STOPPING = True
EARLY_STOP_PATIENCE = 80
EARLY_STOP_MIN_DELTA = 5e-6
EARLY_STOP_START_EPOCH = 0

# give interface constraints time to bite
EARLY_STOP_GRACE_EPOCHS = 250
EARLY_STOP_USE_PHYS_BC_ONLY = True


# ---- Loss weights (SPLIT) ----
LAMBDA_DATA = 1.0
LAMBDA_DATA_WARMSTART = 1.0

# Bulk PDE modest; IF-side PDE small but on; jump strong
LAMBDA_BULK_PDE_MAX = 0.15   # target 0.1–0.2
LAMBDA_IF_PDE_MAX   = 0.10   # small, still meaningful
LAMBDA_JUMP_MAX     = 2.00   # raise above 0.2 (0.5–2.0 is typical)

BULK_PDE_RAMP_EPOCHS = 600
IF_PDE_RAMP_EPOCHS   = 600
JUMP_RAMP_EPOCHS     = 150

BULK_PDE_RAMP_EPOCHS_WARMSTART = 50
IF_PDE_RAMP_EPOCHS_WARMSTART   = 50
JUMP_RAMP_EPOCHS_WARMSTART     = 50

# Physics/data cap with ratio ramp (APPLIES TO PDE ONLY: bulk+if)
ENABLE_TARGET_RATIO_RAMP = True
TARGET_RATIO_START = 0.30
TARGET_RATIO_END   = 1.50
TARGET_RATIO_RAMP_EPOCHS = 500

TARGET_RATIO_START_WARMSTART = 1.00
TARGET_RATIO_END_WARMSTART   = 3.00
TARGET_RATIO_RAMP_EPOCHS_WARMSTART = 200


# ---- Phasor convention ----
PHASOR_S = +1


# ---- Fourier features ----
FF_NUM_FREQ = 64
FF_SCALE = 3.0


# ---- Network ----
HIDDEN = 256
DEPTH = 6
ACTIVATION = "tanh"


# ---- Bulk PDE physics ----
CURL_WEIGHT = 1.0
DIV_WEIGHT_START = 0.0
DIV_WEIGHT_END   = 0.05
DIV_RAMP_EPOCHS  = 400

# Bulk eval keeps div; IF eval is curl-only
DIV_WEIGHT_EVAL_BULK = DIV_WEIGHT_END
DIV_WEIGHT_EVAL_IF   = 0.0   # IMPORTANT: do not evaluate/penalize divergence near interface

# Exclude boundary band from physics
EXCLUDE_BOUNDARY_FROM_PHYS = True
BOUNDARY_BAND = 0.25

# Relative residual normalization
NORMALIZE_PHYS_RESIDUALS = True
PHYS_NORM_EPS = 1e-6


# ---- INTERFACE HANDLING ----
# Shrunk to reduce straddling the jump region
IF_BAND = 0.03
BC_SURFACE_BAND = 0.10

# Tightened BC pairing
BC_DELTA_MIN = 0.005
BC_DELTA_PAD = 0.005
BC_DELTA_MAX = 0.02

BC_W_TANG = 1.0
BC_W_NORM = 0.2

BC_DEN_EPS   = 1e-3   # was effectively 1e-6 inside interface_bc_residuals
BC_DEN_FLOOR = 1e-2   # suppress near-zero-field points


# ---- FIXED QUOTAS ----
PHYS_N_BULK = 256
PHYS_N_IF   = 512          # for jump/BC sampling
PHYS_N_IF_PDE = 512        # for two-sided IF-side PDE sampling

# ---- IF-side PDE sampling (two-sided, off-surface) ----
IF_PDE_MIN_OFFSET = 0.01
IF_PDE_MAX_OFFSET = 0.03
DIV_WEIGHT_IF_TRAIN = 0.0   # curl-only very close to discontinuity

# ---- EVALUATION: use generated geometry-band points (2k–10k) ----
EVAL_MAX_BULK_POINTS = 10000
EVAL_MAX_IF_POINTS   = 10000
EVAL_MAX_BC_POINTS   = 10000

# interface evaluation samples avoid exactly-on-surface derivatives
EVAL_IF_MIN_ABS_OFFSET = 0.01

# ---- Selection metric includes BC ----
SELECT_BC_WEIGHT = 0.5


# Standardizer fitting device
STD_FIT_DEVICE = "cpu"


# ---- Params indices for local material features ----
IDX_EPS_LOCAL = 11
IDX_MU_LOCAL  = 12


# =========================
# Reproducibility
# =========================

def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# Dataset
# =========================

FIELD_COLS = [
    "E_x_re","E_x_im","E_y_re","E_y_im","E_z_re","E_z_im",
    "H_x_re","H_x_im","H_y_re","H_y_im","H_z_re","H_z_im",
]

PARAM_COLS = [
    "eps_d","mu_m","r_d","r_m",
    "c_d_x","c_d_y","c_d_z",
    "c_m_x","c_m_y","c_m_z",
    "f0",
    "eps_local","mu_local",
]

REQ_COLS = ["x","y","z","omega","is_near_interface","pol"] + FIELD_COLS + PARAM_COLS


class FieldsEnrichedDataset(Dataset):
    def __init__(self, csv_path: str):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"CSV not found: {csv_path}\n"
                f"Working directory: {os.getcwd()}\n"
                f"Script directory: {SCRIPT_DIR}\n"
                f"Resolved DATA_DIR: {DATA_DIR}\n"
                f"Fix: put dataset_final_enriched next to this script, or edit DATA_DIR."
            )

        df = pd.read_csv(csv_path, low_memory=False)

        missing = [c for c in REQ_COLS if c not in df.columns]
        if missing:
            raise RuntimeError(
                f"Missing required columns in {csv_path}: {missing}\n"
                f"This script expects the enriched dataset with: pol, is_near_interface, "
                f"eps_local, mu_local, omega, and the 12 field phasor columns."
            )

        numeric_cols = ["x","y","z","omega","is_near_interface"] + FIELD_COLS + PARAM_COLS
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        before = len(df)
        finite_mask = np.isfinite(df[numeric_cols].to_numpy(dtype=np.float64)).all(axis=1)
        df = df.loc[finite_mask].copy()
        dropped = before - len(df)
        if dropped > 0:
            print(f"[data] dropped {dropped} non-finite rows from {csv_path}")

        pol = df["pol"].astype(str).values
        uniq_pol = set(pd.Series(pol).unique().tolist())
        if not uniq_pol.issubset({"Ey", "Ez"}):
            print(f"[warn] unexpected pol values in {csv_path}: {sorted(list(uniq_pol))}")
        pol_bin = np.array([0.0 if p == "Ey" else 1.0 for p in pol], dtype=np.float32).reshape(-1, 1)

        self.coords = df[["x","y","z"]].to_numpy(dtype=np.float32)
        self.params = df[PARAM_COLS].to_numpy(dtype=np.float32)
        self.omega = df["omega"].to_numpy(dtype=np.float32).reshape(-1, 1)
        self.eps_local = df["eps_local"].to_numpy(dtype=np.float32).reshape(-1, 1)
        self.mu_local  = df["mu_local"].to_numpy(dtype=np.float32).reshape(-1, 1)

        self.is_near_interface = (df["is_near_interface"].astype(float).values > 0.5)
        self.targets = df[FIELD_COLS].to_numpy(dtype=np.float32)

        # params_full = PARAM_COLS + pol_bin
        self.params_full = np.concatenate([self.params, pol_bin], axis=1).astype(np.float32)

        if self.coords.shape[0] == 0:
            raise RuntimeError(f"Empty dataset after filtering: {csv_path}")

    def __len__(self) -> int:
        return self.coords.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "coords": torch.from_numpy(self.coords[idx]),
            "params": torch.from_numpy(self.params_full[idx]),
            "omega":  torch.from_numpy(self.omega[idx]),
            "eps":    torch.from_numpy(self.eps_local[idx]),
            "mu":     torch.from_numpy(self.mu_local[idx]),
            "near_if": torch.tensor(bool(self.is_near_interface[idx]), dtype=torch.bool),
            "y":      torch.from_numpy(self.targets[idx]),
        }


# =========================
# Normalization utilities
# =========================

@dataclass
class Standardizer:
    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        m = self.mean.to(device=x.device, dtype=x.dtype)
        s = self.std.to(device=x.device, dtype=x.dtype)
        return (x - m) / (s + 1e-12)


def fit_standardizer(loader: DataLoader, key: str, device: str) -> Standardizer:
    sum_x = None
    sum_x2 = None
    n = 0
    for batch in loader:
        x = batch[key].to(device, dtype=torch.float32).reshape(-1, batch[key].shape[-1])
        if sum_x is None:
            sum_x = x.sum(dim=0)
            sum_x2 = (x * x).sum(dim=0)
        else:
            sum_x += x.sum(dim=0)
            sum_x2 += (x * x).sum(dim=0)
        n += x.shape[0]

    mean = sum_x / max(1, n)
    var = (sum_x2 / max(1, n)) - mean * mean
    std = torch.sqrt(var.clamp_min(1e-6))
    return Standardizer(mean=mean, std=std)


def save_standardizers(path: str, coord_std: Standardizer, param_std: Standardizer) -> None:
    payload = {
        "coord_mean": coord_std.mean.detach().cpu().tolist(),
        "coord_std": coord_std.std.detach().cpu().tolist(),
        "param_mean": param_std.mean.detach().cpu().tolist(),
        "param_std": param_std.std.detach().cpu().tolist(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_standardizers(path: str, device: str) -> Tuple[Standardizer, Standardizer]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    coord = Standardizer(
        mean=torch.tensor(payload["coord_mean"], device=device, dtype=torch.float32),
        std=torch.tensor(payload["coord_std"], device=device, dtype=torch.float32),
    )
    param = Standardizer(
        mean=torch.tensor(payload["param_mean"], device=device, dtype=torch.float32),
        std=torch.tensor(payload["param_std"], device=device, dtype=torch.float32),
    )
    return coord, param


def validate_standardizers(coord_std: Standardizer, param_std: Standardizer, train_ds: FieldsEnrichedDataset) -> None:
    if int(coord_std.mean.numel()) != 3:
        raise RuntimeError(
            f"Standardizers mismatch: coord_std must be length 3 (x,y,z), got {int(coord_std.mean.numel())}"
        )
    expected_param_dim = int(train_ds.params_full.shape[1])
    got_param_dim = int(param_std.mean.numel())
    if got_param_dim != expected_param_dim:
        raise RuntimeError(
            "Standardizers mismatch: INIT_FROM_STDS param_dim does not match dataset params_dim.\n"
            f"  std param_dim   = {got_param_dim}\n"
            f"  data params_dim = {expected_param_dim}"
        )


# =========================
# Fourier features
# =========================

class FourierFeatures(nn.Module):
    def __init__(self, in_dim: int, num_freq: int, scale: float, seed: int = 0):
        super().__init__()
        g = torch.Generator()
        g.manual_seed(seed)
        B = torch.randn(num_freq, in_dim, generator=g) * scale
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * math.pi * (x @ self.B.t())
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


# =========================
# Model
# =========================

def make_mlp(in_dim: int, out_dim: int, hidden: int, depth: int, activation: str) -> nn.Module:
    if activation.lower() == "tanh":
        act = nn.Tanh()
    elif activation.lower() in ("silu", "swish"):
        act = nn.SiLU()
    elif activation.lower() == "gelu":
        act = nn.GELU()
    else:
        raise ValueError(f"Unknown activation: {activation}")

    layers = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        layers.append(act)
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class MaxwellPINN(nn.Module):
    def __init__(self, coord_std: Standardizer, param_std: Standardizer):
        super().__init__()
        self.coord_std = coord_std
        self.param_std = param_std
        self.ff = FourierFeatures(in_dim=3, num_freq=FF_NUM_FREQ, scale=FF_SCALE, seed=SEED)

        ff_dim = 2 * FF_NUM_FREQ
        in_dim = ff_dim + 3 + int(param_std.mean.numel())
        self.net = make_mlp(in_dim, out_dim=12, hidden=HIDDEN, depth=DEPTH, activation=ACTIVATION)

    def forward(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> torch.Tensor:
        coords_n = self.coord_std.normalize(coords_phys)
        params_n = self.param_std.normalize(params_raw)
        ff = self.ff(coords_n)
        x = torch.cat([ff, coords_n, params_n], dim=-1)
        return self.net(x)


# =========================
# Geometry helpers
# params_full layout:
# 0 eps_d, 1 mu_m, 2 r_d, 3 r_m, 4..6 c_d, 7..9 c_m, 10 f0, 11 eps_local, 12 mu_local, 13 pol_bin
# =========================

def _unpack_geom_np(params_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eps_d = params_np[:, 0:1]
    mu_m  = params_np[:, 1:2]
    r_d   = params_np[:, 2:3]
    r_m   = params_np[:, 3:4]
    c_d   = params_np[:, 4:7]
    c_m   = params_np[:, 7:10]
    return eps_d, mu_m, r_d, r_m, c_d, c_m


def _signed_distances_np(coords_np: np.ndarray, params_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    _, _, r_d, r_m, c_d, c_m = _unpack_geom_np(params_np)
    d_d = np.linalg.norm(coords_np - c_d, axis=1, keepdims=True) - r_d
    d_m = np.linalg.norm(coords_np - c_m, axis=1, keepdims=True) - r_m
    return d_d, d_m


def compute_masks_np(
    coords_np: np.ndarray,
    params_np: np.ndarray,
    near_if_np: np.ndarray,
    coord_min_np: np.ndarray,
    coord_max_np: np.ndarray,
) -> Dict[str, np.ndarray]:
    if EXCLUDE_BOUNDARY_FROM_PHYS:
        b = BOUNDARY_BAND
        boundary = (
            (coords_np[:,0] > coord_min_np[0] + b) & (coords_np[:,0] < coord_max_np[0] - b) &
            (coords_np[:,1] > coord_min_np[1] + b) & (coords_np[:,1] < coord_max_np[1] - b) &
            (coords_np[:,2] > coord_min_np[2] + b) & (coords_np[:,2] < coord_max_np[2] - b)
        )
    else:
        boundary = np.ones((coords_np.shape[0],), dtype=bool)

    sd_d, sd_m = _signed_distances_np(coords_np, params_np)
    if_band = (np.abs(sd_d) < IF_BAND) | (np.abs(sd_m) < IF_BAND)
    if_band = if_band.squeeze(1)

    bc_band = (np.abs(sd_d) < BC_SURFACE_BAND) | (np.abs(sd_m) < BC_SURFACE_BAND)
    bc_band = bc_band.squeeze(1)

    bulk_mask = boundary & (~if_band)
    bc_mask   = boundary & bc_band
    if_mask   = boundary & if_band

    return {
        "boundary": boundary,
        "bulk_mask": bulk_mask,
        "bc_mask": bc_mask,
        "if_mask": if_mask,
    }


def eps_mu_from_geometry(coords: torch.Tensor, params: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    eps_d = params[:, 0:1]
    mu_m  = params[:, 1:2]
    r_d   = params[:, 2:3]
    r_m   = params[:, 3:4]
    c_d   = params[:, 4:7]
    c_m   = params[:, 7:10]

    dist_d = torch.linalg.norm(coords - c_d, dim=1, keepdim=True) - r_d
    dist_m = torch.linalg.norm(coords - c_m, dim=1, keepdim=True) - r_m

    inside_d = (dist_d <= 0.0)
    inside_m = (dist_m <= 0.0)

    eps = torch.ones_like(eps_d)
    mu  = torch.ones_like(mu_m)
    eps = torch.where(inside_d, eps_d, eps)
    mu  = torch.where(inside_m, mu_m, mu)
    return eps, mu


def inject_local_eps_mu(params: torch.Tensor, eps: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """
    Return a copy of params with eps_local/mu_local overwritten.
    This is the key fix for discontinuity-aware inputs on sampled points.
    """
    p = params.clone()
    p[:, IDX_EPS_LOCAL:IDX_EPS_LOCAL+1] = eps
    p[:, IDX_MU_LOCAL:IDX_MU_LOCAL+1] = mu
    return p


def sphere_signed_distance(coords: torch.Tensor, center: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(coords - center, dim=1, keepdim=True) - radius


def _safe_normal(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    nrm = torch.linalg.norm(v, dim=1, keepdim=True).clamp_min(eps)
    return v / nrm


def sample_surface_points(
    params: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
    boundary_band: float,
    max_tries: int = 50,
) -> torch.Tensor:
    device = params.device
    N = params.shape[0]

    r_d = params[:, 2:3]
    r_m = params[:, 3:4]
    c_d = params[:, 4:7]
    c_m = params[:, 7:10]

    coords_out = torch.empty((N, 3), device=device, dtype=DTYPE)

    choose_d = (torch.rand((N, 1), device=device) < 0.5)
    center = torch.where(choose_d, c_d, c_m)
    radius = torch.where(choose_d, r_d, r_m)

    def in_bounds(x: torch.Tensor) -> torch.Tensor:
        return (
            (x[:,0] > coord_min[0] + boundary_band) & (x[:,0] < coord_max[0] - boundary_band) &
            (x[:,1] > coord_min[1] + boundary_band) & (x[:,1] < coord_max[1] - boundary_band) &
            (x[:,2] > coord_min[2] + boundary_band) & (x[:,2] < coord_max[2] - boundary_band)
        )

    remaining = torch.ones((N,), device=device, dtype=torch.bool)
    tries = 0
    while remaining.any() and tries < max_tries:
        idx = torch.nonzero(remaining, as_tuple=False).squeeze(1)
        k = idx.numel()
        v = torch.randn((k, 3), device=device, dtype=DTYPE)
        n = _safe_normal(v)
        x = center[idx] + radius[idx] * n
        ok = in_bounds(x)
        coords_out[idx[ok]] = x[ok]
        remaining[idx[ok]] = False
        tries += 1

    if remaining.any():
        idx = torch.nonzero(remaining, as_tuple=False).squeeze(1)
        x = center[idx]
        low = coord_min + boundary_band
        high = coord_max - boundary_band
        coords_out[idx] = torch.max(torch.min(x, high), low)

    return coords_out


def sample_if_band_points(
    params: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
    boundary_band: float,
    if_band: float,
    min_abs_offset: float,
    max_tries: int = 50,
) -> torch.Tensor:
    device = params.device
    N = params.shape[0]

    r_d = params[:, 2:3]
    r_m = params[:, 3:4]
    c_d = params[:, 4:7]
    c_m = params[:, 7:10]

    coords_out = torch.empty((N, 3), device=device, dtype=DTYPE)

    choose_d = (torch.rand((N, 1), device=device) < 0.5)
    center = torch.where(choose_d, c_d, c_m)
    radius = torch.where(choose_d, r_d, r_m)

    def in_bounds(x: torch.Tensor) -> torch.Tensor:
        return (
            (x[:,0] > coord_min[0] + boundary_band) & (x[:,0] < coord_max[0] - boundary_band) &
            (x[:,1] > coord_min[1] + boundary_band) & (x[:,1] < coord_max[1] - boundary_band) &
            (x[:,2] > coord_min[2] + boundary_band) & (x[:,2] < coord_max[2] - boundary_band)
        )

    remaining = torch.ones((N,), device=device, dtype=torch.bool)
    tries = 0
    while remaining.any() and tries < max_tries:
        idx = torch.nonzero(remaining, as_tuple=False).squeeze(1)
        k = idx.numel()

        v = torch.randn((k, 3), device=device, dtype=DTYPE)
        n = _safe_normal(v)

        mag = min_abs_offset + (if_band - min_abs_offset) * torch.rand((k, 1), device=device, dtype=DTYPE)
        sign = torch.where(torch.rand((k, 1), device=device) < 0.5, -1.0, +1.0).to(DTYPE)
        offset = sign * mag

        x = center[idx] + (radius[idx] + offset) * n
        ok = in_bounds(x)

        coords_out[idx[ok]] = x[ok]
        remaining[idx[ok]] = False
        tries += 1

    if remaining.any():
        idx = torch.nonzero(remaining, as_tuple=False).squeeze(1)
        x = center[idx]
        low = coord_min + boundary_band
        high = coord_max - boundary_band
        coords_out[idx] = torch.max(torch.min(x, high), low)

    return coords_out


def sample_two_sided_if_pde_points(
    params: torch.Tensor,
    omega: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
    boundary_band: float,
    min_off: float,
    max_off: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Returns concatenated two-sided points near interface:
      coords_cat: [2M, 3]  (inside + outside)
      params_cat: [2M, P]  (eps_local/mu_local injected per point)
      omega_cat : [2M, 1]
      eps_cat  : [2M, 1]
      mu_cat   : [2M, 1]
      used     : M (number of base surface points kept)
    """
    device = params.device

    # 1) start from true surface points (exactly on sphere surfaces)
    x_if = sample_surface_points(params, coord_min, coord_max, boundary_band=boundary_band)

    # 2) choose nearest sphere for normals
    r_d = params[:, 2:3]; r_m = params[:, 3:4]
    c_d = params[:, 4:7]; c_m = params[:, 7:10]

    sd_d = sphere_signed_distance(x_if, c_d, r_d)
    sd_m = sphere_signed_distance(x_if, c_m, r_m)
    use_d = (sd_d.abs() <= sd_m.abs())
    center = torch.where(use_d, c_d, c_m)

    n = _safe_normal(x_if - center)

    # 3) sample δ and create two-sided points
    delta = min_off + (max_off - min_off) * torch.rand((x_if.shape[0], 1), device=device, dtype=DTYPE)
    x_in  = x_if - delta * n
    x_out = x_if + delta * n

    def in_bounds(x: torch.Tensor) -> torch.Tensor:
        return (
            (x[:,0] > coord_min[0] + boundary_band) & (x[:,0] < coord_max[0] - boundary_band) &
            (x[:,1] > coord_min[1] + boundary_band) & (x[:,1] < coord_max[1] - boundary_band) &
            (x[:,2] > coord_min[2] + boundary_band) & (x[:,2] < coord_max[2] - boundary_band)
        )

    ok = in_bounds(x_in) & in_bounds(x_out)
    if not ok.any():
        empty = torch.empty((0,3), device=device, dtype=DTYPE)
        empty_p = torch.empty((0, params.shape[1]), device=device, dtype=DTYPE)
        empty_w = torch.empty((0,1), device=device, dtype=DTYPE)
        return empty, empty_p, empty_w, empty_w, empty_w, 0

    x_in  = x_in[ok]
    x_out = x_out[ok]
    p_ok  = params[ok]
    w_ok  = omega[ok]

    # 4) compute local eps/mu per side and inject into params
    eps_in,  mu_in  = eps_mu_from_geometry(x_in,  p_ok)
    eps_out, mu_out = eps_mu_from_geometry(x_out, p_ok)

    p_in  = inject_local_eps_mu(p_ok, eps_in,  mu_in)
    p_out = inject_local_eps_mu(p_ok, eps_out, mu_out)

    coords_cat = torch.cat([x_in, x_out], dim=0)
    params_cat = torch.cat([p_in, p_out], dim=0)
    omega_cat  = torch.cat([w_ok, w_ok], dim=0)
    eps_cat    = torch.cat([eps_in, eps_out], dim=0)
    mu_cat     = torch.cat([mu_in, mu_out], dim=0)

    return coords_cat, params_cat, omega_cat, eps_cat, mu_cat, int(p_ok.shape[0])


# =========================
# Maxwell residuals (BULK / homogeneous-side PDE)
# =========================

def grad_scalar(u: torch.Tensor, coords: torch.Tensor, create_graph: bool) -> torch.Tensor:
    return torch.autograd.grad(
        u, coords,
        grad_outputs=torch.ones_like(u),
        create_graph=create_graph,
        retain_graph=True,
        only_inputs=True
    )[0]


def split_fields(y12: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Ex_re, Ex_im = y12[:,0], y12[:,1]
    Ey_re, Ey_im = y12[:,2], y12[:,3]
    Ez_re, Ez_im = y12[:,4], y12[:,5]
    Hx_re, Hx_im = y12[:,6], y12[:,7]
    Hy_re, Hy_im = y12[:,8], y12[:,9]
    Hz_re, Hz_im = y12[:,10], y12[:,11]

    E_re = torch.stack([Ex_re, Ey_re, Ez_re], dim=-1)
    E_im = torch.stack([Ex_im, Ey_im, Ez_im], dim=-1)
    H_re = torch.stack([Hx_re, Hy_re, Hz_re], dim=-1)
    H_im = torch.stack([Hx_im, Hy_im, Hz_im], dim=-1)
    return E_re, E_im, H_re, H_im


def curl_of_vector(Vre: torch.Tensor, Vim: torch.Tensor, coords: torch.Tensor, create_graph: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    Vx_re, Vy_re, Vz_re = Vre[:,0], Vre[:,1], Vre[:,2]
    Vx_im, Vy_im, Vz_im = Vim[:,0], Vim[:,1], Vim[:,2]

    gVx_re = grad_scalar(Vx_re, coords, create_graph=create_graph)
    gVy_re = grad_scalar(Vy_re, coords, create_graph=create_graph)
    gVz_re = grad_scalar(Vz_re, coords, create_graph=create_graph)

    gVx_im = grad_scalar(Vx_im, coords, create_graph=create_graph)
    gVy_im = grad_scalar(Vy_im, coords, create_graph=create_graph)
    gVz_im = grad_scalar(Vz_im, coords, create_graph=create_graph)

    dVx_dx_re, dVx_dy_re, dVx_dz_re = gVx_re[:,0], gVx_re[:,1], gVx_re[:,2]
    dVy_dx_re, dVy_dy_re, dVy_dz_re = gVy_re[:,0], gVy_re[:,1], gVy_re[:,2]
    dVz_dx_re, dVz_dy_re, dVz_dz_re = gVz_re[:,0], gVz_re[:,1], gVz_re[:,2]

    dVx_dx_im, dVx_dy_im, dVx_dz_im = gVx_im[:,0], gVx_im[:,1], gVx_im[:,2]
    dVy_dx_im, dVy_dy_im, dVy_dz_im = gVy_im[:,0], gVy_im[:,1], gVy_im[:,2]
    dVz_dx_im, dVz_dy_im, dVz_dz_im = gVz_im[:,0], gVz_im[:,1], gVz_im[:,2]

    curl_re_x = dVz_dy_re - dVy_dz_re
    curl_im_x = dVz_dy_im - dVy_dz_im

    curl_re_y = dVx_dz_re - dVz_dx_re
    curl_im_y = dVx_dz_im - dVz_dx_im

    curl_re_z = dVy_dx_re - dVx_dy_re
    curl_im_z = dVy_dx_im - dVx_dy_im

    curl_re = torch.stack([curl_re_x, curl_re_y, curl_re_z], dim=-1)
    curl_im = torch.stack([curl_im_x, curl_im_y, curl_im_z], dim=-1)
    return curl_re, curl_im


def div_of_vector(Vre: torch.Tensor, Vim: torch.Tensor, coords: torch.Tensor, create_graph: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    Vx_re, Vy_re, Vz_re = Vre[:,0], Vre[:,1], Vre[:,2]
    Vx_im, Vy_im, Vz_im = Vim[:,0], Vim[:,1], Vim[:,2]

    gVx_re = grad_scalar(Vx_re, coords, create_graph=create_graph)
    gVy_re = grad_scalar(Vy_re, coords, create_graph=create_graph)
    gVz_re = grad_scalar(Vz_re, coords, create_graph=create_graph)

    gVx_im = grad_scalar(Vx_im, coords, create_graph=create_graph)
    gVy_im = grad_scalar(Vy_im, coords, create_graph=create_graph)
    gVz_im = grad_scalar(Vz_im, coords, create_graph=create_graph)

    div_re = gVx_re[:,0] + gVy_re[:,1] + gVz_re[:,2]
    div_im = gVx_im[:,0] + gVy_im[:,1] + gVz_im[:,2]
    return div_re, div_im


def mul_i(re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return (-im, re)


def complex_vec_norm(vre: torch.Tensor, vim: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((vre * vre + vim * vim).sum(dim=-1, keepdim=True) + 1e-12)


def maxwell_residuals_bulk(
    E_re: torch.Tensor, E_im: torch.Tensor,
    H_re: torch.Tensor, H_im: torch.Tensor,
    coords: torch.Tensor,
    omega: torch.Tensor,
    eps: torch.Tensor,
    mu: torch.Tensor,
    s: int,
    create_graph: bool
) -> torch.Tensor:
    curlE_re, curlE_im = curl_of_vector(E_re, E_im, coords, create_graph=create_graph)
    curlH_re, curlH_im = curl_of_vector(H_re, H_im, coords, create_graph=create_graph)

    iH_re, iH_im = mul_i(H_re, H_im)
    rhs1_re = s * omega * mu * iH_re
    rhs1_im = s * omega * mu * iH_im
    r1_re = curlE_re - rhs1_re
    r1_im = curlE_im - rhs1_im

    iE_re, iE_im = mul_i(E_re, E_im)
    rhs2_re = s * omega * eps * iE_re
    rhs2_im = s * omega * eps * iE_im
    r2_re = curlH_re + rhs2_re
    r2_im = curlH_im + rhs2_im

    divE_re, divE_im = div_of_vector(E_re, E_im, coords, create_graph=create_graph)
    divH_re, divH_im = div_of_vector(H_re, H_im, coords, create_graph=create_graph)

    divD_re = eps.squeeze(-1) * divE_re
    divD_im = eps.squeeze(-1) * divE_im
    divB_re = mu.squeeze(-1) * divH_re
    divB_im = mu.squeeze(-1) * divH_im

    if NORMALIZE_PHYS_RESIDUALS:
        den1 = complex_vec_norm(curlE_re, curlE_im) + complex_vec_norm(rhs1_re, rhs1_im) + PHYS_NORM_EPS
        den2 = complex_vec_norm(curlH_re, curlH_im) + complex_vec_norm(rhs2_re, rhs2_im) + PHYS_NORM_EPS
        r1_re = r1_re / den1
        r1_im = r1_im / den1
        r2_re = r2_re / den2
        r2_im = r2_im / den2

        E_mag = complex_vec_norm(E_re, E_im).squeeze(-1)
        H_mag = complex_vec_norm(H_re, H_im).squeeze(-1)
        den3 = (eps.squeeze(-1).abs() * E_mag + 1.0) + PHYS_NORM_EPS
        den4 = (mu.squeeze(-1).abs() * H_mag + 1.0) + PHYS_NORM_EPS
        divD_re = divD_re / den3
        divD_im = divD_im / den3
        divB_re = divB_re / den4
        divB_im = divB_im / den4

    res = torch.cat(
        [
            r1_re, r1_im,
            r2_re, r2_im,
            divD_re.unsqueeze(-1), divD_im.unsqueeze(-1),
            divB_re.unsqueeze(-1), divB_im.unsqueeze(-1),
        ],
        dim=-1
    )
    return res


# =========================
# Interface jump/BC residuals (paired points across nearest surface)
# =========================

def project_tangent(v: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    dot = (v * n).sum(dim=1, keepdim=True)
    return v - n * dot


def interface_bc_residuals(model: nn.Module, *args) -> Tuple[torch.Tensor, int]:
    if len(args) == 4:
        cfg = None
        coords_if, params, coord_min, coord_max = args
    elif len(args) == 5:
        cfg, coords_if, params, coord_min, coord_max = args
    else:
        raise TypeError(
            f"interface_bc_residuals expected 4 or 5 args after model, got {len(args)}"
        )
    """
    Differentiable BC residuals.

    Enforces:
      - Tangential E continuity
      - Tangential H continuity
      - Normal D = εE continuity
      - Normal B = μH continuity

    Assumes: no free surface charge (ρ_s=0) and no free surface current (K_s=0).

    KEY FIX retained: x_in and x_out are evaluated with DIFFERENT eps_local/mu_local inputs
                      (computed from geometry at each point), so the network can represent
                      jumps without smearing.
    """
    device = coords_if.device

    r_d   = params[:, 2:3]
    r_m   = params[:, 3:4]
    c_d   = params[:, 4:7]
    c_m   = params[:, 7:10]

    sd_d = sphere_signed_distance(coords_if, c_d, r_d)
    sd_m = sphere_signed_distance(coords_if, c_m, r_m)

    use_d = (sd_d.abs() <= sd_m.abs())
    center = torch.where(use_d, c_d, c_m)
    sd     = torch.where(use_d, sd_d, sd_m)

    n = _safe_normal(coords_if - center)
    delta = (sd.abs() + BC_DELTA_PAD).clamp(min=BC_DELTA_MIN, max=BC_DELTA_MAX)

    x_in  = coords_if - delta * n
    x_out = coords_if + delta * n

    def in_bounds(x: torch.Tensor) -> torch.Tensor:
        return (
            (x[:,0] > coord_min[0] + BOUNDARY_BAND) & (x[:,0] < coord_max[0] - BOUNDARY_BAND) &
            (x[:,1] > coord_min[1] + BOUNDARY_BAND) & (x[:,1] < coord_max[1] - BOUNDARY_BAND) &
            (x[:,2] > coord_min[2] + BOUNDARY_BAND) & (x[:,2] < coord_max[2] - BOUNDARY_BAND)
        )

    ok = in_bounds(x_in) & in_bounds(x_out)
    if not ok.any():
        return torch.empty((0,1), device=device, dtype=DTYPE), 0

    x_in  = x_in[ok]
    x_out = x_out[ok]
    n_ok  = n[ok]
    p_ok  = params[ok]

    eps_in, mu_in   = eps_mu_from_geometry(x_in,  p_ok)
    eps_out, mu_out = eps_mu_from_geometry(x_out, p_ok)

    p_in  = inject_local_eps_mu(p_ok, eps_in,  mu_in)
    p_out = inject_local_eps_mu(p_ok, eps_out, mu_out)

    y_in  = model(x_in,  p_in)
    y_out = model(x_out, p_out)

    E_in_re, E_in_im, H_in_re, H_in_im = split_fields(y_in)
    E_out_re, E_out_im, H_out_re, H_out_im = split_fields(y_out)

    dE_re = E_out_re - E_in_re
    dE_im = E_out_im - E_in_im
    dH_re = H_out_re - H_in_re
    dH_im = H_out_im - H_in_im

    # Tangential continuity
    tE_re = project_tangent(dE_re, n_ok)
    tE_im = project_tangent(dE_im, n_ok)
    tH_re = project_tangent(dH_re, n_ok)
    tH_im = project_tangent(dH_im, n_ok)

    # Normal D/B continuity
    D_out_re = eps_out * E_out_re
    D_out_im = eps_out * E_out_im
    D_in_re  = eps_in  * E_in_re
    D_in_im  = eps_in  * E_in_im

    B_out_re = mu_out * H_out_re
    B_out_im = mu_out * H_out_im
    B_in_re  = mu_in  * H_in_re
    B_in_im  = mu_in  * H_in_im

    nD_re = ((D_out_re - D_in_re) * n_ok).sum(dim=1, keepdim=True)
    nD_im = ((D_out_im - D_in_im) * n_ok).sum(dim=1, keepdim=True)
    nB_re = ((B_out_re - B_in_re) * n_ok).sum(dim=1, keepdim=True)
    nB_im = ((B_out_im - B_in_im) * n_ok).sum(dim=1, keepdim=True)

    eps0 = BC_DEN_EPS
    floor = BC_DEN_FLOOR


    Eout_t_re = project_tangent(E_out_re, n_ok)
    Eout_t_im = project_tangent(E_out_im, n_ok)
    Ein_t_re  = project_tangent(E_in_re,  n_ok)
    Ein_t_im  = project_tangent(E_in_im,  n_ok)

    Hout_t_re = project_tangent(H_out_re, n_ok)
    Hout_t_im = project_tangent(H_out_im, n_ok)
    Hin_t_re  = project_tangent(H_in_re,  n_ok)
    Hin_t_im  = project_tangent(H_in_im,  n_ok)

    dEt2 = (tE_re**2 + tE_im**2).sum(dim=1, keepdim=True)
    dHt2 = (tH_re**2 + tH_im**2).sum(dim=1, keepdim=True)

    Et_den = (Eout_t_re**2 + Eout_t_im**2 + Ein_t_re**2 + Ein_t_im**2).sum(dim=1, keepdim=True) + eps0
    Ht_den = (Hout_t_re**2 + Hout_t_im**2 + Hin_t_re**2 + Hin_t_im**2).sum(dim=1, keepdim=True) + eps0

    def _get_w(name: str, default: float) -> float:
        if cfg is not None and hasattr(cfg, name):
            return float(getattr(cfg, name))
        return float(globals().get(name, default))

    w_jump_fallback = _get_w("w_jump", 1.0)

    w_tE = _get_w("w_tE", w_jump_fallback)
    w_tH = _get_w("w_tH", w_jump_fallback)
    w_nD = _get_w("w_nD", w_jump_fallback)
    w_nB = _get_w("w_nB", w_jump_fallback)

    rel_tE = w_tE * (dEt2 / Et_den)
    rel_tH = w_tH * (dHt2 / Ht_den)


    nD2 = (nD_re**2 + nD_im**2)
    nB2 = (nB_re**2 + nB_im**2)

    nD_out_re = (D_out_re * n_ok).sum(dim=1, keepdim=True)
    nD_out_im = (D_out_im * n_ok).sum(dim=1, keepdim=True)
    nD_in_re  = (D_in_re  * n_ok).sum(dim=1, keepdim=True)
    nD_in_im  = (D_in_im  * n_ok).sum(dim=1, keepdim=True)
    Dn_den = (nD_out_re**2 + nD_out_im**2 + nD_in_re**2 + nD_in_im**2) + eps0

    nB_out_re = (B_out_re * n_ok).sum(dim=1, keepdim=True)
    nB_out_im = (B_out_im * n_ok).sum(dim=1, keepdim=True)
    nB_in_re  = (B_in_re  * n_ok).sum(dim=1, keepdim=True)
    nB_in_im  = (B_in_im  * n_ok).sum(dim=1, keepdim=True)
    Bn_den = (nB_out_re**2 + nB_out_im**2 + nB_in_re**2 + nB_in_im**2) + eps0

    rel_nD = w_nD * (nD2 / Dn_den)
    rel_nB = w_nB * (nB2 / Bn_den)

    per = BC_W_TANG * (rel_tE + rel_tH) + BC_W_NORM * (rel_nD + rel_nB)
    return per, int(per.shape[0])


def interface_bc_loss(
    model: nn.Module,
    coords_if: torch.Tensor,
    params: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
) -> torch.Tensor:
    per, n = interface_bc_residuals(model, coords_if, params, coord_min, coord_max)
    if n <= 0:
        return torch.tensor(0.0, device=coords_if.device, dtype=DTYPE)
    return per.mean()


# =========================
# Training utilities
# =========================

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


@torch.no_grad()
def evaluate_rmse(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    mse = 0.0
    n = 0
    for batch in loader:
        coords = batch["coords"].to(DEVICE, dtype=DTYPE)
        params = batch["params"].to(DEVICE, dtype=DTYPE)
        y = batch["y"].to(DEVICE, dtype=DTYPE)
        pred = model(coords, params)
        mse += torch.mean((pred - y) ** 2).item() * coords.shape[0]
        n += coords.shape[0]
    mse /= max(1, n)
    return math.sqrt(mse)


def ramp_weight(epoch: int, warmup_epochs_eff: int, max_w: float, ramp_epochs: int) -> float:
    if epoch < warmup_epochs_eff:
        return 0.0
    t = epoch - warmup_epochs_eff
    frac = min(1.0, float(t + 1) / max(1, ramp_epochs))
    return float(max_w * frac)


def target_phys_data_ratio(epoch: int, warmup_epochs_eff: int, warm_start: bool) -> float:
    if not ENABLE_TARGET_RATIO_RAMP:
        return float(TARGET_RATIO_START_WARMSTART if warm_start else TARGET_RATIO_START)

    start = TARGET_RATIO_START_WARMSTART if warm_start else TARGET_RATIO_START
    end   = TARGET_RATIO_END_WARMSTART if warm_start else TARGET_RATIO_END
    rampE = TARGET_RATIO_RAMP_EPOCHS_WARMSTART if warm_start else TARGET_RATIO_RAMP_EPOCHS

    if epoch <= warmup_epochs_eff:
        return float(start)

    t = (epoch - warmup_epochs_eff) / max(1, rampE)
    t = float(np.clip(t, 0.0, 1.0))
    return float(start + t * (end - start))


def div_weight_schedule(epoch: int, warmup_epochs_eff: int) -> float:
    if epoch <= warmup_epochs_eff:
        return float(DIV_WEIGHT_START)
    t = (epoch - warmup_epochs_eff) / max(1, DIV_RAMP_EPOCHS)
    t = float(np.clip(t, 0.0, 1.0))
    return float(DIV_WEIGHT_START + t * (DIV_WEIGHT_END - DIV_WEIGHT_START))


def set_optimizer_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = float(lr)


def warmstart_lr_schedule(epoch: int) -> float:
    # Stage 1: LR kick
    if epoch < WARMSTART_LR_BOOST_EPOCHS:
        return float(WARMSTART_LR_BOOST)

    # Stage 2: drop back to conservative warm-start LR and optionally cosine-decay
    e = epoch - WARMSTART_LR_BOOST_EPOCHS
    base = LR_WARMSTART

    if (not ENABLE_WARMSTART_LR_DECAY) or (e < LR_DECAY_START):
        return float(base)

    denom = max(1, (EPOCHS - 1) - LR_DECAY_START)
    t = (e - LR_DECAY_START) / denom
    t = float(np.clip(t, 0.0, 1.0))
    lr = LR_MIN + 0.5 * (base - LR_MIN) * (1.0 + math.cos(math.pi * t))
    return float(lr)


def safe_torch_load(path: str, map_location: str, weights_only: bool) -> Dict:
    """
    Uses weights_only=True when available (quieting security warnings),
    falls back if torch doesn't support the kwarg.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_ckpt_into_model(model: nn.Module, ckpt_path: str, weights_only: bool) -> Tuple[bool, Dict[str, int], Dict]:
    ckpt = safe_torch_load(ckpt_path, map_location=DEVICE, weights_only=weights_only)
    if "model" not in ckpt:
        raise RuntimeError(f"Checkpoint missing 'model' key: {ckpt_path}")

    sd = ckpt["model"]
    try:
        model.load_state_dict(sd, strict=True)
        return True, {"loaded": len(sd), "skipped": 0}, ckpt
    except RuntimeError as e:
        if not ALLOW_PARTIAL_WARMSTART:
            raise RuntimeError(
                f"Checkpoint: {ckpt_path}\n"
                f"Original error: {str(e).splitlines()[0]}"
            ) from e

        model_sd = model.state_dict()
        filtered = {}
        skipped = 0
        for k, v in sd.items():
            if (k in model_sd) and (tuple(model_sd[k].shape) == tuple(v.shape)):
                filtered[k] = v
            else:
                skipped += 1
        model.load_state_dict(filtered, strict=False)
        print("[init] strict warm-start failed -> applied PARTIAL warm-start (only matching tensors).")
        print(f"[init] loaded={len(filtered)} skipped={skipped}")
        print(f"[init] first error line: {str(e).splitlines()[0]}")
        return False, {"loaded": len(filtered), "skipped": skipped}, ckpt


def _sample_indices_fixed(idx_all: torch.Tensor, n: int) -> torch.Tensor:
    if idx_all.numel() <= 0 or n <= 0:
        return torch.empty((0,), device=idx_all.device, dtype=torch.long)
    if idx_all.numel() >= n:
        rp = torch.randperm(idx_all.numel(), device=idx_all.device)[:n]
        return idx_all[rp]
    r = torch.randint(low=0, high=idx_all.numel(), size=(n,), device=idx_all.device)
    return idx_all[r]


@torch.no_grad()
def _eval_phys_on_indices(
    model: nn.Module,
    coords_all: torch.Tensor,
    params_all: torch.Tensor,
    omega_all: torch.Tensor,
    eps_all: torch.Tensor,
    mu_all: torch.Tensor,
    idx: torch.Tensor,
    div_weight_eval: float,
    chunk: int = 1024,
) -> Dict[str, float]:
    model.eval()
    if idx.numel() == 0:
        return {"phys_total": 0.0, "phys_curl": 0.0, "phys_div": 0.0, "count": 0.0}

    total_curl = 0.0
    total_div = 0.0
    count = 0

    for i in range(0, idx.numel(), chunk):
        j = idx[i:i+chunk]
        coords = coords_all[j].clone().detach().requires_grad_(True)
        params = params_all[j]
        omega  = omega_all[j]
        eps    = eps_all[j]
        mu     = mu_all[j]

        with torch.enable_grad():
            pred = model(coords, params)
            E_re, E_im, H_re, H_im = split_fields(pred)
            res = maxwell_residuals_bulk(
                E_re, E_im, H_re, H_im,
                coords, omega, eps, mu,
                s=PHASOR_S,
                create_graph=False
            )

        curl_res = res[:, :12]
        div_res  = res[:, 12:]

        curl_per = (curl_res ** 2).mean(dim=1)
        div_per  = (div_res ** 2).mean(dim=1)

        total_curl += float(curl_per.sum().item())
        total_div  += float(div_per.sum().item())
        count += int(curl_per.numel())

    phys_curl = total_curl / max(1, count)
    phys_div_raw  = total_div  / max(1, count)
    phys_total = CURL_WEIGHT * phys_curl + float(div_weight_eval) * phys_div_raw
    phys_div_report = phys_div_raw if div_weight_eval > 0.0 else 0.0
    return {"phys_total": phys_total, "phys_curl": phys_curl, "phys_div": phys_div_report, "count": float(count)}


@torch.no_grad()
def _eval_phys_on_points(
    model: nn.Module,
    coords: torch.Tensor,
    params: torch.Tensor,
    omega: torch.Tensor,
    div_weight_eval: float,
    chunk: int = 1024,
) -> Dict[str, float]:
    """
    Physics evaluation on explicitly provided points.
    eps/mu are computed from geometry at these coords.
    eps_local/mu_local inside params are overwritten for these coords
    (important when coords are generated, not from the dataset).
    """
    model.eval()
    if coords.numel() == 0:
        return {"phys_total": 0.0, "phys_curl": 0.0, "phys_div": 0.0, "count": 0.0}

    total_curl = 0.0
    total_div = 0.0
    count = 0

    N = coords.shape[0]
    for i in range(0, N, chunk):
        c = coords[i:i+chunk].clone().detach().requires_grad_(True)
        p = params[i:i+chunk]
        w = omega[i:i+chunk]

        eps, mu = eps_mu_from_geometry(c, p)
        p_loc = inject_local_eps_mu(p, eps, mu)

        with torch.enable_grad():
            pred = model(c, p_loc)
            E_re, E_im, H_re, H_im = split_fields(pred)
            res = maxwell_residuals_bulk(
                E_re, E_im, H_re, H_im,
                c, w, eps, mu,
                s=PHASOR_S,
                create_graph=False
            )

        curl_res = res[:, :12]
        div_res  = res[:, 12:]

        curl_per = (curl_res ** 2).mean(dim=1)
        div_per  = (div_res ** 2).mean(dim=1)

        total_curl += float(curl_per.sum().item())
        total_div  += float(div_per.sum().item())
        count += int(curl_per.numel())

    phys_curl = total_curl / max(1, count)
    phys_div_raw  = total_div  / max(1, count)
    phys_total = CURL_WEIGHT * phys_curl + float(div_weight_eval) * phys_div_raw
    phys_div_report = phys_div_raw if div_weight_eval > 0.0 else 0.0
    return {"phys_total": phys_total, "phys_curl": phys_curl, "phys_div": phys_div_report, "count": float(count)}


@torch.no_grad()
def _eval_bc_on_points(
    model: nn.Module,
    coords: torch.Tensor,
    params: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
    chunk: int = 2048,
) -> Dict[str, float]:
    model.eval()
    if coords.numel() == 0:
        return {"bc": 0.0, "count": 0.0}

    total = 0.0
    used = 0
    N = coords.shape[0]

    for i in range(0, N, chunk):
        c = coords[i:i+chunk]
        p = params[i:i+chunk]
        per, n = interface_bc_residuals(model, c, p, coord_min, coord_max)
        if n > 0:
            total += float(per.sum().item())
            used += int(n)

    bc = total / max(1, used)
    return {"bc": bc, "count": float(used)}


# =========================
# Main
# =========================

def main() -> None:
    seed_everything(SEED)
    ensure_dir(OUT_DIR)

    global INIT_FROM_CKPT, INIT_FROM_STDS
    INIT_FROM_CKPT = _resolve_path(INIT_FROM_CKPT)
    INIT_FROM_STDS = _resolve_path(INIT_FROM_STDS)

    cfg_path = os.path.join(OUT_DIR, "config.json")
    if not os.path.exists(cfg_path):
        cfg = {k: v for k, v in globals().items() if k.isupper()}
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    train_ds = FieldsEnrichedDataset(TRAIN_CSV)
    val_ds   = FieldsEnrichedDataset(VAL_CSV)

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_mem)

    near_train = float(np.mean(train_ds.is_near_interface))
    near_val = float(np.mean(val_ds.is_near_interface))
    print(f"[data] train rows={len(train_ds)}  near_if_frac={near_train:.6f}")
    print(f"[data] val   rows={len(val_ds)}    near_if_frac={near_val:.6f}")
    print(f"[data] IF_BAND={IF_BAND} BC_SURFACE_BAND={BC_SURFACE_BAND} BC_DELTA=[{BC_DELTA_MIN},{BC_DELTA_MAX}]")
    print(f"[data] quotas: BULK={PHYS_N_BULK} IF_PDE(two-sided)={PHYS_N_IF_PDE} JUMP={PHYS_N_IF}")
    print(f"[data] eval caps: bulk<= {EVAL_MAX_BULK_POINTS} if<= {EVAL_MAX_IF_POINTS} bc<= {EVAL_MAX_BC_POINTS}")

    # Quick material-discontinuity diagnostics (answers your "check for that")
    eps_local = train_ds.eps_local.reshape(-1)
    mu_local  = train_ds.mu_local.reshape(-1)
    frac_eps_ne1 = float(np.mean(np.abs(eps_local - 1.0) > 1e-6))
    frac_mu_ne1  = float(np.mean(np.abs(mu_local  - 1.0) > 1e-6))

    eps_d = train_ds.params[:, 0]
    mu_m  = train_ds.params[:, 1]
    frac_epsd_ne1 = float(np.mean(np.abs(eps_d - 1.0) > 1e-6))
    frac_mum_ne1  = float(np.mean(np.abs(mu_m  - 1.0) > 1e-6))

    print(f"[material] frac(eps_local!=1)={frac_eps_ne1:.4f} frac(mu_local!=1)={frac_mu_ne1:.4f}")
    print(f"[material] frac(eps_d!=1)={frac_epsd_ne1:.4f} frac(mu_m!=1)={frac_mum_ne1:.4f}")
    if (frac_eps_ne1 < 1e-6) and (frac_mu_ne1 < 1e-6):
        print("[material][warn] eps_local and mu_local appear ~constant 1.0 everywhere; interface 'D/B' terms become redundant.")

    coord_min_np = train_ds.coords.min(axis=0)
    coord_max_np = train_ds.coords.max(axis=0)
    coord_min = torch.tensor(coord_min_np, device=DEVICE, dtype=DTYPE)
    coord_max = torch.tensor(coord_max_np, device=DEVICE, dtype=DTYPE)

    warmup_epochs_eff = WARMUP_EPOCHS

    # Standardizers
    if INIT_FROM_STDS and os.path.exists(INIT_FROM_STDS):
        coord_std, param_std = load_standardizers(INIT_FROM_STDS, device=DEVICE)
        validate_standardizers(coord_std, param_std, train_ds)
        print(f"[init] loaded standardizers: {INIT_FROM_STDS}")
        save_standardizers(os.path.join(OUT_DIR, "standardizers.json"), coord_std, param_std)
    else:
        coord_std_cpu = fit_standardizer(train_loader, key="coords", device=STD_FIT_DEVICE)
        param_std_cpu = fit_standardizer(train_loader, key="params", device=STD_FIT_DEVICE)
        coord_std = Standardizer(mean=coord_std_cpu.mean.to(DEVICE), std=coord_std_cpu.std.to(DEVICE))
        param_std = Standardizer(mean=param_std_cpu.mean.to(DEVICE), std=param_std_cpu.std.to(DEVICE))
        save_standardizers(os.path.join(OUT_DIR, "standardizers.json"), coord_std, param_std)
        print(f"[init] fitted + saved standardizers: {os.path.join(OUT_DIR, 'standardizers.json')}")

    model = MaxwellPINN(coord_std=coord_std, param_std=param_std).to(DEVICE)

    loaded_ckpt = None
    warm_start = False
    strict_ok = True

    if INIT_FROM_CKPT and os.path.exists(INIT_FROM_CKPT):
        strict_ok, stats, loaded_ckpt = load_ckpt_into_model(model, INIT_FROM_CKPT, weights_only=WARM_START_WEIGHTS_ONLY)
        warm_start = True
        print(f"[init] loaded model weights: {INIT_FROM_CKPT} (strict={int(strict_ok)}; loaded={stats['loaded']} skipped={stats['skipped']})")

        if AUTO_REDUCE_WARMUP_IF_INIT:
            warmup_epochs_eff = min(WARMUP_EPOCHS, INIT_WARMUP_EPOCHS)
            print(f"[init] warm-start detected -> warmup_epochs_eff set to {warmup_epochs_eff}")

    # Optimizer
    if warm_start:
        opt = torch.optim.AdamW(model.parameters(), lr=LR_WARMSTART, weight_decay=WEIGHT_DECAY_WARMSTART)
        print(f"[init] warm-start optimizer: lr={LR_WARMSTART:.2e} wd={WEIGHT_DECAY_WARMSTART:.2e} (with LR kick {WARMSTART_LR_BOOST:.1e} for {WARMSTART_LR_BOOST_EPOCHS} epochs)")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR_WARMUP, weight_decay=WEIGHT_DECAY)
        print(f"[init] scratch optimizer: lr={LR_WARMUP:.2e} wd={WEIGHT_DECAY:.2e}")

    if loaded_ckpt is not None and (not WARM_START_WEIGHTS_ONLY) and ("opt" in loaded_ckpt):
        opt.load_state_dict(loaded_ckpt["opt"])
        print("[init] resumed optimizer state from checkpoint (WARM_START_WEIGHTS_ONLY=False)")

    # Preload full train/val tensors
    train_coords_all = torch.tensor(train_ds.coords, device=DEVICE, dtype=DTYPE)
    train_params_all = torch.tensor(train_ds.params_full, device=DEVICE, dtype=DTYPE)
    train_omega_all  = torch.tensor(train_ds.omega, device=DEVICE, dtype=DTYPE)
    train_eps_all    = torch.tensor(train_ds.eps_local, device=DEVICE, dtype=DTYPE)
    train_mu_all     = torch.tensor(train_ds.mu_local, device=DEVICE, dtype=DTYPE)

    val_coords_all = torch.tensor(val_ds.coords, device=DEVICE, dtype=DTYPE)
    val_params_all = torch.tensor(val_ds.params_full, device=DEVICE, dtype=DTYPE)
    val_omega_all  = torch.tensor(val_ds.omega, device=DEVICE, dtype=DTYPE)
    val_eps_all    = torch.tensor(val_ds.eps_local, device=DEVICE, dtype=DTYPE)
    val_mu_all     = torch.tensor(val_ds.mu_local, device=DEVICE, dtype=DTYPE)

    # Precompute masks (dataset points) only for BULK physics
    train_masks = compute_masks_np(train_ds.coords, train_ds.params_full, train_ds.is_near_interface, coord_min_np, coord_max_np)
    val_masks   = compute_masks_np(val_ds.coords,   val_ds.params_full,   val_ds.is_near_interface,   coord_min_np, coord_max_np)

    train_bulk_idx = torch.tensor(np.nonzero(train_masks["bulk_mask"])[0], device=DEVICE, dtype=torch.long)
    val_bulk_idx_all = torch.tensor(np.nonzero(val_masks["bulk_mask"])[0], device=DEVICE, dtype=torch.long)

    print(f"[mask] train bulk candidates: {int(train_bulk_idx.numel())}")
    print(f"[mask] train IF_PDE/JUMP:     ON_THE_FLY(surface sampling)")
    print(f"[mask] val   bulk candidates: {int(val_bulk_idx_all.numel())}")
    print(f"[mask] val   if/bc eval:       GENERATED (2k–10k)")

    def cap_indices(idx: torch.Tensor, cap: int, seed: int) -> torch.Tensor:
        if idx.numel() <= cap:
            return idx
        g = torch.Generator(device=idx.device)
        g.manual_seed(seed)
        rp = torch.randperm(idx.numel(), generator=g, device=idx.device)[:cap]
        return idx[rp]

    val_bulk_idx = cap_indices(val_bulk_idx_all, EVAL_MAX_BULK_POINTS, seed=SEED + 11)

    # ---- GENERATED VALIDATION SETS (fixed & deterministic) ----
    def make_fixed_eval_sets() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Nval = val_params_all.shape[0]

        n_if = min(EVAL_MAX_IF_POINTS, 10000)
        g_if = torch.Generator(device=DEVICE)
        g_if.manual_seed(SEED + 222)
        idx_if = torch.randint(low=0, high=Nval, size=(n_if,), generator=g_if, device=DEVICE)
        p_if = val_params_all[idx_if]
        w_if = val_omega_all[idx_if]
        c_if = sample_if_band_points(
            p_if, coord_min, coord_max, boundary_band=BOUNDARY_BAND,
            if_band=IF_BAND, min_abs_offset=EVAL_IF_MIN_ABS_OFFSET
        )

        n_bc = min(EVAL_MAX_BC_POINTS, 10000)
        g_bc = torch.Generator(device=DEVICE)
        g_bc.manual_seed(SEED + 333)
        idx_bc = torch.randint(low=0, high=Nval, size=(n_bc,), generator=g_bc, device=DEVICE)
        p_bc = val_params_all[idx_bc]
        c_bc = sample_surface_points(p_bc, coord_min, coord_max, boundary_band=BOUNDARY_BAND)

        return c_if, p_if, w_if, c_bc, p_bc

    val_if_coords_eval, val_if_params_eval, val_if_omega_eval, val_bc_coords_eval, val_bc_params_eval = make_fixed_eval_sets()

    print(f"[eval] generated IF points: {int(val_if_coords_eval.shape[0])}")
    print(f"[eval] generated BC points: {int(val_bc_coords_eval.shape[0])}")

    # Baseline validation metrics
    init_rmse = evaluate_rmse(model, val_loader)

    init_phys_bulk = _eval_phys_on_indices(
        model, val_coords_all, val_params_all, val_omega_all, val_eps_all, val_mu_all,
        idx=val_bulk_idx,
        div_weight_eval=DIV_WEIGHT_EVAL_BULK,
        chunk=1024
    )

    init_phys_if = _eval_phys_on_points(
        model, val_if_coords_eval, val_if_params_eval, val_if_omega_eval,
        div_weight_eval=DIV_WEIGHT_EVAL_IF,
        chunk=1024
    )

    init_bc = _eval_bc_on_points(
        model, val_bc_coords_eval, val_bc_params_eval,
        coord_min=coord_min, coord_max=coord_max,
        chunk=2048
    )

    rmse0 = float(init_rmse)
    phys0 = float(init_phys_bulk["phys_total"])
    bc0   = float(init_bc["bc"])
    bc0_safe = max(1e-12, bc0)

    init_select = (
        (init_rmse / (rmse0 + 1e-12)) +
        (init_phys_bulk["phys_total"] / (phys0 + 1e-12)) +
        SELECT_BC_WEIGHT * (init_bc["bc"] / bc0_safe)
    )

    init_es_metric = (
        (init_phys_bulk["phys_total"] / (phys0 + 1e-12)) +
        SELECT_BC_WEIGHT * (init_bc["bc"] / bc0_safe)
    )

    init_ckpt = {
        "epoch": -1,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "val_rmse": float(init_rmse),

        "val_phys_total_bulk": float(init_phys_bulk["phys_total"]),
        "val_phys_curl_bulk":  float(init_phys_bulk["phys_curl"]),
        "val_phys_div_bulk":   float(init_phys_bulk["phys_div"]),
        "val_phys_bulk_count": float(init_phys_bulk["count"]),

        "val_phys_total_if": float(init_phys_if["phys_total"]),
        "val_phys_curl_if":  float(init_phys_if["phys_curl"]),
        "val_phys_div_if":   float(init_phys_if["phys_div"]),
        "val_phys_if_count": float(init_phys_if["count"]),

        "val_bc": float(init_bc["bc"]),
        "val_bc_count": float(init_bc["count"]),

        "val_select_metric": float(init_select),
        "val_earlystop_metric": float(init_es_metric),
        "note": "init baseline before training in this run",
        "warm_start": bool(warm_start),
        "warm_start_strict": bool(strict_ok),
    }
    torch.save(init_ckpt, os.path.join(OUT_DIR, "init.pt"))

    print(
        f"[init] val_rmse={init_rmse:.6e} | "
        f"BULK phys={init_phys_bulk['phys_total']:.6e} (curl={init_phys_bulk['phys_curl']:.6e}, div={init_phys_bulk['phys_div']:.6e}, n={init_phys_bulk['count']:.0f}) | "
        f"IF phys={init_phys_if['phys_total']:.6e} (curl={init_phys_if['phys_curl']:.6e}, div={init_phys_if['phys_div']:.6e}, n={init_phys_if['count']:.0f}) | "
        f"JUMP bc={init_bc['bc']:.6e} (n={init_bc['count']:.0f}) | "
        f"select={init_select:.6e} es={init_es_metric:.6e}"
    )

    best_select = float(init_select)
    best_epoch = -1
    epochs_since_improve = 0

    best_es = float(init_es_metric)
    best_es_epoch = -1
    epochs_since_improve_es = 0

    early_stop_start_eff = max(EARLY_STOP_START_EPOCH, warmup_epochs_eff + EARLY_STOP_GRACE_EPOCHS)

    t_start = time.time()

    train_all_idx = torch.arange(train_params_all.shape[0], device=DEVICE, dtype=torch.long)

    for epoch in range(EPOCHS):
        model.train()

        lambda_data = LAMBDA_DATA_WARMSTART if warm_start else LAMBDA_DATA

        # Split weights
        bulk_ramp = BULK_PDE_RAMP_EPOCHS_WARMSTART if warm_start else BULK_PDE_RAMP_EPOCHS
        if_ramp   = IF_PDE_RAMP_EPOCHS_WARMSTART   if warm_start else IF_PDE_RAMP_EPOCHS
        jump_ramp = JUMP_RAMP_EPOCHS_WARMSTART     if warm_start else JUMP_RAMP_EPOCHS

        w_bulk_pde_nom = ramp_weight(epoch, warmup_epochs_eff, LAMBDA_BULK_PDE_MAX, bulk_ramp)
        w_if_pde_nom   = ramp_weight(epoch, warmup_epochs_eff, LAMBDA_IF_PDE_MAX,   if_ramp)
        w_jump_nom     = ramp_weight(epoch, warmup_epochs_eff, LAMBDA_JUMP_MAX,     jump_ramp)

        ratio_now = target_phys_data_ratio(epoch, warmup_epochs_eff, warm_start=warm_start)
        div_w_train = div_weight_schedule(epoch, warmup_epochs_eff)

        # LR handling
        if warm_start:
            lr_now = warmstart_lr_schedule(epoch)
            set_optimizer_lr(opt, lr_now)
        else:
            if epoch == warmup_epochs_eff:
                set_optimizer_lr(opt, LR_AFTER_WARMUP)

        running_data = 0.0
        running_pde_bulk = 0.0
        running_pde_if = 0.0
        running_jump = 0.0
        running_w_pde_eff = 0.0
        running_w_jump = 0.0
        n_batches = 0

        used_bulk = 0
        used_if_pde = 0
        used_jump = 0

        for batch in train_loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            y      = batch["y"].to(DEVICE, dtype=DTYPE)

            opt.zero_grad(set_to_none=True)

            # Data loss
            pred = model(coords, params)
            loss_data = torch.mean((pred - y) ** 2)

            loss_pde_bulk = torch.tensor(0.0, device=DEVICE)
            loss_pde_if   = torch.tensor(0.0, device=DEVICE)
            loss_jump     = torch.tensor(0.0, device=DEVICE)

            # ----- BULK PDE fixed quota -----
            if w_bulk_pde_nom > 0.0:
                idx_bulk = _sample_indices_fixed(train_bulk_idx, PHYS_N_BULK)
                used_bulk += int(idx_bulk.numel())

                if idx_bulk.numel() > 0:
                    coords_b = train_coords_all[idx_bulk].clone().detach().requires_grad_(True)
                    params_b = train_params_all[idx_bulk]
                    omega_b  = train_omega_all[idx_bulk]
                    eps_b    = train_eps_all[idx_bulk]
                    mu_b     = train_mu_all[idx_bulk]

                    pred_b = model(coords_b, params_b)
                    E_re, E_im, H_re, H_im = split_fields(pred_b)
                    res = maxwell_residuals_bulk(
                        E_re, E_im, H_re, H_im,
                        coords_b, omega_b, eps_b, mu_b,
                        s=PHASOR_S,
                        create_graph=True
                    )
                    curl_res = res[:, :12]
                    div_res  = res[:, 12:]

                    curl_sq_per = (curl_res ** 2).mean(dim=1)
                    div_sq_per  = (div_res ** 2).mean(dim=1)

                    phys_per = CURL_WEIGHT * curl_sq_per + div_w_train * div_sq_per
                    loss_pde_bulk = phys_per.mean()

            # ----- IF-side PDE fixed quota (two-sided off-surface) -----
            if w_if_pde_nom > 0.0:
                idx_scene = _sample_indices_fixed(train_all_idx, PHYS_N_IF_PDE)
                used_if_pde += int(idx_scene.numel())

                if idx_scene.numel() > 0:
                    p_scene = train_params_all[idx_scene]
                    w_scene = train_omega_all[idx_scene]

                    c_cat, p_cat, w_cat, eps_cat, mu_cat, used = sample_two_sided_if_pde_points(
                        p_scene, w_scene,
                        coord_min, coord_max,
                        boundary_band=BOUNDARY_BAND,
                        min_off=IF_PDE_MIN_OFFSET,
                        max_off=IF_PDE_MAX_OFFSET
                    )

                    if used > 0:
                        coords_i = c_cat.clone().detach().requires_grad_(True)

                        pred_i = model(coords_i, p_cat)
                        E_re, E_im, H_re, H_im = split_fields(pred_i)
                        res_i = maxwell_residuals_bulk(
                            E_re, E_im, H_re, H_im,
                            coords_i, w_cat, eps_cat, mu_cat,
                            s=PHASOR_S,
                            create_graph=True
                        )

                        curl_i = res_i[:, :12]
                        div_i  = res_i[:, 12:]

                        curl_sq = (curl_i ** 2).mean(dim=1)
                        div_sq  = (div_i  ** 2).mean(dim=1)

                        phys_if = CURL_WEIGHT * curl_sq + DIV_WEIGHT_IF_TRAIN * div_sq
                        loss_pde_if = phys_if.mean()

            # ----- JUMP/BC fixed quota (surface sampling) -----
            if w_jump_nom > 0.0:
                idx_scene = _sample_indices_fixed(train_all_idx, PHYS_N_IF)
                used_jump += int(idx_scene.numel())

                if idx_scene.numel() > 0:
                    p_if = train_params_all[idx_scene]
                    c_if = sample_surface_points(p_if, coord_min, coord_max, boundary_band=BOUNDARY_BAND)
                    loss_jump = interface_bc_loss(model, c_if, p_if, coord_min, coord_max)

            # ----- PDE/data ratio cap APPLIES ONLY TO PDE (bulk + IF), never to jump -----
            # Compute a common scale alpha in [0,1] applied to both PDE weights.
            w_bulk_eff = w_bulk_pde_nom
            w_if_eff   = w_if_pde_nom

            pde_term_nom = (w_bulk_pde_nom * loss_pde_bulk) + (w_if_pde_nom * loss_pde_if)
            if float(pde_term_nom.detach().item()) > 0.0:
                max_pde_term = ratio_now * (lambda_data * loss_data.detach())
                alpha = (max_pde_term / (pde_term_nom.detach() + 1e-12)).clamp(min=0.0, max=1.0)
                a = float(alpha.item())
                w_bulk_eff = float(w_bulk_pde_nom * a)
                w_if_eff   = float(w_if_pde_nom   * a)

            loss = (lambda_data * loss_data) + (w_bulk_eff * loss_pde_bulk) + (w_if_eff * loss_pde_if) + (w_jump_nom * loss_jump)
            loss.backward()

            if GRAD_CLIP is not None and GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            opt.step()

            running_data += float(loss_data.item())
            running_pde_bulk += float(loss_pde_bulk.item())
            running_pde_if   += float(loss_pde_if.item())
            running_jump     += float(loss_jump.item())
            running_w_pde_eff += float(w_bulk_eff + w_if_eff)
            running_w_jump += float(w_jump_nom)
            n_batches += 1

        # ----- Validation -----
        val_rmse = evaluate_rmse(model, val_loader)

        val_phys_bulk = _eval_phys_on_indices(
            model, val_coords_all, val_params_all, val_omega_all, val_eps_all, val_mu_all,
            idx=val_bulk_idx,
            div_weight_eval=DIV_WEIGHT_EVAL_BULK,
            chunk=1024
        )

        # IF: curl-only
        val_phys_if = _eval_phys_on_points(
            model, val_if_coords_eval, val_if_params_eval, val_if_omega_eval,
            div_weight_eval=DIV_WEIGHT_EVAL_IF,
            chunk=1024
        )

        val_bc = _eval_bc_on_points(
            model, val_bc_coords_eval, val_bc_params_eval,
            coord_min=coord_min, coord_max=coord_max,
            chunk=2048
        )

        bc_now = float(val_bc["bc"])
        bc0_safe = max(1e-12, float(init_bc["bc"]))

        select_metric = (
            (val_rmse / (rmse0 + 1e-12)) +
            (val_phys_bulk["phys_total"] / (phys0 + 1e-12)) +
            SELECT_BC_WEIGHT * (bc_now / bc0_safe)
        )

        es_metric = (
            (val_phys_bulk["phys_total"] / (phys0 + 1e-12)) +
            SELECT_BC_WEIGHT * (bc_now / bc0_safe)
        )

        improved = (select_metric < (best_select - EARLY_STOP_MIN_DELTA))
        if improved:
            best_select = float(select_metric)
            best_epoch = epoch
            epochs_since_improve = 0

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "best_val_select_metric": best_select,

                "best_val_rmse": float(val_rmse),

                "best_val_phys_total_bulk": float(val_phys_bulk["phys_total"]),
                "best_val_phys_curl_bulk":  float(val_phys_bulk["phys_curl"]),
                "best_val_phys_div_bulk":   float(val_phys_bulk["phys_div"]),
                "best_val_phys_bulk_count": float(val_phys_bulk["count"]),

                "best_val_phys_total_if": float(val_phys_if["phys_total"]),
                "best_val_phys_curl_if":  float(val_phys_if["phys_curl"]),
                "best_val_phys_div_if":   float(val_phys_if["phys_div"]),
                "best_val_phys_if_count": float(val_phys_if["count"]),

                "best_val_bc": float(val_bc["bc"]),
                "best_val_bc_count": float(val_bc["count"]),

                "warm_start": bool(warm_start),
                "warm_start_strict": bool(strict_ok),
            }
            torch.save(ckpt, os.path.join(OUT_DIR, "best.pt"))
        else:
            if epoch >= early_stop_start_eff:
                epochs_since_improve += 1
            else:
                epochs_since_improve = 0

        if epoch >= early_stop_start_eff:
            if es_metric < (best_es - EARLY_STOP_MIN_DELTA):
                best_es = float(es_metric)
                best_es_epoch = epoch
                epochs_since_improve_es = 0
            else:
                epochs_since_improve_es += 1
        else:
            epochs_since_improve_es = 0

        last_ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),

            "val_rmse": float(val_rmse),
            "val_select_metric": float(select_metric),
            "val_earlystop_metric": float(es_metric),

            "val_phys_total_bulk": float(val_phys_bulk["phys_total"]),
            "val_phys_curl_bulk":  float(val_phys_bulk["phys_curl"]),
            "val_phys_div_bulk":   float(val_phys_bulk["phys_div"]),
            "val_phys_bulk_count": float(val_phys_bulk["count"]),

            "val_phys_total_if": float(val_phys_if["phys_total"]),
            "val_phys_curl_if":  float(val_phys_if["phys_curl"]),
            "val_phys_div_if":   float(val_phys_if["phys_div"]),
            "val_phys_if_count": float(val_phys_if["count"]),

            "val_bc": float(val_bc["bc"]),
            "val_bc_count": float(val_bc["count"]),

            "warm_start": bool(warm_start),
            "warm_start_strict": bool(strict_ok),
        }
        torch.save(last_ckpt, os.path.join(OUT_DIR, "last.pt"))

        pat_show = epochs_since_improve if epoch >= early_stop_start_eff else 0
        pat_es_show = epochs_since_improve_es if epoch >= early_stop_start_eff else 0

        if epoch % 25 == 0 or epoch == EPOCHS - 1:
            elapsed = time.time() - t_start
            avg_data = running_data / max(1, n_batches)
            avg_pde_bulk  = running_pde_bulk / max(1, n_batches)
            avg_pde_if    = running_pde_if / max(1, n_batches)
            avg_jump      = running_jump / max(1, n_batches)
            avg_w_pde_eff = running_w_pde_eff / max(1, n_batches)
            avg_w_jump    = running_w_jump / max(1, n_batches)

            data_term = lambda_data * avg_data
            pde_term  = avg_w_pde_eff * (avg_pde_bulk + avg_pde_if)
            jump_term = avg_w_jump * avg_jump

            ratio_term = (pde_term / (data_term + 1e-12))
            lr_show = opt.param_groups[0]["lr"]

            print(
                f"[epoch {epoch:04d}] "
                f"loss_data={avg_data:.4e} "
                f"loss_pde_bulk={avg_pde_bulk:.4e} loss_pde_if={avg_pde_if:.4e} loss_jump={avg_jump:.4e} "
                f"lambda_data={lambda_data:.3f} "
                f"w_bulk={w_bulk_pde_nom:.3f} w_if={w_if_pde_nom:.3f} w_jump={w_jump_nom:.3f} "
                f"w_pde_eff_sum={avg_w_pde_eff:.3f} cap_ratio={ratio_now:.2f} div_w={div_w_train:.3f} "
                f"bulk_used={used_bulk} ifpde_used={used_if_pde} jump_used={used_jump} "
                f"train_pde/data={ratio_term:.3e} "
                f"val_rmse={val_rmse:.4e} | "
                f"BULK phys={val_phys_bulk['phys_total']:.4e} (curl={val_phys_bulk['phys_curl']:.4e}, div={val_phys_bulk['phys_div']:.4e}, n={val_phys_bulk['count']:.0f}) | "
                f"IF phys={val_phys_if['phys_total']:.4e} (curl={val_phys_if['phys_curl']:.4e}, div={val_phys_if['phys_div']:.4e}, n={val_phys_if['count']:.0f}) | "
                f"JUMP bc={val_bc['bc']:.4e} (n={val_bc['count']:.0f}) | "
                f"select={select_metric:.4e} best={best_select:.4e} "
                f"es={es_metric:.4e} best_es={best_es:.4e} "
                f"lr={lr_show:.2e} "
                f"(warmup_eff={warmup_epochs_eff}) "
                f"(pat={pat_show}/{EARLY_STOP_PATIENCE}, best_ep={best_epoch}) "
                f"(pat_es={pat_es_show}/{EARLY_STOP_PATIENCE}, best_es_ep={best_es_epoch}) "
                f"(warm_start={int(warm_start)}) "
                f"(early_stop_start_eff={early_stop_start_eff}) "
                f"({elapsed/60:.1f} min)"
            )

        if EARLY_STOPPING and epoch >= early_stop_start_eff:
            if EARLY_STOP_USE_PHYS_BC_ONLY:
                if epochs_since_improve_es >= EARLY_STOP_PATIENCE:
                    print(
                        f"[early_stop] stopping at epoch {epoch} "
                        f"(no phys+bc improvement >= {EARLY_STOP_MIN_DELTA} "
                        f"for {EARLY_STOP_PATIENCE} epochs). best_es={best_es:.6e} at epoch {best_es_epoch}"
                    )
                    break
            else:
                if epochs_since_improve >= EARLY_STOP_PATIENCE:
                    print(
                        f"[early_stop] stopping at epoch {epoch} "
                        f"(no select-metric improvement >= {EARLY_STOP_MIN_DELTA} "
                        f"for {EARLY_STOP_PATIENCE} epochs). best_select={best_select:.6e} at epoch {best_epoch}"
                    )
                    break

    print(f"[done] best select metric: {best_select:.6e} (epoch {best_epoch})")
    print(f"[done] best early-stop metric (phys+bc): {best_es:.6e} (epoch {best_es_epoch})")
    print(f"Saved init: {os.path.join(OUT_DIR, 'init.pt')}")
    print(f"Saved best: {os.path.join(OUT_DIR, 'best.pt')}")
    print(f"Saved last: {os.path.join(OUT_DIR, 'last.pt')}")
    print(f"Saved stds: {os.path.join(OUT_DIR, 'standardizers.json')}")
    print(f"Saved config: {os.path.join(OUT_DIR, 'config.json')}")


if __name__ == "__main__":
    main()