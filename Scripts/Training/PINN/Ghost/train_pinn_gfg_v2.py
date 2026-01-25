#!/usr/bin/env python3
"""
train_pinn_gfg_v2.py

Maxwell + Ghost-Field PINN (frequency-domain phasors) with Fourier-feature inputs.

What this script is (high-level)
- A single parametric PINN predicts complex E/H phasors AND a scalar ghost field Xi.
- Maxwell equations are enforced in the bulk, but with a ghost-modulated coupling Z(Xi).
- Xi is itself constrained by an EFT-like sourced Helmholtz/Poisson equation where the source is field energy density.

Key engineering upgrades vs your original GFG trainer:
- Physics-first checkpointing + early stopping based on deterministic validation physics metric.
- Same “cap ratio ramp” idea you used in Maxwell-only to prevent physics loss from exploding.
- Optional warm-start from Maxwell-only (loads as much as possible; copies the last layer rows for E/H).
- Proper divergence constraints with Z included: div( eps * Z * E ) and div( mu * Z * H ).
- Region-aware Xi training to fight the extreme class imbalance (vacuum dominates your dataset).
- Boundary Dirichlet prior on Xi (Xi≈0 near ROI boundary) + optional smoothness regularization.
- Rich logging: Xi and Z statistics split by region_id (vacuum/diel/mag).

IMPORTANT CONCEPTUAL NOTE (tell-it-like-it-is)
- If you choose Z = 1 + alpha * Xi (linear), Z can go negative and produce non-physical behavior.
  I keep Z linear by default because you asked for it, but I also include a switch to use Z = exp(alpha*Xi)
  which guarantees positivity and is usually numerically safer.

Dataset expectations (same as your enriched CSVs)
Required columns:
- coords: x,y,z
- targets: E_x_re/im, E_y_re/im, E_z_re/im, H_x_re/im, H_y_re/im, H_z_re/im
- omega, eps_local, mu_local
- is_near_interface (bool)
- region_id (int): 0 vacuum, 1 dielectric, 2 magnetic (as created by your enrichment)

Outputs:
- ./pinn_runs/<OUT_DIR>/{init.pt,best.pt,last.pt,standardizers.json}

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
# CONFIG
# =========================

DATA_DIR = "./dataset_final_enriched"
TRAIN_CSV = os.path.join(DATA_DIR, "fields_train_enriched.csv")
VAL_CSV   = os.path.join(DATA_DIR, "fields_val_enriched.csv")

OUT_DIR = "./GFG_runs"
SEED = 1337

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

# ---- Optional warm-start / resume ----
# If you want to warm-start E/H from your Maxwell-only run, set these.
# IMPORTANT: to get best warm-start behavior, also provide INIT_FROM_MAXWELL_STDS from that same run.
INIT_FROM_MAXWELL_CKPT: Optional[str] = None
INIT_FROM_MAXWELL_STDS: Optional[str] = None

# Resume this run from last.pt if present
RESUME_FROM_LAST = True

# ---- Training schedule ----
EPOCHS = 2500

# LR warmup is for optimizer stability ONLY now (physics is decoupled from LR warmup).
WARMUP_EPOCHS = 200
BATCH_SIZE = 1024

LR_WARMUP = 1e-3
LR_AFTER_WARMUP = 3e-4
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0

# ---- Early stopping (PHYSICS-FIRST) ----
EARLY_STOPPING = True
EARLY_STOP_PATIENCE = 120
EARLY_STOP_MIN_DELTA = 5e-6      # on val_phys_total
EARLY_STOP_START_EPOCH = 0

# ---- Loss weights ----
LAMBDA_DATA = 1.0

# Maxwell (with Z) physics weight
LAMBDA_MAXWELL_MAX = 0.20

# Xi PDE physics weight
LAMBDA_XI_MAX = 0.30

# Vacuum suppression (keeps Xi from being an everywhere “error sponge”)
LAMBDA_XI_REG_VAC = 1e-4

# Dirichlet prior at ROI boundary: Xi ~ 0 near boundary band
LAMBDA_XI_BC = 3e-4

# Optional smoothness prior: ||∇Xi||^2 (helps avoid “speckle Xi”)
ENABLE_XI_SMOOTH = True
LAMBDA_XI_SMOOTH = 1e-5

# Optional “kick-start” to prevent trivial Xi≈0 early.
# This is intentionally small and fades out.
ENABLE_XI_KICKSTART = True
XI_KICKSTART_EPOCHS = 80
XI_TARGET_ABS = 0.05
LAMBDA_XI_KICKSTART = 2e-4

# ---- Physics ramping (FIXED: physics-on immediately but small) ----
# This implements Option 1 correctly.
PHYS_DELAY_EPOCHS = 0            # keep physics on from epoch 0
PHYS_START_FRAC   = 0.02         # epoch 0 uses 2% of max physics weights
PHYS_RAMP_EPOCHS  = 500          # ramps to 100% over this many epochs
PHASOR_S = +1

# ---- Physics/data cap with ratio ramp ----
ENABLE_TARGET_RATIO_RAMP = True
TARGET_RATIO_START = 0.50
TARGET_RATIO_END   = 2.50
TARGET_RATIO_RAMP_EPOCHS = 600

# ---- Divergence weighting (Maxwell) ----
# Curl physics is on early (ramps from epoch 0).
# Divergence can still be delayed for stability (recommended).
CURL_WEIGHT = 1.0
DIV_WEIGHT_START = 0.0
DIV_WEIGHT_END   = 0.05
DIV_RAMP_EPOCHS  = 400

# Delay divergence ramp (default: tie to LR warmup).
DIV_DELAY_EPOCHS = WARMUP_EPOCHS
DIV_WEIGHT_EVAL  = DIV_WEIGHT_END

# ---- Fourier features ----
FF_NUM_FREQ = 64
FF_SCALE = 3.0

# ---- Network ----
HIDDEN = 256
DEPTH = 6
ACTIVATION = "tanh"

# ---- Physics sampling & masking ----
EXCLUDE_INTERFACE_FROM_PHYS = True
EXCLUDE_BOUNDARY_FROM_PHYS = True
BOUNDARY_BAND = 0.25
PHYS_SUBSAMPLE = 512

# ---- Xi region-aware weighting (your dataset is ~98% vacuum) ----
XI_MATERIAL_WEIGHT_MULT = 50.0

# Optional energy-aware weighting (detached so it's importance-weighting, not a new coupling)
ENABLE_XI_ENERGY_WEIGHT = True
XI_ENERGY_WEIGHT_BETA = 0.50  # 0 disables; >0 increases Xi PDE emphasis where EM energy is high

# ---- Ghost coupling parameter initializations (symmetry break) ----
ALPHA_INIT = 1e-2
KAPPA_INIT = 1e-2

# ---- Z(Xi) form ----
Z_FORM = "linear"  # {"linear","exp"}

# Optional safety: discourage Z from going negative (only meaningful for linear).
LAMBDA_Z_NEG_PENALTY = 0.0
Z_NEG_MARGIN = 0.0

# ---- Physics residual normalization ----
NORMALIZE_PHYS_RESIDUALS = True
PHYS_NORM_EPS = 1e-6

# ---- Physics validation metric ----
PHYS_EVAL_SUBSAMPLE_PER_BATCH = 256
PHYS_EVAL_DETERMINISTIC = True

STD_FIT_DEVICE = "cpu"

# ---- Learnable m2 safety (FIXED: freeze early, smaller LR, weak prior + clamp) ----
# This prevents the degeneracy where m2 blows up to kill Xi, or collapses to smear Xi everywhere.
M2_UNFREEZE_EPOCH = 300          # freeze log_m2 until Xi has had time to develop structure
M2_LR_MULT = 0.1                 # 10x smaller LR for log_m2 than the rest
ENABLE_M2_PRIOR = True
LAMBDA_M2_PRIOR = 1e-4           # weak
LOG_M2_PRIOR = 0.0               # prior center (m2 ~ exp(0)=1)
LOG_M2_MIN = -8.0                # clamp range
LOG_M2_MAX = +6.0


# =========================
# Reproducibility
# =========================

def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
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

REQ_COLS = ["x","y","z","omega","is_near_interface","pol","region_id"] + FIELD_COLS + PARAM_COLS


class FieldsEnrichedDataset(Dataset):
    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)

        missing = [c for c in REQ_COLS if c not in df.columns]
        if missing:
            raise RuntimeError(f"Missing required columns in {csv_path}:\n{missing}")

        pol = df["pol"].astype(str).values
        pol_bin = np.array([0.0 if p == "Ey" else 1.0 for p in pol], dtype=np.float32).reshape(-1, 1)

        self.coords = df[["x","y","z"]].to_numpy(dtype=np.float32)
        self.params = df[PARAM_COLS].to_numpy(dtype=np.float32)
        self.params_full = np.concatenate([self.params, pol_bin], axis=1).astype(np.float32)

        self.omega = df["omega"].to_numpy(dtype=np.float32).reshape(-1, 1)
        self.eps_local = df["eps_local"].to_numpy(dtype=np.float32).reshape(-1, 1)
        self.mu_local  = df["mu_local"].to_numpy(dtype=np.float32).reshape(-1, 1)

        self.is_near_interface = df["is_near_interface"].astype(bool).values
        self.region_id = df["region_id"].to_numpy(dtype=np.int64)

        self.targets = df[FIELD_COLS].to_numpy(dtype=np.float32)

        if self.coords.shape[0] == 0:
            raise RuntimeError(f"Empty dataset: {csv_path}")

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
            "region":  torch.tensor(int(self.region_id[idx]), dtype=torch.long),
            "y":       torch.from_numpy(self.targets[idx]),
        }


# =========================
# Normalization utilities
# =========================

@dataclass
class Standardizer:
    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + 1e-12)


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
        mean=torch.tensor(payload["coord_mean"], device=device),
        std=torch.tensor(payload["coord_std"], device=device),
    )
    param = Standardizer(
        mean=torch.tensor(payload["param_mean"], device=device),
        std=torch.tensor(payload["param_std"], device=device),
    )
    return coord, param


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


class MaxwellGFGPINN(nn.Module):
    """
    Predicts:
      - 12 complex field components (E/H phasors)
      - Xi scalar

    Learns:
      - alpha: coupling strength inside Z(Xi)
      - kappa: coupling strength inside the Xi source term
      - m2: Xi mass^2 scale (kept positive via exp(log_m2))
    """
    def __init__(self, coord_std: Standardizer, param_std: Standardizer):
        super().__init__()
        self.coord_std = coord_std
        self.param_std = param_std
        self.ff = FourierFeatures(in_dim=3, num_freq=FF_NUM_FREQ, scale=FF_SCALE, seed=SEED)

        ff_dim = 2 * FF_NUM_FREQ
        in_dim = ff_dim + 3 + int(param_std.mean.numel())
        self.net = make_mlp(in_dim, out_dim=13, hidden=HIDDEN, depth=DEPTH, activation=ACTIVATION)

        self.alpha = nn.Parameter(torch.tensor(float(ALPHA_INIT)))
        self.kappa = nn.Parameter(torch.tensor(float(KAPPA_INIT)))

        # m2 = exp(log_m2), starts at 1.0 by default
        self.log_m2 = nn.Parameter(torch.tensor(float(LOG_M2_PRIOR)))

    def forward(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coords_n = self.coord_std.normalize(coords_phys)
        params_n = self.param_std.normalize(params_raw)
        ff = self.ff(coords_n)
        x = torch.cat([ff, coords_n, params_n], dim=-1)
        out = self.net(x)
        fields12 = out[:, :12]
        xi = out[:, 12:13]
        return fields12, xi

    def m2(self) -> torch.Tensor:
        return torch.exp(self.log_m2)

    def Z(self, xi: torch.Tensor) -> torch.Tensor:
        if Z_FORM.lower() == "exp":
            return torch.exp(self.alpha * xi)
        if Z_FORM.lower() == "linear":
            return 1.0 + self.alpha * xi
        raise ValueError(f"Unknown Z_FORM: {Z_FORM}")


# =========================
# Physics helpers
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


def mul_i(re: torch.Tensor, im: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return (-im, re)


def complex_vec_norm(vre: torch.Tensor, vim: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((vre * vre + vim * vim).sum(dim=-1, keepdim=True) + 1e-12)


def curl_of_vector(
    Vre: torch.Tensor,
    Vim: torch.Tensor,
    coords: torch.Tensor,
    create_graph: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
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


def div_of_vector(
    Vre: torch.Tensor,
    Vim: torch.Tensor,
    coords: torch.Tensor,
    create_graph: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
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


def laplacian(u: torch.Tensor, coords: torch.Tensor, create_graph: bool) -> torch.Tensor:
    if u.ndim == 2 and u.shape[1] == 1:
        u = u[:,0]
    gu = grad_scalar(u, coords, create_graph=True)  # must be True for 2nd deriv
    d2 = 0.0
    for d in range(3):
        g2 = torch.autograd.grad(
            gu[:, d], coords,
            grad_outputs=torch.ones_like(gu[:, d]),
            create_graph=create_graph,
            retain_graph=True,
            only_inputs=True
        )[0][:, d]
        d2 = d2 + g2
    return d2


def maxwell_residuals_with_Z(
    E_re: torch.Tensor, E_im: torch.Tensor,
    H_re: torch.Tensor, H_im: torch.Tensor,
    coords: torch.Tensor,
    omega: torch.Tensor,
    eps: torch.Tensor,
    mu: torch.Tensor,
    Z: torch.Tensor,
    s: int,
    create_graph: bool
) -> torch.Tensor:
    curlE_re, curlE_im = curl_of_vector(E_re, E_im, coords, create_graph=create_graph)
    curlH_re, curlH_im = curl_of_vector(H_re, H_im, coords, create_graph=create_graph)

    iH_re, iH_im = mul_i(H_re, H_im)
    rhs1_re = s * omega * (mu * Z) * iH_re
    rhs1_im = s * omega * (mu * Z) * iH_im
    r1_re = curlE_re - rhs1_re
    r1_im = curlE_im - rhs1_im

    iE_re, iE_im = mul_i(E_re, E_im)
    rhs2_re = s * omega * (eps * Z) * iE_re
    rhs2_im = s * omega * (eps * Z) * iE_im
    r2_re = curlH_re + rhs2_re
    r2_im = curlH_im + rhs2_im

    sE = (eps * Z)
    sH = (mu  * Z)

    DE_re = sE * E_re
    DE_im = sE * E_im
    BH_re = sH * H_re
    BH_im = sH * H_im

    divDE_re, divDE_im = div_of_vector(DE_re, DE_im, coords, create_graph=create_graph)
    divBH_re, divBH_im = div_of_vector(BH_re, BH_im, coords, create_graph=create_graph)

    r3_re, r3_im = divDE_re, divDE_im
    r4_re, r4_im = divBH_re, divBH_im

    if NORMALIZE_PHYS_RESIDUALS:
        den1 = complex_vec_norm(curlE_re, curlE_im) + complex_vec_norm(rhs1_re, rhs1_im) + PHYS_NORM_EPS
        den2 = complex_vec_norm(curlH_re, curlH_im) + complex_vec_norm(rhs2_re, rhs2_im) + PHYS_NORM_EPS
        r1_re = r1_re / den1
        r1_im = r1_im / den1
        r2_re = r2_re / den2
        r2_im = r2_im / den2

        E_mag = complex_vec_norm(E_re, E_im).squeeze(-1)
        H_mag = complex_vec_norm(H_re, H_im).squeeze(-1)
        sE_mag = sE.squeeze(-1).abs()
        sH_mag = sH.squeeze(-1).abs()
        den3 = (sE_mag * E_mag + 1.0) + PHYS_NORM_EPS
        den4 = (sH_mag * H_mag + 1.0) + PHYS_NORM_EPS
        r3_re = r3_re / den3
        r3_im = r3_im / den3
        r4_re = r4_re / den4
        r4_im = r4_im / den4

    res = torch.cat([
        r1_re, r1_im,
        r2_re, r2_im,
        r3_re.unsqueeze(-1), r3_im.unsqueeze(-1),
        r4_re.unsqueeze(-1), r4_im.unsqueeze(-1),
    ], dim=-1)
    return res


def xi_residual(
    xi: torch.Tensor,
    coords: torch.Tensor,
    eps: torch.Tensor,
    mu: torch.Tensor,
    E_re: torch.Tensor,
    E_im: torch.Tensor,
    H_re: torch.Tensor,
    H_im: torch.Tensor,
    m2: torch.Tensor,
    kappa: torch.Tensor,
    create_graph: bool
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    E2 = torch.sum(E_re**2 + E_im**2, dim=-1)
    H2 = torch.sum(H_re**2 + H_im**2, dim=-1)

    lap = laplacian(xi, coords, create_graph=create_graph)
    src = (eps.squeeze(-1) * E2) + (mu.squeeze(-1) * H2)
    r = lap - (m2.squeeze() * xi.squeeze(-1)) - (kappa.squeeze() * src)
    return r, {"E2": E2, "H2": H2, "src": src}


# =========================
# Training utilities
# =========================

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _path_exists(p: Optional[str]) -> bool:
    return bool(p) and os.path.exists(p)


@torch.no_grad()
def evaluate_rmse(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    mse = 0.0
    n = 0
    for batch in loader:
        coords = batch["coords"].to(DEVICE, dtype=DTYPE)
        params = batch["params"].to(DEVICE, dtype=DTYPE)
        y = batch["y"].to(DEVICE, dtype=DTYPE)
        pred12, _xi = model(coords, params)
        mse += torch.mean((pred12 - y) ** 2).item() * coords.shape[0]
        n += coords.shape[0]
    mse /= max(1, n)
    return math.sqrt(mse)


def _mask_bulk(
    coords_p: torch.Tensor,
    near_p: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor
) -> torch.Tensor:
    if EXCLUDE_INTERFACE_FROM_PHYS:
        mask = ~near_p
    else:
        mask = torch.ones_like(near_p, dtype=torch.bool)

    if EXCLUDE_BOUNDARY_FROM_PHYS:
        x, yv, z = coords_p[:, 0], coords_p[:, 1], coords_p[:, 2]
        bulk = (
            (x  > coord_min[0] + BOUNDARY_BAND) & (x  < coord_max[0] - BOUNDARY_BAND) &
            (yv > coord_min[1] + BOUNDARY_BAND) & (yv < coord_max[1] - BOUNDARY_BAND) &
            (z  > coord_min[2] + BOUNDARY_BAND) & (z  < coord_max[2] - BOUNDARY_BAND)
        )
        mask = mask & bulk

    return mask


def _mask_boundary_band(
    coords_p: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor
) -> torch.Tensor:
    x, yv, z = coords_p[:, 0], coords_p[:, 1], coords_p[:, 2]
    in_inner = (
        (x  > coord_min[0] + BOUNDARY_BAND) & (x  < coord_max[0] - BOUNDARY_BAND) &
        (yv > coord_min[1] + BOUNDARY_BAND) & (yv < coord_max[1] - BOUNDARY_BAND) &
        (z  > coord_min[2] + BOUNDARY_BAND) & (z  < coord_max[2] - BOUNDARY_BAND)
    )
    return ~in_inner


def physics_weight(epoch: int, max_weight: float) -> float:
    """
    Option-1 schedule:
    - physics is ON from epoch 0 (nonzero start)
    - ramps up smoothly to max_weight over PHYS_RAMP_EPOCHS
    """
    if max_weight <= 0.0:
        return 0.0
    if epoch < PHYS_DELAY_EPOCHS:
        return 0.0
    t = epoch - PHYS_DELAY_EPOCHS
    frac = 1.0 if PHYS_RAMP_EPOCHS <= 0 else min(1.0, float(t) / max(1, PHYS_RAMP_EPOCHS))
    return float(max_weight * (float(PHYS_START_FRAC) + (1.0 - float(PHYS_START_FRAC)) * frac))


def target_phys_data_ratio(epoch: int) -> float:
    if not ENABLE_TARGET_RATIO_RAMP:
        return float(TARGET_RATIO_END)
    t = (epoch - PHYS_DELAY_EPOCHS) / max(1, TARGET_RATIO_RAMP_EPOCHS)
    t = float(np.clip(t, 0.0, 1.0))
    return float(TARGET_RATIO_START + t * (TARGET_RATIO_END - TARGET_RATIO_START))


def div_weight_schedule(epoch: int) -> float:
    if epoch <= DIV_DELAY_EPOCHS:
        return float(DIV_WEIGHT_START)
    t = (epoch - DIV_DELAY_EPOCHS) / max(1, DIV_RAMP_EPOCHS)
    t = float(np.clip(t, 0.0, 1.0))
    return float(DIV_WEIGHT_START + t * (DIV_WEIGHT_END - DIV_WEIGHT_START))


def _kickstart_weight(epoch: int) -> float:
    if (not ENABLE_XI_KICKSTART) or (epoch >= XI_KICKSTART_EPOCHS):
        return 0.0
    return float(LAMBDA_XI_KICKSTART * (1.0 - epoch / max(1, XI_KICKSTART_EPOCHS)))


def _xi_point_weights(region: torch.Tensor, src_energy: torch.Tensor) -> torch.Tensor:
    w = torch.ones_like(src_energy, dtype=DTYPE)
    nonvac = (region != 0)
    w = torch.where(nonvac, w * float(XI_MATERIAL_WEIGHT_MULT), w)

    if ENABLE_XI_ENERGY_WEIGHT and XI_ENERGY_WEIGHT_BETA > 0.0:
        e = src_energy.detach()
        e = e / (e.mean().clamp_min(1e-12))
        w = w * (1.0 + float(XI_ENERGY_WEIGHT_BETA) * e)

    return w


def evaluate_physics_metric(
    model: MaxwellGFGPINN,
    loader: DataLoader,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
    seed: int
) -> Dict[str, float]:
    """
    Deterministic physics metric:
      val_phys_total = w_curl*phys_curl + DIV_WEIGHT_EVAL*phys_div + phys_xi
    plus diagnostics: mean(|Xi|) and mean(Z) per region.
    """
    model.eval()

    total_curl = 0.0
    total_div = 0.0
    total_xi = 0.0
    count = 0

    reg_counts = {0: 0, 1: 0, 2: 0}
    reg_xi_abs_sum = {0: 0.0, 1: 0.0, 2: 0.0}
    reg_z_sum = {0: 0.0, 1: 0.0, 2: 0.0}
    reg_z2_sum = {0: 0.0, 1: 0.0, 2: 0.0}

    g = None
    if PHYS_EVAL_DETERMINISTIC:
        g = torch.Generator(device=DEVICE)
        g.manual_seed(seed)

    # IMPORTANT: we need gradients for physics evaluation
    with torch.enable_grad():
        for batch in loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            omega = batch["omega"].to(DEVICE, dtype=DTYPE)
            eps   = batch["eps"].to(DEVICE, dtype=DTYPE)
            mu    = batch["mu"].to(DEVICE, dtype=DTYPE)
            near  = batch["near_if"].to(DEVICE)
            region = batch["region"].to(DEVICE)

            B = coords.shape[0]
            k = min(PHYS_EVAL_SUBSAMPLE_PER_BATCH, B)

            if k < B:
                if g is None:
                    idx = torch.randperm(B, device=DEVICE)[:k]
                else:
                    idx = torch.randperm(B, generator=g, device=DEVICE)[:k]
                coords_p = coords[idx]
                params_p = params[idx]
                omega_p  = omega[idx]
                eps_p    = eps[idx]
                mu_p     = mu[idx]
                near_p   = near[idx]
                region_p = region[idx]
            else:
                coords_p, params_p, omega_p, eps_p, mu_p, near_p, region_p = coords, params, omega, eps, mu, near, region

            mask = _mask_bulk(coords_p, near_p, coord_min, coord_max)
            if not mask.any():
                continue

            coords_phys = coords_p[mask].clone().detach().requires_grad_(True)
            params_phys = params_p[mask]
            omega_phys  = omega_p[mask]
            eps_phys    = eps_p[mask]
            mu_phys     = mu_p[mask]
            region_phys = region_p[mask]

            pred12, xi = model(coords_phys, params_phys)
            E_re, E_im, H_re, H_im = split_fields(pred12)
            Z = model.Z(xi)

            resM = maxwell_residuals_with_Z(
                E_re, E_im, H_re, H_im,
                coords_phys, omega_phys, eps_phys, mu_phys,
                Z=Z, s=PHASOR_S,
                create_graph=False
            )
            curl_res = resM[:, :12]
            div_res  = resM[:, 12:]

            curl_per = (curl_res ** 2).mean(dim=1)
            div_per  = (div_res ** 2).mean(dim=1)

            r_xi, aux = xi_residual(
                xi, coords_phys, eps_phys, mu_phys,
                E_re, E_im, H_re, H_im,
                m2=model.m2(), kappa=model.kappa,
                create_graph=False
            )
            xi_per = (r_xi ** 2)

            total_curl += float(curl_per.sum().item())
            total_div  += float(div_per.sum().item())
            total_xi   += float(xi_per.sum().item())
            count += int(curl_per.numel())

            for rid in (0, 1, 2):
                msk = (region_phys == rid)
                if msk.any():
                    reg_counts[rid] += int(msk.sum().item())
                    reg_xi_abs_sum[rid] += float(xi[msk].abs().sum().item())
                    zvals = Z[msk].squeeze(-1)
                    reg_z_sum[rid] += float(zvals.sum().item())
                    reg_z2_sum[rid] += float((zvals * zvals).sum().item())

    if count == 0:
        return {"phys_total": float("inf"), "phys_curl": float("inf"), "phys_div": float("inf"), "phys_xi": float("inf")}

    phys_curl = total_curl / count
    phys_div  = total_div  / count
    phys_xi   = total_xi   / count
    phys_total = CURL_WEIGHT * phys_curl + float(DIV_WEIGHT_EVAL) * phys_div + phys_xi

    region_stats = {}
    for rid in (0, 1, 2):
        c = max(1, reg_counts[rid])
        xi_abs_mean = reg_xi_abs_sum[rid] / c
        z_mean = reg_z_sum[rid] / c
        z_var = max(0.0, (reg_z2_sum[rid] / c) - z_mean * z_mean)
        z_std = math.sqrt(z_var)
        region_stats[rid] = {"xi_abs_mean": xi_abs_mean, "z_mean": z_mean, "z_std": z_std, "count": reg_counts[rid]}

    return {
        "phys_total": phys_total,
        "phys_curl": phys_curl,
        "phys_div": phys_div,
        "phys_xi": phys_xi,
        "region_stats": region_stats,
    }


# -------------------------
# Warm-start helper
# -------------------------

def warmstart_from_maxwell(model_gfg: MaxwellGFGPINN, maxwell_ckpt_path: str) -> None:
    ckpt = torch.load(maxwell_ckpt_path, map_location=DEVICE)
    if "model" not in ckpt:
        raise RuntimeError(f"Maxwell checkpoint missing 'model' key: {maxwell_ckpt_path}")

    src_sd = ckpt["model"]
    dst_sd = model_gfg.state_dict()

    copied = 0
    skipped = 0
    for k, v in src_sd.items():
        if (k in dst_sd) and (dst_sd[k].shape == v.shape):
            dst_sd[k].copy_(v)
            copied += 1
        else:
            skipped += 1

    def _last_linear_key(sd: Dict[str, torch.Tensor], prefix: str) -> Optional[str]:
        cand = []
        for k in sd.keys():
            if k.startswith(prefix) and k.endswith(".weight"):
                cand.append(k)
        if not cand:
            return None
        def _idx(k: str) -> int:
            try:
                mid = k[len(prefix):].split(".")[0]
                return int(mid)
            except Exception:
                return -1
        cand.sort(key=_idx)
        return cand[-1]

    src_w_key = _last_linear_key(src_sd, "net.")
    dst_w_key = _last_linear_key(dst_sd, "net.")
    if src_w_key and dst_w_key:
        src_b_key = src_w_key[:-6] + ".bias"
        dst_b_key = dst_w_key[:-6] + ".bias"

        if (src_w_key in src_sd) and (dst_w_key in dst_sd):
            sw = src_sd[src_w_key]
            dw = dst_sd[dst_w_key]
            if sw.ndim == 2 and dw.ndim == 2 and sw.shape[0] == 12 and dw.shape[0] == 13 and sw.shape[1] == dw.shape[1]:
                dw[:12].copy_(sw)
        if (src_b_key in src_sd) and (dst_b_key in dst_sd):
            sb = src_sd[src_b_key]
            db = dst_sd[dst_b_key]
            if sb.ndim == 1 and db.ndim == 1 and sb.shape[0] == 12 and db.shape[0] == 13:
                db[:12].copy_(sb)

    model_gfg.load_state_dict(dst_sd, strict=True)
    print(f"[warmstart] copied {copied} tensors (skipped {skipped}); copied first 12 rows of final layer if applicable.")


# =========================
# Main
# =========================

def main() -> None:
    seed_everything(SEED)
    ensure_dir(OUT_DIR)

    train_ds = FieldsEnrichedDataset(TRAIN_CSV)
    val_ds   = FieldsEnrichedDataset(VAL_CSV)

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_mem)

    coord_min_np = train_ds.coords.min(axis=0)
    coord_max_np = train_ds.coords.max(axis=0)
    coord_min = torch.tensor(coord_min_np, device=DEVICE, dtype=DTYPE)
    coord_max = torch.tensor(coord_max_np, device=DEVICE, dtype=DTYPE)

    std_path = os.path.join(OUT_DIR, "standardizers.json")
    if _path_exists(INIT_FROM_MAXWELL_STDS):
        coord_std, param_std = load_standardizers(INIT_FROM_MAXWELL_STDS, device=DEVICE)
        print(f"[init] loaded standardizers: {INIT_FROM_MAXWELL_STDS}")
        save_standardizers(std_path, coord_std, param_std)
    else:
        coord_std_cpu = fit_standardizer(train_loader, key="coords", device=STD_FIT_DEVICE)
        param_std_cpu = fit_standardizer(train_loader, key="params", device=STD_FIT_DEVICE)
        coord_std = Standardizer(mean=coord_std_cpu.mean.to(DEVICE), std=coord_std_cpu.std.to(DEVICE))
        param_std = Standardizer(mean=param_std_cpu.mean.to(DEVICE), std=param_std_cpu.std.to(DEVICE))
        save_standardizers(std_path, coord_std, param_std)
        print(f"[init] fitted + saved standardizers: {std_path}")

    model = MaxwellGFGPINN(coord_std=coord_std, param_std=param_std).to(DEVICE)

    # Freeze m2 early (safety)
    if M2_UNFREEZE_EPOCH > 0:
        model.log_m2.requires_grad_(False)

    # Optimizer with separate LR for log_m2
    base_params = []
    for n, p in model.named_parameters():
        if n == "log_m2":
            continue
        base_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": float(LR_WARMUP), "weight_decay": float(WEIGHT_DECAY)},
            {"params": [model.log_m2], "lr": float(LR_WARMUP) * float(M2_LR_MULT), "weight_decay": 0.0},
        ],
        lr=float(LR_WARMUP),
        weight_decay=float(WEIGHT_DECAY),
    )

    start_epoch = 0

    last_path = os.path.join(OUT_DIR, "last.pt")
    if RESUME_FROM_LAST and os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=DEVICE)
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=True)
        if "opt" in ckpt:
            try:
                opt.load_state_dict(ckpt["opt"])
            except Exception as e:
                print(f"[resume] WARNING: optimizer state load failed (likely param-group mismatch). Reinitializing optimizer. err={e}")
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        print(f"[resume] resumed from {last_path} at epoch {start_epoch}")
    else:
        if _path_exists(INIT_FROM_MAXWELL_CKPT):
            warmstart_from_maxwell(model, INIT_FROM_MAXWELL_CKPT)
            print(f"[init] warm-started from Maxwell checkpoint: {INIT_FROM_MAXWELL_CKPT}")

    # Ensure m2 freeze state is consistent with resumed epoch
    if start_epoch < M2_UNFREEZE_EPOCH:
        model.log_m2.requires_grad_(False)
    else:
        model.log_m2.requires_grad_(True)

    init_rmse = evaluate_rmse(model, val_loader)
    init_phys = evaluate_physics_metric(model, val_loader, coord_min, coord_max, seed=SEED)
    init_phys_total = init_phys["phys_total"]

    torch.save({
        "epoch": start_epoch - 1,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "val_rmse": init_rmse,
        "val_phys_total": init_phys_total,
        "val_phys_curl": init_phys["phys_curl"],
        "val_phys_div": init_phys["phys_div"],
        "val_phys_xi": init_phys["phys_xi"],
        "alpha": float(model.alpha.detach().cpu()),
        "kappa": float(model.kappa.detach().cpu()),
        "m2": float(model.m2().detach().cpu()),
        "log_m2": float(model.log_m2.detach().cpu()),
        "note": "init baseline before training in this run",
    }, os.path.join(OUT_DIR, "init.pt"))

    print(
        f"[init] val_rmse={init_rmse:.6e} "
        f"val_phys_total={init_phys_total:.6e} "
        f"(curl={init_phys['phys_curl']:.6e}, div={init_phys['phys_div']:.6e}, xi={init_phys['phys_xi']:.6e}) "
        f"alpha={float(model.alpha.detach().cpu()):.3e} "
        f"kappa={float(model.kappa.detach().cpu()):.3e} "
        f"m2={float(model.m2().detach().cpu()):.3e} "
        f"log_m2={float(model.log_m2.detach().cpu()):.3e} "
        f"m2_trainable={bool(model.log_m2.requires_grad)}"
    )

    best_phys = init_phys_total
    best_epoch = start_epoch - 1
    epochs_since_improve = 0

    t_start = time.time()

    for epoch in range(start_epoch, EPOCHS):
        model.train()

        # Unfreeze m2 at the chosen time
        if epoch == M2_UNFREEZE_EPOCH:
            model.log_m2.requires_grad_(True)
            print(f"[m2] unfreezing log_m2 at epoch {epoch} (lr_mult={M2_LR_MULT})")

        # LR schedule
        if epoch == WARMUP_EPOCHS:
            opt.param_groups[0]["lr"] = float(LR_AFTER_WARMUP)
            opt.param_groups[1]["lr"] = float(LR_AFTER_WARMUP) * float(M2_LR_MULT)

        w_maxw_nom = physics_weight(epoch, LAMBDA_MAXWELL_MAX)
        w_xi_nom   = physics_weight(epoch, LAMBDA_XI_MAX)
        ratio_now  = target_phys_data_ratio(epoch)
        div_w_train = div_weight_schedule(epoch)
        w_kick = _kickstart_weight(epoch)

        run_data = 0.0
        run_maxw = 0.0
        run_xi   = 0.0
        run_reg_vac = 0.0
        run_bc = 0.0
        run_smooth = 0.0
        run_zneg = 0.0
        run_m2prior = 0.0
        run_w_scale = 0.0
        n_batches = 0

        for batch in train_loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            y      = batch["y"].to(DEVICE, dtype=DTYPE)
            omega  = batch["omega"].to(DEVICE, dtype=DTYPE)
            eps    = batch["eps"].to(DEVICE, dtype=DTYPE)
            mu     = batch["mu"].to(DEVICE, dtype=DTYPE)
            near   = batch["near_if"].to(DEVICE)
            region = batch["region"].to(DEVICE)

            opt.zero_grad(set_to_none=True)

            pred12, xi = model(coords, params)

            loss_data = torch.mean((pred12 - y) ** 2)

            # Regularize Xi in vacuum
            loss_reg_vac = torch.tensor(0.0, device=DEVICE)
            is_vac = (region == 0)
            if is_vac.any():
                loss_reg_vac = torch.mean((xi[is_vac] ** 2))

            # Dirichlet prior on boundary band (Xi ≈ 0 near ROI boundary)
            loss_bc = torch.tensor(0.0, device=DEVICE)
            if LAMBDA_XI_BC > 0.0:
                bmask = _mask_boundary_band(coords, coord_min, coord_max)
                if bmask.any():
                    loss_bc = torch.mean((xi[bmask] ** 2))

            # Optional smoothness: ||∇Xi||^2
            loss_smooth = torch.tensor(0.0, device=DEVICE)
            if ENABLE_XI_SMOOTH and (LAMBDA_XI_SMOOTH > 0.0):
                coords_g = coords.clone().detach().requires_grad_(True)
                _pred12g, xig = model(coords_g, params)
                gx = grad_scalar(xig.squeeze(-1), coords_g, create_graph=True)
                loss_smooth = torch.mean(torch.sum(gx * gx, dim=-1))

            # Optional kick-start: encourage |Xi| ≈ XI_TARGET_ABS in non-vacuum early
            loss_kick = torch.tensor(0.0, device=DEVICE)
            if w_kick > 0.0:
                nonvac = (region != 0)
                if nonvac.any():
                    loss_kick = torch.mean((xi[nonvac].abs() - float(XI_TARGET_ABS)) ** 2)

            # Z negativity penalty (optional safety)
            loss_zneg = torch.tensor(0.0, device=DEVICE)
            if LAMBDA_Z_NEG_PENALTY > 0.0:
                Z = model.Z(xi)
                neg = torch.relu(float(Z_NEG_MARGIN) - Z)
                loss_zneg = torch.mean(neg * neg)

            # m2 prior (weak)
            loss_m2_prior = torch.tensor(0.0, device=DEVICE)
            if ENABLE_M2_PRIOR and (LAMBDA_M2_PRIOR > 0.0):
                loss_m2_prior = (model.log_m2 - float(LOG_M2_PRIOR)) ** 2

            loss_maxw = torch.tensor(0.0, device=DEVICE)
            loss_xi = torch.tensor(0.0, device=DEVICE)

            # Physics losses (bulk only, subsampled)
            if (w_maxw_nom > 0.0) or (w_xi_nom > 0.0):
                B = coords.shape[0]
                if PHYS_SUBSAMPLE < B:
                    idx = torch.randperm(B, device=DEVICE)[:PHYS_SUBSAMPLE]
                    coords_p = coords[idx]
                    params_p = params[idx]
                    omega_p  = omega[idx]
                    eps_p    = eps[idx]
                    mu_p     = mu[idx]
                    near_p   = near[idx]
                    region_p = region[idx]
                else:
                    coords_p, params_p, omega_p, eps_p, mu_p, near_p, region_p = coords, params, omega, eps, mu, near, region

                mask = _mask_bulk(coords_p, near_p, coord_min, coord_max)
                if mask.any():
                    coords_phys = coords_p[mask].clone().detach().requires_grad_(True)
                    params_phys = params_p[mask]
                    omega_phys  = omega_p[mask]
                    eps_phys    = eps_p[mask]
                    mu_phys     = mu_p[mask]
                    region_phys = region_p[mask]

                    pred_phys12, xi_phys = model(coords_phys, params_phys)
                    E_re, E_im, H_re, H_im = split_fields(pred_phys12)
                    Z = model.Z(xi_phys)

                    resM = maxwell_residuals_with_Z(
                        E_re, E_im, H_re, H_im,
                        coords_phys, omega_phys, eps_phys, mu_phys,
                        Z=Z, s=PHASOR_S,
                        create_graph=True
                    )
                    curl_res = resM[:, :12]
                    div_res  = resM[:, 12:]
                    loss_maxw = (CURL_WEIGHT * torch.mean(curl_res ** 2) +
                                 div_w_train * torch.mean(div_res ** 2))

                    r_xi, aux = xi_residual(
                        xi_phys, coords_phys, eps_phys, mu_phys,
                        E_re, E_im, H_re, H_im,
                        m2=model.m2(), kappa=model.kappa,
                        create_graph=True
                    )

                    w_pts = _xi_point_weights(region_phys, aux["src"]).to(DEVICE)
                    w_pts = w_pts / (w_pts.mean().clamp_min(1e-12))
                    loss_xi = torch.mean(w_pts * (r_xi ** 2))

            # Physics cap: scale both Maxwell and Xi together so they don't overpower data
            phys_total_det = (w_maxw_nom * loss_maxw.detach()) + (w_xi_nom * loss_xi.detach())
            w_scale = 1.0
            if (w_maxw_nom > 0.0 or w_xi_nom > 0.0) and (phys_total_det.item() > 0.0):
                max_phys_term = ratio_now * (LAMBDA_DATA * loss_data.detach())
                w_scale = float((max_phys_term / (phys_total_det + 1e-12)).clamp(max=1.0).item())

            w_maxw_eff = w_scale * w_maxw_nom
            w_xi_eff   = w_scale * w_xi_nom

            loss = (
                (LAMBDA_DATA * loss_data) +
                (w_maxw_eff * loss_maxw) +
                (w_xi_eff * loss_xi) +
                (LAMBDA_XI_REG_VAC * loss_reg_vac) +
                (LAMBDA_XI_BC * loss_bc) +
                (LAMBDA_XI_SMOOTH * loss_smooth if ENABLE_XI_SMOOTH else 0.0) +
                (w_kick * loss_kick) +
                (LAMBDA_Z_NEG_PENALTY * loss_zneg) +
                (LAMBDA_M2_PRIOR * loss_m2_prior)
            )

            loss.backward()

            if GRAD_CLIP is not None and GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            opt.step()

            # Clamp log_m2 range (hard safety)
            with torch.no_grad():
                model.log_m2.clamp_(float(LOG_M2_MIN), float(LOG_M2_MAX))

            run_data += float(loss_data.item())
            run_maxw += float(loss_maxw.item())
            run_xi   += float(loss_xi.item())
            run_reg_vac += float(loss_reg_vac.item())
            run_bc += float(loss_bc.item())
            run_smooth += float(loss_smooth.item())
            run_zneg += float(loss_zneg.item())
            run_m2prior += float(loss_m2_prior.item())
            run_w_scale += float(w_scale)
            n_batches += 1

        val_rmse = evaluate_rmse(model, val_loader)
        val_phys = evaluate_physics_metric(model, val_loader, coord_min, coord_max, seed=SEED)
        val_phys_total = val_phys["phys_total"]

        improved = (val_phys_total < (best_phys - EARLY_STOP_MIN_DELTA))
        if improved:
            best_phys = val_phys_total
            best_epoch = epoch
            epochs_since_improve = 0

            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "best_val_phys_total": best_phys,
                "best_val_rmse": val_rmse,
                "val_phys_curl": val_phys["phys_curl"],
                "val_phys_div": val_phys["phys_div"],
                "val_phys_xi": val_phys["phys_xi"],
                "region_stats": val_phys["region_stats"],
                "alpha": float(model.alpha.detach().cpu()),
                "kappa": float(model.kappa.detach().cpu()),
                "m2": float(model.m2().detach().cpu()),
                "log_m2": float(model.log_m2.detach().cpu()),
            }, os.path.join(OUT_DIR, "best.pt"))
        else:
            epochs_since_improve += 1

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "val_rmse": val_rmse,
            "val_phys_total": val_phys_total,
            "val_phys_curl": val_phys["phys_curl"],
            "val_phys_div": val_phys["phys_div"],
            "val_phys_xi": val_phys["phys_xi"],
            "region_stats": val_phys["region_stats"],
            "alpha": float(model.alpha.detach().cpu()),
            "kappa": float(model.kappa.detach().cpu()),
            "m2": float(model.m2().detach().cpu()),
            "log_m2": float(model.log_m2.detach().cpu()),
        }, os.path.join(OUT_DIR, "last.pt"))

        if epoch % 25 == 0 or epoch == EPOCHS - 1:
            elapsed = time.time() - t_start
            avg = lambda x: x / max(1, n_batches)
            lr_base = opt.param_groups[0]["lr"]
            lr_m2 = opt.param_groups[1]["lr"]

            rs = val_phys["region_stats"]
            def _rs_line(rid: int, name: str) -> str:
                s = rs.get(rid, {})
                return f"{name}:|Xi|={s.get('xi_abs_mean', float('nan')):.3e} Z={s.get('z_mean', float('nan')):.3e}±{s.get('z_std', float('nan')):.3e} n={s.get('count', 0)}"

            print(
                f"[epoch {epoch:04d}] "
                f"loss_data={avg(run_data):.4e} "
                f"loss_maxw={avg(run_maxw):.4e} "
                f"loss_xi={avg(run_xi):.4e} "
                f"vac_reg={avg(run_reg_vac):.2e} "
                f"bc={avg(run_bc):.2e} "
                f"smooth={avg(run_smooth):.2e} "
                f"m2prior={avg(run_m2prior):.2e} "
                f"w_maxw={w_maxw_nom:.3f} w_xi={w_xi_nom:.3f} "
                f"w_scale={avg(run_w_scale):.3f} cap_ratio={ratio_now:.2f} div_w={div_w_train:.3f} "
                f"val_rmse={val_rmse:.4e} "
                f"val_phys_total={val_phys_total:.4e} "
                f"(curl={val_phys['phys_curl']:.2e}, div={val_phys['phys_div']:.2e}, xi={val_phys['phys_xi']:.2e}) "
                f"best_phys={best_phys:.4e} "
                f"alpha={float(model.alpha.detach().cpu()):.2e} "
                f"kappa={float(model.kappa.detach().cpu()):.2e} "
                f"m2={float(model.m2().detach().cpu()):.2e} "
                f"log_m2={float(model.log_m2.detach().cpu()):.2e} "
                f"lr={lr_base:.2e} (m2_lr={lr_m2:.2e}) "
                f"(pat={epochs_since_improve}/{EARLY_STOP_PATIENCE}, best_ep={best_epoch}) "
                f"m2_trainable={bool(model.log_m2.requires_grad)} "
                f"({_rs_line(0,'vac')} | {_rs_line(1,'diel')} | {_rs_line(2,'mag')}) "
                f"({elapsed/60:.1f} min)"
            )

        if EARLY_STOPPING and epoch >= EARLY_STOP_START_EPOCH:
            if epochs_since_improve >= EARLY_STOP_PATIENCE:
                print(
                    f"[early_stop] stopping at epoch {epoch} "
                    f"(no val_phys_total improvement >= {EARLY_STOP_MIN_DELTA} "
                    f"for {EARLY_STOP_PATIENCE} epochs). best_phys={best_phys:.6e} at epoch {best_epoch}"
                )
                break

    print(f"[done] best val_phys_total: {best_phys:.6e} (epoch {best_epoch})")
    print(f"Saved init: {os.path.join(OUT_DIR, 'init.pt')}")
    print(f"Saved best: {os.path.join(OUT_DIR, 'best.pt')}")
    print(f"Saved last: {os.path.join(OUT_DIR, 'last.pt')}")
    print(f"Saved stds: {os.path.join(OUT_DIR, 'standardizers.json')}")


if __name__ == "__main__":
    main()
