#!/usr/bin/env python3
"""
train_pinn_gfg_v3.py (IMPACT-enabled)

Identifiable Xi plan:

(2) Xi PDE uses DATASET FIELDS (y) as source, not predicted fields.
(3) Separate Xi trunk (its own MLP) so Xi has capacity even if E/H is frozen.
(4) Two-stage schedule:
    Stage A: FIX kappa, m2 -> solve Xi
    Stage B: UNFREEZE kappa/m2 with weak priors (optional)
(5) IMPACT TEST (enabled by default):
    - Load best Xi solution (best val_xi)
    - Freeze Xi, kappa, m2
    - Unfreeze E/H (tiny LR + drift penalty)
    - Train E/H with DATA loss + Maxwell physics using Z(Xi)
    - Compare val_rmse vs baseline Maxwell RMSE
    - Monitor maxwell_std (Z=1) vs maxwell_ghost (Z(Xi)) and drift

Outputs:
- init.pt
- best_xi.pt (best val_xi)
- best.pt    (alias of best_xi.pt for compatibility)
- best_impact.pt (best val_rmse during IMPACT under physics gate)
- last.pt
- standardizers.json
"""

from __future__ import annotations

import os
import math
import json
import time
import copy
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =========================
# CONFIG
# =========================

DATA_DIR = "./dataset_final_enriched"
TRAIN_CSV = os.path.join(DATA_DIR, "fields_train_enriched.csv")
VAL_CSV   = os.path.join(DATA_DIR, "fields_val_enriched.csv")

OUT_DIR = "./Ghost_runs_identXi_v4"
SEED = 1337

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

# ---- Init from checkpoint ----
INIT_FROM_GFG_CKPT = "./Ghost_runs_identXi_v3/best.pt"
INIT_FROM_GFG_STDS = "./Ghost_runs_identXi_v3/standardizers.json"

INIT_FROM_MAXWELL_CKPT = "./Maxwell_best.pt"
INIT_FROM_MAXWELL_STDS = "./Maxwell_Best_standardizers.json"

RESUME_FROM_LAST = False

# ---- Training staging ----
STAGE_A_EPOCHS = 250   # FIX kappa,m2 -> solve Xi
STAGE_B_EPOCHS = 250   # unfreeze kappa/m2 weak priors (optional)

# IMPORTANT: enable IMPACT by default (this is the whole point of the final comparison)
IMPACT_EPOCHS  = 150   # set >0 to run impact test training

EPOCHS = STAGE_A_EPOCHS + STAGE_B_EPOCHS + IMPACT_EPOCHS

BATCH_SIZE = 1024
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0

# Base LR (Xi)
LR_XI = 1e-4

# LR for kappa/m2 when unfrozen (Stage B)
LR_KAPPA = 2e-5
LR_M2    = 1e-5

# Impact stage (fields fine-tune) LR
LR_FIELDS = 2e-5

# ---- Fourier features ----
FF_NUM_FREQ = 64
FF_SCALE = 3.0

# ---- Networks ----
HIDDEN_FIELDS = 256
DEPTH_FIELDS  = 6

HIDDEN_XI = 256
DEPTH_XI  = 6

ACTIVATION = "tanh"

# ---- Physics masks ----
EXCLUDE_BOUNDARY_FROM_PHYS = True
BOUNDARY_BAND = 0.25

# Maxwell: optionally exclude interface (keep for stability)
EXCLUDE_INTERFACE_FROM_MAXWELL_PHYS = True

# ---- Sampling ----
PHYS_SUBSAMPLE = 1024
PHYS_EVAL_SUBSAMPLE_PER_BATCH = 512

PHYS_MIN_NONVAC = 256
PHYS_EVAL_MIN_NONVAC = 128

# ---- Xi interface inclusion + oversampling ----
XI_USE_GEOM_INTERFACE_INFER = True
GEOM_INTERFACE_BAND_ABS = 0.05
XI_MIN_NEAR_IF = 256
XI_EVAL_MIN_NEAR_IF = 128

# ---- Loss weights ----
LAMBDA_DATA_STAGE_AB = 0.0
LAMBDA_DATA_IMPACT   = 1.0

LAMBDA_XI_PDE = 0.60

LAMBDA_XI_REG_VAC = 2e-4
LAMBDA_XI_BC      = 3e-4
ENABLE_XI_SMOOTH  = True
LAMBDA_XI_SMOOTH  = 5e-6

XI_MATERIAL_WEIGHT_MULT = 100.0
ENABLE_XI_ENERGY_WEIGHT = True
XI_ENERGY_WEIGHT_BETA   = 0.80

# ---- Ghost coupling Z(xi) ----
Z_FORM = "exp"  # exp guarantees positivity

ALPHA_INIT = 1e-2
ENABLE_ALPHA_TRAIN_IMPACT = True
LR_ALPHA = 1e-5
LAMBDA_ALPHA_PRIOR = 0.0
ALPHA_PRIOR_VALUE = 1e-2

# ---- Stage A fixed values ----
STAGE_A_FIX_KAPPA = True
KAPPA_A = 1e-2

STAGE_A_FIX_M2 = True
M2_A = 1.0

# ---- Stage B unfreeze ----
STAGE_B_TRAIN_KAPPA = True
STAGE_B_TRAIN_M2    = True

ENABLE_KAPPA_PRIOR_B = True
LOG_KAPPA_PRIOR_B = math.log(KAPPA_A)
LAMBDA_KAPPA_PRIOR_B = 1e-6

ENABLE_M2_PRIOR_B = True
LOG_M2_PRIOR_B = math.log(M2_A)
LAMBDA_M2_PRIOR_B = 1e-6

LOG_M2_MIN = -8.0
LOG_M2_MAX = +6.0

# ---- Early stop ----
# Xi early-stop is ONLY relevant if you are NOT running IMPACT.
EARLY_STOPPING_XI = True
EARLY_STOP_PATIENCE_XI = 200
EARLY_STOP_MIN_DELTA_XI = 1e-7
EARLY_STOP_START_EPOCH_XI = 25

# Impact early stop (based on RMSE improvement under physics gate)
EARLY_STOPPING_IMPACT = True
EARLY_STOP_PATIENCE_IMPACT = 60
EARLY_STOP_MIN_DELTA_IMPACT = 1e-6
EARLY_STOP_START_IMPACT_EPOCHS = 10  # relative to impact start

# ---- Maxwell physics (impact) ----
PHASOR_S = +1
CURL_WEIGHT = 1.0
DIV_WEIGHT_EVAL = 0.05

LAMBDA_MAXWELL_IMPACT = 0.05
LAMBDA_FIELDS_DRIFT = 0.10

# Gate: do not accept improvements if maxwell_std worsens too much
BEST_GATE_MAXWELL_REL_TOL = 0.05

STD_FIT_DEVICE = "cpu"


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
        mean=torch.tensor(payload["coord_mean"], device=device, dtype=torch.float32),
        std=torch.tensor(payload["coord_std"], device=device, dtype=torch.float32),
    )
    param = Standardizer(
        mean=torch.tensor(payload["param_mean"], device=device, dtype=torch.float32),
        std=torch.tensor(payload["param_std"], device=device, dtype=torch.float32),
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
# Model (two trunks)
# =========================

def make_mlp(in_dim: int, out_dim: int, hidden: int, depth: int, activation: str) -> nn.Sequential:
    if activation.lower() == "tanh":
        act = nn.Tanh()
    elif activation.lower() in ("silu", "swish"):
        act = nn.SiLU()
    elif activation.lower() == "gelu":
        act = nn.GELU()
    else:
        raise ValueError(f"Unknown activation: {activation}")

    layers: List[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        layers.append(act)
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def inv_softplus(x: float) -> float:
    return float(math.log(max(1e-12, math.expm1(x))))


class MaxwellGFGPINN(nn.Module):
    def __init__(self, coord_std: Standardizer, param_std: Standardizer):
        super().__init__()
        self.coord_std = coord_std
        self.param_std = param_std
        self.ff = FourierFeatures(in_dim=3, num_freq=FF_NUM_FREQ, scale=FF_SCALE, seed=SEED)

        ff_dim = 2 * FF_NUM_FREQ
        in_dim = ff_dim + 3 + int(param_std.mean.numel())

        self.trunk_fields = make_mlp(in_dim, out_dim=HIDDEN_FIELDS, hidden=HIDDEN_FIELDS, depth=DEPTH_FIELDS, activation=ACTIVATION)
        self.head_fields  = nn.Linear(HIDDEN_FIELDS, 12)

        self.trunk_xi = make_mlp(in_dim, out_dim=HIDDEN_XI, hidden=HIDDEN_XI, depth=DEPTH_XI, activation=ACTIVATION)
        self.head_xi  = nn.Linear(HIDDEN_XI, 1)

        self.alpha_raw = nn.Parameter(torch.tensor(inv_softplus(float(ALPHA_INIT)), dtype=torch.float32))
        self.kappa_raw = nn.Parameter(torch.tensor(inv_softplus(float(KAPPA_A)), dtype=torch.float32))
        self.log_m2    = nn.Parameter(torch.tensor(float(math.log(float(M2_A))), dtype=torch.float32))

    def _features(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> torch.Tensor:
        coords_n = self.coord_std.normalize(coords_phys)
        params_n = self.param_std.normalize(params_raw)
        ff = self.ff(coords_n)
        return torch.cat([ff, coords_n, params_n], dim=-1)

    def forward(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._features(coords_phys, params_raw)
        hf = self.trunk_fields(x)
        hx = self.trunk_xi(x)
        fields12 = self.head_fields(hf)
        xi = self.head_xi(hx)
        return fields12, xi

    def forward_fields(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> torch.Tensor:
        x = self._features(coords_phys, params_raw)
        hf = self.trunk_fields(x)
        return self.head_fields(hf)

    def forward_xi(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> torch.Tensor:
        x = self._features(coords_phys, params_raw)
        hx = self.trunk_xi(x)
        return self.head_xi(hx)

    def alpha(self) -> torch.Tensor:
        return F.softplus(self.alpha_raw) + 1e-8

    def kappa(self) -> torch.Tensor:
        return F.softplus(self.kappa_raw) + 1e-8

    def m2(self) -> torch.Tensor:
        return torch.exp(self.log_m2)

    def Z(self, xi: torch.Tensor) -> torch.Tensor:
        if Z_FORM.lower() == "exp":
            return torch.exp(self.alpha() * xi)
        if Z_FORM.lower() == "linear":
            return 1.0 + self.alpha() * xi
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


def laplacian(u: torch.Tensor, coords: torch.Tensor, create_graph: bool) -> torch.Tensor:
    if u.ndim == 2 and u.shape[1] == 1:
        u = u[:,0]
    gu = grad_scalar(u, coords, create_graph=True)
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

    res = torch.cat([
        r1_re, r1_im,
        r2_re, r2_im,
        divDE_re.unsqueeze(-1), divDE_im.unsqueeze(-1),
        divBH_re.unsqueeze(-1), divBH_im.unsqueeze(-1),
    ], dim=-1)
    return res


# =========================
# Xi residual (uses DATASET fields)
# =========================

def xi_residual_from_dataset_fields(
    xi: torch.Tensor,
    coords: torch.Tensor,
    eps: torch.Tensor,
    mu: torch.Tensor,
    y12_true: torch.Tensor,
    m2: torch.Tensor,
    kappa: torch.Tensor,
    create_graph: bool
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    E_re, E_im, H_re, H_im = split_fields(y12_true)

    E2 = torch.sum(E_re**2 + E_im**2, dim=-1)
    H2 = torch.sum(H_re**2 + H_im**2, dim=-1)

    lap = laplacian(xi, coords, create_graph=create_graph)

    src = (eps.squeeze(-1) * E2) + (mu.squeeze(-1) * H2)
    src_mean = src.mean().detach().clamp_min(1e-12)
    src_norm = src / src_mean

    r = lap - (m2.squeeze() * xi.squeeze(-1)) - (kappa.squeeze() * src_norm)
    return r, {"E2": E2, "H2": H2, "src": src, "src_norm": src_norm, "src_mean": src_mean}


# =========================
# Masking + oversampling
# =========================

def _mask_boundary_band(coords_p: torch.Tensor, coord_min: torch.Tensor, coord_max: torch.Tensor) -> torch.Tensor:
    x, yv, z = coords_p[:, 0], coords_p[:, 1], coords_p[:, 2]
    in_inner = (
        (x  > coord_min[0] + BOUNDARY_BAND) & (x  < coord_max[0] - BOUNDARY_BAND) &
        (yv > coord_min[1] + BOUNDARY_BAND) & (yv < coord_max[1] - BOUNDARY_BAND) &
        (z  > coord_min[2] + BOUNDARY_BAND) & (z  < coord_max[2] - BOUNDARY_BAND)
    )
    return ~in_inner


def _mask_maxwell_bulk(coords_p: torch.Tensor, near_p: torch.Tensor, coord_min: torch.Tensor, coord_max: torch.Tensor) -> torch.Tensor:
    if EXCLUDE_INTERFACE_FROM_MAXWELL_PHYS:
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


# params indices in params_full (PARAM_COLS + pol_bin)
IDX_R_D   = 2
IDX_R_M   = 3
IDX_C_D_X = 4
IDX_C_D_Y = 5
IDX_C_D_Z = 6
IDX_C_M_X = 7
IDX_C_M_Y = 8
IDX_C_M_Z = 9


def geom_near_interface(coords: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    if not XI_USE_GEOM_INTERFACE_INFER:
        return torch.zeros((coords.shape[0],), device=coords.device, dtype=torch.bool)

    band = float(GEOM_INTERFACE_BAND_ABS)

    c_d = params[:, [IDX_C_D_X, IDX_C_D_Y, IDX_C_D_Z]]
    r_d = params[:, IDX_R_D].clamp_min(0.0)
    d_d = torch.linalg.norm(coords - c_d, dim=1) - r_d
    near_d = d_d.abs() < band

    c_m = params[:, [IDX_C_M_X, IDX_C_M_Y, IDX_C_M_Z]]
    r_m = params[:, IDX_R_M].clamp_min(0.0)
    d_m = torch.linalg.norm(coords - c_m, dim=1) - r_m
    near_m = d_m.abs() < band

    return near_d | near_m


def xi_phys_mask_and_near(
    coords: torch.Tensor,
    near_if_csv: torch.Tensor,
    params: torch.Tensor,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    near_geom = geom_near_interface(coords, params) if XI_USE_GEOM_INTERFACE_INFER else torch.zeros_like(near_if_csv)
    near_for_quota = near_if_csv | near_geom

    if EXCLUDE_BOUNDARY_FROM_PHYS:
        x, yv, z = coords[:, 0], coords[:, 1], coords[:, 2]
        bulk = (
            (x  > coord_min[0] + BOUNDARY_BAND) & (x  < coord_max[0] - BOUNDARY_BAND) &
            (yv > coord_min[1] + BOUNDARY_BAND) & (yv < coord_max[1] - BOUNDARY_BAND) &
            (z  > coord_min[2] + BOUNDARY_BAND) & (z  < coord_max[2] - BOUNDARY_BAND)
        )
        mask_xi = bulk
    else:
        mask_xi = torch.ones_like(near_if_csv, dtype=torch.bool)

    return mask_xi, near_for_quota


def _exclude_indices(src: torch.Tensor, exclude: torch.Tensor) -> torch.Tensor:
    if exclude.numel() == 0 or src.numel() == 0:
        return src
    if hasattr(torch, "isin"):
        return src[~torch.isin(src, exclude)]
    return src[(src[:, None] != exclude[None, :]).all(dim=1)]


def subsample_with_nearif_and_nonvac_quota(
    valid_idx: torch.Tensor,
    region_full: torch.Tensor,
    near_full: torch.Tensor,
    k_total: int,
    k_nonvac_min: int,
    k_near_min: int,
    generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    device = valid_idx.device
    n = int(valid_idx.numel())
    if n <= k_total:
        return valid_idx

    def pick(src: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 0 or src.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        perm = torch.randperm(src.numel(), device=device, generator=generator)
        return src[perm[:k]]

    region_valid = region_full[valid_idx]
    near_valid = near_full[valid_idx]

    near_idx = valid_idx[near_valid]
    nonvac_idx = valid_idx[region_valid != 0]

    k_near = min(int(k_near_min), int(near_idx.numel()), int(k_total))
    chosen = pick(near_idx, k_near)

    remaining = int(k_total - chosen.numel())
    if remaining <= 0:
        return chosen[torch.randperm(chosen.numel(), device=device, generator=generator)]

    chosen_nonvac = int((region_full[chosen] != 0).sum().item()) if chosen.numel() else 0
    need_nv = max(0, int(k_nonvac_min) - chosen_nonvac)
    need_nv = min(need_nv, remaining)

    if need_nv > 0 and nonvac_idx.numel() > 0:
        nonvac_rem = _exclude_indices(nonvac_idx, chosen)
        add_nv = pick(nonvac_rem, need_nv)
        chosen = torch.cat([chosen, add_nv], dim=0)
        remaining = int(k_total - chosen.numel())
        if remaining <= 0:
            return chosen[torch.randperm(chosen.numel(), device=device, generator=generator)]

    valid_rem = _exclude_indices(valid_idx, chosen)
    add_rest = pick(valid_rem, remaining)
    out = torch.cat([chosen, add_rest], dim=0)
    return out[torch.randperm(out.numel(), device=device, generator=generator)]


# =========================
# Xi point weighting
# =========================

def _xi_point_weights(region: torch.Tensor, src_energy: torch.Tensor) -> torch.Tensor:
    w = torch.ones_like(src_energy, dtype=DTYPE)
    nonvac = (region != 0)
    w = torch.where(nonvac, w * float(XI_MATERIAL_WEIGHT_MULT), w)

    if ENABLE_XI_ENERGY_WEIGHT and XI_ENERGY_WEIGHT_BETA > 0.0:
        e = src_energy.detach()
        e = e / (e.mean().clamp_min(1e-12))
        w = w * (1.0 + float(XI_ENERGY_WEIGHT_BETA) * e)

    return w


# =========================
# Checkpoint helpers
# =========================

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _path_exists(p: Optional[str]) -> bool:
    return bool(p) and os.path.exists(p)


def safe_torch_load(path: str, map_location=DEVICE):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _copy_matching(dst_sd: Dict[str, torch.Tensor], src_sd: Dict[str, torch.Tensor], keys: List[str]) -> int:
    copied = 0
    with torch.no_grad():
        for k in keys:
            if k in dst_sd and k in src_sd and dst_sd[k].shape == src_sd[k].shape:
                dst_sd[k].copy_(src_sd[k])
                copied += 1
    return copied


def warmstart_fields_from_maxwell(model: MaxwellGFGPINN, ckpt_path: str) -> None:
    ckpt = safe_torch_load(ckpt_path, map_location=DEVICE)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    msd = model.state_dict()
    copied = 0

    if "ff.B" in sd and "ff.B" in msd and sd["ff.B"].shape == msd["ff.B"].shape:
        with torch.no_grad():
            msd["ff.B"].copy_(sd["ff.B"])
        copied += 1

    direct_keys = [k for k in sd.keys() if k.startswith("trunk_fields.") or k.startswith("head_fields.")]
    if len(direct_keys) > 0:
        copied += _copy_matching(msd, sd, direct_keys)
        model.load_state_dict(msd, strict=False)
        print(f"[warmstart] FIELDS direct copied={copied} from {ckpt_path}")
        return

    net_keys = [k for k in sd.keys() if k.startswith("net.")]
    if len(net_keys) == 0:
        model.load_state_dict(msd, strict=False)
        print(f"[warmstart] FIELDS nothing matched (no trunk_fields/head_fields/net) from {ckpt_path}")
        return

    for i in [0, 2, 4, 6, 8, 10]:
        w = f"net.{i}.weight"
        b = f"net.{i}.bias"
        tw = f"trunk_fields.{i}.weight"
        tb = f"trunk_fields.{i}.bias"
        if w in sd and tw in msd and sd[w].shape == msd[tw].shape:
            with torch.no_grad():
                msd[tw].copy_(sd[w])
            copied += 1
        if b in sd and tb in msd and sd[b].shape == msd[tb].shape:
            with torch.no_grad():
                msd[tb].copy_(sd[b])
            copied += 1

    tw_last = "trunk_fields.12.weight"
    tb_last = "trunk_fields.12.bias"
    if tw_last in msd:
        W = msd[tw_last]
        if W.shape[0] == W.shape[1]:
            with torch.no_grad():
                msd[tw_last].zero_()
                msd[tw_last].copy_(torch.eye(W.shape[0], device=W.device, dtype=W.dtype))
            copied += 1
    if tb_last in msd:
        with torch.no_grad():
            msd[tb_last].zero_()
        copied += 1

    if "net.12.weight" in sd and "head_fields.weight" in msd and sd["net.12.weight"].shape == msd["head_fields.weight"].shape:
        with torch.no_grad():
            msd["head_fields.weight"].copy_(sd["net.12.weight"])
        copied += 1
    if "net.12.bias" in sd and "head_fields.bias" in msd and sd["net.12.bias"].shape == msd["head_fields.bias"].shape:
        with torch.no_grad():
            msd["head_fields.bias"].copy_(sd["net.12.bias"])
        copied += 1

    model.load_state_dict(msd, strict=False)
    print(f"[warmstart] FIELDS mapped copied={copied} from {ckpt_path}")


def warmstart_xi_from_ghost(model: MaxwellGFGPINN, ckpt_path: str) -> None:
    ckpt = safe_torch_load(ckpt_path, map_location=DEVICE)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    msd = model.state_dict()
    xi_keys = [k for k in sd.keys() if k.startswith("trunk_xi.") or k.startswith("head_xi.")]
    copied = _copy_matching(msd, sd, xi_keys)
    model.load_state_dict(msd, strict=False)
    print(f"[warmstart] XI copied={copied} from {ckpt_path}")


# =========================
# Eval helpers
# =========================

@torch.no_grad()
def evaluate_rmse_fields(model: MaxwellGFGPINN, loader: DataLoader) -> float:
    model.eval()
    mse = 0.0
    n = 0
    for batch in loader:
        coords = batch["coords"].to(DEVICE, dtype=DTYPE)
        params = batch["params"].to(DEVICE, dtype=DTYPE)
        y = batch["y"].to(DEVICE, dtype=DTYPE)
        pred12 = model.forward_fields(coords, params)
        mse += torch.mean((pred12 - y) ** 2).item() * coords.shape[0]
        n += coords.shape[0]
    mse /= max(1, n)
    return math.sqrt(mse)


@torch.no_grad()
def evaluate_fields_drift_rmse(model: MaxwellGFGPINN, baseline_fields_model: MaxwellGFGPINN, loader: DataLoader) -> float:
    model.eval()
    baseline_fields_model.eval()
    mse = 0.0
    n = 0
    for batch in loader:
        coords = batch["coords"].to(DEVICE, dtype=DTYPE)
        params = batch["params"].to(DEVICE, dtype=DTYPE)
        base_pred = baseline_fields_model.forward_fields(coords, params)
        cur_pred  = model.forward_fields(coords, params)
        mse += torch.mean((cur_pred - base_pred) ** 2).item() * coords.shape[0]
        n += coords.shape[0]
    mse /= max(1, n)
    return math.sqrt(mse)


def evaluate_maxwell_metric(
    model: MaxwellGFGPINN,
    loader: DataLoader,
    coord_min: torch.Tensor,
    coord_max: torch.Tensor,
    seed: int,
    use_ghost_Z: bool
) -> Dict[str, float]:
    model.eval()
    total_curl = 0.0
    total_div = 0.0
    count = 0

    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)

    with torch.enable_grad():
        for batch in loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            omega = batch["omega"].to(DEVICE, dtype=DTYPE)
            eps   = batch["eps"].to(DEVICE, dtype=DTYPE)
            mu    = batch["mu"].to(DEVICE, dtype=DTYPE)
            near  = batch["near_if"].to(DEVICE)

            mask = _mask_maxwell_bulk(coords, near, coord_min, coord_max)
            if not mask.any():
                continue

            valid_idx = torch.where(mask)[0]
            k = min(PHYS_EVAL_SUBSAMPLE_PER_BATCH, int(valid_idx.numel()))
            perm = torch.randperm(valid_idx.numel(), device=DEVICE, generator=g)[:k]
            idx = valid_idx[perm]

            coords_m = coords[idx].clone().detach().requires_grad_(True)
            params_m = params[idx]
            omega_m  = omega[idx]
            eps_m    = eps[idx]
            mu_m     = mu[idx]

            pred12, xi = model(coords_m, params_m)
            E_re, E_im, H_re, H_im = split_fields(pred12)

            Z = model.Z(xi) if use_ghost_Z else torch.ones_like(xi)

            resM = maxwell_residuals_with_Z(
                E_re, E_im, H_re, H_im,
                coords_m, omega_m, eps_m, mu_m,
                Z=Z, s=PHASOR_S,
                create_graph=False
            )
            curl_res = resM[:, :12]
            div_res  = resM[:, 12:]

            curl_per = (curl_res ** 2).mean(dim=1)
            div_per  = (div_res ** 2).mean(dim=1)

            total_curl += float(curl_per.sum().item())
            total_div  += float(div_per.sum().item())
            count += int(curl_per.numel())

    if count == 0:
        return {"curl": float("inf"), "div": float("inf"), "maxwell": float("inf")}

    curl = total_curl / count
    div  = total_div / count
    maxw = CURL_WEIGHT * curl + float(DIV_WEIGHT_EVAL) * div
    return {"curl": float(curl), "div": float(div), "maxwell": float(maxw)}


def evaluate_xi_metric(model: MaxwellGFGPINN, loader: DataLoader, coord_min: torch.Tensor, coord_max: torch.Tensor, seed: int) -> float:
    model.eval()
    total = 0.0
    count = 0

    g = torch.Generator(device=DEVICE)
    g.manual_seed(seed)

    with torch.enable_grad():
        for batch in loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            eps   = batch["eps"].to(DEVICE, dtype=DTYPE)
            mu    = batch["mu"].to(DEVICE, dtype=DTYPE)
            near_csv = batch["near_if"].to(DEVICE)
            region = batch["region"].to(DEVICE)
            y_true = batch["y"].to(DEVICE, dtype=DTYPE)

            mask_xi, near_for_quota = xi_phys_mask_and_near(coords, near_csv, params, coord_min, coord_max)
            if not mask_xi.any():
                continue

            valid_idx = torch.where(mask_xi)[0]
            idx = subsample_with_nearif_and_nonvac_quota(
                valid_idx=valid_idx,
                region_full=region,
                near_full=near_for_quota,
                k_total=min(PHYS_EVAL_SUBSAMPLE_PER_BATCH, int(valid_idx.numel())),
                k_nonvac_min=PHYS_EVAL_MIN_NONVAC,
                k_near_min=XI_EVAL_MIN_NEAR_IF,
                generator=g
            )

            coords_x = coords[idx].clone().detach().requires_grad_(True)
            params_x = params[idx]
            eps_x    = eps[idx]
            mu_x     = mu[idx]
            region_x = region[idx]
            y_x_true = y_true[idx]

            xi_x = model.forward_xi(coords_x, params_x)

            r_xi, aux = xi_residual_from_dataset_fields(
                xi_x, coords_x, eps_x, mu_x, y_x_true,
                m2=model.m2(), kappa=model.kappa(),
                create_graph=False
            )

            w_pts = _xi_point_weights(region_x, aux["src"]).to(DEVICE)
            w_pts = w_pts / (w_pts.mean().clamp_min(1e-12))

            total += float((w_pts * (r_xi ** 2)).sum().item())
            count += int(r_xi.numel())

    if count == 0:
        return float("inf")
    return total / count


# =========================
# Main
# =========================

def main() -> None:
    seed_everything(SEED)
    ensure_dir(OUT_DIR)

    INIT_PATH = os.path.join(OUT_DIR, "init.pt")
    BEST_XI_PATH = os.path.join(OUT_DIR, "best_xi.pt")
    BEST_IMPACT_PATH = os.path.join(OUT_DIR, "best_impact.pt")
    LAST_PATH = os.path.join(OUT_DIR, "last.pt")
    STD_PATH = os.path.join(OUT_DIR, "standardizers.json")

    train_ds = FieldsEnrichedDataset(TRAIN_CSV)
    val_ds   = FieldsEnrichedDataset(VAL_CSV)

    pin_mem = torch.cuda.is_available()
    g_loader = torch.Generator()
    g_loader.manual_seed(SEED)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=pin_mem, generator=g_loader)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_mem)

    coord_min_np = train_ds.coords.min(axis=0)
    coord_max_np = train_ds.coords.max(axis=0)
    coord_min = torch.tensor(coord_min_np, device=DEVICE, dtype=DTYPE)
    coord_max = torch.tensor(coord_max_np, device=DEVICE, dtype=DTYPE)

    # ---- Standardizers ----
    std_src = INIT_FROM_GFG_STDS if _path_exists(INIT_FROM_GFG_STDS) else (INIT_FROM_MAXWELL_STDS if _path_exists(INIT_FROM_MAXWELL_STDS) else None)
    if std_src is not None:
        coord_std, param_std = load_standardizers(std_src, device=DEVICE)
        print(f"[init] loaded standardizers: {std_src}")
        save_standardizers(STD_PATH, coord_std, param_std)
    else:
        coord_std_cpu = fit_standardizer(train_loader, key="coords", device=STD_FIT_DEVICE)
        param_std_cpu = fit_standardizer(train_loader, key="params", device=STD_FIT_DEVICE)
        coord_std = Standardizer(mean=coord_std_cpu.mean.to(DEVICE), std=coord_std_cpu.std.to(DEVICE))
        param_std = Standardizer(mean=param_std_cpu.mean.to(DEVICE), std=param_std_cpu.std.to(DEVICE))
        save_standardizers(STD_PATH, coord_std, param_std)
        print(f"[init] fitted + saved standardizers: {STD_PATH}")

    model = MaxwellGFGPINN(coord_std=coord_std, param_std=param_std).to(DEVICE)

    # ---- Warmstart: FIELDS from Maxwell, XI from Ghost ----
    if _path_exists(INIT_FROM_MAXWELL_CKPT):
        warmstart_fields_from_maxwell(model, INIT_FROM_MAXWELL_CKPT)
        print(f"[init] warm-started FIELDS from {INIT_FROM_MAXWELL_CKPT}")
    else:
        print("[init] Maxwell ckpt not found; fields start random")

    if _path_exists(INIT_FROM_GFG_CKPT):
        warmstart_xi_from_ghost(model, INIT_FROM_GFG_CKPT)
        print(f"[init] warm-started XI from {INIT_FROM_GFG_CKPT}")
    else:
        print("[init] Ghost ckpt not found; Xi starts random")

    # ---- Stage A: FIX kappa/m2 ----
    if STAGE_A_FIX_KAPPA:
        model.kappa_raw.requires_grad_(False)
        with torch.no_grad():
            model.kappa_raw.copy_(torch.tensor(inv_softplus(float(KAPPA_A)), device=DEVICE, dtype=torch.float32))

    if STAGE_A_FIX_M2:
        model.log_m2.requires_grad_(False)
        with torch.no_grad():
            model.log_m2.copy_(torch.tensor(float(math.log(float(M2_A))), device=DEVICE, dtype=torch.float32))

    # Freeze fields in A/B
    model.trunk_fields.requires_grad_(False)
    model.head_fields.requires_grad_(False)

    # Xi trainable in A/B
    model.trunk_xi.requires_grad_(True)
    model.head_xi.requires_grad_(True)

    # alpha only in impact
    model.alpha_raw.requires_grad_(False)

    # Optimizer with param groups
    opt = torch.optim.AdamW(
        [
            {"params": list(model.trunk_xi.parameters()) + list(model.head_xi.parameters()), "lr": float(LR_XI), "weight_decay": float(WEIGHT_DECAY)},
            {"params": [model.kappa_raw], "lr": float(LR_KAPPA), "weight_decay": 0.0},
            {"params": [model.log_m2], "lr": float(LR_M2), "weight_decay": 0.0},
            {"params": list(model.trunk_fields.parameters()) + list(model.head_fields.parameters()), "lr": float(LR_FIELDS), "weight_decay": float(WEIGHT_DECAY)},
            {"params": [model.alpha_raw], "lr": float(LR_ALPHA), "weight_decay": 0.0},
        ],
        lr=float(LR_XI),
        weight_decay=float(WEIGHT_DECAY),
    )

    # Baseline metrics (this is your Maxwell baseline for RMSE)
    baseline_rmse = evaluate_rmse_fields(model, val_loader)
    baseline_std  = evaluate_maxwell_metric(model, val_loader, coord_min, coord_max, seed=SEED, use_ghost_Z=False)
    baseline_gh   = evaluate_maxwell_metric(model, val_loader, coord_min, coord_max, seed=SEED, use_ghost_Z=True)
    baseline_xi   = evaluate_xi_metric(model, val_loader, coord_min, coord_max, seed=SEED)

    baseline_maxwell_std = float(baseline_std["maxwell"])
    baseline_maxwell_ghost = float(baseline_gh["maxwell"])

    print(
        f"[init] baseline_val_rmse={baseline_rmse:.6e} "
        f"maxwell_std={baseline_maxwell_std:.6e} (curl={baseline_std['curl']:.6e}, div={baseline_std['div']:.6e}) "
        f"maxwell_ghost={baseline_maxwell_ghost:.6e} "
        f"val_xi_metric={baseline_xi:.6e} "
        f"alpha={float(model.alpha().detach().cpu()):.3e} "
        f"kappa={float(model.kappa().detach().cpu()):.3e} "
        f"m2={float(model.m2().detach().cpu()):.3e}"
    )

    # Save init
    torch.save(
        {
            "epoch": -1,
            "model": model.state_dict(),
            "baseline_val_rmse": baseline_rmse,
            "baseline_maxwell_std": baseline_maxwell_std,
            "baseline_maxwell_ghost": baseline_maxwell_ghost,
            "baseline_val_xi_metric": baseline_xi,
            "alpha": float(model.alpha().detach().cpu()),
            "kappa": float(model.kappa().detach().cpu()),
            "m2": float(model.m2().detach().cpu()),
            "log_m2": float(model.log_m2.detach().cpu()),
            "note": "init (impact-enabled)",
        },
        INIT_PATH,
    )

    # Track best Xi
    best_xi = float(baseline_xi)
    best_xi_epoch = -1
    xi_epochs_since_improve = 0

    # Save baseline as best_xi initially (so we always have a file to load)
    torch.save({"epoch": -1, "model": model.state_dict(), "best_xi": best_xi}, BEST_XI_PATH)
    torch.save({"epoch": -1, "model": model.state_dict(), "best_xi": best_xi}, os.path.join(OUT_DIR, "best.pt"))

    # Track best IMPACT
    impact_started = False
    impact_start_epoch = STAGE_A_EPOCHS + STAGE_B_EPOCHS
    baseline_fields_model: Optional[MaxwellGFGPINN] = None

    best_impact_rmse = float(baseline_rmse)
    best_impact_epoch = -1
    impact_epochs_since_improve = 0

    t0 = time.time()

    for epoch in range(EPOCHS):
        in_stage_a = (epoch < STAGE_A_EPOCHS)
        in_stage_b = (STAGE_A_EPOCHS <= epoch < (STAGE_A_EPOCHS + STAGE_B_EPOCHS))
        in_impact  = (epoch >= (STAGE_A_EPOCHS + STAGE_B_EPOCHS))

        # Enter Stage B
        if epoch == STAGE_A_EPOCHS:
            print(f"[stage] entering Stage B at epoch {epoch}")
            if STAGE_B_TRAIN_KAPPA:
                model.kappa_raw.requires_grad_(True)
            if STAGE_B_TRAIN_M2:
                model.log_m2.requires_grad_(True)

        # Enter IMPACT
        if epoch == (STAGE_A_EPOCHS + STAGE_B_EPOCHS) and IMPACT_EPOCHS > 0:
            print(f"[stage] entering IMPACT at epoch {epoch}")

            # Load best Xi solution before touching fields
            if os.path.exists(BEST_XI_PATH):
                ck = safe_torch_load(BEST_XI_PATH, map_location=DEVICE)
                sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
                model.load_state_dict(sd, strict=False)
                print(f"[impact] loaded best Xi checkpoint from {BEST_XI_PATH}")

            # Freeze Xi and (kappa,m2) during IMPACT for a clean “impact on fields” test
            model.trunk_xi.requires_grad_(False)
            model.head_xi.requires_grad_(False)
            model.kappa_raw.requires_grad_(False)
            model.log_m2.requires_grad_(False)

            # Unfreeze fields and optionally alpha
            model.trunk_fields.requires_grad_(True)
            model.head_fields.requires_grad_(True)
            if ENABLE_ALPHA_TRAIN_IMPACT:
                model.alpha_raw.requires_grad_(True)

            # Baseline fields snapshot for drift penalty and drift evaluation
            baseline_fields_model = copy.deepcopy(model).to(DEVICE)
            baseline_fields_model.eval()
            for p in baseline_fields_model.parameters():
                p.requires_grad_(False)

            impact_started = True
            best_impact_rmse = float(evaluate_rmse_fields(model, val_loader))
            best_impact_epoch = epoch - 1
            impact_epochs_since_improve = 0

            # Save starting point as best_impact baseline
            torch.save(
                {
                    "epoch": epoch - 1,
                    "model": model.state_dict(),
                    "best_impact_rmse": best_impact_rmse,
                    "note": "impact start baseline",
                },
                BEST_IMPACT_PATH,
            )

        lambda_data = float(LAMBDA_DATA_IMPACT if in_impact else LAMBDA_DATA_STAGE_AB)
        lambda_kappa_prior = float(LAMBDA_KAPPA_PRIOR_B if (in_stage_b and ENABLE_KAPPA_PRIOR_B) else 0.0)
        lambda_m2_prior    = float(LAMBDA_M2_PRIOR_B    if (in_stage_b and ENABLE_M2_PRIOR_B)    else 0.0)
        lambda_maxwell     = float(LAMBDA_MAXWELL_IMPACT if in_impact else 0.0)

        run_loss = run_xi = run_maxw = run_reg_vac = run_bc = run_smooth = 0.0
        run_kappa_prior = run_m2_prior = run_drift = run_data = 0.0
        nb = 0

        model.train()
        for batch in train_loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            y_true = batch["y"].to(DEVICE, dtype=DTYPE)
            omega  = batch["omega"].to(DEVICE, dtype=DTYPE)
            eps    = batch["eps"].to(DEVICE, dtype=DTYPE)
            mu     = batch["mu"].to(DEVICE, dtype=DTYPE)
            near_csv = batch["near_if"].to(DEVICE)
            region = batch["region"].to(DEVICE)

            opt.zero_grad(set_to_none=True)

            # Data loss (impact only)
            loss_data = torch.tensor(0.0, device=DEVICE)
            if lambda_data > 0.0:
                pred12 = model.forward_fields(coords, params)
                loss_data = torch.mean((pred12 - y_true) ** 2)

            # Xi regularizers / BC (still computed, but Xi is frozen in IMPACT)
            xi_all = model.forward_xi(coords, params)

            loss_reg_vac = torch.tensor(0.0, device=DEVICE)
            is_vac = (region == 0)
            if is_vac.any():
                loss_reg_vac = torch.mean((xi_all[is_vac] ** 2))

            loss_bc = torch.tensor(0.0, device=DEVICE)
            if LAMBDA_XI_BC > 0.0:
                bmask = _mask_boundary_band(coords, coord_min, coord_max)
                if bmask.any():
                    loss_bc = torch.mean((xi_all[bmask] ** 2))

            loss_smooth = torch.tensor(0.0, device=DEVICE)
            if ENABLE_XI_SMOOTH and (LAMBDA_XI_SMOOTH > 0.0):
                coords_g = coords.clone().detach().requires_grad_(True)
                xi_g = model.forward_xi(coords_g, params)
                gx = grad_scalar(xi_g.squeeze(-1), coords_g, create_graph=True)
                loss_smooth = torch.mean(torch.sum(gx * gx, dim=-1))

            # Xi PDE loss (A/B only makes sense; in IMPACT Xi is frozen so this will not improve)
            loss_xi = torch.tensor(0.0, device=DEVICE)
            if not in_impact:
                mask_xi, near_for_quota = xi_phys_mask_and_near(coords, near_csv, params, coord_min, coord_max)
                valid_idx = torch.where(mask_xi)[0]
                if valid_idx.numel() > 0:
                    idx = subsample_with_nearif_and_nonvac_quota(
                        valid_idx=valid_idx,
                        region_full=region,
                        near_full=near_for_quota,
                        k_total=min(PHYS_SUBSAMPLE, int(valid_idx.numel())),
                        k_nonvac_min=PHYS_MIN_NONVAC,
                        k_near_min=XI_MIN_NEAR_IF,
                        generator=None
                    )

                    coords_x = coords[idx].clone().detach().requires_grad_(True)
                    params_x = params[idx]
                    eps_x    = eps[idx]
                    mu_x     = mu[idx]
                    region_x = region[idx]
                    y_x_true = y_true[idx]

                    xi_x = model.forward_xi(coords_x, params_x)

                    r_xi, aux = xi_residual_from_dataset_fields(
                        xi_x, coords_x, eps_x, mu_x, y_x_true,
                        m2=model.m2(), kappa=model.kappa(),
                        create_graph=True
                    )

                    w_pts = _xi_point_weights(region_x, aux["src"]).to(DEVICE)
                    w_pts = w_pts / (w_pts.mean().clamp_min(1e-12))
                    loss_xi = torch.mean(w_pts * (r_xi ** 2))

            # Maxwell physics loss (impact only) using Z(Xi)
            loss_maxw = torch.tensor(0.0, device=DEVICE)
            if lambda_maxwell > 0.0:
                mask_m = _mask_maxwell_bulk(coords, near_csv, coord_min, coord_max)
                valid_m = torch.where(mask_m)[0]
                if valid_m.numel() > 0:
                    k = min(PHYS_SUBSAMPLE, int(valid_m.numel()))
                    perm = torch.randperm(valid_m.numel(), device=DEVICE)[:k]
                    idxm = valid_m[perm]

                    coords_m = coords[idxm].clone().detach().requires_grad_(True)
                    params_m = params[idxm]
                    omega_m  = omega[idxm]
                    eps_m    = eps[idxm]
                    mu_m     = mu[idxm]

                    pred12_m, xi_m = model(coords_m, params_m)
                    E_re, E_im, H_re, H_im = split_fields(pred12_m)
                    Zm = model.Z(xi_m)

                    resM = maxwell_residuals_with_Z(
                        E_re, E_im, H_re, H_im,
                        coords_m, omega_m, eps_m, mu_m,
                        Z=Zm, s=PHASOR_S,
                        create_graph=True
                    )

                    curl_res = resM[:, :12]
                    div_res  = resM[:, 12:]
                    loss_maxw = (CURL_WEIGHT * torch.mean(curl_res ** 2) +
                                 float(DIV_WEIGHT_EVAL) * torch.mean(div_res ** 2))

            # Drift penalty (impact)
            loss_drift = torch.tensor(0.0, device=DEVICE)
            if in_impact and baseline_fields_model is not None and LAMBDA_FIELDS_DRIFT > 0.0:
                with torch.no_grad():
                    base_pred = baseline_fields_model.forward_fields(coords, params)
                pred_now = model.forward_fields(coords, params)
                loss_drift = torch.mean((pred_now - base_pred) ** 2)

            # Weak priors in Stage B
            loss_kappa_prior = torch.tensor(0.0, device=DEVICE)
            if lambda_kappa_prior > 0.0:
                log_k = torch.log(model.kappa())
                loss_kappa_prior = (log_k - float(LOG_KAPPA_PRIOR_B)) ** 2

            loss_m2_prior = torch.tensor(0.0, device=DEVICE)
            if lambda_m2_prior > 0.0:
                loss_m2_prior = (model.log_m2 - float(LOG_M2_PRIOR_B)) ** 2

            loss_alpha_prior = torch.tensor(0.0, device=DEVICE)
            if LAMBDA_ALPHA_PRIOR > 0.0:
                loss_alpha_prior = (model.alpha() - float(ALPHA_PRIOR_VALUE)) ** 2

            loss = (
                (lambda_data * loss_data) +
                (LAMBDA_XI_PDE * loss_xi) +
                (LAMBDA_XI_REG_VAC * loss_reg_vac) +
                (LAMBDA_XI_BC * loss_bc) +
                (LAMBDA_XI_SMOOTH * loss_smooth if ENABLE_XI_SMOOTH else 0.0) +
                (lambda_maxwell * loss_maxw) +
                (LAMBDA_FIELDS_DRIFT * loss_drift) +
                (lambda_kappa_prior * loss_kappa_prior) +
                (lambda_m2_prior * loss_m2_prior) +
                (LAMBDA_ALPHA_PRIOR * loss_alpha_prior)
            )

            loss.backward()
            if GRAD_CLIP and GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

            with torch.no_grad():
                model.log_m2.clamp_(float(LOG_M2_MIN), float(LOG_M2_MAX))

            run_loss += float(loss.item())
            run_xi += float(loss_xi.item())
            run_maxw += float(loss_maxw.item())
            run_reg_vac += float(loss_reg_vac.item())
            run_bc += float(loss_bc.item())
            run_smooth += float(loss_smooth.item())
            run_kappa_prior += float(loss_kappa_prior.item())
            run_m2_prior += float(loss_m2_prior.item())
            run_drift += float(loss_drift.item())
            run_data += float(loss_data.item())
            nb += 1

        # ---- Validation ----
        val_rmse = evaluate_rmse_fields(model, val_loader)
        val_std  = evaluate_maxwell_metric(model, val_loader, coord_min, coord_max, seed=SEED, use_ghost_Z=False)
        val_gh   = evaluate_maxwell_metric(model, val_loader, coord_min, coord_max, seed=SEED, use_ghost_Z=True)
        val_xi   = evaluate_xi_metric(model, val_loader, coord_min, coord_max, seed=SEED)

        val_maxwell_std = float(val_std["maxwell"])
        val_maxwell_ghost = float(val_gh["maxwell"])

        val_drift_rmse = 0.0
        if in_impact and baseline_fields_model is not None:
            val_drift_rmse = float(evaluate_fields_drift_rmse(model, baseline_fields_model, val_loader))

        # Physics gate (IMPACT only)
        ok_maxwell = True
        if in_impact:
            ok_maxwell = (val_maxwell_std <= baseline_maxwell_std * (1.0 + float(BEST_GATE_MAXWELL_REL_TOL)))

        # Save best_xi in A/B (not in impact)
        if not in_impact:
            improved_xi = (val_xi < (best_xi - EARLY_STOP_MIN_DELTA_XI))
            if improved_xi:
                best_xi = float(val_xi)
                best_xi_epoch = epoch
                xi_epochs_since_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "best_xi": best_xi,
                        "val_rmse": val_rmse,
                        "maxwell_std": val_maxwell_std,
                        "maxwell_ghost": val_maxwell_ghost,
                        "alpha": float(model.alpha().detach().cpu()),
                        "kappa": float(model.kappa().detach().cpu()),
                        "m2": float(model.m2().detach().cpu()),
                        "note": "best by val_xi (A/B)",
                    },
                    BEST_XI_PATH,
                )
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "best_xi": best_xi,
                        "val_rmse": val_rmse,
                        "maxwell_std": val_maxwell_std,
                        "maxwell_ghost": val_maxwell_ghost,
                        "alpha": float(model.alpha().detach().cpu()),
                        "kappa": float(model.kappa().detach().cpu()),
                        "m2": float(model.m2().detach().cpu()),
                        "note": "best by val_xi (A/B)",
                    },
                    os.path.join(OUT_DIR, "best.pt"),
                )
            else:
                xi_epochs_since_improve += 1

        # Save best_impact by RMSE under physics gate
        if in_impact and ok_maxwell:
            improved_rmse = (val_rmse < (best_impact_rmse - EARLY_STOP_MIN_DELTA_IMPACT))
            if improved_rmse:
                best_impact_rmse = float(val_rmse)
                best_impact_epoch = epoch
                impact_epochs_since_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "best_impact_rmse": best_impact_rmse,
                        "baseline_rmse": baseline_rmse,
                        "maxwell_std": val_maxwell_std,
                        "maxwell_ghost": val_maxwell_ghost,
                        "val_xi": float(val_xi),
                        "val_drift_rmse": float(val_drift_rmse),
                        "alpha": float(model.alpha().detach().cpu()),
                        "kappa": float(model.kappa().detach().cpu()),
                        "m2": float(model.m2().detach().cpu()),
                        "note": "best by val_rmse (IMPACT) under maxwell_std gate",
                    },
                    BEST_IMPACT_PATH,
                )
            else:
                impact_epochs_since_improve += 1
        elif in_impact:
            impact_epochs_since_improve += 1

        # Save last
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "val_rmse": val_rmse,
                "val_xi": float(val_xi),
                "maxwell_std": val_maxwell_std,
                "maxwell_ghost": val_maxwell_ghost,
                "ok_maxwell": bool(ok_maxwell),
                "val_drift_rmse": float(val_drift_rmse),
                "alpha": float(model.alpha().detach().cpu()),
                "kappa": float(model.kappa().detach().cpu()),
                "m2": float(model.m2().detach().cpu()),
                "log_m2": float(model.log_m2.detach().cpu()),
            },
            LAST_PATH,
        )

        # Logging
        if epoch % 25 == 0 or epoch == EPOCHS - 1:
            elapsed = (time.time() - t0) / 60.0
            avg = lambda x: x / max(1, nb)
            stage = "A" if in_stage_a else ("B" if in_stage_b else "IMPACT")
            print(
                f"[epoch {epoch:04d}][stage {stage}] "
                f"loss={avg(run_loss):.4e} data={avg(run_data):.3e} xi={avg(run_xi):.3e} "
                f"maxw={avg(run_maxw):.3e} drift={avg(run_drift):.3e} "
                f"vac={avg(run_reg_vac):.2e} bc={avg(run_bc):.2e} smooth={avg(run_smooth):.2e} "
                f"kappa_prior={avg(run_kappa_prior):.2e} m2_prior={avg(run_m2_prior):.2e} "
                f"val_rmse={val_rmse:.6e} (baseline={baseline_rmse:.6e}, bestImpact={best_impact_rmse:.6e}) "
                f"val_xi={float(val_xi):.6e} (bestXi={best_xi:.6e}) "
                f"maxwell_std={val_maxwell_std:.6e} ok={ok_maxwell} "
                f"maxwell_ghost={val_maxwell_ghost:.6e} "
                f"val_drift_rmse={val_drift_rmse:.3e} "
                f"alpha={float(model.alpha().detach().cpu()):.2e} "
                f"kappa={float(model.kappa().detach().cpu()):.2e} "
                f"m2={float(model.m2().detach().cpu()):.2e} "
                f"elapsed={elapsed:.1f}min "
                f"(xi_pat={xi_epochs_since_improve}/{EARLY_STOP_PATIENCE_XI}, impact_pat={impact_epochs_since_improve}/{EARLY_STOP_PATIENCE_IMPACT})"
            )

        # Early stop logic
        if (IMPACT_EPOCHS <= 0) and EARLY_STOPPING_XI and epoch >= EARLY_STOP_START_EPOCH_XI:
            if xi_epochs_since_improve >= EARLY_STOP_PATIENCE_XI:
                print(
                    f"[early_stop_xi] epoch={epoch} no xi improvement >= {EARLY_STOP_MIN_DELTA_XI} "
                    f"for {EARLY_STOP_PATIENCE_XI} epochs. best_xi={best_xi:.6e} at {best_xi_epoch}"
                )
                break

        if IMPACT_EPOCHS > 0 and in_impact and EARLY_STOPPING_IMPACT:
            rel_impact_epoch = epoch - impact_start_epoch
            if rel_impact_epoch >= EARLY_STOP_START_IMPACT_EPOCHS:
                if impact_epochs_since_improve >= EARLY_STOP_PATIENCE_IMPACT:
                    print(
                        f"[early_stop_impact] epoch={epoch} no RMSE improvement >= {EARLY_STOP_MIN_DELTA_IMPACT} "
                        f"for {EARLY_STOP_PATIENCE_IMPACT} epochs. best_impact_rmse={best_impact_rmse:.6e} at {best_impact_epoch}"
                    )
                    break

    # Final summary
    print("\n[summary]")
    print(f"Baseline (Maxwell fields): val_rmse={baseline_rmse:.6e}")
    print(f"Best Xi: val_xi={best_xi:.6e} at epoch={best_xi_epoch} (file: {BEST_XI_PATH})")
    if IMPACT_EPOCHS > 0 and os.path.exists(BEST_IMPACT_PATH):
        ck = safe_torch_load(BEST_IMPACT_PATH, map_location="cpu")
        print(f"Best IMPACT: val_rmse={ck.get('best_impact_rmse', float('nan')):.6e} at epoch={ck.get('epoch', -999)} (file: {BEST_IMPACT_PATH})")
        print(f"  Physics: maxwell_std={ck.get('maxwell_std', float('nan')):.6e} vs baseline_std={baseline_maxwell_std:.6e}")
        print(f"  Ghost:   maxwell_ghost={ck.get('maxwell_ghost', float('nan')):.6e} vs baseline_ghost={baseline_maxwell_ghost:.6e}")
        print(f"  Drift:   val_drift_rmse={ck.get('val_drift_rmse', float('nan')):.6e}")
    else:
        print("IMPACT disabled or best_impact.pt not found.")

    print(f"\nSaved init: {INIT_PATH}")
    print(f"Saved best_xi: {BEST_XI_PATH} (and alias best.pt)")
    print(f"Saved best_impact: {BEST_IMPACT_PATH}")
    print(f"Saved last: {LAST_PATH}")
    print(f"Saved stds: {STD_PATH}")


if __name__ == "__main__":
    main()
