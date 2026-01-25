# train_pinn_maxwell_gfg_ff.py
#!/usr/bin/env python3
"""
Maxwell + Ghost Field (Xi) PINN with Fourier feature inputs.

This implements a *minimal* ghost coupling for v1 testing:

1) Ghost-modified Maxwell (simple scalar coupling):
   Z(Xi) = 1 + alpha * Xi
   curlE - s*i*omega*(mu*Z)*H = 0
   curlH + s*i*omega*(eps*Z)*E = 0

2) Ghost field PDE (Helmholtz/Poisson-like EFT proxy):
   Laplacian(Xi) - m2*Xi - kappa*(mu*|H|^2 - eps*|E|^2) = 0

3) Regularization:
   - Xi is penalized in vacuum (keeps it from becoming an unconstrained error sponge).

You will refine the ghost equation later; this script is deliberately minimal but consistent.

Edit CONFIG at the top, then run:
  python train_pinn_maxwell_gfg_ff.py
"""

from __future__ import annotations

import os
import math
import json
import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# CONFIG (edit this)
# =========================

DATA_DIR = "./dataset_final_enriched"
TRAIN_CSV = os.path.join(DATA_DIR, "fields_train_enriched.csv")
VAL_CSV   = os.path.join(DATA_DIR, "fields_val_enriched.csv")

OUT_DIR = "./pinn_runs/maxwell_plus_gfg_ff"
SEED = 1337

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

# Training
EPOCHS = 2500
WARMUP_EPOCHS = 250
BATCH_SIZE = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-6
GRAD_CLIP = 1.0

# Loss weights
LAMBDA_DATA = 1.0
LAMBDA_MAXWELL_MAX = 1.0
LAMBDA_XI_MAX = 0.3
LAMBDA_XI_REG = 1e-3                 # keeps Xi small; we will tune later

RAMP_EPOCHS = 400

PHASOR_S = +1

# Fourier features
FF_NUM_FREQ = 64
FF_SCALE = 3.0

# Network
HIDDEN = 256
DEPTH = 6
ACTIVATION = "tanh"

EXCLUDE_INTERFACE_FROM_PHYS = True
PHYS_SUBSAMPLE = 512

# Ghost PDE hyperparams (initial EFT proxy)
M2_FIXED = 1.0                        # m^2 (kept fixed for v1)
# alpha and kappa are learned (start near 0 so "ghost off" is the default)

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
        pol_bin = np.array([0.0 if p == "Ey" else 1.0 for p in pol], dtype=np.float32)

        self.coords = df[["x","y","z"]].to_numpy(dtype=np.float32)
        self.params = df[PARAM_COLS].to_numpy(dtype=np.float32)
        self.pol_bin = pol_bin.reshape(-1, 1)
        self.params_full = np.concatenate([self.params, self.pol_bin], axis=1).astype(np.float32)

        self.omega = df["omega"].to_numpy(dtype=np.float32).reshape(-1, 1)
        self.eps_local = df["eps_local"].to_numpy(dtype=np.float32).reshape(-1, 1)
        self.mu_local  = df["mu_local"].to_numpy(dtype=np.float32).reshape(-1, 1)

        self.is_near_interface = df["is_near_interface"].astype(bool).values
        self.region_id = df["region_id"].to_numpy(dtype=np.int64)  # 0 vacuum, 1 diel, 2 mag (from enrichment)

        self.targets = df[FIELD_COLS].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return self.coords.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "coords": torch.from_numpy(self.coords[idx]),
            "params": torch.from_numpy(self.params_full[idx]),
            "omega":  torch.from_numpy(self.omega[idx]),
            "eps":    torch.from_numpy(self.eps_local[idx]),
            "mu":     torch.from_numpy(self.mu_local[idx]),
            "near_if": torch.tensor(self.is_near_interface[idx], dtype=torch.bool),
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
        x = batch[key].to(device, dtype=torch.float32)
        x = x.reshape(-1, x.shape[-1])   # (B, D)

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
# Fourier features + model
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

def make_mlp(in_dim: int, out_dim: int, hidden: int, depth: int, activation: str) -> nn.Module:
    if activation.lower() == "tanh":
        act = nn.Tanh()
    elif activation.lower() in ("silu","swish"):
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
    def __init__(self, coord_std: Standardizer, param_std: Standardizer):
        super().__init__()
        self.coord_std = coord_std
        self.param_std = param_std
        self.ff = FourierFeatures(in_dim=3, num_freq=FF_NUM_FREQ, scale=FF_SCALE, seed=SEED)

        ff_dim = 2 * FF_NUM_FREQ
        in_dim = ff_dim + 3 + param_std.mean.numel()
        # outputs: 12 fields + Xi
        self.net = make_mlp(in_dim, out_dim=13, hidden=HIDDEN, depth=DEPTH, activation=ACTIVATION)

        # Learnable coupling strengths (start near zero => reduces to Maxwell-only initially)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.kappa = nn.Parameter(torch.tensor(0.0))

    def forward(self, coords_phys: torch.Tensor, params_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coords_n = self.coord_std.normalize(coords_phys)
        params_n = self.param_std.normalize(params_raw)
        ff = self.ff(coords_n)
        x = torch.cat([ff, coords_n, params_n], dim=-1)
        out = self.net(x)
        fields12 = out[:, :12]
        xi = out[:, 12:13]  # (B,1)
        return fields12, xi

    def Z(self, xi: torch.Tensor) -> torch.Tensor:
        # Z = 1 + alpha*Xi; keep it from going negative/insane early
        # soft clamp via tanh; you can change this later
        return 1.0 + 0.5 * torch.tanh(self.alpha * xi)


# =========================
# Physics helpers
# =========================

def grad_scalar(u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        u, coords,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

def split_fields(y12: torch.Tensor):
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

def curl_of_vector(Vre: torch.Tensor, Vim: torch.Tensor, coords: torch.Tensor):
    Vx_re, Vy_re, Vz_re = Vre[:,0], Vre[:,1], Vre[:,2]
    Vx_im, Vy_im, Vz_im = Vim[:,0], Vim[:,1], Vim[:,2]

    gVx_re = grad_scalar(Vx_re, coords); gVy_re = grad_scalar(Vy_re, coords); gVz_re = grad_scalar(Vz_re, coords)
    gVx_im = grad_scalar(Vx_im, coords); gVy_im = grad_scalar(Vy_im, coords); gVz_im = grad_scalar(Vz_im, coords)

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

def div_of_vector(Vre: torch.Tensor, Vim: torch.Tensor, coords: torch.Tensor):
    Vx_re, Vy_re, Vz_re = Vre[:,0], Vre[:,1], Vre[:,2]
    Vx_im, Vy_im, Vz_im = Vim[:,0], Vim[:,1], Vim[:,2]
    gVx_re = grad_scalar(Vx_re, coords); gVy_re = grad_scalar(Vy_re, coords); gVz_re = grad_scalar(Vz_re, coords)
    gVx_im = grad_scalar(Vx_im, coords); gVy_im = grad_scalar(Vy_im, coords); gVz_im = grad_scalar(Vz_im, coords)
    div_re = gVx_re[:,0] + gVy_re[:,1] + gVz_re[:,2]
    div_im = gVx_im[:,0] + gVy_im[:,1] + gVz_im[:,2]
    return div_re, div_im

def mul_i(re: torch.Tensor, im: torch.Tensor):
    return (-im, re)

def laplacian(u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    # u: (B,1) or (B,)
    if u.ndim == 2 and u.shape[1] == 1:
        u = u[:,0]
    gu = grad_scalar(u, coords)  # (B,3)
    d2 = 0.0
    for d in range(3):
        d2 += torch.autograd.grad(
            gu[:, d], coords,
            grad_outputs=torch.ones_like(gu[:, d]),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0][:, d]
    return d2  # (B,)

def maxwell_residuals_with_Z(
    E_re, E_im, H_re, H_im,
    coords, omega, eps, mu,
    Z, s: int
) -> torch.Tensor:
    curlE_re, curlE_im = curl_of_vector(E_re, E_im, coords)
    curlH_re, curlH_im = curl_of_vector(H_re, H_im, coords)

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

    divE_re, divE_im = div_of_vector(E_re, E_im, coords)
    divH_re, divH_im = div_of_vector(H_re, H_im, coords)
    r3_re = (eps.squeeze(-1) * divE_re)
    r3_im = (eps.squeeze(-1) * divE_im)
    r4_re = (mu.squeeze(-1) * divH_re)
    r4_im = (mu.squeeze(-1) * divH_im)

    res = torch.cat([
        r1_re, r1_im,
        r2_re, r2_im,
        r3_re.unsqueeze(-1), r3_im.unsqueeze(-1),
        r4_re.unsqueeze(-1), r4_im.unsqueeze(-1),
    ], dim=-1)
    return res


# =========================
# Training
# =========================

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

@torch.no_grad()
def evaluate(model: MaxwellGFGPINN, loader: DataLoader) -> Dict[str, float]:
    model.eval()
    mse = 0.0
    n = 0
    for batch in loader:
        coords = batch["coords"].to(DEVICE, dtype=DTYPE)
        params = batch["params"].to(DEVICE, dtype=DTYPE)
        y = batch["y"].to(DEVICE, dtype=DTYPE)
        pred12, xi = model(coords, params)
        mse += torch.mean((pred12 - y)**2).item() * coords.shape[0]
        n += coords.shape[0]
    mse /= max(1, n)
    return {"val_mse": mse, "val_rmse": math.sqrt(mse)}

def ramp(epoch: int, maxv: float) -> float:
    if epoch < WARMUP_EPOCHS:
        return 0.0
    t = epoch - WARMUP_EPOCHS
    if t >= RAMP_EPOCHS:
        return maxv
    return maxv * (t / max(1, RAMP_EPOCHS))

def main() -> None:
    seed_everything(SEED)
    ensure_dir(OUT_DIR)

    train_ds = FieldsEnrichedDataset(TRAIN_CSV)
    val_ds   = FieldsEnrichedDataset(VAL_CSV)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    coord_std = fit_standardizer(train_loader, key="coords", device=DEVICE)
    param_std = fit_standardizer(train_loader, key="params", device=DEVICE)
    save_standardizers(os.path.join(OUT_DIR, "standardizers.json"), coord_std, param_std)

    model = MaxwellGFGPINN(coord_std=coord_std, param_std=param_std).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val = float("inf")
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        w_maxwell = ramp(epoch, LAMBDA_MAXWELL_MAX)
        w_xi      = ramp(epoch, LAMBDA_XI_MAX)

        run_data = 0.0
        run_maxw = 0.0
        run_xi   = 0.0
        run_reg  = 0.0
        n_batches = 0

        for batch in train_loader:
            coords = batch["coords"].to(DEVICE, dtype=DTYPE)
            params = batch["params"].to(DEVICE, dtype=DTYPE)
            y      = batch["y"].to(DEVICE, dtype=DTYPE)

            omega = batch["omega"].to(DEVICE, dtype=DTYPE)
            eps   = batch["eps"].to(DEVICE, dtype=DTYPE)
            mu    = batch["mu"].to(DEVICE, dtype=DTYPE)
            near  = batch["near_if"].to(DEVICE)
            region = batch["region"].to(DEVICE)  # 0 vacuum, 1 diel, 2 mag

            opt.zero_grad(set_to_none=True)

            pred12, xi = model(coords, params)

            # Data loss: fit E/H (all points)
            loss_data = torch.mean((pred12 - y) ** 2)

            # Regularize Xi in vacuum (prevents Xi becoming a free “error sponge” everywhere)
            is_vac = (region == 0)
            loss_reg = torch.tensor(0.0, device=DEVICE)
            if is_vac.any():
                loss_reg = torch.mean((xi[is_vac] ** 2))

            loss_maxw = torch.tensor(0.0, device=DEVICE)
            loss_xi = torch.tensor(0.0, device=DEVICE)

            if (w_maxwell > 0.0) or (w_xi > 0.0):
                # physics subsample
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

                if EXCLUDE_INTERFACE_FROM_PHYS:
                    mask = ~near_p
                else:
                    mask = torch.ones_like(near_p, dtype=torch.bool)

                if mask.any():
                    coords_phys = coords_p[mask].clone().detach().requires_grad_(True)
                    params_phys = params_p[mask]
                    omega_phys  = omega_p[mask]
                    eps_phys    = eps_p[mask]
                    mu_phys     = mu_p[mask]
                    region_phys = region_p[mask]

                    pred_phys12, xi_phys = model(coords_phys, params_phys)
                    E_re, E_im, H_re, H_im = split_fields(pred_phys12)

                    Z = model.Z(xi_phys)  # (Bphys,1)
                    res_maxw = maxwell_residuals_with_Z(
                        E_re, E_im, H_re, H_im,
                        coords_phys, omega_phys, eps_phys, mu_phys,
                        Z=Z, s=PHASOR_S
                    )
                    loss_maxw = torch.mean(res_maxw**2)

                    # Ghost PDE residual: Laplacian(Xi) - m^2 Xi - kappa*(mu|H|^2 - eps|E|^2) = 0
                    # Compute |E|^2, |H|^2 from predicted fields
                    E2 = torch.sum(E_re**2 + E_im**2, dim=-1)  # (Bphys,)
                    H2 = torch.sum(H_re**2 + H_im**2, dim=-1)

                    lap = laplacian(xi_phys, coords_phys)      # (Bphys,)
                    src = (mu_phys.squeeze(-1) * H2) - (eps_phys.squeeze(-1) * E2)
                    r_xi = lap - (M2_FIXED * xi_phys.squeeze(-1)) - (model.kappa * src)

                    loss_xi = torch.mean(r_xi**2)

            loss = (LAMBDA_DATA * loss_data) + (w_maxwell * loss_maxw) + (w_xi * loss_xi) + (LAMBDA_XI_REG * loss_reg)
            loss.backward()

            if GRAD_CLIP is not None and GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            opt.step()

            run_data += loss_data.item()
            run_maxw += loss_maxw.item()
            run_xi   += loss_xi.item()
            run_reg  += loss_reg.item() if isinstance(loss_reg, torch.Tensor) else float(loss_reg)
            n_batches += 1

        metrics = evaluate(model, val_loader)
        val_rmse = metrics["val_rmse"]

        if val_rmse < best_val:
            best_val = val_rmse
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "best_val_rmse": best_val,
                "alpha": float(model.alpha.detach().cpu()),
                "kappa": float(model.kappa.detach().cpu()),
                "config": {
                    "PHASOR_S": PHASOR_S,
                    "M2_FIXED": M2_FIXED,
                    "FF_NUM_FREQ": FF_NUM_FREQ,
                    "FF_SCALE": FF_SCALE,
                    "HIDDEN": HIDDEN,
                    "DEPTH": DEPTH,
                }
            }
            torch.save(ckpt, os.path.join(OUT_DIR, "best.pt"))

        if epoch % 25 == 0 or epoch == EPOCHS - 1:
            elapsed = (time.time() - t0) / 60.0
            print(
                f"[epoch {epoch:04d}] "
                f"data={run_data/max(1,n_batches):.3e} "
                f"maxw={run_maxw/max(1,n_batches):.3e} "
                f"xi={run_xi/max(1,n_batches):.3e} "
                f"reg={run_reg/max(1,n_batches):.3e} "
                f"wM={w_maxwell:.3f} wX={w_xi:.3f} "
                f"alpha={float(model.alpha.detach().cpu()):+.3e} "
                f"kappa={float(model.kappa.detach().cpu()):+.3e} "
                f"val_rmse={val_rmse:.3e} best={best_val:.3e} "
                f"({elapsed:.1f} min)"
            )

    print(f"[done] best val rmse: {best_val:.6e}")
    print(f"Saved: {os.path.join(OUT_DIR, 'best.pt')}")

if __name__ == "__main__":
    main()
