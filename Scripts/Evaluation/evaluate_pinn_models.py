import os
import re
import json
import math
import time
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neighbors import NearestNeighbors


# =========================
# USER PATHS (YOUR FILES)
# =========================
BASE_DIR = r"C:\Users\adm\Desktop\SecondIndividual"
TEST_CSV = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\Clean\dataset_final_enriched\fields_test_enriched.csv"

OUT_DIR = os.path.join(BASE_DIR, "Evaluation")
OUT_CSV = os.path.join(OUT_DIR, "eval_pinn_metrics.csv")

GHOST_CKPT = r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Ghost\best_Ghost.pt"
GHOST_STD  = r"C:\Users\adm\Desktop\SecondIndividual\Metadata\Ghost_standardizers_best.json"

MAXWELL_CKPT = r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Maxwell\Maxwell_final.pt"
MAXWELL_STD  = r"C:\Users\adm\Desktop\SecondIndividual\Metadata\Maxwell_final_standardizers.json"

# Physics proxy settings
PHYS_K = 20
PHYS_MAX_POINTS = 2500
PHYS_SEED = 1337
OMEGA_FALLBACK = 1.0


# =========================
# SMALL HELPERS
# =========================
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def safe_to_csv(df: pd.DataFrame, out_path: str):
    """Robust save on Windows (avoids PermissionError when CSV is open)."""
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)

    tmp_path = out_path + ".tmp"
    df.to_csv(tmp_path, index=False)

    try:
        os.replace(tmp_path, out_path)
        print(f"[done] wrote: {out_path}")
        return out_path
    except PermissionError:
        ts = time.strftime("%Y%m%d_%H%M%S")
        fallback = out_path.replace(".csv", f"_{ts}.csv")
        os.replace(tmp_path, fallback)
        print(f"[warn] target locked (probably open in Excel). wrote fallback: {fallback}")
        return fallback
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

def rmse(y_true, y_pred):
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))

def read_standardizers(std_path: str):
    with open(std_path, "r", encoding="utf-8") as f:
        std = json.load(f)

    for k in ["coord_mean", "coord_std", "param_mean", "param_std"]:
        if k not in std:
            raise RuntimeError(f"Standardizers file missing key '{k}': {std_path}")

    coord_mean = np.asarray(std["coord_mean"], dtype=np.float64)
    coord_std  = np.asarray(std["coord_std"], dtype=np.float64)
    param_mean = np.asarray(std["param_mean"], dtype=np.float64)
    param_std  = np.asarray(std["param_std"], dtype=np.float64)

    if coord_mean.shape[0] != 3 or coord_std.shape[0] != 3:
        raise RuntimeError(f"Expected coord_mean/std length 3 in {std_path}")

    n_params = int(param_mean.shape[0])
    if param_std.shape[0] != n_params:
        raise RuntimeError(f"param_mean/std length mismatch in {std_path}")

    return std, coord_mean, coord_std, param_mean, param_std, n_params

def get_field_colmap(df: pd.DataFrame):
    """Supports either Ex_re/Ex_im... or E_x_re/E_x_im... naming."""
    canon = {
        "Ex_re":"Ex_re","Ex_im":"Ex_im","Ey_re":"Ey_re","Ey_im":"Ey_im","Ez_re":"Ez_re","Ez_im":"Ez_im",
        "Hx_re":"Hx_re","Hx_im":"Hx_im","Hy_re":"Hy_re","Hy_im":"Hy_im","Hz_re":"Hz_re","Hz_im":"Hz_im",
    }
    if all(c in df.columns for c in canon.values()):
        return canon

    alt = {
        "Ex_re":"E_x_re","Ex_im":"E_x_im","Ey_re":"E_y_re","Ey_im":"E_y_im","Ez_re":"E_z_re","Ez_im":"E_z_im",
        "Hx_re":"H_x_re","Hx_im":"H_x_im","Hy_re":"H_y_re","Hy_im":"H_y_im","Hz_re":"H_z_re","Hz_im":"H_z_im",
    }
    if all(c in df.columns for c in alt.values()):
        return alt

    return None

def choose_interface_mask(df: pd.DataFrame):
    """Prefer enriched explicit interface flags if present."""
    has_d = "is_near_diel_interface" in df.columns
    has_m = "is_near_mag_interface" in df.columns
    if has_d or has_m:
        mask = np.zeros(len(df), dtype=bool)
        if has_d:
            mask |= df["is_near_diel_interface"].astype(bool).to_numpy()
        if has_m:
            mask |= df["is_near_mag_interface"].astype(bool).to_numpy()
        return mask

    for c in ["near_if", "near_interface", "is_near_interface", "nearIF"]:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            return (df[c].to_numpy() > 0.5)

    for c in ["dist_to_if", "distance_to_if", "if_dist", "d_if"]:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            v = df[c].to_numpy(dtype=np.float64)
            thr = np.quantile(v, 0.02)
            return (v <= thr)

    return None

def corr_abs_err_intensity_from_fields(df: pd.DataFrame, abs_err: np.ndarray):
    """Correlation between per-point vector error magnitude and true intensity."""
    mapping = get_field_colmap(df)
    if mapping is None:
        return float("nan")

    Exr, Exi = df[mapping["Ex_re"]].to_numpy(np.float64), df[mapping["Ex_im"]].to_numpy(np.float64)
    Eyr, Eyi = df[mapping["Ey_re"]].to_numpy(np.float64), df[mapping["Ey_im"]].to_numpy(np.float64)
    Ezr, Ezi = df[mapping["Ez_re"]].to_numpy(np.float64), df[mapping["Ez_im"]].to_numpy(np.float64)

    Hxr, Hxi = df[mapping["Hx_re"]].to_numpy(np.float64), df[mapping["Hx_im"]].to_numpy(np.float64)
    Hyr, Hyi = df[mapping["Hy_re"]].to_numpy(np.float64), df[mapping["Hy_im"]].to_numpy(np.float64)
    Hzr, Hzi = df[mapping["Hz_re"]].to_numpy(np.float64), df[mapping["Hz_im"]].to_numpy(np.float64)

    E2 = (Exr**2+Exi**2) + (Eyr**2+Eyi**2) + (Ezr**2+Ezi**2)
    H2 = (Hxr**2+Hxi**2) + (Hyr**2+Hyi**2) + (Hzr**2+Hzi**2)
    inten = np.sqrt(E2 + H2)

    if np.std(inten) > 1e-12 and np.std(abs_err) > 1e-12:
        return float(np.corrcoef(inten, abs_err)[0, 1])
    return float("nan")

def get_omega(df: pd.DataFrame) -> np.ndarray:
    if "omega" in df.columns and pd.api.types.is_numeric_dtype(df["omega"]):
        return df["omega"].to_numpy(dtype=np.float64)
    for fcol in ["freq", "frequency", "f0", "f"]:
        if fcol in df.columns and pd.api.types.is_numeric_dtype(df[fcol]):
            return (2.0 * math.pi * df[fcol].to_numpy(dtype=np.float64))
    return np.full((len(df),), OMEGA_FALLBACK, dtype=np.float64)

def get_eps_mu(df: pd.DataFrame):
    eps = None
    mu = None
    for ecol in ["eps_r", "epsilon_r", "eps", "epsilon"]:
        if ecol in df.columns and pd.api.types.is_numeric_dtype(df[ecol]):
            eps = df[ecol].to_numpy(dtype=np.float64)
            break
    for mcol in ["mu_r", "mur", "mu"]:
        if mcol in df.columns and pd.api.types.is_numeric_dtype(df[mcol]):
            mu = df[mcol].to_numpy(dtype=np.float64)
            break
    if eps is None:
        eps = np.ones((len(df),), dtype=np.float64)
    if mu is None:
        mu = np.ones((len(df),), dtype=np.float64)
    return eps, mu

def load_checkpoint_raw(ckpt_path: str):
    return torch.load(ckpt_path, map_location="cpu")

def extract_state_dict(ckpt) -> dict:
    """
    Supports:
      - {"model": state_dict}
      - {"state_dict": state_dict}
      - raw state_dict
    """
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            return ckpt["model"]
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return ckpt["state_dict"]
        if any(isinstance(k, str) and k.endswith(".weight") for k in ckpt.keys()):
            return ckpt
    raise RuntimeError("Unrecognized checkpoint format (cannot extract state_dict)")

def strip_prefix_from_sd(sd: dict, prefix: str) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = v
    return out

def find_prefix(sd: dict, regex: str):
    """
    Find prefix for a key family. regex must have a leading capture for prefix.
    Example regex: r"^(.*)trunk_fields\.\d+\.weight$"
    """
    pat = re.compile(regex)
    for k in sd.keys():
        m = pat.match(k)
        if m:
            return m.group(1)
    return None

def find_ffB_key(sd: dict, prefix: str):
    k1 = prefix + "ff.B"
    if k1 in sd:
        return k1
    for k in sd.keys():
        if k.startswith(prefix) and k.endswith("ff.B"):
            return k
    return None

def infer_sequential_linear_depth(sd_stripped: dict, base: str):
    """
    For keys like:
      trunk_fields.0.weight, trunk_fields.2.weight, ...
    base must be "trunk_fields" or "trunk_xi" or "net"
    Returns (hidden, depth_linear_layers)
    NOTE: This counts all Linear layers present. For Maxwell net.*, this includes the output.
    """
    pat = re.compile(rf"^{re.escape(base)}\.(\d+)\.weight$")
    wkeys = []
    for k in sd_stripped.keys():
        m = pat.match(k)
        if m:
            wkeys.append((int(m.group(1)), k))
    if not wkeys:
        raise RuntimeError(f"No {base}.*.weight found after prefix stripping")
    wkeys.sort(key=lambda t: t[0])

    hidden = int(sd_stripped[wkeys[0][1]].shape[0])  # out_features of first layer
    depth = len(wkeys)
    return hidden, depth

def infer_maxwell_arch(sd_stripped: dict):
    """
    FIXED: Infer Maxwell architecture correctly.

    Your Maxwell checkpoint uses an interleaved pattern:
      net.0 Linear(in -> hidden)
      net.1 Tanh
      net.2 Linear(hidden -> hidden)
      ...
      net.12 Linear(hidden -> 12)   # output

    If you naively count net.*.weight you include the output, and you end up building
    too many hidden layers. Instead, find the output layer index (out_features=12)
    and derive n_hidden_layers = out_idx // 2 (for the interleaved pattern).
    """
    pat = re.compile(r"^net\.(\d+)\.weight$")
    layers = []
    for k, v in sd_stripped.items():
        m = pat.match(k)
        if m and isinstance(v, torch.Tensor) and v.ndim == 2:
            idx = int(m.group(1))
            out_f = int(v.shape[0])
            in_f  = int(v.shape[1])
            layers.append((idx, out_f, in_f))

    if not layers:
        raise RuntimeError("No net.*.weight found after prefix stripping")

    out_candidates = [t for t in layers if t[1] == 12]
    if not out_candidates:
        raise RuntimeError("Could not find net.*.weight with out_features=12 (output layer)")

    out_idx = max(out_candidates, key=lambda t: t[0])[0]

    non_out = [t for t in layers if t[0] != out_idx]
    if not non_out:
        raise RuntimeError("Found output layer but no hidden layers (?)")
    non_out.sort(key=lambda t: t[0])
    hidden = int(non_out[0][1])

    idxs = sorted([idx for idx, _, _ in layers])
    interleaved = (0 in idxs) and all(i % 2 == 0 for i in idxs) and (out_idx % 2 == 0)

    if interleaved:
        n_hidden_layers = out_idx // 2
    else:
        # fallback for unusual layouts (linear-only sequential)
        n_hidden_layers = out_idx

    return hidden, n_hidden_layers


# =========================
# PINN MODEL DEFINITIONS
# =========================
class FourierFeatures(nn.Module):
    def __init__(self, B: torch.Tensor, use_2pi: bool):
        super().__init__()
        self.register_buffer("B", B.clone().detach())
        self.use_2pi = use_2pi

    def forward(self, x):
        proj = x @ self.B.t()
        if self.use_2pi:
            proj = 2.0 * math.pi * proj
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=1)

class MaxwellPINN(nn.Module):
    def __init__(self, B: torch.Tensor, n_params: int, hidden: int, depth: int, use_2pi: bool):
        super().__init__()
        self.ff = FourierFeatures(B, use_2pi=use_2pi)
        m = B.shape[0]
        in_dim = 3 + n_params + 2 * m

        layers = []
        last = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(last, hidden))
            layers.append(nn.Tanh())
            last = hidden
        layers.append(nn.Linear(last, 12))
        self.net = nn.Sequential(*layers)

    def forward(self, coords, params):
        ff = self.ff(coords)
        x = torch.cat([coords, params, ff], dim=1)
        return self.net(x)

class GhostDualTrunkPINN(nn.Module):
    """
    Matches your checkpoint keys:
      trunk_fields.* , head_fields.*
      trunk_xi.*     , head_xi.*
    """
    def __init__(self, B: torch.Tensor, n_params: int,
                 hidden_fields: int, depth_fields: int,
                 hidden_xi: int, depth_xi: int,
                 use_2pi: bool):
        super().__init__()
        self.ff = FourierFeatures(B, use_2pi=use_2pi)
        m = B.shape[0]
        in_dim = 3 + n_params + 2 * m

        tf = []
        last = in_dim
        for _ in range(depth_fields):
            tf.append(nn.Linear(last, hidden_fields))
            tf.append(nn.Tanh())
            last = hidden_fields
        self.trunk_fields = nn.Sequential(*tf)
        self.head_fields = nn.Linear(hidden_fields, 12)

        tx = []
        last = in_dim
        for _ in range(depth_xi):
            tx.append(nn.Linear(last, hidden_xi))
            tx.append(nn.Tanh())
            last = hidden_xi
        self.trunk_xi = nn.Sequential(*tx)
        self.head_xi = nn.Linear(hidden_xi, 1)

        # params present in state_dict (safe to keep; strict=False when loading)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))
        self.kappa_raw = nn.Parameter(torch.tensor(0.0))
        self.log_m2 = nn.Parameter(torch.tensor(0.0))

    def forward(self, coords, params):
        ff = self.ff(coords)
        x = torch.cat([coords, params, ff], dim=1)

        hf = self.trunk_fields(x)
        fields = self.head_fields(hf)

        hx = self.trunk_xi(x)
        xi = self.head_xi(hx)

        return fields, xi


# =========================
# PARAM COLUMN MATCHING
# =========================
def match_param_columns(df: pd.DataFrame, std: dict, n_params: int):
    # best case: standardizers includes names
    for key in ["param_cols", "param_columns", "params", "param_names"]:
        if key in std and isinstance(std[key], list) and len(std[key]) == n_params:
            cols = [str(c) for c in std[key]]
            if all(c in df.columns for c in cols):
                return cols

    # fallback: mean/std matching
    field_map = get_field_colmap(df)
    field_cols = set(field_map.values()) if field_map else set()

    drop = set(["x", "y", "z", "run_id", "meta_hash", "split", "id", "subset", "set"])
    drop |= field_cols

    candidates = []
    for c in df.columns:
        if c in drop:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            v = df[c].to_numpy(dtype=np.float64)
            if float(np.std(v)) < 1e-12:
                continue
            candidates.append(c)

    if len(candidates) < n_params:
        raise RuntimeError(f"Not enough numeric param candidates to match: have {len(candidates)}, need {n_params}")

    target_means = np.asarray(std["param_mean"], dtype=np.float64)
    target_stds  = np.asarray(std["param_std"], dtype=np.float64)

    stats = []
    for c in candidates:
        v = df[c].to_numpy(dtype=np.float64)
        stats.append((c, float(np.mean(v)), float(np.std(v))))

    used = set()
    assigned = [None] * n_params
    for slot in range(n_params):
        best = None
        best_cost = float("inf")
        for c, m, s in stats:
            if c in used:
                continue
            cost = (m - target_means[slot])**2 + (s - target_stds[slot])**2
            if cost < best_cost:
                best_cost = cost
                best = c
        assigned[slot] = best
        used.add(best)

    return assigned


# =========================
# PHYSICS PROXIES (kNN gradients)
# =========================
def physics_proxy_curlE_divB(df, y_pred_12, field_map):
    for c in ["x", "y", "z"]:
        if c not in df.columns:
            return float("nan"), float("nan"), 0

    coords = df[["x", "y", "z"]].to_numpy(dtype=np.float64)
    omega = get_omega(df)
    _eps, mu = get_eps_mu(df)

    near = choose_interface_mask(df)
    idx_all = np.arange(len(df))
    if near is not None:
        idx_all = idx_all[~near]  # prefer bulk

    if len(idx_all) == 0:
        return float("nan"), float("nan"), 0

    rng = np.random.default_rng(PHYS_SEED)
    use_n = min(PHYS_MAX_POINTS, len(idx_all))
    pick = rng.choice(idx_all, size=use_n, replace=False)

    nnbr = NearestNeighbors(n_neighbors=PHYS_K + 1)
    nnbr.fit(coords)

    def cplx(i_re, i_im, row):
        return y_pred_12[row, i_re] + 1j * y_pred_12[row, i_im]

    curlE_rel = []
    divB_rel = []
    n_done = 0

    for row in pick:
        neigh = nnbr.kneighbors(coords[row:row+1], return_distance=False)[0][1:]
        if len(neigh) < 6:
            continue

        x0 = coords[row]
        dX = coords[neigh] - x0
        A = np.concatenate([np.ones((len(neigh), 1)), dX], axis=1)

        U = y_pred_12[neigh]  # (k, 12)
        try:
            P, *_ = np.linalg.lstsq(A, U, rcond=None)
        except Exception:
            continue

        grads = P[1:4, :]  # d/dx,d/dy,d/dz

        def grad_comp(base_idx):
            r = grads[:, base_idx]
            im = grads[:, base_idx + 1]
            g = r + 1j * im
            return g[0], g[1], g[2]

        dEx_dx, dEx_dy, dEx_dz = grad_comp(0)
        dEy_dx, dEy_dy, dEy_dz = grad_comp(2)
        dEz_dx, dEz_dy, dEz_dz = grad_comp(4)

        dHx_dx, dHx_dy, dHx_dz = grad_comp(6)
        dHy_dx, dHy_dy, dHy_dz = grad_comp(8)
        dHz_dx, dHz_dy, dHz_dz = grad_comp(10)

        curlE = np.array([
            (dEz_dy - dEy_dz),
            (dEx_dz - dEz_dx),
            (dEy_dx - dEx_dy)
        ], dtype=np.complex128)

        divH = (dHx_dx + dHy_dy + dHz_dz)

        Hx = cplx(6, 7, row)
        Hy = cplx(8, 9, row)
        Hz = cplx(10, 11, row)
        Hvec = np.array([Hx, Hy, Hz], dtype=np.complex128)

        w = omega[row]
        mui = mu[row]

        termE = 1j * w * mui * Hvec
        rE = min(np.linalg.norm(curlE - termE), np.linalg.norm(curlE + termE))
        denomE = np.linalg.norm(curlE) + np.linalg.norm(termE) + 1e-12
        curlE_rel.append(float(rE / denomE))

        gradH_frob = float(np.sqrt(
            abs(dHx_dx)**2 + abs(dHx_dy)**2 + abs(dHx_dz)**2 +
            abs(dHy_dx)**2 + abs(dHy_dy)**2 + abs(dHy_dz)**2 +
            abs(dHz_dx)**2 + abs(dHz_dy)**2 + abs(dHz_dz)**2
        )) + 1e-12

        divB_rel.append(float(abs(mui * divH) / (mui * gradH_frob + 1e-12)))
        n_done += 1

    if n_done == 0:
        return float("nan"), float("nan"), 0

    curlE_rms = float(np.sqrt(np.mean(np.square(np.asarray(curlE_rel, dtype=np.float64)))))
    divB_rms  = float(np.sqrt(np.mean(np.square(np.asarray(divB_rel, dtype=np.float64)))))
    return curlE_rms, divB_rms, n_done


# =========================
# EVALUATE ONE MODEL (DETECTS YOUR GHOST FORMAT)
# =========================
def evaluate_one_pinn(df: pd.DataFrame, ckpt_path: str, std_path: str, label: str):
    std, coord_mean, coord_std, param_mean, param_std, n_params = read_standardizers(std_path)

    field_map = get_field_colmap(df)
    if field_map is None:
        raise RuntimeError("Could not find field component columns (need Ex/Ey/Ez and Hx/Hy/Hz re+im).")

    field_cols = [
        field_map["Ex_re"], field_map["Ex_im"],
        field_map["Ey_re"], field_map["Ey_im"],
        field_map["Ez_re"], field_map["Ez_im"],
        field_map["Hx_re"], field_map["Hx_im"],
        field_map["Hy_re"], field_map["Hy_im"],
        field_map["Hz_re"], field_map["Hz_im"],
    ]

    param_cols = match_param_columns(df, std, n_params=n_params)
    use_cols = ["x", "y", "z"] + param_cols + field_cols
    data_use = df.dropna(subset=use_cols).copy()

    coords = data_use[["x", "y", "z"]].to_numpy(dtype=np.float64)
    params = data_use[param_cols].to_numpy(dtype=np.float64)
    y_true = data_use[field_cols].to_numpy(dtype=np.float64)

    coords_std = (coords - coord_mean) / (coord_std + 1e-12)
    params_std = (params - param_mean) / (param_std + 1e-12)

    sd = extract_state_dict(load_checkpoint_raw(ckpt_path))

    coords_t = torch.from_numpy(coords_std.astype(np.float32))
    params_t = torch.from_numpy(params_std.astype(np.float32))

    rng = np.random.default_rng(123)
    sub_n = min(1000, len(data_use))
    sub_idx = rng.choice(np.arange(len(data_use)), size=sub_n, replace=False)

    # Detect formats:
    # 1) Ghost dual trunk: trunk_fields.* + trunk_xi.*
    # 2) Maxwell style: net.*
    ghost_prefix = find_prefix(sd, r"^(.*)trunk_fields\.\d+\.weight$")
    max_prefix   = find_prefix(sd, r"^(.*)net\.\d+\.weight$")

    if ghost_prefix is not None:
        # ----- Ghost dual-trunk -----
        sd_sub = strip_prefix_from_sd(sd, ghost_prefix)

        ffB_key = find_ffB_key(sd, ghost_prefix)
        if ffB_key is None:
            raise RuntimeError(f"[{label}] Could not find '*ff.B' under prefix '{ghost_prefix}'")

        B = sd[ffB_key]
        if not isinstance(B, torch.Tensor):
            B = torch.tensor(B, dtype=torch.float32)
        B = B.float()

        hidden_f, depth_f = infer_sequential_linear_depth(sd_sub, base="trunk_fields")
        hidden_x, depth_x = infer_sequential_linear_depth(sd_sub, base="trunk_xi")

        best_use_2pi = None
        best_rmse = float("inf")
        best_model = None

        for use_2pi in [False, True]:
            model = GhostDualTrunkPINN(
                B=B, n_params=n_params,
                hidden_fields=hidden_f, depth_fields=depth_f,
                hidden_xi=hidden_x, depth_xi=depth_x,
                use_2pi=use_2pi
            )
            model.load_state_dict(sd_sub, strict=False)
            model.eval()
            with torch.no_grad():
                pred, _xi = model(coords_t[sub_idx], params_t[sub_idx])
                pred = pred.cpu().numpy()
            r = rmse(y_true[sub_idx].reshape(sub_n, -1), pred.reshape(sub_n, -1))
            if r < best_rmse:
                best_rmse = r
                best_use_2pi = use_2pi
                best_model = model

        model = best_model
        model_kind = "pinn_ghost"
        note_extra = f"ghost dual-trunk; prefix='{ghost_prefix}'; use_2pi={best_use_2pi}"

        bs = 2048
        preds = []
        with torch.no_grad():
            for i in range(0, len(data_use), bs):
                out, _xi = model(coords_t[i:i+bs], params_t[i:i+bs])
                preds.append(out.cpu().numpy())
        y_pred = np.vstack(preds).astype(np.float64)

    elif max_prefix is not None:
        # ----- Maxwell net-style -----
        sd_sub = strip_prefix_from_sd(sd, max_prefix)

        ffB_key = find_ffB_key(sd, max_prefix)
        if ffB_key is None:
            raise RuntimeError(f"[{label}] Could not find '*ff.B' under prefix '{max_prefix}'")

        B = sd[ffB_key]
        if not isinstance(B, torch.Tensor):
            B = torch.tensor(B, dtype=torch.float32)
        B = B.float()

        # FIXED: infer hidden + number of hidden layers correctly
        hidden, depth = infer_maxwell_arch(sd_sub)

        best_use_2pi = None
        best_rmse = float("inf")
        best_model = None

        for use_2pi in [False, True]:
            model = MaxwellPINN(B=B, n_params=n_params, hidden=hidden, depth=depth, use_2pi=use_2pi)
            model.load_state_dict(sd_sub, strict=False)
            model.eval()
            with torch.no_grad():
                pred = model(coords_t[sub_idx], params_t[sub_idx]).cpu().numpy()
            r = rmse(y_true[sub_idx].reshape(sub_n, -1), pred.reshape(sub_n, -1))
            if r < best_rmse:
                best_rmse = r
                best_use_2pi = use_2pi
                best_model = model

        model = best_model
        model_kind = "pinn_maxwell"
        note_extra = f"maxwell net-style; prefix='{max_prefix}'; use_2pi={best_use_2pi}; depth={depth}"

        bs = 2048
        preds = []
        with torch.no_grad():
            for i in range(0, len(data_use), bs):
                out = model(coords_t[i:i+bs], params_t[i:i+bs])
                preds.append(out.cpu().numpy())
        y_pred = np.vstack(preds).astype(np.float64)

    else:
        sample_keys = list(sd.keys())[:60]
        raise RuntimeError(
            f"[{label}] Could not detect 'trunk_fields.*' or 'net.*' in checkpoint.\n"
            f"First keys: {sample_keys}"
        )

    # Fit metrics over 12D fields
    fit_rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    fit_mae  = float(mean_absolute_error(y_true, y_pred))
    fit_r2   = float(r2_score(y_true, y_pred, multioutput="uniform_average"))

    # Interface sensitivity (FIXED indexing)
    near_mask = choose_interface_mask(data_use)
    near_ratio = float("nan")
    if near_mask is not None:
        nm = near_mask.astype(bool)
        if nm.any() and (~nm).any():
            rmse_bulk = rmse(y_true[~nm], y_pred[~nm])
            rmse_near = rmse(y_true[nm], y_pred[nm])
            if rmse_bulk > 1e-12:
                near_ratio = float(rmse_near / rmse_bulk)

    # Error vs intensity correlation
    abs_err = np.linalg.norm((y_pred - y_true), axis=1)
    err_corr = corr_abs_err_intensity_from_fields(data_use, abs_err)

    # Physics proxies
    curlE_rms, divB_rms, phys_n = physics_proxy_curlE_divB(data_use, y_pred, field_map)

    return {
        "model_name": ckpt_path.replace("\\", "/"),
        "model_type": model_kind,
        "dataset": os.path.basename(TEST_CSV),
        "target_set": "fields12",
        "n_samples": int(len(data_use)),
        "rmse": float(fit_rmse),
        "mae": float(fit_mae),
        "r2": float(fit_r2),
        "near_if_ratio": float(near_ratio),
        "abs_err_corr_intensity": float(err_corr),
        "phys_rel_curlE_rms": float(curlE_rms),
        "phys_rel_divB_rms": float(divB_rms),
        "notes": f"OK ({note_extra}; phys_n={phys_n}; n_params={n_params})",
    }


# =========================
# MAIN
# =========================
def main():
    ensure_dir(OUT_DIR)

    for p in [TEST_CSV, GHOST_CKPT, GHOST_STD, MAXWELL_CKPT, MAXWELL_STD]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing required file: {p}")

    df = pd.read_csv(TEST_CSV)
    print(f"[data] loaded enriched test: {TEST_CSV} rows={len(df)} cols={len(df.columns)}")

    nm = choose_interface_mask(df)
    if nm is not None:
        print(f"[geo] near-interface fraction = {float(np.mean(nm)):.4f}")
    else:
        print("[geo] near-interface mask not available")

    rows = []

    row_max = evaluate_one_pinn(df, MAXWELL_CKPT, MAXWELL_STD, label="Maxwell")
    rows.append(row_max)
    print(f"[ok] {row_max['model_type']}: rmse={row_max['rmse']:.4f} r2={row_max['r2']:.3f} "
          f"curlE={row_max['phys_rel_curlE_rms']:.3e} divB={row_max['phys_rel_divB_rms']:.3e}")

    row_ghost = evaluate_one_pinn(df, GHOST_CKPT, GHOST_STD, label="Ghost")
    rows.append(row_ghost)
    print(f"[ok] {row_ghost['model_type']}: rmse={row_ghost['rmse']:.4f} r2={row_ghost['r2']:.3f} "
          f"curlE={row_ghost['phys_rel_curlE_rms']:.3e} divB={row_ghost['phys_rel_divB_rms']:.3e}")

    out = pd.DataFrame(rows)
    safe_to_csv(out, OUT_CSV)
    print(out)


if __name__ == "__main__":
    main()
