import os
import re
import json
import zipfile
import math
import numpy as np
import pandas as pd

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

import torch
import torch.nn as nn


# =========================
# USER PATHS
# =========================
BASE_DIR = r"C:\Users\adm\Desktop\SecondIndividual"

# CHANGED: evaluate on enriched test split (so we can infer geometry metadata)
TEST_CSV = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\Clean\dataset_final_enriched\fields_test_enriched.csv"

OUT_DIR = os.path.join(BASE_DIR, "Evaluation")
OUT_CSV = os.path.join(OUT_DIR, "eval_poly_mlp_metrics.csv")

ZIP_PATH = os.path.join(BASE_DIR, "trained_models.zip")
EXTRACT_DIR = os.path.join(BASE_DIR, "_tmp_models_extract")


# =========================
# EVAL CONTROLS (keep minimal)
# =========================
DROP_OOB = True               # if is_oob exists (or we create it), drop rows where is_oob==1
DROP_ENERGY_OUTLIERS = True   # robust outlier drop on EH_energy (recommended)
ROBUST_Z_THRESH = 6.0         # common robust-z threshold (MAD-based)


# =========================
# SMALL HELPERS
# =========================
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def extract_zip(zip_path, extract_dir):
    if os.path.isdir(extract_dir) and len(os.listdir(extract_dir)) > 0:
        return extract_dir
    ensure_dir(extract_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir

def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def safe_relpath(path, root):
    try:
        return os.path.relpath(path, root).replace("\\", "/")
    except Exception:
        return path.replace("\\", "/")

def robust_z_mad(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Robust z-score using MAD (scaled to match std for Gaussian):
        z = (x - median(x)) / (1.4826 * MAD)
    """
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad + eps
    return (x - med) / scale

def compute_EH_energy_from_phasors(df: pd.DataFrame):
    """
    Computes:
      E_mag = sqrt(|Ex|^2+|Ey|^2+|Ez|^2), where |Ex|^2 = Ex_re^2 + Ex_im^2
      H_mag similarly
      EH_energy = E_mag^2 + H_mag^2   (this matches your saved prediction CSVs)
    """
    needed = [
        "E_x_re","E_x_im","E_y_re","E_y_im","E_z_re","E_z_im",
        "H_x_re","H_x_im","H_y_re","H_y_im","H_z_re","H_z_im",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"Cannot compute EH_energy; missing phasor columns: {missing}")

    Ex2 = df["E_x_re"].to_numpy(np.float64)**2 + df["E_x_im"].to_numpy(np.float64)**2
    Ey2 = df["E_y_re"].to_numpy(np.float64)**2 + df["E_y_im"].to_numpy(np.float64)**2
    Ez2 = df["E_z_re"].to_numpy(np.float64)**2 + df["E_z_im"].to_numpy(np.float64)**2

    Hx2 = df["H_x_re"].to_numpy(np.float64)**2 + df["H_x_im"].to_numpy(np.float64)**2
    Hy2 = df["H_y_re"].to_numpy(np.float64)**2 + df["H_y_im"].to_numpy(np.float64)**2
    Hz2 = df["H_z_re"].to_numpy(np.float64)**2 + df["H_z_im"].to_numpy(np.float64)**2

    E_mag = np.sqrt(Ex2 + Ey2 + Ez2)
    H_mag = np.sqrt(Hx2 + Hy2 + Hz2)

    EH_energy = (E_mag**2 + H_mag**2)

    return E_mag, H_mag, EH_energy

def ensure_energy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures df has: E_mag, H_mag, EH_energy, energy_z_robust, is_energy_outlier, is_oob
    """
    df = df.copy()

    if "E_mag" not in df.columns or "H_mag" not in df.columns or "EH_energy" not in df.columns:
        E_mag, H_mag, EH_energy = compute_EH_energy_from_phasors(df)
        df["E_mag"] = E_mag
        df["H_mag"] = H_mag
        df["EH_energy"] = EH_energy

    if "energy_z_robust" not in df.columns:
        z = robust_z_mad(df["EH_energy"].to_numpy(np.float64))
        df["energy_z_robust"] = z

    if "is_energy_outlier" not in df.columns:
        df["is_energy_outlier"] = (np.abs(df["energy_z_robust"].to_numpy(np.float64)) > ROBUST_Z_THRESH).astype(int)

    # enriched test usually has no OOB points; create column for consistent filtering + consistent schema
    if "is_oob" not in df.columns:
        df["is_oob"] = 0

    return df

def choose_interface_mask(df: pd.DataFrame):
    """
    Enriched dataset: best signal is boolean flags:
      is_near_diel_interface OR is_near_mag_interface

    If those aren’t present, fall back to:
      dist_to_*_surface <= interface_band

    Final fallback: closest 2% to either surface.
    """
    # Best: explicit flags
    has_d = "is_near_diel_interface" in df.columns
    has_m = "is_near_mag_interface" in df.columns
    if has_d or has_m:
        mask = np.zeros(len(df), dtype=bool)
        if has_d:
            mask |= df["is_near_diel_interface"].astype(bool).to_numpy()
        if has_m:
            mask |= df["is_near_mag_interface"].astype(bool).to_numpy()
        return mask

    # Next: distance + band width
    dist_cols = []
    if "dist_to_diel_surface" in df.columns:
        dist_cols.append("dist_to_diel_surface")
    if "dist_to_mag_surface" in df.columns:
        dist_cols.append("dist_to_mag_surface")

    if dist_cols and "interface_band" in df.columns and pd.api.types.is_numeric_dtype(df["interface_band"]):
        band = df["interface_band"].to_numpy(np.float64)
        # if band is constant, fine; if per-row, fine too
        mask = np.zeros(len(df), dtype=bool)
        for c in dist_cols:
            v = df[c].to_numpy(np.float64)
            mask |= (v <= band)
        return mask

    # Final fallback: closest 2% to either surface (min distance)
    if dist_cols:
        dmin = None
        for c in dist_cols:
            v = df[c].to_numpy(np.float64)
            dmin = v if dmin is None else np.minimum(dmin, v)
        thr = np.quantile(dmin, 0.02)
        return (dmin <= thr)

    return None

def corr_abs_err_intensity(df: pd.DataFrame, abs_err: np.ndarray):
    """
    Correlation between absolute error and intensity.
    Use intensity = sqrt(E_mag^2 + H_mag^2) (i.e., sqrt(EH_energy)).
    """
    if "EH_energy" in df.columns and pd.api.types.is_numeric_dtype(df["EH_energy"]):
        inten = np.sqrt(df["EH_energy"].to_numpy(np.float64))
        if np.std(inten) > 1e-12 and np.std(abs_err) > 1e-12:
            return float(np.corrcoef(inten, abs_err)[0, 1])
    return float("nan")


# =========================
# MLP MODEL (robust rebuild)
# =========================
class MLPWithXi(nn.Module):
    """
    Backbone: Linear + act repeated.
    xi_head: Linear(last -> 1)
    y_head:  Linear((last+1) -> 1) on concat([h, xi])
    """
    def __init__(self, in_dim: int, hidden_sizes, activation="tanh"):
        super().__init__()
        act = nn.Tanh() if str(activation).lower() == "tanh" else nn.GELU()

        layers = []
        last = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last, int(h)))
            layers.append(act)
            last = int(h)

        self.backbone = nn.Sequential(*layers)
        self.xi_head = nn.Linear(last, 1)
        self.y_head = nn.Linear(last + 1, 1)

    def forward(self, x):
        h = self.backbone(x)
        xi = self.xi_head(h)
        y = self.y_head(torch.cat([h, xi], dim=1))
        return y, xi

def infer_mlp_arch_from_state_dict(sd: dict):
    """
    Infer in_dim + hidden_sizes from state_dict keys like:
      backbone.0.weight, backbone.2.weight, ...
    """
    pat = re.compile(r"^backbone\.(\d+)\.weight$")
    items = []
    for k, v in sd.items():
        m = pat.match(k)
        if m and hasattr(v, "shape") and len(v.shape) == 2:
            idx = int(m.group(1))
            items.append((idx, v.shape))
    if not items:
        raise RuntimeError("Could not infer MLP backbone from state_dict (missing backbone.*.weight keys).")

    items.sort(key=lambda t: t[0])
    in_dim = int(items[0][1][1])
    hidden_sizes = [int(s[0]) for _, s in items]  # out_features per Linear
    return in_dim, hidden_sizes


# =========================
# MAIN
# =========================
def main():
    ensure_dir(OUT_DIR)

    if not os.path.isfile(ZIP_PATH):
        raise FileNotFoundError(f"Missing: {ZIP_PATH}")

    root = extract_zip(ZIP_PATH, EXTRACT_DIR)
    print(f"[info] models zip: {ZIP_PATH}")
    print(f"[info] extracted models to: {root}")

    df = pd.read_csv(TEST_CSV)
    print(f"[data] loaded test: {TEST_CSV} rows={len(df)} cols={len(df.columns)}")

    # Ensure target + diagnostics exist
    df = ensure_energy_columns(df)

    # Interface mask from enriched geometry metadata
    near_mask = choose_interface_mask(df)
    if near_mask is not None:
        print(f"[geo] near-interface fraction = {float(np.mean(near_mask)):.4f}")
    else:
        print("[geo] near-interface mask: NOT AVAILABLE (no geometry cols found)")

    # Outlier info (for transparency)
    n_out = int(df["is_energy_outlier"].sum()) if "is_energy_outlier" in df.columns else 0
    print(f"[qc] energy outliers (robust z > {ROBUST_Z_THRESH}): {n_out}")

    # Find report jsons (poly + mlp)
    report_paths = []
    for dp, _, fn in os.walk(root):
        for f in fn:
            if re.match(r"report_.*\.json$", f, flags=re.IGNORECASE):
                report_paths.append(os.path.join(dp, f))

    if not report_paths:
        raise RuntimeError("No report_*.json found in extracted zip. Expected training reports next to models.")

    rows = []

    for rpt in sorted(report_paths):
        with open(rpt, "r", encoding="utf-8") as f:
            report = json.load(f)

        rpt_dir = os.path.dirname(rpt)
        target = report.get("target", None)
        if target is None or target not in df.columns:
            continue

        # Identify if this is poly report or MLP report
        is_poly = ("best_degree" in report) and ("numeric_features" in report)
        is_mlp = ("preprocess_path" in report) and ("y_scaler_path" in report)

        # per-report drop control (poly explicitly has it; mlp doesn’t, so default True for consistency)
        drop_outliers_this = bool(report.get("drop_outliers", True))

        if is_poly:
            model_type = "poly"
            model_candidates = [p for p in os.listdir(rpt_dir) if p.lower().endswith((".joblib", ".pkl"))]
            if not model_candidates:
                print(f"[skip] poly report at {rpt} but no model file found next to it.")
                continue
            model_path = os.path.join(rpt_dir, model_candidates[0])

            numeric_features = report.get("numeric_features", [])
            categorical_features = report.get("categorical_features", [])
            feat_cols = list(numeric_features) + list(categorical_features)

            missing = [c for c in feat_cols if c not in df.columns]
            if missing:
                print(f"[skip] {model_path} missing columns in test csv: {missing}")
                continue

            model = joblib.load(model_path)

            data_use = df.dropna(subset=feat_cols + [target]).copy()

            # Apply same cleaning idea as your saved predictions
            n0 = len(data_use)
            dropped_oob = 0
            dropped_out = 0
            if DROP_OOB and "is_oob" in data_use.columns:
                before = len(data_use)
                data_use = data_use[data_use["is_oob"].to_numpy(np.float64) <= 0.5]
                dropped_oob = before - len(data_use)
            if DROP_ENERGY_OUTLIERS and drop_outliers_this and "is_energy_outlier" in data_use.columns:
                before = len(data_use)
                data_use = data_use[data_use["is_energy_outlier"].to_numpy(np.float64) <= 0.5]
                dropped_out = before - len(data_use)

            X_df = data_use[feat_cols]  # keep as DataFrame for ColumnTransformer
            y_true = data_use[target].to_numpy(dtype=np.float64)

            y_pred = np.asarray(model.predict(X_df), dtype=np.float64).reshape(-1)
            abs_err = np.abs(y_pred - y_true)

            fit_rmse = rmse(y_true, y_pred)
            fit_mae = mean_absolute_error(y_true, y_pred)
            fit_r2 = r2_score(y_true, y_pred)

            # interface sensitivity
            near_ratio = float("nan")
            if near_mask is not None:
                near_mask_use = near_mask[data_use.index.to_numpy()]
                if near_mask_use.any() and (~near_mask_use).any():
                    rmse_bulk = rmse(y_true[~near_mask_use], y_pred[~near_mask_use])
                    rmse_near = rmse(y_true[near_mask_use], y_pred[near_mask_use])
                    if rmse_bulk > 1e-12:
                        near_ratio = rmse_near / rmse_bulk

            note = f"OK; dropped_oob={dropped_oob}; dropped_outliers={dropped_out}; n0={n0}"
            rows.append({
                "model_name": safe_relpath(model_path, root),
                "model_type": model_type,
                "dataset": os.path.basename(TEST_CSV),
                "target_set": target,
                "n_samples": int(len(y_true)),
                "rmse": float(fit_rmse),
                "mae": float(fit_mae),
                "r2": float(fit_r2),
                "near_if_ratio": float(near_ratio),
                "abs_err_corr_intensity": corr_abs_err_intensity(data_use, abs_err),
                "phys_rel_curlE_rms": float("nan"),   # not applicable (scalar output)
                "phys_rel_divB_rms": float("nan"),    # not applicable (scalar output)
                "notes": note,
            })
            print(f"[ok] poly {target}: rmse={fit_rmse:.4f} r2={fit_r2:.3f}")

        elif is_mlp:
            model_type = "mlp"

            preprocess_path = os.path.join(rpt_dir, "preprocess.joblib")
            y_scaler_path = os.path.join(rpt_dir, "y_scaler.joblib")

            pt_files = [p for p in os.listdir(rpt_dir) if p.lower().endswith((".pt", ".pth"))]
            if not pt_files:
                print(f"[skip] MLP report at {rpt} but no .pt model found next to it.")
                continue
            model_path = os.path.join(rpt_dir, pt_files[0])

            if not os.path.isfile(preprocess_path) or not os.path.isfile(y_scaler_path):
                print(f"[skip] missing preprocess.joblib or y_scaler.joblib next to {model_path}")
                continue

            preprocess = joblib.load(preprocess_path)
            y_scaler = joblib.load(y_scaler_path)

            ckpt = torch.load(model_path, map_location="cpu")

            # handle both formats: {"state_dict": ...} OR raw state_dict
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                sd = ckpt.get("state_dict", None)
                cfg = ckpt.get("config", {}) or {}
            elif isinstance(ckpt, dict) and any(k.startswith("backbone.") for k in ckpt.keys()):
                sd = ckpt
                cfg = {}
            else:
                print(f"[skip] {model_path} unrecognized checkpoint format")
                continue

            if sd is None:
                print(f"[skip] {model_path} has no state_dict")
                continue

            # Infer architecture from weights (most robust)
            try:
                in_dim, hidden_sizes = infer_mlp_arch_from_state_dict(sd)
            except Exception as e:
                print(f"[skip] {model_path} -> could not infer MLP arch from state_dict: {e}")
                continue

            activation = cfg.get("activation", "tanh")
            model = MLPWithXi(in_dim=in_dim, hidden_sizes=hidden_sizes, activation=activation)
            model.load_state_dict(sd, strict=True)
            model.eval()

            # Feature columns: prefer cfg; fallback to what preprocess likely expects
            numeric_features = cfg.get("numeric_features", ["x", "y", "z", "f0"])
            categorical_features = cfg.get("categorical_features", ["pol"])
            feat_cols = list(numeric_features) + list(categorical_features)

            missing = [c for c in feat_cols if c not in df.columns]
            if missing:
                print(f"[skip] {model_path} missing columns in test csv: {missing}")
                continue

            data_use = df.dropna(subset=feat_cols + [target]).copy()

            # Apply same cleaning idea as your saved predictions
            n0 = len(data_use)
            dropped_oob = 0
            dropped_out = 0
            if DROP_OOB and "is_oob" in data_use.columns:
                before = len(data_use)
                data_use = data_use[data_use["is_oob"].to_numpy(np.float64) <= 0.5]
                dropped_oob = before - len(data_use)
            if DROP_ENERGY_OUTLIERS and drop_outliers_this and "is_energy_outlier" in data_use.columns:
                before = len(data_use)
                data_use = data_use[data_use["is_energy_outlier"].to_numpy(np.float64) <= 0.5]
                dropped_out = before - len(data_use)

            X_raw = data_use[feat_cols]
            X_proc = preprocess.transform(X_raw)
            if hasattr(X_proc, "toarray"):
                X_proc = X_proc.toarray()
            X_proc = np.asarray(X_proc, dtype=np.float32)

            y_true = data_use[target].to_numpy(dtype=np.float64).reshape(-1, 1)

            with torch.no_grad():
                y_scaled_pred, _xi_pred = model(torch.from_numpy(X_proc))
                y_scaled_pred = y_scaled_pred.cpu().numpy().astype(np.float64)

            # inverse scale back to target units
            try:
                y_pred = y_scaler.inverse_transform(y_scaled_pred).reshape(-1)
            except Exception:
                y_pred = y_scaled_pred.reshape(-1)

            y_true_1d = y_true.reshape(-1)
            abs_err = np.abs(y_pred - y_true_1d)

            fit_rmse = rmse(y_true_1d, y_pred)
            fit_mae = mean_absolute_error(y_true_1d, y_pred)
            fit_r2 = r2_score(y_true_1d, y_pred)

            near_ratio = float("nan")
            if near_mask is not None:
                near_mask_use = near_mask[data_use.index.to_numpy()]
                if near_mask_use.any() and (~near_mask_use).any():
                    rmse_bulk = rmse(y_true_1d[~near_mask_use], y_pred[~near_mask_use])
                    rmse_near = rmse(y_true_1d[near_mask_use], y_pred[near_mask_use])
                    if rmse_bulk > 1e-12:
                        near_ratio = rmse_near / rmse_bulk

            note = f"OK; dropped_oob={dropped_oob}; dropped_outliers={dropped_out}; n0={n0}; arch={hidden_sizes}"
            rows.append({
                "model_name": safe_relpath(model_path, root),
                "model_type": model_type,
                "dataset": os.path.basename(TEST_CSV),
                "target_set": target,
                "n_samples": int(len(y_true_1d)),
                "rmse": float(fit_rmse),
                "mae": float(fit_mae),
                "r2": float(fit_r2),
                "near_if_ratio": float(near_ratio),
                "abs_err_corr_intensity": corr_abs_err_intensity(data_use, abs_err),
                "phys_rel_curlE_rms": float("nan"),   # not applicable (scalar output)
                "phys_rel_divB_rms": float("nan"),    # not applicable (scalar output)
                "notes": note,
            })
            print(f"[ok] mlp {target}: rmse={fit_rmse:.4f} r2={fit_r2:.3f}")

    out = pd.DataFrame(rows)
    ensure_dir(OUT_DIR)
    out.to_csv(OUT_CSV, index=False)
    print(f"\n[done] wrote: {OUT_CSV}")
    print(out)


if __name__ == "__main__":
    main()
