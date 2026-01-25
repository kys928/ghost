import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Evaluate multiple Ghost/GFG checkpoints on the same test split
# - Robust to different state_dict naming (trunk vs trunk_fields/trunk_xi)
# - Avoids huge output files (prevents disk-full crashes)
# ============================================================

TEST_CSV = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\Clean\dataset_final_enriched\fields_test_enriched.csv"
OUT_DIR  = r"C:\Users\adm\Desktop\SecondIndividual\Evaluation\xi_batch_eval"

# If True: write per-point files (but "skinny" to save space).
# If False: only summary CSVs are written (recommended if disk is tight).
WRITE_PER_POINT = True

# Only these columns are kept in per-point output (much smaller than full CSV)
PER_POINT_KEEP_COLS = [
    "run_id", "pol", "x", "y", "z",
    "EH_energy",  # remove if you want even smaller
]

XYZ_COLS = ["x", "y", "z"]
RUN_COLS = [
    "eps_d","mu_m","r_d","r_m",
    "c_d_x","c_d_y","c_d_z",
    "c_m_x","c_m_y","c_m_z",
    "f0",
    "eps_local","mu_local",
    "pol",
]

MODELS = [
    {
        "name": "Ghost",
        "ckpt": r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Ghost\Ghost.pt",
        "std":  r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Ghost\standardizers.json",
    },
    {
        "name": "Ghost_2",
        "ckpt": r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Ghost\Ghost_2.pt",
        "std":  r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Ghost\standardizers_2.json",
    },
    {
        "name": "best_Ghost",
        "ckpt": r"C:\Users\adm\Desktop\SecondIndividual\trained_models\pinn\Ghost\best_Ghost.pt",
        "std":  r"C:\Users\adm\Desktop\SecondIndividual\Metadata\Ghost_standardizers_best.json",
    },
]


# -------------------------
# MODEL
# -------------------------
class FourierFeatures(nn.Module):
    def __init__(self, B: torch.Tensor):
        super().__init__()
        self.register_buffer("B", B)  # (M,3)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * np.pi) * (xyz @ self.B.T)  # (N,M)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)  # (N,2M)


class GFGNet(nn.Module):
    def __init__(self, B: torch.Tensor, in_dim: int, width: int):
        super().__init__()
        self.ff = FourierFeatures(B)

        def trunk():
            return nn.Sequential(
                nn.Linear(in_dim, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
                nn.Linear(width, width), nn.SiLU(),
            )

        self.trunk_fields = trunk()
        self.head_fields = nn.Linear(width, 12)

        self.trunk_xi = trunk()
        self.head_xi = nn.Linear(width, 1)

        # positive params (some checkpoints may not contain them; safe defaults)
        self.alpha_raw = nn.Parameter(torch.zeros(()))
        self.kappa_raw = nn.Parameter(torch.zeros(()))
        self.log_m2    = nn.Parameter(torch.zeros(()))

    @property
    def alpha(self): return F.softplus(self.alpha_raw)
    @property
    def kappa(self): return F.softplus(self.kappa_raw)
    @property
    def m2(self):    return torch.exp(self.log_m2)

    def forward(self, feats: torch.Tensor):
        hF = self.trunk_fields(feats)
        fields12 = self.head_fields(hF)

        hX = self.trunk_xi(feats)
        xi = self.head_xi(hX).squeeze(-1)
        return fields12, xi


# -------------------------
# UTILS
# -------------------------
def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def strip_prefixes(sd: dict) -> dict:
    keys = list(sd.keys())
    if keys and all(k.startswith("module.") for k in keys):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    keys = list(sd.keys())
    if keys and all(k.startswith("model.") for k in keys):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    return sd


def extract_state_dict(ckpt_obj):
    if not isinstance(ckpt_obj, dict):
        raise ValueError("Checkpoint is not a dict.")

    if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        sd = ckpt_obj["model"]
    elif "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
        sd = ckpt_obj["state_dict"]
    else:
        sd = ckpt_obj

    return strip_prefixes(sd)


def find_ff_B(sd: dict) -> torch.Tensor:
    if "ff.B" in sd:
        return sd["ff.B"]
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and k.endswith("ff.B"):
            return v
    raise ValueError("Could not locate Fourier matrix B in checkpoint (expected key like 'ff.B').")


def infer_width_from_sd(sd: dict, in_dim_expected: int) -> int:
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == in_dim_expected:
            return int(v.shape[0])
    raise ValueError(f"Could not infer width: no 2D weight with in_features={in_dim_expected} found.")


def remap_shared_trunk(sd: dict) -> dict:
    """
    Older checkpoints use a single 'trunk.*' (shared for fields+xi).
    Our current model expects trunk_fields.* and trunk_xi.*.

    This duplicates trunk.* into both.
    """
    has_shared = any(k.startswith("trunk.") for k in sd.keys())
    has_split = any(k.startswith("trunk_fields.") for k in sd.keys()) or any(k.startswith("trunk_xi.") for k in sd.keys())
    if has_shared and not has_split:
        new_sd = dict(sd)
        for k, v in sd.items():
            if k.startswith("trunk."):
                suffix = k[len("trunk."):]
                new_sd[f"trunk_fields.{suffix}"] = v
                new_sd[f"trunk_xi.{suffix}"] = v
        return new_sd
    return sd


def encode_pol(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df["pol"].dtype == object:
        pol_map = {"Ey": 0.0, "Ez": 1.0, "Ex": 2.0}
        df["pol"] = df["pol"].map(pol_map)
        if df["pol"].isna().any():
            bad = df.loc[df["pol"].isna(), "pol"].unique()
            raise ValueError(f"Unknown pol values encountered: {bad}")
    return df


def apply_standardizers(df: pd.DataFrame, std: dict) -> pd.DataFrame:
    df = df.copy()

    if len(std["coord_mean"]) != 3 or len(std["coord_std"]) != 3:
        raise ValueError("Standardizers coord_mean/coord_std must be length 3.")
    if len(RUN_COLS) != len(std["param_mean"]) or len(RUN_COLS) != len(std["param_std"]):
        raise ValueError(
            f"Param count mismatch: RUN_COLS has {len(RUN_COLS)} but standardizers expects {len(std['param_mean'])}."
        )

    for i, c in enumerate(XYZ_COLS):
        df[c] = (df[c] - std["coord_mean"][i]) / (std["coord_std"][i] + 1e-12)

    for i, c in enumerate(RUN_COLS):
        df[c] = (df[c] - std["param_mean"][i]) / (std["param_std"][i] + 1e-12)

    return df


def build_feats(model: GFGNet, df_std: pd.DataFrame) -> torch.Tensor:
    xyz = torch.tensor(df_std[XYZ_COLS].to_numpy(), dtype=torch.float32)
    run = torch.tensor(df_std[RUN_COLS].to_numpy(), dtype=torch.float32)

    base = torch.cat([xyz, run], dim=1)
    ff   = model.ff(xyz)
    return torch.cat([base, ff], dim=1)


def infer_xi(model: GFGNet, feats: torch.Tensor, batch_size: int = 200_000) -> np.ndarray:
    xi_all = []
    with torch.no_grad():
        for i in range(0, feats.shape[0], batch_size):
            _, xi = model(feats[i:i+batch_size])
            xi_all.append(xi.cpu().numpy())
    return np.concatenate(xi_all, axis=0)


def safe_to_csv(df: pd.DataFrame, path: str):
    """
    Write CSV safely. If disk is full, raise with a helpful message.
    """
    try:
        df.to_csv(path, index=False)
    except OSError as e:
        if "No space left on device" in str(e):
            raise OSError(
                f"No space left on device while writing:\n  {path}\n\n"
                f"Fix: set WRITE_PER_POINT=False, or remove columns from PER_POINT_KEEP_COLS, "
                f"or delete/move old files in:\n  {OUT_DIR}"
            ) from e
        raise


def evaluate_one(model_name: str, ckpt_path: str, std_path: str, df_raw: pd.DataFrame) -> dict:
    ckpt_obj = torch.load(ckpt_path, map_location="cpu")
    sd = extract_state_dict(ckpt_obj)
    sd = remap_shared_trunk(sd)

    B = find_ff_B(sd)
    M = int(B.shape[0])
    in_dim_expected = (3 + len(RUN_COLS)) + (2 * M)

    width = infer_width_from_sd(sd, in_dim_expected)

    model = GFGNet(B=B, in_dim=in_dim_expected, width=width)

    # Strict load should now succeed for shared-trunk checkpoints too, but keep fallback.
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError:
        model.load_state_dict(sd, strict=False)

    model.eval()

    std = load_json(std_path)

    df_std = encode_pol(df_raw)
    df_std = apply_standardizers(df_std, std)

    feats = build_feats(model, df_std)
    assert feats.shape[1] == in_dim_expected, f"[{model_name}] feats dim {feats.shape[1]} != {in_dim_expected}"

    xi_pred = infer_xi(model, feats)

    alpha = float(model.alpha.detach().cpu())
    z_pred = 1.0 + alpha * xi_pred

    # Summary
    out = pd.DataFrame({"xi_pred": xi_pred, "Z_pred": z_pred})
    summary = {
        "model": model_name,
        "ckpt_path": ckpt_path,
        "std_path": std_path,
        "fourier_M": M,
        "in_dim": in_dim_expected,
        "width": width,
        "alpha": alpha,
        "xi_mean": float(out["xi_pred"].mean()),
        "xi_std": float(out["xi_pred"].std()),
        "xi_p01": float(out["xi_pred"].quantile(0.01)),
        "xi_p99": float(out["xi_pred"].quantile(0.99)),
        "Z_mean": float(out["Z_pred"].mean()),
        "Z_std": float(out["Z_pred"].std()),
        "n_rows": int(len(df_raw)),
    }

    if "EH_energy" in df_raw.columns:
        summary["corr_xi_EH_energy"] = float(pd.Series(xi_pred).corr(df_raw["EH_energy"]))
    else:
        summary["corr_xi_EH_energy"] = np.nan

    # Write outputs
    os.makedirs(OUT_DIR, exist_ok=True)
    sum_path = os.path.join(OUT_DIR, f"xi_inference_{model_name}_summary.csv")
    pd.DataFrame([summary]).to_csv(sum_path, index=False)

    if WRITE_PER_POINT:
        # Skinny per-point file
        keep = [c for c in PER_POINT_KEEP_COLS if c in df_raw.columns]
        df_pp = df_raw[keep].copy()
        df_pp["xi_pred"] = xi_pred
        df_pp["Z_pred"] = z_pred

        pp_path = os.path.join(OUT_DIR, f"xi_inference_{model_name}_skinny.csv")
        safe_to_csv(df_pp, pp_path)

        print(f"\n[{model_name}] wrote:\n  {pp_path}\n  {sum_path}")
    else:
        print(f"\n[{model_name}] wrote:\n  {sum_path}")

    print(f"[{model_name}] alpha={alpha:.6g} xi_mean={summary['xi_mean']:.6g} xi_std={summary['xi_std']:.6g} "
          f"corr(xi,EH_energy)={summary['corr_xi_EH_energy']:.6g}")

    return summary


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df_raw = pd.read_csv(TEST_CSV)

    required = set(XYZ_COLS + RUN_COLS)
    missing = [c for c in required if c not in df_raw.columns]
    if missing:
        raise ValueError(f"Test CSV missing required columns: {missing}")

    all_summaries = []
    for m in MODELS:
        all_summaries.append(evaluate_one(m["name"], m["ckpt"], m["std"], df_raw))

    combined_path = os.path.join(OUT_DIR, "xi_inference_ALL_summaries.csv")
    pd.DataFrame(all_summaries).to_csv(combined_path, index=False)
    print("\nWrote combined summary:", combined_path)


if __name__ == "__main__":
    main()
