#!/usr/bin/env python3
"""
enrich_dataset_for_pinn.py

Enrich the GFG/MEEP phasor-field dataset so it is ready for a *parametric* Maxwell PINN.

Input (from your generator):
- manifest_runs.jsonl  (one JSON line per run; includes eps_d, mu_m, r_d, r_m, c_d, c_m, resolution, etc.)
- fields_train.csv / fields_val.csv / fields_test.csv  (phasor E/H components sampled in ROI)

Output:
- fields_*_enriched.csv with:
  - run parameters attached per row (sphere radii/centers, eps_d, mu_m, etc.)
  - local material coefficients eps_local(x), mu_local(x) (piecewise constant from sphere membership)
  - interface proximity flags for stable physics-loss masking
  - derived magnitudes and energy proxies (your |E|^2+|H|^2 and a physics-weighted proxy)

Why this matters:
A Maxwell PINN needs the PDE coefficients at the collocation points.
In your dataset, epsilon/mu vary by region (vacuum vs dielectric sphere vs magnetic sphere),
so we must reconstruct eps(x), mu(x) from per-run geometry.

Dependencies:
- numpy, pandas (standard in most ML environments)

Usage:
    python enrich_dataset_for_pinn.py \
        --in_dir  /path/to/dataset_final \
        --out_dir /path/to/dataset_final_enriched \
        --interface_cells 1.5

Notes:
- This script assumes your spheres do NOT overlap (your generator enforces side-by-side with gap >= 0).
- If you later want collocation points (unlabeled), generate them in the ROI and use the same
  "local material" logic implemented here.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd


FIELD_FILES = {
    "train": "fields_train.csv",
    "val":   "fields_val.csv",
    "test":  "fields_test.csv",
}


def load_manifest(manifest_path: str) -> pd.DataFrame:
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    # expand centers into columns
    df[["c_d_x", "c_d_y", "c_d_z"]] = pd.DataFrame(df["c_d"].tolist(), index=df.index)
    df[["c_m_x", "c_m_y", "c_m_z"]] = pd.DataFrame(df["c_m"].tolist(), index=df.index)
    keep = [
        "run_id", "eps_d", "mu_m", "r_d", "r_m",
        "c_d_x", "c_d_y", "c_d_z", "c_m_x", "c_m_y", "c_m_z",
        "resolution", "pml", "roi_margin", "adj_gap", "side_axis",
        "cell_size", "seed",
    ]
    return df[keep]


def mag2(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    return re * re + im * im


def enrich_split(df: pd.DataFrame, runs_df: pd.DataFrame, interface_cells: float) -> pd.DataFrame:
    out = df.merge(runs_df, on="run_id", how="left", validate="many_to_one")
    if out.isna().any().any():
        missing = out[out["eps_d"].isna()]["run_id"].unique().tolist()
        raise RuntimeError(f"Missing run metadata for run_id(s): {missing}")

    # omega from f0
    out["omega"] = 2.0 * np.pi * out["f0"].astype(float)

    # point arrays
    x = out["x"].to_numpy(float)
    y = out["y"].to_numpy(float)
    z = out["z"].to_numpy(float)
    p = np.stack([x, y, z], axis=1)

    cd = np.stack(
        [out["c_d_x"].to_numpy(float), out["c_d_y"].to_numpy(float), out["c_d_z"].to_numpy(float)],
        axis=1,
    )
    cm = np.stack(
        [out["c_m_x"].to_numpy(float), out["c_m_y"].to_numpy(float), out["c_m_z"].to_numpy(float)],
        axis=1,
    )

    dist_d = np.linalg.norm(p - cd, axis=1)
    dist_m = np.linalg.norm(p - cm, axis=1)

    r_d = out["r_d"].to_numpy(float)
    r_m = out["r_m"].to_numpy(float)

    sd_d = dist_d - r_d  # signed distance to dielectric surface
    sd_m = dist_m - r_m  # signed distance to magnetic surface

    out["sd_diel"] = sd_d
    out["sd_mag"] = sd_m
    out["dist_to_diel_surface"] = np.abs(sd_d)
    out["dist_to_mag_surface"] = np.abs(sd_m)

    in_d = sd_d <= 0.0
    in_m = sd_m <= 0.0

    # region_id: 0 vacuum, 1 dielectric sphere, 2 magnetic sphere
    region = np.zeros(len(out), dtype=np.int8)
    region[in_d] = 1
    region[in_m] = 2
    out["region_id"] = region
    out["is_in_dielectric"] = in_d
    out["is_in_magnetic"] = in_m

    # local eps/mu (piecewise constant)
    eps_local = np.ones(len(out), dtype=np.float32)
    mu_local = np.ones(len(out), dtype=np.float32)
    eps_local[in_d] = out.loc[in_d, "eps_d"].to_numpy(float)
    mu_local[in_m] = out.loc[in_m, "mu_m"].to_numpy(float)
    out["eps_local"] = eps_local
    out["mu_local"] = mu_local

    # interface band: N grid cells around surfaces
    band = interface_cells / out["resolution"].astype(float)
    out["interface_band"] = band
    out["is_near_diel_interface"] = out["dist_to_diel_surface"] <= band
    out["is_near_mag_interface"] = out["dist_to_mag_surface"] <= band
    out["is_near_interface"] = out["is_near_diel_interface"] | out["is_near_mag_interface"]

    # derived magnitudes/energies
    Ex2 = mag2(out["E_x_re"].to_numpy(float), out["E_x_im"].to_numpy(float))
    Ey2 = mag2(out["E_y_re"].to_numpy(float), out["E_y_im"].to_numpy(float))
    Ez2 = mag2(out["E_z_re"].to_numpy(float), out["E_z_im"].to_numpy(float))
    Hx2 = mag2(out["H_x_re"].to_numpy(float), out["H_x_im"].to_numpy(float))
    Hy2 = mag2(out["H_y_re"].to_numpy(float), out["H_y_im"].to_numpy(float))
    Hz2 = mag2(out["H_z_re"].to_numpy(float), out["H_z_im"].to_numpy(float))

    out["E2"] = Ex2 + Ey2 + Ez2
    out["H2"] = Hx2 + Hy2 + Hz2

    # your project target:
    out["EH_energy"] = out["E2"] + out["H2"]

    # physics-aligned proxy (up to a factor of 1/2; we keep the scaling simple):
    out["energy_phys_proxy"] = out["eps_local"] * out["E2"] + out["mu_local"] * out["H2"]

    out["E_mag"] = np.sqrt(out["E2"])
    out["H_mag"] = np.sqrt(out["H2"])

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Path to dataset_final (contains manifest_runs.jsonl and fields_*.csv)")
    ap.add_argument("--out_dir", required=True, help="Where to write enriched CSVs")
    ap.add_argument("--interface_cells", type=float, default=1.5, help="Mask width around interfaces in grid cells")
    args = ap.parse_args()

    in_dir = os.path.abspath(args.in_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    manifest_path = os.path.join(in_dir, "manifest_runs.jsonl")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"manifest_runs.jsonl not found in: {in_dir}")

    runs_df = load_manifest(manifest_path)

    for split, fn in FIELD_FILES.items():
        path = os.path.join(in_dir, fn)
        if not os.path.exists(path):
            print(f"[warn] Missing {fn} in {in_dir}; skipping {split}.")
            continue
        df = pd.read_csv(path)
        out = enrich_split(df, runs_df, interface_cells=args.interface_cells)
        out_path = os.path.join(out_dir, f"fields_{split}_enriched.csv")
        out.to_csv(out_path, index=False)
        print(f"[ok] wrote {out_path} rows={len(out):,} cols={out.shape[1]}")

    # copy manifest for convenience
    out_manifest = os.path.join(out_dir, "manifest_runs.jsonl")
    if not os.path.exists(out_manifest):
        with open(manifest_path, "r", encoding="utf-8") as fsrc, open(out_manifest, "w", encoding="utf-8") as fdst:
            fdst.write(fsrc.read())

    print("[done] enrichment complete")


if __name__ == "__main__":
    main()
