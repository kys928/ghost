"""
Dataset_Allocation_Script.py

Generates a single reproducible, simulated full electromagnetic-field dataset using Meep (FDTD).

Scene
  - Plane-wave excitation (implemented as a broad source plane near the left boundary)
  - Two objects:
      1) Primary dielectric sphere (moderate size)
      2) Secondary dielectric inclusion sphere (small size), possibly near/inside primary

Outputs (per sampled point)
  - Coordinates (x,y,z) at grid points inside an ROI (excluding PML + margin)
  - Complex phasors at a single frequency f0: Ex, Ey, Ez, Hx, Hy, Hz (real+imag)
  - run_id, split, polarization label, f0, meta_hash

Splitting
  - Split assignment is per run_id (no leakage). All points from a run_id belong to one split.

Notes
  - This is a dataset generator, not a cleaner. Cleaning/normalization is meant to happen later.
  - This uses H rather than B. If you want B, convert later (B = μ0 H in vacuum / μr documented).

Dependencies
  - meep, numpy (required)
  - pandas, pyarrow (optional, for parquet conversion helper at the bottom)
"""

import os
import json
import math
import csv
import hashlib
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np

try:
    import meep as mp
except Exception as e:
    raise RuntimeError(
        "Failed to import meep. On Windows, use WSL2 or Linux with conda-forge: "
        "conda install -c conda-forge meep"
    ) from e


# =========================
# User-editable CONFIG
# =========================

OUT_DIR = "dataset"  # will be created if missing

BASE_SEED = 1337

# Dataset size: start small, validate pipeline, then scale
N_RUNS = 30
POINTS_PER_RUN = 1500

# Splits by run_id
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# FDTD / geometry
RESOLUTION = 18  # grid points per Meep length unit (higher = slower)
PML_THICKNESS = 1.0
ROI_MARGIN = 0.5

# Cell size (Meep units)
Lx, Ly, Lz = 10.0, 8.0, 8.0

# Source (frequency-domain target)
F0 = 0.15           # frequency in Meep units (keep fixed for v1)
FWIDTH = 0.10       # gaussian pulse bandwidth; DFT will extract at F0
RUN_TIME = 220      # simulation time; increase if fields look underconverged

# Parameter ranges (v1)
EPS1_RANGE = (2.0, 6.0)     # primary permittivity
EPS2_RANGE = (2.0, 10.0)    # secondary permittivity
R1_RANGE = (0.7, 1.3)       # primary radius
R2_RANGE = (0.18, 0.45)     # secondary radius

# Keep objects away from boundaries
OBJ_MARGIN = 1.2  # additional safety margin beyond PML+ROI_MARGIN


# =========================
# Data structures
# =========================

@dataclass(frozen=True)
class RunParams:
    run_id: int
    seed: int
    split: str
    f0: float
    pol: str
    cell_size: Tuple[float, float, float]
    resolution: int
    pml: float
    roi_margin: float
    # Primary object
    eps1: float
    r1: float
    c1: Tuple[float, float, float]
    # Secondary inclusion
    eps2: float
    r2: float
    c2: Tuple[float, float, float]


# =========================
# Utility
# =========================

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def stable_json_hash(obj: Dict) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))

def ensure_dirs():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)

def split_for_run_index(i: int) -> str:
    # deterministic split assignment by index
    n_train = int(round(N_RUNS * TRAIN_FRAC))
    n_val = int(round(N_RUNS * VAL_FRAC))
    # remainder is test
    if i < n_train:
        return "train"
    if i < n_train + n_val:
        return "val"
    return "test"

def rng_for_run(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)

def sample_in_box(rng: np.random.Generator, xmin, xmax, ymin, ymax, zmin, zmax) -> Tuple[float, float, float]:
    x = rng.uniform(xmin, xmax)
    y = rng.uniform(ymin, ymax)
    z = rng.uniform(zmin, zmax)
    return x, y, z

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def compute_roi() -> Tuple[mp.Vector3, mp.Vector3]:
    """
    Returns (roi_center, roi_size) excluding PML and margin.
    """
    roi_size = mp.Vector3(
        Lx - 2.0 * (PML_THICKNESS + ROI_MARGIN),
        Ly - 2.0 * (PML_THICKNESS + ROI_MARGIN),
        Lz - 2.0 * (PML_THICKNESS + ROI_MARGIN),
    )
    roi_center = mp.Vector3(0.0, 0.0, 0.0)
    if roi_size.x <= 0 or roi_size.y <= 0 or roi_size.z <= 0:
        raise ValueError("ROI is non-positive. Reduce PML/margins or increase cell size.")
    return roi_center, roi_size

def roi_bounds(roi_center: mp.Vector3, roi_size: mp.Vector3) -> Tuple[float, float, float, float, float, float]:
    xmin = roi_center.x - roi_size.x / 2.0
    xmax = roi_center.x + roi_size.x / 2.0
    ymin = roi_center.y - roi_size.y / 2.0
    ymax = roi_center.y + roi_size.y / 2.0
    zmin = roi_center.z - roi_size.z / 2.0
    zmax = roi_center.z + roi_size.z / 2.0
    return xmin, xmax, ymin, ymax, zmin, zmax

def safe_object_bounds() -> Tuple[float, float, float, float, float, float]:
    """
    Computes object placement bounds that avoid PML and boundaries.
    """
    # Keep objects inside an inner box
    inner_margin = PML_THICKNESS + ROI_MARGIN + OBJ_MARGIN
    xmin = -Lx/2 + inner_margin
    xmax =  Lx/2 - inner_margin
    ymin = -Ly/2 + inner_margin
    ymax =  Ly/2 - inner_margin
    zmin = -Lz/2 + inner_margin
    zmax =  Lz/2 - inner_margin
    if xmin >= xmax or ymin >= ymax or zmin >= zmax:
        raise ValueError("Cell too small for object margins. Increase cell size or reduce OBJ_MARGIN.")
    return xmin, xmax, ymin, ymax, zmin, zmax


# =========================
# Run parameter sampling
# =========================

def sample_run_params(run_id: int) -> RunParams:
    split = split_for_run_index(run_id)
    seed = BASE_SEED + 1000 * run_id

    rng = rng_for_run(seed)

    pol = "Ey" if (run_id % 2 == 0) else "Ez"  # balanced

    eps1 = float(rng.uniform(*EPS1_RANGE))
    eps2 = float(rng.uniform(*EPS2_RANGE))

    r1 = float(rng.uniform(*R1_RANGE))
    r2 = float(rng.uniform(*R2_RANGE))

    bx0, bx1, by0, by1, bz0, bz1 = safe_object_bounds()

    # Primary center
    c1 = sample_in_box(rng, bx0, bx1, by0, by1, bz0, bz1)

    # Secondary inclusion: prefer near primary to create localized structure
    # We'll sample around c1 with a Gaussian, then clamp to safe bounds.
    dx, dy, dz = rng.normal(0.0, 0.8), rng.normal(0.0, 0.8), rng.normal(0.0, 0.8)
    c2 = (
        clamp(c1[0] + dx, bx0, bx1),
        clamp(c1[1] + dy, by0, by1),
        clamp(c1[2] + dz, bz0, bz1),
    )

    return RunParams(
        run_id=run_id,
        seed=seed,
        split=split,
        f0=F0,
        pol=pol,
        cell_size=(Lx, Ly, Lz),
        resolution=RESOLUTION,
        pml=PML_THICKNESS,
        roi_margin=ROI_MARGIN,
        eps1=eps1,
        r1=r1,
        c1=c1,
        eps2=eps2,
        r2=r2,
        c2=c2,
    )


# =========================
# Meep simulation + sampling
# =========================

def build_sim(params: RunParams) -> Tuple[mp.Simulation, object, mp.Vector3, mp.Vector3]:
    cell = mp.Vector3(*params.cell_size)
    boundary_layers = [mp.PML(params.pml)]

    default_mat = mp.Medium(epsilon=1.0)  # vacuum-like

    # Two dielectric spheres
    primary = mp.Sphere(
        radius=params.r1,
        center=mp.Vector3(*params.c1),
        material=mp.Medium(epsilon=params.eps1),
    )
    secondary = mp.Sphere(
        radius=params.r2,
        center=mp.Vector3(*params.c2),
        material=mp.Medium(epsilon=params.eps2),
    )

    geometry = [primary, secondary]

    # Plane-wave-ish source: a broad source plane near left boundary.
    # With PML, the backward-propagating component is absorbed quickly.
    roi_center, roi_size = compute_roi()

    x_src = -params.cell_size[0] / 2.0 + params.pml + 0.2
    src_center = mp.Vector3(x_src, 0.0, 0.0)
    src_size = mp.Vector3(0.0, roi_size.y, roi_size.z)

    pol_comp = mp.Ey if params.pol == "Ey" else mp.Ez

    sources = [
        mp.Source(
            src=mp.GaussianSource(frequency=params.f0, fwidth=FWIDTH),
            component=pol_comp,
            center=src_center,
            size=src_size,
            amplitude=1.0,
        )
    ]

    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=boundary_layers,
        geometry=geometry,
        sources=sources,
        resolution=params.resolution,
        default_material=default_mat,
    )

    # Capture DFT fields (complex phasors at f0) in ROI
    dft_obj = sim.add_dft_fields(
        [mp.Ex, mp.Ey, mp.Ez, mp.Hx, mp.Hy, mp.Hz],
        params.f0, 0, 1,
        center=roi_center,
        size=roi_size,
    )

    return sim, dft_obj, roi_center, roi_size

def grid_coords(center: float, size: float, n: int, resolution: int) -> np.ndarray:
    """
    Approximate coordinate array for DFT grid points inside ROI.
    We treat samples as cell-centered at half-steps.
    """
    start = center - size / 2.0
    return start + (np.arange(n) + 0.5) / resolution

def sample_points_from_dft(
    sim: mp.Simulation,
    dft_obj,
    params: RunParams,
    roi_center: mp.Vector3,
    roi_size: mp.Vector3,
    n_points: int,
) -> np.ndarray:
    """
    Runs the simulation, extracts DFT arrays, then samples n_points from grid indices.

    Returns: rows as numpy structured array-like list of dicts in caller.
    """
    # Run simulation long enough for the DFT at f0 to converge.
    sim.run(until=RUN_TIME)

    # Pull DFT arrays (complex)
    Ex = sim.get_dft_array(dft_obj, mp.Ex, 0)
    Ey = sim.get_dft_array(dft_obj, mp.Ey, 0)
    Ez = sim.get_dft_array(dft_obj, mp.Ez, 0)
    Hx = sim.get_dft_array(dft_obj, mp.Hx, 0)
    Hy = sim.get_dft_array(dft_obj, mp.Hy, 0)
    Hz = sim.get_dft_array(dft_obj, mp.Hz, 0)

    # Shapes (nx, ny, nz)
    nx, ny, nz = Ex.shape

    rng = rng_for_run(params.seed + 777)

    # Random indices inside ROI grid
    ix = rng.integers(0, nx, size=n_points, endpoint=False)
    iy = rng.integers(0, ny, size=n_points, endpoint=False)
    iz = rng.integers(0, nz, size=n_points, endpoint=False)

    xs = grid_coords(roi_center.x, roi_size.x, nx, params.resolution)
    ys = grid_coords(roi_center.y, roi_size.y, ny, params.resolution)
    zs = grid_coords(roi_center.z, roi_size.z, nz, params.resolution)

    rows = []
    meta_hash = stable_json_hash(asdict(params))

    for a in range(n_points):
        i, j, k = int(ix[a]), int(iy[a]), int(iz[a])

        row = {
            "run_id": params.run_id,
            "split": params.split,
            "x": float(xs[i]),
            "y": float(ys[j]),
            "z": float(zs[k]),
            "pol": params.pol,
            "f0": float(params.f0),
            "E_x_re": float(np.real(Ex[i, j, k])),
            "E_x_im": float(np.imag(Ex[i, j, k])),
            "E_y_re": float(np.real(Ey[i, j, k])),
            "E_y_im": float(np.imag(Ey[i, j, k])),
            "E_z_re": float(np.real(Ez[i, j, k])),
            "E_z_im": float(np.imag(Ez[i, j, k])),
            "H_x_re": float(np.real(Hx[i, j, k])),
            "H_x_im": float(np.imag(Hx[i, j, k])),
            "H_y_re": float(np.real(Hy[i, j, k])),
            "H_y_im": float(np.imag(Hy[i, j, k])),
            "H_z_re": float(np.real(Hz[i, j, k])),
            "H_z_im": float(np.imag(Hz[i, j, k])),
            "meta_hash": meta_hash,
        }
        rows.append(row)

    # Free memory associated with this sim instance
    sim.reset_meep()

    return rows


# =========================
# Main dataset generation
# =========================

def main():
    ensure_dirs()

    manifest_path = os.path.join(OUT_DIR, "manifest_runs.jsonl")
    run_dir = os.path.join(OUT_DIR, "runs")

    # Output split files (streaming CSV)
    train_csv = os.path.join(OUT_DIR, "fields_train.csv")
    val_csv = os.path.join(OUT_DIR, "fields_val.csv")
    test_csv = os.path.join(OUT_DIR, "fields_test.csv")

    # Define column order once
    fieldnames = [
        "run_id","split","x","y","z","pol","f0",
        "E_x_re","E_x_im","E_y_re","E_y_im","E_z_re","E_z_im",
        "H_x_re","H_x_im","H_y_re","H_y_im","H_z_re","H_z_im",
        "meta_hash",
    ]

    # Open writers
    f_train = open(train_csv, "w", newline="", encoding="utf-8")
    f_val = open(val_csv, "w", newline="", encoding="utf-8")
    f_test = open(test_csv, "w", newline="", encoding="utf-8")
    w_train = csv.DictWriter(f_train, fieldnames=fieldnames)
    w_val = csv.DictWriter(f_val, fieldnames=fieldnames)
    w_test = csv.DictWriter(f_test, fieldnames=fieldnames)
    w_train.writeheader()
    w_val.writeheader()
    w_test.writeheader()

    # Manifest writer
    f_manifest = open(manifest_path, "w", encoding="utf-8")

    print(f"[info] Generating dataset into: {os.path.abspath(OUT_DIR)}")
    print(f"[info] Runs={N_RUNS}, points/run={POINTS_PER_RUN}, f0={F0}, resolution={RESOLUTION}")

    for run_id in range(N_RUNS):
        params = sample_run_params(run_id)

        # Save run metadata JSON
        run_json_path = os.path.join(run_dir, f"run_{run_id:06d}.json")
        with open(run_json_path, "w", encoding="utf-8") as f:
            json.dump(asdict(params), f, indent=2, sort_keys=True)

        # Append to manifest
        manifest_row = asdict(params)
        manifest_row["meta_hash"] = stable_json_hash(manifest_row)
        f_manifest.write(json.dumps(manifest_row, sort_keys=True) + "\n")

        # Build and run simulation, sample points
        try:
            sim, dft_obj, roi_center, roi_size = build_sim(params)
            rows = sample_points_from_dft(sim, dft_obj, params, roi_center, roi_size, POINTS_PER_RUN)
        except Exception as e:
            # Fail fast with clear context
            raise RuntimeError(f"Simulation failed for run_id={run_id}, split={params.split}") from e

        # Write rows to appropriate split
        if params.split == "train":
            for r in rows:
                w_train.writerow(r)
        elif params.split == "val":
            for r in rows:
                w_val.writerow(r)
        else:
            for r in rows:
                w_test.writerow(r)

        print(f"[ok] run_id={run_id:03d} split={params.split} pol={params.pol} eps1={params.eps1:.2f} eps2={params.eps2:.2f}")

    # Close files
    f_train.close()
    f_val.close()
    f_test.close()
    f_manifest.close()

    print("[done] Wrote:")
    print(f"  {manifest_path}")
    print(f"  {train_csv}")
    print(f"  {val_csv}")
    print(f"  {test_csv}")

    print()
    print("[next] Cleaning phase can convert CSV -> Parquet and apply normalization; allocation stays fixed.")

    # Optional: convert CSV -> Parquet if deps installed
    try:
        import pandas as pd  # noqa
        import pyarrow as pa  # noqa
        import pyarrow.parquet as pq  # noqa

        def csv_to_parquet(csv_path: str, out_path: str):
            df = pd.read_csv(csv_path)
            df.to_parquet(out_path, index=False)

        csv_to_parquet(train_csv, os.path.join(OUT_DIR, "fields_train.parquet"))
        csv_to_parquet(val_csv, os.path.join(OUT_DIR, "fields_val.parquet"))
        csv_to_parquet(test_csv, os.path.join(OUT_DIR, "fields_test.parquet"))
        print("[ok] Also wrote Parquet files (fields_*.parquet).")
    except Exception:
        print("[note] Parquet conversion skipped (install pandas+pyarrow to enable).")

if __name__ == "__main__":
    main()
