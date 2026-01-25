import os
import json
import math
import numpy as np
import pandas as pd


# =========================
# USER CONFIG (edit if needed)
# =========================

TRAIN_CSV = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\fields_train.csv"
TEST_CSV  = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\fields_test.csv"
VAL_CSV   = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\fields_val.csv"

# These should match your simulation cell and resolution.
# From your logs: cell is 10 x 8 x 8, resolution 18.
CELL_SIZE = (10.0, 8.0, 8.0)   # (sx, sy, sz)
RESOLUTION = 18                # grid points per unit length; dx = 1/RESOLUTION

# Robust outlier threshold on EH_energy per run (MAD-z score)
ROBUST_Z_THRESH = 6.0

# If True, drop rows with out-of-bounds indices. If False, keep but mark them.
DROP_OOB = False


# =========================
# Helpers: column detection
# =========================

def _find_first_existing(cols, candidates):
    """Return the first candidate that exists in cols, else None."""
    s = set(cols)
    for c in candidates:
        if c in s:
            return c
    return None

def detect_run_id_col(df):
    return _find_first_existing(df.columns, ["run_id", "run", "runid", "RunID", "RunId"])

def detect_pol_col(df):
    return _find_first_existing(df.columns, ["pol", "polarization", "Pol", "POL"])

def detect_f0_col(df):
    return _find_first_existing(df.columns, ["f0", "freq", "frequency", "F0"])

def detect_xyz_cols(df):
    x = _find_first_existing(df.columns, ["x", "X"])
    y = _find_first_existing(df.columns, ["y", "Y"])
    z = _find_first_existing(df.columns, ["z", "Z"])
    return x, y, z

def detect_complex_component(df, base):
    """
    Detect re/im columns for a field component (e.g. base="Ex").
    Supports common naming variants.
    Returns (re_col, im_col) or (None, None).
    """
    cols = df.columns

    # Common patterns
    re_candidates = [
        f"{base}_re", f"{base}_real", f"{base}_r", f"{base}.re", f"{base}Re", f"{base}Real",
        f"{base}_RE", f"{base}_REAL", f"{base}_R",
    ]
    im_candidates = [
        f"{base}_im", f"{base}_imag", f"{base}_i", f"{base}.im", f"{base}Im", f"{base}Imag",
        f"{base}_IM", f"{base}_IMAG", f"{base}_I",
    ]

    # Also allow lowercase base variants (ex_re, etc.)
    re_candidates += [c.lower() for c in re_candidates]
    im_candidates += [c.lower() for c in im_candidates]

    re_col = _find_first_existing(cols, re_candidates)
    im_col = _find_first_existing(cols, im_candidates)

    return re_col, im_col

def detect_EH_components(df):
    """
    Returns dict with keys:
      E: (Ex_re, Ex_im, Ey_re, Ey_im, Ez_re, Ez_im)
      H: (Hx_re, Hx_im, Hy_re, Hy_im, Hz_re, Hz_im)
    Any missing component -> None entries.
    """
    Ex_re, Ex_im = detect_complex_component(df, "Ex")
    Ey_re, Ey_im = detect_complex_component(df, "Ey")
    Ez_re, Ez_im = detect_complex_component(df, "Ez")

    # Some datasets use E_x naming
    if Ex_re is None:
        Ex_re, Ex_im = detect_complex_component(df, "E_x")
    if Ey_re is None:
        Ey_re, Ey_im = detect_complex_component(df, "E_y")
    if Ez_re is None:
        Ez_re, Ez_im = detect_complex_component(df, "E_z")

    Hx_re, Hx_im = detect_complex_component(df, "Hx")
    Hy_re, Hy_im = detect_complex_component(df, "Hy")
    Hz_re, Hz_im = detect_complex_component(df, "Hz")

    if Hx_re is None:
        Hx_re, Hx_im = detect_complex_component(df, "H_x")
    if Hy_re is None:
        Hy_re, Hy_im = detect_complex_component(df, "H_y")
    if Hz_re is None:
        Hz_re, Hz_im = detect_complex_component(df, "H_z")

    return {
        "Ex_re": Ex_re, "Ex_im": Ex_im,
        "Ey_re": Ey_re, "Ey_im": Ey_im,
        "Ez_re": Ez_re, "Ez_im": Ez_im,
        "Hx_re": Hx_re, "Hx_im": Hx_im,
        "Hy_re": Hy_re, "Hy_im": Hy_im,
        "Hz_re": Hz_re, "Hz_im": Hz_im,
    }


# =========================
# Grid snapping + indices
# =========================

def compute_grid_params(cell_size, resolution):
    sx, sy, sz = cell_size
    dx = 1.0 / float(resolution)
    Nx = int(round(sx * resolution))
    Ny = int(round(sy * resolution))
    Nz = int(round(sz * resolution))
    return dx, (Nx, Ny, Nz)

def _index_and_snap_1d(coord, L, N, dx, mode):
    """
    mode="centered": domain [-L/2, +L/2], centers start at -L/2 + dx/2
    mode="zero":     domain [0, L],       centers start at 0 + dx/2
    Returns (i, snapped_coord, in_bounds)
    """
    if mode == "centered":
        start = -L / 2.0 + dx / 2.0
    elif mode == "zero":
        start = 0.0 + dx / 2.0
    else:
        raise ValueError("mode must be 'centered' or 'zero'")

    i = np.rint((coord - start) / dx).astype(np.int64)
    snapped = start + i * dx
    inb = (i >= 0) & (i < N)
    return i, snapped, inb

def choose_coord_mode(df, xcol, ycol, zcol, cell_size, resolution):
    """
    Try both 'centered' and 'zero' conventions; pick the one with more in-bounds points.
    """
    dx, (Nx, Ny, Nz) = compute_grid_params(cell_size, resolution)
    sx, sy, sz = cell_size

    x = df[xcol].to_numpy(dtype=np.float64)
    y = df[ycol].to_numpy(dtype=np.float64)
    z = df[zcol].to_numpy(dtype=np.float64)

    # centered
    ix_c, xs_c, inx_c = _index_and_snap_1d(x, sx, Nx, dx, "centered")
    iy_c, ys_c, iny_c = _index_and_snap_1d(y, sy, Ny, dx, "centered")
    iz_c, zs_c, inz_c = _index_and_snap_1d(z, sz, Nz, dx, "centered")
    inb_c = (inx_c & iny_c & inz_c).mean()

    # zero
    ix_z, xs_z, inx_z = _index_and_snap_1d(x, sx, Nx, dx, "zero")
    iy_z, ys_z, iny_z = _index_and_snap_1d(y, sy, Ny, dx, "zero")
    iz_z, zs_z, inz_z = _index_and_snap_1d(z, sz, Nz, dx, "zero")
    inb_z = (inx_z & iny_z & inz_z).mean()

    mode = "centered" if inb_c >= inb_z else "zero"
    return mode, float(inb_c), float(inb_z)

def apply_snap_and_indices(df, xcol, ycol, zcol, cell_size, resolution, mode):
    dx, (Nx, Ny, Nz) = compute_grid_params(cell_size, resolution)
    sx, sy, sz = cell_size

    x = df[xcol].to_numpy(dtype=np.float64)
    y = df[ycol].to_numpy(dtype=np.float64)
    z = df[zcol].to_numpy(dtype=np.float64)

    ix, xs, inx = _index_and_snap_1d(x, sx, Nx, dx, mode)
    iy, ys, iny = _index_and_snap_1d(y, sy, Ny, dx, mode)
    iz, zs, inz = _index_and_snap_1d(z, sz, Nz, dx, mode)

    df["ix"] = ix
    df["iy"] = iy
    df["iz"] = iz

    df["x_snap"] = xs
    df["y_snap"] = ys
    df["z_snap"] = zs

    df["is_oob"] = ~(inx & iny & inz)
    return df, {"dx": dx, "Nx": Nx, "Ny": Ny, "Nz": Nz, "mode": mode}


# =========================
# Magnitudes + robust outliers
# =========================

def compute_complex_mag2(re, im):
    return re * re + im * im

def add_energy_features_and_outliers(df, run_id_col, comps):
    """
    Adds:
      E_mag, H_mag, EH_energy
      energy_z_robust (per-run MAD z-score)
      is_energy_outlier
    Requires E/H complex components.
    """

    required = [
        comps["Ex_re"], comps["Ex_im"], comps["Ey_re"], comps["Ey_im"], comps["Ez_re"], comps["Ez_im"],
        comps["Hx_re"], comps["Hx_im"], comps["Hy_re"], comps["Hy_im"], comps["Hz_re"], comps["Hz_im"],
    ]
    if any(c is None for c in required):
        raise RuntimeError(
            "Could not detect all required E/H component columns. "
            "Check your CSV column names and update detect_EH_components() patterns."
        )

    Exr = df[comps["Ex_re"]].astype(np.float64).to_numpy()
    Exi = df[comps["Ex_im"]].astype(np.float64).to_numpy()
    Eyr = df[comps["Ey_re"]].astype(np.float64).to_numpy()
    Eyi = df[comps["Ey_im"]].astype(np.float64).to_numpy()
    Ezr = df[comps["Ez_re"]].astype(np.float64).to_numpy()
    Ezi = df[comps["Ez_im"]].astype(np.float64).to_numpy()

    Hxr = df[comps["Hx_re"]].astype(np.float64).to_numpy()
    Hxi = df[comps["Hx_im"]].astype(np.float64).to_numpy()
    Hyr = df[comps["Hy_re"]].astype(np.float64).to_numpy()
    Hyi = df[comps["Hy_im"]].astype(np.float64).to_numpy()
    Hzr = df[comps["Hz_re"]].astype(np.float64).to_numpy()
    Hzi = df[comps["Hz_im"]].astype(np.float64).to_numpy()

    E2 = (
        compute_complex_mag2(Exr, Exi)
        + compute_complex_mag2(Eyr, Eyi)
        + compute_complex_mag2(Ezr, Ezi)
    )
    H2 = (
        compute_complex_mag2(Hxr, Hxi)
        + compute_complex_mag2(Hyr, Hyi)
        + compute_complex_mag2(Hzr, Hzi)
    )

    # mags and energy
    df["E_mag"] = np.sqrt(E2)
    df["H_mag"] = np.sqrt(H2)
    df["EH_energy"] = E2 + H2

    # Robust z-score per run: z = 0.6745*(x - median)/MAD
    # MAD = median(|x - median|)
    def robust_z(group):
        x = group["EH_energy"].to_numpy(dtype=np.float64)
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        if mad <= 0 or not np.isfinite(mad):
            z = np.zeros_like(x, dtype=np.float64)
        else:
            z = 0.6745 * (x - med) / mad
        return pd.Series(z, index=group.index)

    df["energy_z_robust"] = df.groupby(run_id_col, group_keys=False).apply(robust_z)
    df["is_energy_outlier"] = df["energy_z_robust"].abs() > ROBUST_Z_THRESH

    return df


# =========================
# Deduplication
# =========================

def deduplicate(df, group_cols, complex_cols):
    """
    Group by group_cols and average numeric columns; keep first for non-numeric.
    This averages all complex components and any additional numeric metadata.
    """
    # Decide aggregation for each column:
    agg = {}
    for c in df.columns:
        if c in group_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            agg[c] = "mean"
        else:
            agg[c] = "first"

    # Ensure complex columns are numeric
    for c in complex_cols:
        if c is not None:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    out = df.groupby(group_cols, as_index=False).agg(agg)
    return out


# =========================
# Main pipeline per split file
# =========================

def clean_one_file(csv_path, split_name, cell_size, resolution):
    df = pd.read_csv(csv_path)

    # Ensure split column exists (even though you're using separate files)
    split_col = "split"
    if split_col not in df.columns:
        df[split_col] = split_name

    run_id_col = detect_run_id_col(df)
    if run_id_col is None:
        raise RuntimeError(f"Could not find run_id column in {csv_path}. Expected something like run_id/run/runid.")

    pol_col = detect_pol_col(df)
    if pol_col is None:
        df["pol"] = "unknown"
        pol_col = "pol"

    f0_col = detect_f0_col(df)
    if f0_col is None:
        df["f0"] = np.nan
        f0_col = "f0"

    xcol, ycol, zcol = detect_xyz_cols(df)
    if any(c is None for c in [xcol, ycol, zcol]):
        raise RuntimeError(f"Could not find x/y/z columns in {csv_path}.")

    comps = detect_EH_components(df)

    # Choose coordinate convention
    mode, inb_centered, inb_zero = choose_coord_mode(df, xcol, ycol, zcol, cell_size, resolution)

    # Apply snapping and indices
    df, grid_info = apply_snap_and_indices(df, xcol, ycol, zcol, cell_size, resolution, mode)

    # Optionally drop out-of-bounds
    if DROP_OOB:
        df = df.loc[~df["is_oob"]].copy()

    # Add energy features and robust outliers
    df = add_energy_features_and_outliers(df, run_id_col, comps)

    # Deduplicate (by snapped indices)
    group_cols = [run_id_col, split_col, pol_col, f0_col, "ix", "iy", "iz"]
    complex_cols = [
        comps["Ex_re"], comps["Ex_im"], comps["Ey_re"], comps["Ey_im"], comps["Ez_re"], comps["Ez_im"],
        comps["Hx_re"], comps["Hx_im"], comps["Hy_re"], comps["Hy_im"], comps["Hz_re"], comps["Hz_im"],
    ]
    df_dedup = deduplicate(df, group_cols, complex_cols)

    # Post-dedup: keep canonical snapped coords derived from indices (already in x_snap/y_snap/z_snap means)
    # Make sure types are clean
    for c in ["ix", "iy", "iz"]:
        df_dedup[c] = df_dedup[c].round().astype(np.int64)

    # Basic report stats
    report = {
        "file": csv_path,
        "split": split_name,
        "rows_in": int(len(pd.read_csv(csv_path))),
        "rows_after_oob_drop": int(len(df)),
        "rows_out": int(len(df_dedup)),
        "coord_mode_chosen": mode,
        "in_bounds_fraction_centered": inb_centered,
        "in_bounds_fraction_zero": inb_zero,
        "grid": {
            "cell_size": list(cell_size),
            "resolution": int(resolution),
            "dx": float(grid_info["dx"]),
            "Nx": int(grid_info["Nx"]),
            "Ny": int(grid_info["Ny"]),
            "Nz": int(grid_info["Nz"]),
        },
        "oob_count_in_kept_df": int(df["is_oob"].sum()) if "is_oob" in df.columns else None,
        "energy_outlier_count": int(df["is_energy_outlier"].sum()) if "is_energy_outlier" in df.columns else None,
        "index_ranges": {
            "ix_min": int(df["ix"].min()),
            "ix_max": int(df["ix"].max()),
            "iy_min": int(df["iy"].min()),
            "iy_max": int(df["iy"].max()),
            "iz_min": int(df["iz"].min()),
            "iz_max": int(df["iz"].max()),
        }
    }

    return df_dedup, report


def main():
    out_dir = os.path.dirname("C:/Users/adm/Desktop/SecondIndividual/Dataset/Clean")
    reports = []

    # Train
    train_clean, rep_train = clean_one_file(TRAIN_CSV, "train", CELL_SIZE, RESOLUTION)
    train_out = os.path.join(out_dir, "fields_train_clean.csv")
    train_clean.to_csv(train_out, index=False)
    reports.append(rep_train)

    # Val
    val_clean, rep_val = clean_one_file(VAL_CSV, "val", CELL_SIZE, RESOLUTION)
    val_out = os.path.join(out_dir, "fields_val_clean.csv")
    val_clean.to_csv(val_out, index=False)
    reports.append(rep_val)

    # Test
    test_clean, rep_test = clean_one_file(TEST_CSV, "test", CELL_SIZE, RESOLUTION)
    test_out = os.path.join(out_dir, "fields_test_clean.csv")
    test_clean.to_csv(test_out, index=False)
    reports.append(rep_test)

    # Write combined report
    report_path = os.path.join(out_dir, "data_cleaning_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"reports": reports}, f, indent=2)

    print("Done.")
    print("Wrote:")
    print(" ", train_out)
    print(" ", val_out)
    print(" ", test_out)
    print(" ", report_path)


if __name__ == "__main__":
    main()
