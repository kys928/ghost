#!/usr/bin/env python3
"""
EDA: Curvature + Linear Residual Visualizations for EM-field dataset (GFG project)

Why this exists
- You want *visual evidence* that the field varies nonlinearly in space (so purely linear regression is too rigid),
  without brute-forcing many polynomial degrees.

What this script produces
A) For a single run_id (and optionally one polarization) it creates:
   1) 2D field map on a z-slice (scatter)
   2) Curvature visualization on that z-slice
   3) Linear regression residual visualization on that z-slice
   4) Optional: 3D local curvature histogram (strong quantitative evidence)
   5) Optional: Structure function S(r) = E[(f(x)-f(x'))^2 | ||x-x'||≈r]

Important note about your dataset
- Your points are not necessarily a full dense grid on each slice (many ix/iy cells can be missing).
  So the script supports two plotting modes:
  - "grid mode" (imshow) when the slice is dense enough
  - "scatter mode" (scatter colored by value) when the slice is sparse

Dependencies
- numpy, pandas, matplotlib, scikit-learn
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

# =========================
# User knobs (edit these)
# =========================

CSV_PATH = "fields_train_clean.csv"   # or fields_val_clean.csv / fields_test_clean.csv
OUT_DIR  = "eda_outputs"

TARGET   = "EH_energy"               # recommended: "EH_energy", "E_mag", "H_mag"

# Run/polarization selection
RUN_ID   = "AUTO"                    # "AUTO" -> most frequent run_id in this split
POL      = "AUTO"                    # "AUTO" -> most frequent pol within selected run; or set explicitly

# Slice selection
Z_SLICE  = "AUTO"                    # "AUTO" -> nearest to median z within selection

# Optional analyses
DO_LOCAL_3D_CURVATURE = True
DO_STRUCTURE_FUNCTION = True

# Neighborhood sizes
K_NEIGHBORS_3D = 40                  # 3D local quadratic fit
K_NEIGHBORS_2D = 30                  # 2D local quadratic fit on slice

# Structure function settings
SUBSAMPLE_POINTS = 2000
PAIR_SAMPLES     = 30000

# Plot settings
DPI = 140

# Heuristic: when a slice grid is too sparse, we fall back to scatter mode
MAX_NAN_FRACTION_FOR_GRID = 0.35


def ensure_out_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def choose_mode_value(series: pd.Series):
    m = series.mode()
    return m.iloc[0] if len(m) else series.iloc[0]


def pick_nearest_value(series: pd.Series, target_value: float):
    idx = (series - target_value).abs().idxmin()
    return series.loc[idx]


def savefig(out_dir: Path, name: str):
    fp = out_dir / name
    plt.savefig(fp, dpi=DPI, bbox_inches="tight")
    print(f"[saved] {fp}")


def build_slice(d: pd.DataFrame):
    """
    Prefer slicing by grid index `iz` (if present), because exact float z values can be too sparse.
    If `iz` is missing, fall back to z equality.
    """
    if "iz" in d.columns:
        if Z_SLICE == "AUTO":
            # Choose an informative iz slice automatically:
            # 1) Prefer slices with enough points (top 5 densest)
            # 2) Among them, choose the one with the highest target variance (most "structure" to visualize)
            counts = d["iz"].value_counts()
            top = counts.head(5).index.tolist()
            var_by_iz = d[d["iz"].isin(top)].groupby("iz")[TARGET].var()
            iz_sel = int(var_by_iz.idxmax())
        else:
            # allow user to pass integer-like Z_SLICE
            iz_sel = int(float(Z_SLICE))

        sl = d[d["iz"] == iz_sel].copy()
        if len(sl) == 0:
            raise ValueError(f"No rows for iz == {iz_sel}. Try a different Z_SLICE or inspect unique iz values.")
        z_sel = float(sl["z"].median()) if "z" in sl.columns else float(iz_sel)
        return sl, z_sel
    else:
        if Z_SLICE == "AUTO":
            z0 = float(d["z"].median())
            z_sel = float(pick_nearest_value(d["z"], z0))
        else:
            z_sel = float(Z_SLICE)

        sl = d[d["z"] == z_sel].copy()
        if len(sl) == 0:
            raise ValueError(f"No rows for z == {z_sel}. Try Z_SLICE='AUTO' or inspect unique z values.")
        return sl, z_sel


def plot_2d_field_map(sl: pd.DataFrame, z_sel: float, out_dir: Path):
    plt.figure()
    sc = plt.scatter(sl["x"], sl["y"], c=sl[TARGET], s=10)
    plt.title(f"2D field map: {TARGET} over (x,y)\n(run={sl['run_id'].iloc[0]}, z={z_sel})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.colorbar(sc, label=TARGET)
    savefig(out_dir, f"slice_2d_field_{TARGET}.png")
    plt.close()


def try_build_grid(sl: pd.DataFrame, value_col: str):
    """
    Attempt to build a 2D (iy, ix) grid for imshow plots.
    Returns (grid_array, nan_fraction). If ix/iy are missing, returns (None, 1.0).
    """
    if not {"ix", "iy"}.issubset(sl.columns):
        return None, 1.0

    grid = sl.pivot_table(index="iy", columns="ix", values=value_col, aggfunc="mean")
    G = grid.to_numpy()
    nan_fraction = float(np.isnan(G).mean()) if G.size else 1.0
    return G, nan_fraction


def local_quadratic_curvature_2d(sl: pd.DataFrame) -> np.ndarray:
    """
    Pointwise curvature on a 2D slice via local quadratic fit in (x,y).

    f(x+Δ) ≈ a + b·Δ + 1/2 Δ^T H Δ  (here Δ is 2D)
    curvature_score = ||H||_F
    """
    X = sl[["x", "y"]].to_numpy(float)
    y = sl[TARGET].to_numpy(float)

    # Choose k so we don't accidentally use *all* points on sparse slices (which would make curvature look constant).
    # Quadratic in 2D has 6 parameters, so we want meaningfully more than 6 points per local fit.
    k = min(K_NEIGHBORS_2D, len(X), max(12, len(X)//5))
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(X)
    idx = nn.kneighbors(X, return_distance=False)

    def quad_features(D):
        dx, dy = D[:, 0], D[:, 1]
        return np.column_stack([
            np.ones(len(D)),
            dx, dy,
            dx*dx, dy*dy,
            dx*dy
        ])

    curv = np.empty(len(X), dtype=float)

    for i in range(len(X)):
        neigh = idx[i]
        D = X[neigh] - X[i]
        A = quad_features(D)
        b = y[neigh]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)

        cxx, cyy, cxy = coef[3], coef[4], coef[5]
        H = np.array([[2*cxx, cxy],
                      [cxy,  2*cyy]])
        curv[i] = np.linalg.norm(H, ord="fro")

    return curv


def plot_curvature_visual(sl: pd.DataFrame, z_sel: float, out_dir: Path):
    # Try grid mode first
    G, nan_frac = try_build_grid(sl, TARGET)
    use_grid = (G is not None) and (nan_frac <= MAX_NAN_FRACTION_FOR_GRID) and (min(G.shape) >= 8)

    if use_grid:
        # Fill NaNs to avoid gradients becoming all-NaN.
        # Simple interpolation-like fill: nearest in each axis, then remaining with global mean.
        Gf = pd.DataFrame(G).interpolate(axis=0, limit_direction="both").interpolate(axis=1, limit_direction="both")
        Gf = Gf.fillna(Gf.stack().mean())
        F = Gf.to_numpy()

        Fy, Fx = np.gradient(F)
        Fyy, _ = np.gradient(Fy)
        Fxy, Fxx = np.gradient(Fx)

        curv = np.sqrt(Fxx**2 + 2*(Fxy**2) + Fyy**2)

        plt.figure()
        im = plt.imshow(curv, origin="lower", aspect="auto")
        plt.title(f"Curvature map (Hessian magnitude) of {TARGET}\n(run={sl['run_id'].iloc[0]}, z={z_sel})")
        plt.xlabel("ix")
        plt.ylabel("iy")
        plt.colorbar(im, label="curvature (higher = more bending)")
        savefig(out_dir, f"slice_curvature_map_{TARGET}.png")
        plt.close()

        finite = curv[np.isfinite(curv)]
        if finite.size:
            print("[curvature slice/grid] min/median/90%/99%/max =",
                  float(np.min(finite)), float(np.median(finite)),
                  float(np.quantile(finite, 0.9)), float(np.quantile(finite, 0.99)), float(np.max(finite)))
        else:
            print("[warn] curvature grid produced no finite values; falling back to scatter mode.")
            use_grid = False

    if not use_grid:
        # Scatter curvature scores at points (works on sparse slices)
        curv_pt = local_quadratic_curvature_2d(sl)
        plt.figure()
        sc = plt.scatter(sl["x"], sl["y"], c=curv_pt, s=10)
        plt.title(f"Curvature (local quadratic fit) of {TARGET}\n(run={sl['run_id'].iloc[0]}, z={z_sel})")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.colorbar(sc, label="curvature score")
        savefig(out_dir, f"slice_curvature_scatter_{TARGET}.png")
        plt.close()

        s = pd.Series(curv_pt)
        print("[curvature slice/scatter] min/median/90%/99%/max =",
              float(s.min()), float(s.median()), float(s.quantile(0.9)), float(s.quantile(0.99)), float(s.max()))


def plot_linear_residual_visual(sl: pd.DataFrame, z_sel: float, out_dir: Path):
    X = sl[["x", "y", "z"]].to_numpy(float)
    y = sl[TARGET].to_numpy(float)

    lin = LinearRegression().fit(X, y)
    res = y - lin.predict(X)

    # Prefer grid residual map if the slice is dense enough
    sl2 = sl.copy()
    sl2["residual"] = res
    R, nan_frac = try_build_grid(sl2, "residual")
    use_grid = (R is not None) and (nan_frac <= MAX_NAN_FRACTION_FOR_GRID) and (min(R.shape) >= 8)

    if use_grid:
        Rf = pd.DataFrame(R).interpolate(axis=0, limit_direction="both").interpolate(axis=1, limit_direction="both")
        Rf = Rf.fillna(0.0)
        Rshow = Rf.to_numpy()

        plt.figure()
        im = plt.imshow(Rshow, origin="lower", aspect="auto")
        plt.title(f"Linear regression residuals (actual - predicted)\nTarget={TARGET} | run={sl['run_id'].iloc[0]} | z={z_sel}")
        plt.xlabel("ix")
        plt.ylabel("iy")
        plt.colorbar(im, label="residual")
        savefig(out_dir, f"slice_linear_residuals_{TARGET}.png")
        plt.close()
    else:
        plt.figure()
        sc = plt.scatter(sl["x"], sl["y"], c=res, s=10)
        plt.title(f"Linear regression residuals (scatter)\nTarget={TARGET} | run={sl['run_id'].iloc[0]} | z={z_sel}")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.colorbar(sc, label="residual")
        savefig(out_dir, f"slice_linear_residuals_scatter_{TARGET}.png")
        plt.close()

    s = pd.Series(res)
    print("[linear residuals] mean/std/median/90%/99%/max_abs =",
          float(s.mean()), float(s.std()), float(s.median()),
          float(s.quantile(0.9)), float(s.quantile(0.99)), float(np.max(np.abs(res))))


def local_3d_curvature_scores(d: pd.DataFrame) -> np.ndarray:
    """
    Local 3D curvature score via kNN quadratic fit around each point.
    We approximate f(x+Δ) ≈ a + b·Δ + 1/2 Δ^T H Δ, then use ||H||_F.
    """
    X = d[["x", "y", "z"]].to_numpy(float)
    y = d[TARGET].to_numpy(float)

    nn = NearestNeighbors(n_neighbors=min(K_NEIGHBORS_3D, len(X)), algorithm="auto").fit(X)
    idx = nn.kneighbors(X, return_distance=False)

    def quad_features(D):
        dx, dy, dz = D[:, 0], D[:, 1], D[:, 2]
        return np.column_stack([
            np.ones(len(D)),
            dx, dy, dz,
            dx*dx, dy*dy, dz*dz,
            dx*dy, dx*dz, dy*dz
        ])

    curv = np.empty(len(X), dtype=float)

    for i in range(len(X)):
        neigh = idx[i]
        D = X[neigh] - X[i]
        A = quad_features(D)
        b = y[neigh]
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)

        cxx, cyy, czz = coef[4], coef[5], coef[6]
        cxy, cxz, cyz = coef[7], coef[8], coef[9]

        H = np.array([
            [2*cxx,   cxy,   cxz],
            [cxy,   2*cyy,   cyz],
            [cxz,    cyz,  2*czz]
        ])

        curv[i] = np.linalg.norm(H, ord="fro")

    return curv


def plot_local_3d_curvature(d: pd.DataFrame, out_dir: Path):
    print("[info] computing local 3D curvature scores (can take a bit)...")
    curv = local_3d_curvature_scores(d)
    s = pd.Series(curv)

    plt.figure()
    plt.hist(curv, bins=60)
    plt.title(f"Local 3D curvature score distribution (target={TARGET})\n(run={d['run_id'].iloc[0]})")
    plt.xlabel("curvature_score_3d")
    plt.ylabel("count")
    savefig(out_dir, f"curvature_3d_hist_{TARGET}.png")
    plt.close()

    print("[curvature 3D] min/median/90%/99%/max =",
          float(s.min()), float(s.median()), float(s.quantile(0.9)), float(s.quantile(0.99)), float(s.max()))


def plot_structure_function(d: pd.DataFrame, out_dir: Path):
    """
    Structure function S(r) = E[(f(x)-f(x'))^2 | ||x-x'|| ≈ r]
    Interprets how fast the field changes with distance (a length-scale view).
    """
    X = d[["x", "y", "z"]].to_numpy(float)
    y = d[TARGET].to_numpy(float)

    rng = np.random.default_rng(0)
    m = min(SUBSAMPLE_POINTS, len(X))
    sel = rng.choice(len(X), size=m, replace=False)
    Xs = X[sel]
    ys = y[sel]

    pairs = int(PAIR_SAMPLES)
    i = rng.integers(0, m, size=pairs)
    j = rng.integers(0, m, size=pairs)

    D = np.linalg.norm(Xs[i] - Xs[j], axis=1)
    V = (ys[i] - ys[j])**2

    bins = np.linspace(float(D.min()), float(D.max()), 30)
    bin_idx = np.digitize(D, bins)

    centers, means = [], []
    for b in range(1, len(bins)):
        mask = bin_idx == b
        if mask.sum() < 50:
            continue
        centers.append(0.5*(bins[b-1] + bins[b]))
        means.append(float(V[mask].mean()))

    plt.figure()
    plt.plot(centers, means, marker="o", linewidth=1)
    plt.title(f"Structure function: how fast {TARGET} changes with distance\n(run={d['run_id'].iloc[0]})")
    plt.xlabel("distance r")
    plt.ylabel("mean squared difference")
    savefig(out_dir, f"structure_function_{TARGET}.png")
    plt.close()


def main():
    out_dir = ensure_out_dir(OUT_DIR)

    csv_path = Path(CSV_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV_PATH not found: {csv_path.resolve()}")

    df = pd.read_csv(csv_path)

    if TARGET not in df.columns:
        raise KeyError(f"TARGET='{TARGET}' not found. Example columns: {list(df.columns)[:25]} ...")

    # Select run
    if "run_id" in df.columns:
        run_id = choose_mode_value(df["run_id"]) if RUN_ID == "AUTO" else RUN_ID
        d = df[df["run_id"] == run_id].copy()
    else:
        run_id = None
        d = df.copy()

    # Select pol
    pol = None
    if "pol" in d.columns:
        pol = choose_mode_value(d["pol"]) if POL == "AUTO" else POL
        d = d[d["pol"] == pol].copy()

    if len(d) == 0:
        raise ValueError("Selection produced 0 rows. Try different RUN_ID/POL or set them to 'AUTO'.")

    print("[info] CSV_PATH:", csv_path)
    print("[info] Selected run_id:", run_id)
    print("[info] Selected pol:", pol)
    print("[info] Rows:", len(d))
    print("[info] Target:", TARGET)
    print("[info] Output dir:", out_dir.resolve())

    # Slice and plots
    sl, z_sel = build_slice(d)
    plot_2d_field_map(sl, z_sel, out_dir)

    plot_curvature_visual(sl, z_sel, out_dir)
    plot_linear_residual_visual(sl, z_sel, out_dir)

    # Optional: stronger evidence
    if DO_LOCAL_3D_CURVATURE:
        plot_local_3d_curvature(d, out_dir)

    if DO_STRUCTURE_FUNCTION:
        plot_structure_function(d, out_dir)

    print("[done] EDA outputs created.")


if __name__ == "__main__":
    main()
