#!/usr/bin/env python3
"""
gfg_em_3d_viz.py

CPU-friendly, standalone 3D visualization of a "Meep-like" EM scene + Ghost Field Geometry overlay.

What you get:
- Two dielectric spheres (rendered as geometry): big sphere + small sphere
- A plane wave propagating along +x (hits both spheres at the same time)
- Synthetic EM fields E and B (phasor-ish / time-harmonic snapshot)
- A "scattering/disturbance" envelope around the spheres so the field is not trivial
- Energy density rho_EM
- Ghost / informational field Xi derived from rho_EM (smooth, localized, non-negative)
- 3D rendering:
  - translucent volume render of Xi
  - optional Xi isosurface
  - E-field arrows (vector field), optionally streamlines
- Optional animation: save a GIF

Notes:
- This is NOT running Meep/FDTD. It's an analytic + heuristic field model designed to LOOK and TEACH like a Meep result.
- If you want actual Meep data, you export grids from Meep and feed them into the same PyVista pipeline.

Dependencies (recommended):
  pip install pyvista vtk numpy

Optional for GIF:
  pip install imageio

Run:
  python gfg_em_3d_viz.py

Controls are at the top in the CONFIG section.
"""

from __future__ import annotations

import sys
import math
import numpy as np

# ----------------------------
# CONFIG
# ----------------------------
CONFIG = {
    # Domain / grid
    "bounds": {  # meters (arbitrary units are fine; just be consistent)
        "x": (-1.2, 1.2),
        "y": (-1.0, 1.0),
        "z": (-1.0, 1.0),
    },
    "grid": {  # keep moderate for CPU; volume rendering cost grows fast
        "nx": 80,
        "ny": 70,
        "nz": 70,
    },

    # Spheres (positions chosen so plane wave from -x hits both essentially "together")
    "sphere_big": {
        "center": (0.15, 0.00, 0.00),
        "radius": 0.35,
        "color": "green",
        "opacity": 0.35,
    },
    "sphere_small": {
        "center": (0.15, 0.55, 0.00),  # "next to" the big one in +y direction
        "radius": 0.18,
        "color": "deeppink",
        "opacity": 0.55,
    },

    # Plane wave parameters (time-harmonic snapshot)
    "wave": {
        "E0": 1.0,        # amplitude
        "k": 6.0 * math.pi, # wavenumber (2π/λ). Here λ ~ 0.333 units
        "omega": 6.0 * math.pi,  # choose omega=k*c with c=1 in our units
        "direction": (1.0, 0.0, 0.0),  # propagate +x
        "polarization": (0.0, 1.0, 0.0), # E mostly along +y
        "phase0": 0.0,
    },

    # "Scattering / disturbance" model around spheres
    # This is a *teaching* approximation: we modulate amplitude and slightly rotate polarization locally.
    "disturbance": {
        "strength_big": 0.60,     # 0..1: how much the big sphere disturbs fields near it
        "strength_small": 0.75,   # 0..1
        "falloff_sigma_scale": 1.20,  # sigma = scale * radius
        "twist_strength": 0.35,   # rotates E a bit around z (visual richness)
    },

    # Ghost field Xi construction from energy density
    "ghost": {
        "xi0": 0.0,
        "gamma": 1.2,        # coupling from normalized energy to Xi
        "smooth_sigma": 0.35, # controls spatial smoothing envelope (larger => smoother Xi blob)
        "floor": 0.0,         # enforce Xi >= floor
    },

    # Visualization
    "viz": {
        "show_axes": True,
        "bg_color": "black",
        "show_isosurface": True,
        "isosurface_level": 0.35,  # in normalized Xi units (0..1)
        "volume_opacity": "sigmoid",  # pyvista opacity preset: "sigmoid", "linear", "geom", etc.
        "volume_shade": True,

        # Vector arrows
        "arrow_subsample": 6,      # higher => fewer arrows
        "arrow_scale": 0.12,       # arrow size multiplier
        "arrow_max_clamp": 1.4,    # clamp arrow magnitudes for readability

        # Optional streamlines (can be expensive)
        "show_streamlines": False,
        "streamline_seeds": 120,
        "streamline_max_steps": 200,

        # Animation
        "animate": False,
        "n_frames": 60,
        "dt": 0.12,                # phase increment per frame
        "save_gif": True,
        "gif_path": "gfg_em_3d.gif",
    },
}


# ----------------------------
# Import PyVista/VTK (required for translucent volume)
# ----------------------------
def require_pyvista():
    try:
        import pyvista as pv  # noqa: F401
        return True
    except Exception as e:
        print("\nERROR: PyVista is required for this visualization.\n")
        print("Install with:")
        print("  pip install pyvista vtk numpy\n")
        print("Optional for GIF saving:")
        print("  pip install imageio\n")
        print("Details:", repr(e))
        return False


# ----------------------------
# Physics-ish building blocks
# ----------------------------
def unit(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return v
    return v / n


def gaussian_blob(x, y, z, c, sigma):
    """exp(-r^2/(2 sigma^2)) centered at c."""
    dx = x - c[0]
    dy = y - c[1]
    dz = z - c[2]
    r2 = dx*dx + dy*dy + dz*dz
    return np.exp(-r2 / (2.0 * sigma * sigma + 1e-12))


def rotate_about_z(vx, vy, angle):
    """Rotate vector components (vx, vy) in XY plane by 'angle'."""
    ca = np.cos(angle)
    sa = np.sin(angle)
    rx = ca * vx - sa * vy
    ry = sa * vx + ca * vy
    return rx, ry


def build_fields_and_xi():
    # Grid
    bx = CONFIG["bounds"]["x"]
    by = CONFIG["bounds"]["y"]
    bz = CONFIG["bounds"]["z"]
    nx = CONFIG["grid"]["nx"]
    ny = CONFIG["grid"]["ny"]
    nz = CONFIG["grid"]["nz"]

    x = np.linspace(bx[0], bx[1], nx)
    y = np.linspace(by[0], by[1], ny)
    z = np.linspace(bz[0], bz[1], nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # Wave parameters
    wcfg = CONFIG["wave"]
    E0 = float(wcfg["E0"])
    k = float(wcfg["k"])
    omega = float(wcfg["omega"])
    khat = unit(wcfg["direction"])
    ehat = unit(wcfg["polarization"])
    # Force ehat ⟂ khat (quick sanitize)
    ehat = unit(ehat - np.dot(ehat, khat) * khat)

    # Time / phase is handled outside (for animation). Here we return a closure.
    s_big = CONFIG["sphere_big"]
    s_small = CONFIG["sphere_small"]
    c_big = np.array(s_big["center"], dtype=float)
    c_small = np.array(s_small["center"], dtype=float)

    # Disturbance parameters
    dcfg = CONFIG["disturbance"]
    sig_big = dcfg["falloff_sigma_scale"] * s_big["radius"]
    sig_small = dcfg["falloff_sigma_scale"] * s_small["radius"]

    blob_big = gaussian_blob(X, Y, Z, c_big, sig_big)
    blob_small = gaussian_blob(X, Y, Z, c_small, sig_small)

    # Combined disturbance factor: reduces/reshapes local amplitude near spheres
    # (Think: effective medium perturbation / scattering "activity zone")
    disturb_amp = (
        1.0
        - dcfg["strength_big"] * blob_big
        - dcfg["strength_small"] * blob_small
    )
    disturb_amp = np.clip(disturb_amp, 0.15, 1.25)

    # Local "twist" adds a gentle polarization rotation near spheres (visual richness)
    twist = dcfg["twist_strength"] * (blob_big + 1.25 * blob_small)

    # Convenience: plane wave phase φ = k * (khat·r) - ω t + φ0
    # We'll evaluate at time t via the closure below.

    def eval_at_time(t: float):
        # scalar phase
        phase = k * (khat[0]*X + khat[1]*Y + khat[2]*Z) - omega * t + wcfg["phase0"]
        cosphi = np.cos(phase)

        # Base E field (linear polarization)
        Ex = E0 * ehat[0] * cosphi
        Ey = E0 * ehat[1] * cosphi
        Ez = E0 * ehat[2] * cosphi

        # Apply amplitude disturbance
        Ex *= disturb_amp
        Ey *= disturb_amp
        Ez *= disturb_amp

        # Apply local twist (rotate Ex/Ey in XY plane)
        Ex2, Ey2 = rotate_about_z(Ex, Ey, twist)
        Ex, Ey = Ex2, Ey2

        # Compute B as (1/c) * (khat × E). We take c=1 units here (visualization units).
        Bx = khat[1]*Ez - khat[2]*Ey
        By = khat[2]*Ex - khat[0]*Ez
        Bz = khat[0]*Ey - khat[1]*Ex

        # Energy density proxy (dimensionless): rho ~ |E|^2 + |B|^2
        # In vacuum SI it's 0.5*(eps0|E|^2 + |B|^2/mu0). We use a normalized version.
        E2 = Ex*Ex + Ey*Ey + Ez*Ez
        B2 = Bx*Bx + By*By + Bz*Bz
        rho = 0.5 * (E2 + B2)

        # Normalize rho to 0..1 for stable Xi mapping
        rho_min = float(np.min(rho))
        rho_max = float(np.max(rho))
        rho_n = (rho - rho_min) / (rho_max - rho_min + 1e-12)

        # Ghost field Xi: smooth, localized, non-negative.
        gcfg = CONFIG["ghost"]
        # Add a broad smoothing envelope so Xi is not noisy: exp(-r^2/(2*smooth_sigma^2))
        # (This mimics an IR-regularized informational field response.)
        smooth_env = np.exp(-(X*X + Y*Y + Z*Z) / (2.0 * gcfg["smooth_sigma"]**2 + 1e-12))
        Xi = gcfg["xi0"] + gcfg["gamma"] * rho_n * (0.65 + 0.35 * smooth_env)
        Xi = np.maximum(Xi, gcfg["floor"])

        # Normalize Xi to 0..1 for volume rendering
        xi_min = float(np.min(Xi))
        xi_max = float(np.max(Xi))
        Xi_n = (Xi - xi_min) / (xi_max - xi_min + 1e-12)

        # Return fields + scalars
        return (Ex, Ey, Ez), (Bx, By, Bz), rho_n, Xi_n

    return (X, Y, Z), eval_at_time


# ----------------------------
# PyVista Visualization
# ----------------------------
def run_pyvista():
    import pyvista as pv

    (X, Y, Z), eval_at_time = build_fields_and_xi()

    # Build a UniformGrid (ImageData) from our structured mesh.
    # PyVista expects dimensions as (nx, ny, nz) and origin/spacing.
    nx, ny, nz = X.shape
    bx = CONFIG["bounds"]["x"]
    by = CONFIG["bounds"]["y"]
    bz = CONFIG["bounds"]["z"]

    dx = (bx[1] - bx[0]) / (nx - 1)
    dy = (by[1] - by[0]) / (ny - 1)
    dz = (bz[1] - bz[0]) / (nz - 1)

    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(dx, dy, dz),
        origin=(bx[0], by[0], bz[0]),
    )

    # Evaluate at t=0 initially
    (Ex, Ey, Ez), _, _, Xi_n = eval_at_time(0.0)

    # Store Xi and E vectors in the grid
    grid["Xi"] = Xi_n.ravel(order="F")  # Fortran order often matches VTK expectations for structured data
    E_vec = np.stack([Ex, Ey, Ez], axis=-1)
    grid["E"] = E_vec.reshape(-1, 3, order="F")

    # Plotter
    pv.set_plot_theme("dark")
    plotter = pv.Plotter()
    plotter.set_background(CONFIG["viz"]["bg_color"])

    # Add spheres
    sb = CONFIG["sphere_big"]
    ss = CONFIG["sphere_small"]
    big = pv.Sphere(radius=sb["radius"], center=sb["center"], theta_resolution=64, phi_resolution=64)
    small = pv.Sphere(radius=ss["radius"], center=ss["center"], theta_resolution=64, phi_resolution=64)

    plotter.add_mesh(big, color=sb["color"], opacity=sb["opacity"], smooth_shading=True)
    plotter.add_mesh(small, color=ss["color"], opacity=ss["opacity"], smooth_shading=True)

    # Volume render Xi (translucent)
    viz = CONFIG["viz"]
    vol_actor = plotter.add_volume(
        grid,
        scalars="Xi",
        opacity=viz["volume_opacity"],  # preset or list
        shade=viz["volume_shade"],
    )

    # Optional Xi isosurface for crisp boundary
    iso_actor = None
    if viz["show_isosurface"]:
        iso = grid.contour(isosurfaces=[viz["isosurface_level"]], scalars="Xi")
        iso_actor = plotter.add_mesh(iso, opacity=0.18, smooth_shading=True)

    # E-field arrows: subsample points for readability
    step = int(viz["arrow_subsample"])
    # Extract points and vectors from the structured grid at subsampled indices
    Xi_pts = []
    Xi_vecs = []

    # We'll sample the underlying arrays directly (fast and predictable)
    Exs, Eys, Ezs = Ex[::step, ::step, ::step], Ey[::step, ::step, ::step], Ez[::step, ::step, ::step]
    Xs, Ys, Zs = X[::step, ::step, ::step], Y[::step, ::step, ::step], Z[::step, ::step, ::step]

    mags = np.sqrt(Exs*Exs + Eys*Eys + Ezs*Ezs)
    clamp = float(viz["arrow_max_clamp"])
    scale = float(viz["arrow_scale"])

    # Avoid enormous arrows: clamp magnitude, preserve direction
    mags_safe = np.maximum(mags, 1e-12)
    factor = np.minimum(mags, clamp) / mags_safe

    Exs2 = Exs * factor
    Eys2 = Eys * factor
    Ezs2 = Ezs * factor

    pts = np.stack([Xs, Ys, Zs], axis=-1).reshape(-1, 3)
    vec = np.stack([Exs2, Eys2, Ezs2], axis=-1).reshape(-1, 3)

    # Build a PolyData with vectors, then glyph
    pdata = pv.PolyData(pts)
    pdata["Evec"] = vec
    arrows = pdata.glyph(orient="Evec", scale=True, factor=scale)

    arrow_actor = plotter.add_mesh(arrows, opacity=0.85)

    # Optional streamlines (can be expensive; turned off by default)
    stream_actor = None
    if viz["show_streamlines"]:
        # Create random seed points in the volume
        rng = np.random.default_rng(0)
        nseed = int(viz["streamline_seeds"])
        sx = rng.uniform(bx[0], bx[1], size=nseed)
        sy = rng.uniform(by[0], by[1], size=nseed)
        sz = rng.uniform(bz[0], bz[1], size=nseed)
        seeds = pv.PolyData(np.stack([sx, sy, sz], axis=-1))
        # Streamlines using the vector field "E"
        streams = grid.streamlines_from_source(
            seeds,
            vectors="E",
            max_steps=int(viz["streamline_max_steps"]),
            initial_step_length=0.03,
            terminal_speed=1e-4,
        )
        stream_actor = plotter.add_mesh(streams, opacity=0.45)

    if viz["show_axes"]:
        plotter.show_axes()

    plotter.add_text(
        "Synthetic EM + Ghost Field (Ξ)  |  Volume=Ξ, Arrows=E",
        position="upper_left",
        font_size=10,
        color="white",
    )

    # Animation: update Xi and E each frame, optionally save GIF
    if viz["animate"]:
        gif_on = bool(viz["save_gif"])
        gif_path = str(viz["gif_path"])
        n_frames = int(viz["n_frames"])
        dt = float(viz["dt"])

        if gif_on:
            try:
                plotter.open_gif(gif_path)
            except Exception:
                print("Could not open GIF writer. Install imageio: pip install imageio")
                gif_on = False

        # Precompute subsample indices for arrow update
        for i in range(n_frames):
            t = i * dt
            (Ex, Ey, Ez), _, _, Xi_n = eval_at_time(t)

            # Update grid scalars/vectors
            grid["Xi"] = Xi_n.ravel(order="F")
            E_vec = np.stack([Ex, Ey, Ez], axis=-1)
            grid["E"] = E_vec.reshape(-1, 3, order="F")

            # Update isosurface if enabled
            if viz["show_isosurface"] and iso_actor is not None:
                iso_new = grid.contour(isosurfaces=[viz["isosurface_level"]], scalars="Xi")
                iso_actor.mapper.SetInputData(iso_new)

            # Update arrows by rebuilding glyphs (simple and robust)
            Exs, Eys, Ezs = Ex[::step, ::step, ::step], Ey[::step, ::step, ::step], Ez[::step, ::step, ::step]
            mags = np.sqrt(Exs*Exs + Eys*Eys + Ezs*Ezs)
            mags_safe = np.maximum(mags, 1e-12)
            factor = np.minimum(mags, clamp) / mags_safe
            vec = np.stack([Exs*factor, Eys*factor, Ezs*factor], axis=-1).reshape(-1, 3)

            pdata["Evec"] = vec
            arrows_new = pdata.glyph(orient="Evec", scale=True, factor=scale)
            arrow_actor.mapper.SetInputData(arrows_new)

            plotter.render()
            if gif_on:
                plotter.write_frame()

        if gif_on:
            print(f"Saved GIF to: {gif_path}")

        plotter.show()
        return

    # Non-animated
    plotter.show()


def main():
    if not require_pyvista():
        sys.exit(1)
    run_pyvista()


if __name__ == "__main__":
    main()
