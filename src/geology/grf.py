"""
Stationary Gaussian random fields by circulant embedding (FFT), any grid size.

Same variogram model as the SGS of C-PINO (exponential, practical range in cells,
anisotropy azimuth from +x, nugget, sill 1), but unconditional and O(N log N), so
1e8-cell fields are possible (float32, ~4 arrays of the padded size in memory).

Index convention everywhere in this package: field[i, j], i = x (Eclipse I),
j = y (Eclipse J), both 0-based.
"""

from __future__ import annotations

import numpy as np


def aniso_dist(dx, dy, vg):
    """Anisotropic lag normalised by the ranges (h = 1 at the practical range)."""
    az = np.deg2rad(vg["azimuth_deg"])
    u = dx * np.cos(az) + dy * np.sin(az)            # along the major axis
    v = -dx * np.sin(az) + dy * np.cos(az)           # along the minor axis
    return np.sqrt((u / vg["range_major"]) ** 2 + (v / vg["range_minor"]) ** 2)


def gaussian_field(nx, ny, vg, seed=0, dtype=np.float32):
    """Zero-mean, unit-variance field[i, j] with the exponential variogram vg (+ nugget)."""
    rng = np.random.default_rng(seed)
    pad = int(np.ceil(2.0 * vg["range_major"]))
    mx, my = nx + pad, ny + pad                       # periodic embedding, wrap-around lag
    # signed lags (the anisotropy needs the sign), shorter way round the periodic grid
    si = np.where(np.arange(mx) <= mx // 2, np.arange(mx), np.arange(mx) - mx).astype(dtype)
    sj = np.where(np.arange(my) <= my // 2, np.arange(my), np.arange(my) - my).astype(dtype)
    h = aniso_dist(si[:, None], sj[None, :], vg)
    c = (np.exp(-3.0 * h)).astype(dtype)
    del h
    lam = np.fft.rfft2(c).real
    del c
    np.maximum(lam, 0.0, out=lam)
    np.sqrt(lam, out=lam)
    w = rng.standard_normal((mx, my), dtype=np.float32 if dtype == np.float32 else np.float64)
    z = np.fft.irfft2(np.fft.rfft2(w) * lam, s=(mx, my))
    del w, lam
    z = z[:nx, :ny].astype(dtype)
    z = (z - z.mean()) / z.std()
    nug = float(vg.get("nugget", 0.0))
    if nug > 0:
        e = rng.standard_normal((nx, ny), dtype=np.float32 if dtype == np.float32 else np.float64)
        z = np.sqrt(1.0 - nug) * z + np.sqrt(nug) * e.astype(dtype)
    return z


def sample_variogram(gcfg, rng):
    """Variogram drawn uniformly from gcfg.variogram_prior (azimuth, ranges, nugget)."""
    vg = dict(gcfg.variogram)
    for k, (lo, hi) in gcfg.variogram_prior.items():
        vg[k] = float(rng.uniform(lo, hi))
    vg["range_minor"] = min(vg["range_minor"], vg["range_major"])
    return vg


def porosity_field(nx, ny, gcfg, vg, seed=0):
    ps = gcfg.porosity
    z = gaussian_field(nx, ny, vg, seed)
    return np.clip(ps.mean + ps.std * z, ps.lo, ps.hi).astype(np.float32)


def perm_from_poro(phi, gcfg):
    """k = K_ref * exp(b * (phi - phi_ref)) [mD]."""
    p = gcfg.perm
    return (p.K_ref * np.exp(p.b * (phi - p.phi_ref))).astype(np.float32)
