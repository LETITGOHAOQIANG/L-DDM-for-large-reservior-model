"""
Well pattern, randomised BHP controls, Peaceman connection factor and dead-oil PVT.

    well_layout(nx, ny, scfg)         -> I (nw,), J (nw,) 0-based, names
    random_controls(ccfg, nw, T, rng) -> {"bhp": (nw, T) bar, "open": (nw, T) bool, "base": bool}
    connection_factor(k, gcfg, scfg)  -> CF [m3 cP / (d bar)], Eclipse COMPDAT default
    inv_bo_mu(p, scfg)                -> 1 / (Bo mu), PVDO interpolation
    peaceman_rate(p_cell, bhp, cf, scfg) -> surface oil rate [sm3/d], > 0 = production
"""

from __future__ import annotations

import numpy as np

CDARCY = 0.00852702          # METRIC Darcy constant


def well_layout(nx, ny, scfg):
    w = scfg.wells
    ii = np.arange(int(w.offset), nx, int(w.spacing))
    jj = np.arange(int(w.offset), ny, int(w.spacing))
    J, I = np.meshgrid(jj, ii, indexing="ij")         # names run along I first, then J
    I, J = I.ravel(), J.ravel()
    names = np.array([f"P{k + 1}" for k in range(len(I))])
    return I.astype(np.int64), J.astype(np.int64), names


def _piecewise(T, max_seg, lo, hi, p_shut, rng):
    n_seg = int(rng.integers(1, max_seg + 1))
    cuts = np.sort(rng.choice(np.arange(1, T), size=n_seg - 1, replace=False)) if n_seg > 1 else np.array([], int)
    edges = np.concatenate([[0], cuts, [T]])
    val, op = np.zeros(T), np.ones(T, bool)
    for a, b in zip(edges[:-1], edges[1:]):
        val[a:b] = rng.uniform(lo, hi)
        op[a:b] = rng.random() >= p_shut
    return val, op


def base_controls(ccfg, nw, T):
    return {"bhp": np.full((nw, T), float(ccfg["base_bhp_bar"]), np.float32),
            "open": np.ones((nw, T), bool), "base": True}


def random_controls(ccfg, nw, T, rng, allow_base=True):
    if allow_base and rng.random() < float(ccfg.get("frac_base", 0.0)):
        return base_controls(ccfg, nw, T)
    lo, hi = ccfg["bhp_bar"]
    v, o = zip(*[_piecewise(T, int(ccfg["max_segments"]), lo, hi, float(ccfg["p_shut"]), rng) for _ in range(nw)])
    return {"bhp": np.array(v, np.float32), "open": np.array(o), "base": False}


def connection_factor(k, gcfg, scfg, skin=0.0):
    """Eclipse default CF of a vertical completion, kx = ky = k [mD], h = dz (Peaceman r0)."""
    g = gcfg.grid
    r0 = 0.28 * np.sqrt(g.dx_m ** 2 + g.dy_m ** 2) / 2.0
    rw = 0.5 * float(scfg.schedule.well_diameter_m)
    return CDARCY * 2.0 * np.pi * np.asarray(k) * g.dz_m / (np.log(r0 / rw) + skin)


def inv_bo_mu(p, scfg):
    """1 / (Bo mu) by linear interpolation in pressure (PVDO), constant extrapolation."""
    tab = np.asarray(scfg.fluid.bo_table, float)
    f = 1.0 / (tab[:, 1] * float(scfg.fluid.mu_oil_cp))
    return np.interp(p, tab[:, 0], f)


def peaceman_rate(p_cell, bhp, cf, scfg):
    """A one-connection producer cannot inject: no flow when the cell pressure is below the BHP."""
    return cf * inv_bo_mu(p_cell, scfg) * np.maximum(p_cell - bhp, 0.0)
