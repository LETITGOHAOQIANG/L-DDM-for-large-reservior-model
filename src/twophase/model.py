"""
Two-phase rock-fluid functions, five-spot pattern, BHP controls and well rates.

    TwoPhaseConfig(path)                       simulation.yaml of config_2p
    kr_table(cfg) -> (Sw, krw, kro)            the SWOF table; kr() interpolates it linearly, as the simulator does
    five_spot(nx, ny, cfg) -> I, J, names, inj 0-based; inj (nw,) bool
    controls(cfg, inj, T, rng)                 {"bhp": (nw, T), "open": (nw, T), "base": bool}
    well_rates(p, sw, bhp, op, cf, inj, cfg)   surface rates (oil, water, injected water) [sm3/d], all >= 0

Producers: q_ph = CF kr_ph / (B_ph mu_ph) (p - BHP). Water injectors inject with the total mobility of
the connection cell (Eclipse convention): q = CF (kro / mu_o + krw / mu_w) / Bw (BHP - p). No crossflow.
"""

from __future__ import annotations

import numpy as np

from src.geology.config import _NS
from src.simulation.eclipse import SimulationConfig
from src.simulation.wells import _piecewise, connection_factor  # noqa: F401


class TwoPhaseConfig(SimulationConfig):
    def __init__(self, path):
        super().__init__(path)
        if "relperm" not in self.raw:
            raise ValueError(f"{path} is a single-phase configuration: use --config_dir config_2p and a new working_dir")
        self.relperm = _NS(self.raw["relperm"])


def kr_table(cfg):
    r = cfg.relperm
    s = np.linspace(0.0, 1.0, int(r.n_rows))
    sw = np.round(r.swc + s * (1 - r.swc - r.sor), 5)
    krw, kro = np.round(r.krw_max * s ** r.n_w, 6), np.round(r.kro_max * (1 - s) ** r.n_o, 6)
    return np.append(sw, 1.0), np.append(krw, 1.0), np.append(kro, 0.0)


def kr(sw, cfg):
    t = kr_table(cfg)
    return np.interp(sw, t[0], t[1]), np.interp(sw, t[0], t[2])


def bo(p, cfg):
    """1 / Bo linear between the table points (PVDO)."""
    t = np.asarray(cfg.fluid.bo_table, float)
    return 1.0 / np.interp(p, t[:, 0], 1.0 / t[:, 1])


def bw(p, cfg):
    x = cfg.fluid.cw_1_bar * (np.asarray(p, float) - cfg.schedule.p_init_bar)
    return cfg.fluid.bw / (1 + x + 0.5 * x * x)


def five_spot(nx, ny, cfg):
    w = cfg.wells
    ii, jj = np.arange(int(w.offset), nx, int(w.spacing)), np.arange(int(w.offset), ny, int(w.spacing))
    B, A = np.meshgrid(np.arange(len(jj)), np.arange(len(ii)), indexing="ij")
    A, B = A.ravel(), B.ravel()
    inj = (A + B) % 2 == 1
    num = np.where(inj, np.cumsum(inj), np.cumsum(~inj))
    names = np.array([f"{'I' if k else 'P'}{n}" for k, n in zip(inj, num)])
    return ii[A].astype(np.int64), jj[B].astype(np.int64), names, inj


def controls(cfg, inj, T, rng, mode="source"):
    """mode: source (random, a fraction frac_base constant) | random | base."""
    c, nw = cfg.controls, len(inj)
    kind = [c["inj"] if k else c["prod"] for k in inj]
    if mode == "base" or (mode == "source" and rng.random() < float(c["frac_base"])):
        b = np.array([k["base_bhp_bar"] for k in kind], np.float32)
        return {"bhp": np.repeat(b[:, None], T, 1), "open": np.ones((nw, T), bool), "base": True}
    v, o = zip(*[_piecewise(T, int(c["max_segments"]), *k["bhp_bar"], float(k["p_shut"]), rng) for k in kind])
    return {"bhp": np.round(np.array(v), 1).astype(np.float32), "open": np.array(o), "base": False}


def well_rates(p, sw, bhp, op, cf, inj, cfg):
    f = cfg.fluid
    krw, kro = kr(sw, cfg)
    lw, lo = krw / f.mu_water_cp, kro / f.mu_oil_cp
    inj = inj.reshape(inj.shape + (1,) * (np.ndim(p) - 1))
    dp = np.where(inj, np.maximum(bhp - p, 0), np.maximum(p - bhp, 0)) * op * cf
    return (np.where(inj, 0, dp * lo / bo(p, cfg)), np.where(inj, 0, dp * lw / bw(p, cfg)),
            np.where(inj, dp * (lw + lo) / bw(p, cfg), 0))
