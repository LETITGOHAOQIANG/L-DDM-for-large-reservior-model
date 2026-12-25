"""
tNavigator / Eclipse deck of the two-phase cases (OIL + WATER, PRESSURE and SWAT initial state).

    write_case(case_dir, name, cfg, gcfg, poro, permx, wells, controls, restart, title)
wells = (I, J, names, inj) of five_spot. Same case folder as the single-phase cases.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.simulation.eclipse import write_array
from src.twophase.model import kr_table


def data_text(name, cfg, gcfg, nx, ny, inj, title=""):
    g, s, fl, n, nw = gcfg.grid, cfg.schedule, cfg.fluid, nx * ny, len(inj)
    pvdo = "\n".join(f" {p:<5g} {b:.3f} {fl.mu_oil_cp}" for p, b in fl.bo_table) + " /"
    swof = "\n".join(f" {a:.5f} {b:.6f} {c:.6f} 0.0" for a, b, c in zip(*kr_table(cfg))) + " /"
    return f"""-- ===================================================================
-- {name}: oil-water flood for the L-DDM study
-- {nx} x {ny} x 1 cells ({g.dx_m:g} m x {g.dy_m:g} m x {g.dz_m:g} m), {int((~inj).sum())} producers + {int(inj.sum())} injectors (BHP)
-- {s.n_steps} report steps x {s.dt_days} days
-- {title}
-- ===================================================================
RUNSPEC
TITLE
{name}

DIMENS
 {nx} {ny} 1 /

OIL
WATER
METRIC

START
 {cfg.start_date} /

TABDIMS
 1 1 60 20 /

WELLDIMS
 {nw} 1 2 {nw} /

UNIFOUT

-- -------------------------------------------------------------------
GRID
INIT

DX
 {n}*{g.dx_m:g} /
DY
 {n}*{g.dy_m:g} /
DZ
 {n}*{g.dz_m:g} /
TOPS
 {n}*{g.top_m:g} /

INCLUDE
 'INCLUDE/PORO.INC' /

INCLUDE
 'INCLUDE/PERMX.INC' /

COPY
 PERMX PERMY /
 PERMX PERMZ /
/

MULTIPLY
 PERMZ {gcfg.perm.kz_kx} /
/

-- -------------------------------------------------------------------
PROPS

-- Sw  krw  kro  Pcow
SWOF
{swof}

-- Pref(bar)  Bw  Cw(1/bar)  visc_w(cP)  viscosibility
PVTW
 {s.p_init_bar:g} {fl.bw:g} {fl.cw_1_bar:.2E} {fl.mu_water_cp:g} 0.0 /

-- dead oil: P(bar)  Bo  visc_o(cP)
PVDO
{pvdo}

ROCK
 {s.p_init_bar:g} {fl.c_rock_1_bar:.2E} /

-- oil  water  gas (kg/m3)
DENSITY
 {fl.oil_density:g} {fl.water_density:g} 1.0 /

-- -------------------------------------------------------------------
SOLUTION

-- one layer: uniform pressure, connate water
PRESSURE
 {n}*{s.p_init_bar:g} /

SWAT
 {n}*{cfg.relperm.swc:g} /

-- -------------------------------------------------------------------
SUMMARY
FOPR
FWPR
FWIR
FOPT
FWPT
FWIT
FPR
WOPR
/
WWPR
/
WWIR
/
WBHP
/

-- -------------------------------------------------------------------
SCHEDULE

INCLUDE
 'INCLUDE/SCHEDULE.INC' /

END
"""


def schedule_text(cfg, wells, ctl, restart="all"):
    """Controls are written only for the wells whose BHP or status changes."""
    I, J, names, inj = wells
    s, bhp, op = cfg.schedule, ctl["bhp"], ctl["open"]
    T = int(s.n_steps)
    L = ["-- wells: name group I J ref_depth phase", "WELSPECS"]
    L += [f" '{w}' '{'INJ' if k else 'PROD'}' {i + 1} {j + 1} 1* '{'WATER' if k else 'OIL'}' /" for w, i, j, k in zip(names, I, J, inj)]
    L += ["/", "", "-- completions: well I J K1 K2 status sat_table CF diameter(m)", "COMPDAT"]
    L += [f" '{w}' {i + 1} {j + 1} 1 1 'OPEN' 1* 1* {s.well_diameter_m} /" for w, i, j in zip(names, I, J)]
    L += ["/", "", "RPTRST", f" 'BASIC={2 if restart == 'all' else 0}' /"]
    for t in range(T):
        ch = np.ones(len(names), bool) if t == 0 else (bhp[:, t] != bhp[:, t - 1]) | (op[:, t] != op[:, t - 1])
        for mask, key, mid in ((ch & ~inj, "WCONPROD", "'BHP' 5*"), (ch & inj, "WCONINJE", "'BHP' 2*")):
            if not mask.any():
                continue
            L += ["", f"-- ---- report step {t + 1}: {int(mask.sum())} wells ----", key]
            wt = "'WATER' " if key == "WCONINJE" else ""
            L += [f" '{names[k]}' {wt}'{'OPEN' if op[k, t] else 'SHUT'}' {mid} {bhp[k, t]:.1f} /" for k in np.where(mask)[0]]
            L.append("/")
        if restart == "last" and t == T - 1:
            L += ["", "RPTRST", " 'BASIC=2' /"]
        L += ["", "TSTEP", f" {s.dt_days} /"]
    return "\n".join(L) + "\n"


def write_case(case_dir, name, cfg, gcfg, poro, permx, wells, ctl, restart="all", title=""):
    d = Path(case_dir)
    (d / "INCLUDE").mkdir(parents=True, exist_ok=True)
    (d / f"{name}.DATA").write_text(data_text(name, cfg, gcfg, *poro.shape, wells[3], title))
    write_array(d / "INCLUDE" / "PORO.INC", "PORO", poro, fmt="%.5f")
    write_array(d / "INCLUDE" / "PERMX.INC", "PERMX", permx, fmt="%.4f")
    (d / "INCLUDE" / "SCHEDULE.INC").write_text(schedule_text(cfg, wells, ctl, restart))
