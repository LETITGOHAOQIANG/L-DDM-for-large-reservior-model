"""
Eclipse / tNavigator writers for the single-phase-oil depletion cases.

tNavigator does not accept one-phase models, so the deck is OIL + WATER with Sw = sw_init (0)
everywhere and krw = 0 up to swcr (0.9): water is immobile and absent, kro(0) = 1, and the
solution equals the single-phase oil solution.

    write_case(case_dir, name, scfg, gcfg, poro, permx, controls, restart="all")

Case folder:
    <case>/<name>.DATA
    <case>/INCLUDE/PORO.INC      porosity (fraction), I fastest
    <case>/INCLUDE/PERMX.INC     [mD]
    <case>/INCLUDE/SCHEDULE.INC  wells, BHP controls, report steps

Arrays are written in chunks, so 1e8-cell cases do not need a 1e8-line string in memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.geology.config import _NS
from src.simulation.wells import well_layout


class SimulationConfig:
    def __init__(self, config_path):
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.raw = cfg
        self.start_date = cfg.get("start_date", "1 'JAN' 2027")
        self.schedule = _NS(cfg["schedule"])
        self.fluid = _NS(cfg["fluid"])
        self.wells = _NS(cfg["wells"])
        self.controls = dict(cfg["controls"])

    @property
    def times(self):
        s = self.schedule
        return float(s.dt_days) * np.arange(1, int(s.n_steps) + 1)


def write_array(path, key, F, fmt="%.5f", per_line=10, chunk_cols=None):
    """F[i, j] -> Eclipse order (I fastest, then J), written column block by column block."""
    F = np.asarray(F)
    nx, ny = F.shape
    chunk_cols = chunk_cols or max(1, 2_000_000 // nx)
    with open(path, "w") as f:
        f.write(f"{key}\n")
        for j0 in range(0, ny, chunk_cols):
            v = F[:, j0:j0 + chunk_cols].T.ravel()
            full = (len(v) // per_line) * per_line
            if full:
                np.savetxt(f, v[:full].reshape(-1, per_line), fmt=fmt)
            if full < len(v):
                f.write(" ".join(fmt % x for x in v[full:]) + "\n")
        f.write("/\n")


def data_text(name, scfg, gcfg, nx, ny, nw, title=""):
    g, s, fl = gcfg.grid, scfg.schedule, scfg.fluid
    n = nx * ny
    pvdo = "\n".join(f" {p:<5g} {bo:.3f} {fl.mu_oil_cp}" for p, bo in fl.bo_table) + " /"
    pvtw = " ".join(f"{x:g}" for x in fl.water_pvtw)
    swcr = float(fl.swcr)
    swof = "\n".join([" 0.0    0.0  1.0  0.0", f" {swcr / 2:<6g} 0.0  0.5  0.0",
                      f" {swcr:<6g} 0.0  0.0  0.0", " 1.0    1.0  0.0  0.0"]) + " /"
    return f"""-- ===================================================================
-- {name}: single-phase oil depletion for the L-DDM study (OIL+WATER deck, Sw = {fl.sw_init:g}, water immobile)
-- {nx} x {ny} x 1 cells ({g.dx_m:g} m x {g.dy_m:g} m x {g.dz_m:g} m), {nw} producers (BHP)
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
 {scfg.start_date} /

TABDIMS
 1 1 20 20 /

WELLDIMS
 {nw} 1 1 {nw} /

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

-- dead oil: P(bar)  Bo  visc_o(cP)
PVDO
{pvdo}

ROCK
 {s.p_init_bar:g} {fl.c_rock_1_bar:.2E} /

-- water: Pref  Bw  cw  mu_w  viscosibility
PVTW
 {pvtw} /

-- Sw  krw  kro  Pcow : krw = 0 up to Sw = {fl.swcr:g} (water immobile), kro(Sw = 0) = 1
SWOF
{swof}

-- oil  water  gas (kg/m3)
DENSITY
 {fl.oil_density:g} {fl.water_density:g} 1.0 /

-- -------------------------------------------------------------------
SOLUTION

-- one layer: uniform initial pressure, So = 1 (Sw = {fl.sw_init:g})
PRESSURE
 {n}*{s.p_init_bar:g} /

SWAT
 {n}*{fl.sw_init:g} /

-- -------------------------------------------------------------------
SUMMARY
FOPR
FOPT
FWPR
FPR
WOPR
/
WOPT
/
WBHP
/

-- -------------------------------------------------------------------
SCHEDULE

INCLUDE
 'INCLUDE/SCHEDULE.INC' /

END
"""


def schedule_text(scfg, I, J, names, controls, restart="all"):
    """Controls of step t are written only for the wells whose BHP or status changes."""
    s = scfg.schedule
    T = int(s.n_steps)
    bhp, op = controls["bhp"], controls["open"]
    L = ["-- wells: name group I J ref_depth phase", "WELSPECS"]
    L += [f" '{w}' 'G1' {i + 1} {j + 1} 1* 'OIL' /" for w, i, j in zip(names, I, J)]
    L += ["/", "", "-- completions: well I J K1 K2 status sat_table CF diameter(m)", "COMPDAT"]
    L += [f" '{w}' {i + 1} {j + 1} 1 1 'OPEN' 1* 1* {s.well_diameter_m} /" for w, i, j in zip(names, I, J)]
    L.append("/")
    if restart == "all":
        L += ["", "-- PRESSURE at every report step", "RPTRST", " 'BASIC=2' /"]
    else:
        L += ["", "RPTRST", " 'BASIC=0' /"]
    for t in range(T):
        if t == 0:
            idx = np.arange(len(names))
        else:
            idx = np.where((bhp[:, t] != bhp[:, t - 1]) | (op[:, t] != op[:, t - 1]))[0]
        if len(idx):
            L += ["", f"-- ---- controls from report step {t + 1} ({len(idx)} wells) ----", "WCONPROD"]
            L += [f" '{names[k]}' '{'OPEN' if op[k, t] else 'SHUT'}' 'BHP' 5* {bhp[k, t]:.1f} /" for k in idx]
            L.append("/")
        if restart == "last" and t == T - 1:
            L += ["", "-- PRESSURE of the last report step only", "RPTRST", " 'BASIC=2' /"]
        L += ["", "TSTEP", f" {s.dt_days} /"]
    return "\n".join(L) + "\n"


def write_case(case_dir, name, scfg, gcfg, poro, permx, controls, restart="all", title=""):
    case_dir = Path(case_dir)
    (case_dir / "INCLUDE").mkdir(parents=True, exist_ok=True)
    nx, ny = poro.shape
    I, J, names = well_layout(nx, ny, scfg)
    data = case_dir / f"{name}.DATA"
    data.write_text(data_text(name, scfg, gcfg, nx, ny, len(names), title))
    write_array(case_dir / "INCLUDE" / "PORO.INC", "PORO", poro, fmt="%.5f")
    write_array(case_dir / "INCLUDE" / "PERMX.INC", "PERMX", permx, fmt="%.4f")
    (case_dir / "INCLUDE" / "SCHEDULE.INC").write_text(schedule_text(scfg, I, J, names, controls, restart))
    return data
