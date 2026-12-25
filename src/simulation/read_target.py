"""
Step 2c - read the tNavigator runs of one target case (CPU and/or GPU mode).

    python -m src.simulation.read_target --working_dir s1 --case TARGET_1000

Reads runs/<wd>/targets/<case>/{cpu,gpu}/ (whichever has a DONE marker) and writes
runs/<wd>/targets/<case>/reference.npz:
    time (T,), wells, WOPR_<mode> / WBHP_<mode> (nw, T), FOPR_<mode> / FPR_<mode> (T,)
    p_steps (k,): report steps of the stored maps; PRESSURE_<mode> (k, nx, ny) float32
    wall_<mode>: tNavigator run time [s]
Stored maps: every report step when the case has <= 1e7 cells, else the last step only
(override with --steps). CPU vs GPU mode differences are logged (they should be at the
level of the solver tolerances).
Figures in runs/<wd>/targets/<case>/figures/: pressure_<mode>, wells_WOPR_<mode>,
cpu_vs_gpu (.png + .pdf).
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.geology.plots import maps_row
from src.simulation import plots
from src.simulation.eclipse import SimulationConfig
from src.simulation.read_case import load_case, wall_time
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser(description="Read the tNavigator runs of a target case")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--steps", nargs="*", type=int, default=None, help="report steps of the stored maps")
    a = p.parse_args()

    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    tcfg = load_yaml(a.working_dir, "targets.yaml", a.config_dir)
    root = gcfg.working_dir / "targets" / a.case
    setup_logging(gcfg.working_dir / "targets" / "targets.log")
    log_section(logger, f"Read target {a.case}")

    nx, ny = (int(x) for x in tcfg["cases"][a.case])
    T = int(scfg.schedule.n_steps)
    inp = np.load(root / "inputs.npz")
    wells = [str(x) for x in inp["wells"]]
    I, J = inp["well_i"], inp["well_j"]
    steps = a.steps
    if steps is None:
        steps = list(range(T + 1)) if (nx * ny <= 1e7 and tcfg.get("restart", "all") == "all") else [T]
    maxpx = int(tcfg.get("max_plot_px", 1000))

    res, modes = {"wells": np.array(wells), "p_steps": np.array(steps)}, []
    for mode in ("cpu", "gpu"):
        d = root / mode
        if not (d / "DONE").exists():
            logger.info(f"  {mode}: no DONE marker, skipped")
            continue
        r = load_case(d, nx, ny, wells, scfg, steps=steps)
        modes.append(mode)
        res["time"] = r["time"]
        for k in ("WOPR", "WBHP", "WOPT"):
            res[f"{k}_{mode}"] = r[k]
        for k in ("FOPR", "FOPT", "FPR"):
            if k in r:
                res[f"{k}_{mode}"] = r[k]
        res[f"PRESSURE_{mode}"] = r["PRESSURE"]
        res[f"wall_{mode}"] = wall_time(d)
        logger.info(f"  {mode}: wall time {res[f'wall_{mode}']:.0f} s; FOPR {r['FOPR'][0]:.1f} -> {r['FOPR'][-1]:.1f} m3/d; "
                    f"FPR {r['FPR'][0]:.1f} -> {r['FPR'][-1]:.1f} bar")
        fd = root / "figures"
        tt = scfg.times
        Pm = r["PRESSURE"]
        sel = [k for k, s in enumerate(steps) if s > 0][-4:]
        maps_row([Pm[k] for k in sel], [f"t = {tt[steps[k] - 1]:.0f} d" for k in sel], fd / f"pressure_{mode}",
                 "Pressure (bar)", I, J, max_px=maxpx)
        show = [wells[k] for k in np.linspace(0, len(wells) - 1, 9).astype(int)]
        plots.well_curves(tt, r["WOPR"], wells, show, fd / f"wells_WOPR_{mode}", "WOPR")
    if not modes:
        raise SystemExit("no finished run")
    if len(modes) == 2:
        dP = np.abs(res["PRESSURE_cpu"] - res["PRESSURE_gpu"])
        q1, q2 = res["WOPR_cpu"], res["WOPR_gpu"]
        m = q1 > 1e-3
        logger.info(f"  CPU vs GPU: |dp| max {dP.max():.3e} bar, mean {dP.mean():.3e}; WOPR relative "
                    f"difference median {np.median(np.abs(q2[m] - q1[m]) / q1[m]):.2e}; "
                    f"speed-up GPU/CPU {res['wall_cpu'] / res['wall_gpu']:.2f}")
        plots.rate_check(q1, q2, root / "figures" / "cpu_vs_gpu", "WOPR, tNavigator CPU (m³/d)", "WOPR, tNavigator GPU (m³/d)")
    np.savez(root / "reference.npz", **res)
    logger.info(f"written {root / 'reference.npz'}")


if __name__ == "__main__":
    main()
