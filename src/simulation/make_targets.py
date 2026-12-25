"""
Step 2a - write the large target cases (tNavigator reference + later the L-DDM).

    python -m src.simulation.make_targets --working_dir s1 [--cases TARGET_1000 TARGET_3000]

Fixed variogram of geology.yaml; regular producer pattern; controls of targets.yaml
(random piecewise BHP as the source cases, or the constant base BHP).
Memory: the GRF needs ~6 float32 arrays of the padded grid (1e8 cells: ~3 GB) and writing
PORO / PERMX takes a few minutes per array (~1 GB of text each) -> scripts/make_targets.slurm.

Written to runs/<wd>/targets/<NAME>/:
    cpu/<NAME>.DATA + INCLUDE/       tNavigator CPU run
    gpu/<NAME>.DATA + INCLUDE/       tNavigator GPU run (same files; separate folder, separate output)
    inputs.npz                       poro, permx (nx, ny) float32; bhp, open (nw, T); well_i, well_j; wells
    figures/                         porosity, controls_examples (.png + .pdf)
"""

from __future__ import annotations

import argparse
import logging
import shutil

import numpy as np

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.geology.grf import perm_from_poro, porosity_field
from src.geology.plots import field_map
from src.simulation import plots
from src.simulation.eclipse import SimulationConfig, write_case
from src.simulation.wells import base_controls, random_controls, well_layout
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser(description="Write the large target cases")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--cases", nargs="*", default=None, help="subset of targets.yaml cases")
    a = p.parse_args()

    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    tcfg = load_yaml(a.working_dir, "targets.yaml", a.config_dir)
    root = gcfg.working_dir / "targets"
    root.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "targets.log")
    log_section(logger, "Target cases")

    T = int(scfg.schedule.n_steps)
    todo = a.cases or list(tcfg["cases"])
    for c_i, name in enumerate(todo):
        nx, ny = (int(x) for x in tcfg["cases"][name])
        out = root / name
        I, J, wells = well_layout(nx, ny, scfg)
        nw = len(wells)
        seed = int(tcfg["seed"]) + c_i
        logger.info(f"{name}: {nx} x {ny} = {nx * ny:.2e} cells, {nw} producers, GRF seed {seed}")
        poro = porosity_field(nx, ny, gcfg, gcfg.variogram, seed=seed)
        permx = perm_from_poro(poro, gcfg)
        rng = np.random.default_rng(seed + 17)
        if tcfg.get("controls", "random") == "random":
            ctl = random_controls(scfg.controls, nw, T, rng, allow_base=False)
        else:
            ctl = base_controls(scfg.controls, nw, T)
        title = f"target case, variogram {gcfg.variogram}, controls {tcfg.get('controls', 'random')}"
        write_case(out / "cpu", name, scfg, gcfg, poro, permx, ctl, restart=tcfg.get("restart", "all"), title=title)
        if (out / "gpu").exists():
            shutil.rmtree(out / "gpu")
        shutil.copytree(out / "cpu", out / "gpu")
        np.savez(out / "inputs.npz", poro=poro, permx=permx, bhp=ctl["bhp"], open=ctl["open"],
                 well_i=I, well_j=J, wells=wells)
        logger.info(f"  porosity {poro.mean():.4f} +- {poro.std():.4f}; k P10/P50/P90 = "
                    + "/".join(f"{np.percentile(permx[::7, ::7], q):.1f}" for q in (10, 50, 90)) + " mD")
        logger.info(f"  shut well-steps {1 - ctl['open'].mean():.3f}; written {out / 'cpu'} and {out / 'gpu'}")
        fd = out / "figures"
        field_map(100 * poro, fd / "porosity", name, "Porosity (%)", I, J, max_px=int(tcfg.get("max_plot_px", 1000)))
        plots.controls_examples([{k: v[:6] if k != "base" else v for k, v in ctl.items()}],
                                [name], scfg.times, fd / "controls_examples")
        del poro, permx
    logger.info(f"next: sbatch --export=ALL,WD={a.working_dir},CASE={todo[0]},MODE=cpu scripts/run_target.slurm")


if __name__ == "__main__":
    main()
