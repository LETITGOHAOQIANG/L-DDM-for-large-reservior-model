"""
Step 1a - write the tNavigator "source" cases (training data of the local solver).

    python -m src.simulation.make_source --working_dir s1 [--n 60]

Every case: its own variogram (geology.yaml variogram_prior), porosity GRF, k from phi,
the regular producer pattern of simulation.yaml and randomised piecewise BHP controls.

Written to runs/<wd>/source/:
    cases/SRC_0001/SRC_0001.DATA + INCLUDE/{PORO,PERMX,SCHEDULE}.INC, ...
    case_list.txt     one case folder per line (for scripts/run_cases.slurm)
    inputs.npz        poro, permx (N, nx, ny); bhp (N, nw, T) bar; open (N, nw, T); base (N,);
                      well_i, well_j (nw,) 0-based; wells; names; train / val / test (case indices)
    variograms.json
    source.log
    figures/          geology_examples, controls_examples, variogram_params (.png + .pdf)
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.geology.grf import perm_from_poro, porosity_field, sample_variogram
from src.geology.plots import maps_row
from src.simulation import plots
from src.simulation.eclipse import SimulationConfig, write_case
from src.simulation.wells import random_controls, well_layout
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser(description="Write the tNavigator source cases")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--n", type=int, default=None, help="override source.n_cases")
    a = p.parse_args()

    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    src = load_yaml(a.working_dir, "dataset.yaml", a.config_dir)["source"]
    out = gcfg.working_dir / "source"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "source.log")
    log_section(logger, "Source cases")

    N, nx, ny, seed = a.n or int(src["n_cases"]), int(src["nx"]), int(src["ny"]), int(src["seed"])
    T = int(scfg.schedule.n_steps)
    I, J, wells = well_layout(nx, ny, scfg)
    nw = len(wells)
    rng = np.random.default_rng(seed)
    names = [f"SRC_{k + 1:04d}" for k in range(N)]

    poro = np.zeros((N, nx, ny), np.float32)
    vgs, C = [], []
    for k, nm in enumerate(names):
        vg = sample_variogram(gcfg, rng)
        poro[k] = porosity_field(nx, ny, gcfg, vg, seed=seed * 1000 + k)
        c = random_controls(scfg.controls, nw, T, rng)
        vgs.append(vg)
        C.append(c)
        write_case(out / "cases" / nm, nm, scfg, gcfg, poro[k], perm_from_poro(poro[k], gcfg), c,
                   restart="all", title=f"source case, variogram {json.dumps({x: round(v, 2) for x, v in vg.items()})}")
    permx = perm_from_poro(poro, gcfg)
    (out / "case_list.txt").write_text("\n".join(names) + "\n")
    (out / "variograms.json").write_text(json.dumps(dict(zip(names, vgs)), indent=1))

    perm_idx = np.random.default_rng(seed + 1).permutation(N)
    sp = src["split"]
    n_tr, n_va = int(round(sp["train"] * N)), int(round(sp["val"] * N))
    np.savez_compressed(
        out / "inputs.npz", poro=poro, permx=permx, names=np.array(names),
        bhp=np.stack([c["bhp"] for c in C]).astype(np.float32), open=np.stack([c["open"] for c in C]),
        base=np.array([c["base"] for c in C]), well_i=I, well_j=J, wells=wells,
        train=np.sort(perm_idx[:n_tr]), val=np.sort(perm_idx[n_tr:n_tr + n_va]), test=np.sort(perm_idx[n_tr + n_va:]))

    logger.info(f"{N} cases of {nx} x {ny} cells, {nw} producers each, {T} x {scfg.schedule.dt_days} d")
    logger.info(f"porosity {poro.mean():.4f} +- {poro.std():.4f}; k P10/P50/P90 = "
                + "/".join(f"{np.percentile(permx, q):.1f}" for q in (10, 50, 90)) + " mD")
    logger.info(f"split by case: train {n_tr} / val {n_va} / test {N - n_tr - n_va}; "
                f"{sum(c['base'] for c in C)} cases with the base control")
    logger.info(f"shut well-steps: {np.mean([1 - c['open'].mean() for c in C]):.3f}")

    fd = out / "figures"
    maps_row([100 * poro[k] for k in range(min(8, N))],
             [f"{names[k]}, az {vgs[k]['azimuth_deg']:.0f}°" for k in range(min(8, N))],
             fd / "geology_examples", "Porosity (%)", I, J, ncol=4)
    plots.controls_examples(C[:4], names[:4], scfg.times, fd / "controls_examples")
    plots.variogram_params(vgs, fd / "variogram_params")
    logger.info(f"written {out}")
    logger.info(f"next: sbatch --export=ALL,WD={a.working_dir} scripts/run_cases.slurm")


if __name__ == "__main__":
    main()
