"""
Write the two-phase tNavigator cases.

    python -m src.twophase.make_cases source  --working_dir w1 --config_dir config_2p [--n 60]
    python -m src.twophase.make_cases targets --working_dir w1 --config_dir config_2p [--cases TARGET_1000]

source   runs/<wd>/source/cases/SRC_xxxx/, case_list.txt, inputs.npz, source.log, figures/
targets  runs/<wd>/targets/<NAME>/{cpu,gpu}/, inputs.npz, figures/
inputs.npz: poro, permx, bhp (.., nw, T) bar, open (.., nw, T), well_i, well_j (0-based), wells (names), inj (nw,) bool;
source also names, base, train / val / test (case indices).
Simulate with the same scripts as the single-phase cases: scripts/run_cases.slurm, scripts/run_target.slurm.
"""

from __future__ import annotations

import argparse
import logging
import shutil

import numpy as np

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.geology.grf import perm_from_poro, porosity_field, sample_variogram
from src.geology.plots import CMAP
from src.twophase import plots
from src.twophase.deck import write_case
from src.twophase.model import TwoPhaseConfig, controls, five_spot
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def source(a, gcfg, cfg):
    dc = load_yaml(a.working_dir, "dataset.yaml", a.config_dir)["source"]
    out = gcfg.working_dir / "source"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "source.log")
    log_section(logger, "Two-phase source cases")
    N, nx, ny, seed, T = a.n or int(dc["n_cases"]), int(dc["nx"]), int(dc["ny"]), int(dc["seed"]), int(cfg.schedule.n_steps)
    wells = five_spot(nx, ny, cfg)
    rng = np.random.default_rng(seed)
    names = [f"SRC_{k + 1:04d}" for k in range(N)]
    poro, C, az = np.zeros((N, nx, ny), np.float32), [], []
    for k, nm in enumerate(names):
        vg = sample_variogram(gcfg, rng)
        poro[k] = porosity_field(nx, ny, gcfg, vg, seed=seed * 1000 + k)
        C.append(controls(cfg, wells[3], T, rng))
        az.append(vg["azimuth_deg"])
        write_case(out / "cases" / nm, nm, cfg, gcfg, poro[k], perm_from_poro(poro[k], gcfg), wells, C[-1],
                   title="variogram " + ", ".join(f"{x} {v:.2f}" for x, v in vg.items()))
    (out / "case_list.txt").write_text("\n".join(names) + "\n")
    permx, ix, sp = perm_from_poro(poro, gcfg), np.random.default_rng(seed + 1).permutation(N), dc["split"]
    a1 = int(round(sp["train"] * N))
    a2 = a1 + int(round(sp["val"] * N))
    np.savez_compressed(out / "inputs.npz", poro=poro, permx=permx, names=np.array(names), bhp=np.stack([c["bhp"] for c in C]),
                        open=np.stack([c["open"] for c in C]), base=np.array([c["base"] for c in C]), well_i=wells[0], well_j=wells[1],
                        wells=wells[2], inj=wells[3], train=np.sort(ix[:a1]), val=np.sort(ix[a1:a2]), test=np.sort(ix[a2:]))
    logger.info(f"{N} cases of {nx} x {ny} cells, {(~wells[3]).sum()} producers + {wells[3].sum()} injectors, {T} x {cfg.schedule.dt_days} d; "
                f"train {a1} / val {a2 - a1} / test {N - a2}")
    logger.info("k P10/P50/P90 = " + "/".join(f"{v:.0f}" for v in np.percentile(permx, (10, 50, 90))) + " mD")
    n = min(4, N)
    plots.grid_maps([("Porosity (%)", [100 * poro[k] for k in range(n)], None, CMAP)], [f"{names[k]}, az {az[k]:.0f}°" for k in range(n)],
                    out / "figures" / "geology_examples", (wells[0], wells[1], wells[3]))
    logger.info(f"written {out}")
    logger.info(f"next: sbatch --export=ALL,WD={a.working_dir} scripts/run_cases.slurm")


def targets(a, gcfg, cfg):
    tc = load_yaml(a.working_dir, "targets.yaml", a.config_dir)
    root = gcfg.working_dir / "targets"
    root.mkdir(parents=True, exist_ok=True)
    setup_logging(root / "targets.log")
    log_section(logger, "Two-phase target cases")
    for name in a.cases or list(tc["cases"]):
        nx, ny = (int(v) for v in tc["cases"][name])
        seed = int(tc["seed"]) + list(tc["cases"]).index(name)
        wells = five_spot(nx, ny, cfg)
        poro = porosity_field(nx, ny, gcfg, gcfg.variogram, seed=seed)
        permx = perm_from_poro(poro, gcfg)
        c = controls(cfg, wells[3], int(cfg.schedule.n_steps), np.random.default_rng(seed + 17), tc.get("controls", "random"))
        out = root / name
        write_case(out / "cpu", name, cfg, gcfg, poro, permx, wells, c, tc.get("restart", "all"), "target case")
        shutil.rmtree(out / "gpu", ignore_errors=True)
        shutil.copytree(out / "cpu", out / "gpu", ignore=lambda d, f: [x for x in f if x not in ("INCLUDE", f"{name}.DATA") and not x.endswith(".INC")])
        np.savez(out / "inputs.npz", poro=poro, permx=permx, bhp=c["bhp"], open=c["open"], well_i=wells[0], well_j=wells[1], wells=wells[2], inj=wells[3])
        plots.grid_maps([("Porosity (%)", [100 * poro], None, CMAP)], [name], out / "figures" / "porosity", (wells[0], wells[1], wells[3]))
        logger.info(f"{name}: {nx} x {ny} cells, {(~wells[3]).sum()} producers + {wells[3].sum()} injectors, written {out}")


def main():
    p = argparse.ArgumentParser(description="Write the two-phase tNavigator cases")
    p.add_argument("what", choices=["source", "targets"])
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config_2p")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--cases", nargs="*", default=None)
    a = p.parse_args()
    cfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))      # first: refuses a single-phase folder
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    (source if a.what == "source" else targets)(a, gcfg, cfg)


if __name__ == "__main__":
    main()
