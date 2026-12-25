"""
Compare the well controls that were set with those that tNavigator executed, and write a new case with the executed ones.

    python -m src.twophase.executed_controls --working_dir w1 --case TARGET_1000 [--new TARGET_1000E]

tNavigator shuts an injector whose rate would become negative (cell pressure above its BHP) until its next control change,
although the deck says OPEN. In the new case these wells are SHUT explicitly for these steps (a well shut inside a step is
shut for the whole step), so that tNavigator and the L-DDM (--shut none) solve the same problem with the same known controls.
Needs targets/<case>/reference.npz (src.twophase.collect target). Written:
    targets/<case>/control_check.csv     well, type, first / last step, BHP set, for every deviation
    targets/<new>/{cpu,gpu}/, inputs.npz the new case (same geology and BHP)
After its run and `collect`, repeat with --case <new>: "0 well-steps" means that every control was executed.
"""

from __future__ import annotations

import argparse
import logging
import shutil

import numpy as np

from src.geology.config import GeologyConfig, run_config
from src.twophase.deck import write_case
from src.twophase.model import TwoPhaseConfig
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description="Controls set vs controls executed by tNavigator")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--case", default="TARGET_1000")
    ap.add_argument("--new", default=None, help="name of the new case; default: only check")
    ap.add_argument("--config_dir", default="config_2p")
    a = ap.parse_args()
    if a.new == a.case:
        raise SystemExit("--new must differ from --case")
    cfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    root = gcfg.working_dir / "targets"
    setup_logging(root / a.case / "control_check.log")
    log_section(logger, f"Controls set vs executed: {a.case}")
    inp, ref = dict(np.load(root / a.case / "inputs.npz")), np.load(root / a.case / "reference.npz")
    bhp, op, inj, names = inp["bhp"], inp["open"], inp["inj"], [str(w) for w in inp["wells"]]
    modes = [m for m in ("cpu", "gpu") if f"WWIR_{m}" in ref.files]
    off = np.zeros_like(op)
    for m in modes:
        q = np.where(inj[:, None], ref[f"WWIR_{m}"], ref[f"WOPR_{m}"] + ref[f"WWPR_{m}"])
        x = op & (q <= 0)
        off |= x
        logger.info(f"{m}: set OPEN but no flow: {x[inj].sum()} injector well-steps ({x[inj].any(1).sum()} of {inj.sum()} wells), "
                    f"{x[~inj].sum()} producer well-steps; set SHUT but flowing: {(~op & (q > 0)).sum()}")
        if f"WBHP_{m}" in ref.files:
            d = np.abs(ref[f"WBHP_{m}"] - bhp)[op & (q > 0)]
            logger.info(f"{m}: |BHP executed - BHP set| of the flowing wells: median {np.median(d):.3f}, max {d.max():.3f} bar, {(d > 0.1).sum()} well-steps above 0.1 bar")
    rows = []
    for k in np.where(off.any(1))[0]:
        t = np.where(off[k])[0]
        for s in np.split(t, np.where(np.diff(t) > 1)[0] + 1):
            rows.append(f"{names[k]},{'injector' if inj[k] else 'producer'},{s[0] + 1},{s[-1] + 1},{bhp[k, s].min():.1f},{bhp[k, s].max():.1f}")
    (root / a.case / "control_check.csv").write_text("well,type,first_step,last_step,bhp_set_min_bar,bhp_set_max_bar\n" + "\n".join(rows) + "\n")
    logger.info(f"{int(off.sum())} well-steps not executed as set ({', '.join(modes)} together); list: {root / a.case / 'control_check.csv'}")
    if not a.new:
        return
    out = root / a.new
    if out.exists():
        raise SystemExit(f"{out} exists already")
    inp["open"] = op & ~off
    write_case(out / "cpu", a.new, cfg, gcfg, inp["poro"], inp["permx"], (inp["well_i"], inp["well_j"], inp["wells"], inj),
               {"bhp": bhp, "open": inp["open"]}, "all", f"{a.case} with the executed controls")
    shutil.copytree(out / "cpu", out / "gpu")
    np.savez(out / "inputs.npz", **inp)
    logger.info(f"written {out}: {int(off.sum())} well-steps changed from OPEN to SHUT")


if __name__ == "__main__":
    main()
