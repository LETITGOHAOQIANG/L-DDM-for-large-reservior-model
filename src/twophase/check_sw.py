"""
Where does Sw leave [swc, 1 - sor] in the collected two-phase source cases, and do wells flow backwards?

    python -m src.twophase.check_sw --working_dir w1 [--tol 0.002]

Reads source/data/ (pressure, swat, wells.npz) and source/inputs.npz; writes source/check_sw.log only.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from src.geology.config import GeologyConfig, run_config
from src.twophase.model import TwoPhaseConfig
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description="Sw outside the mobile range, reversed wells")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--config_dir", default="config_2p")
    ap.add_argument("--tol", type=float, default=0.002)
    a = ap.parse_args()
    cfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    src = gcfg.working_dir / "source"
    setup_logging(src / "check_sw.log")
    log_section(logger, "Two-phase: Sw range and reversed wells")
    inp = np.load(src / "inputs.npz")
    I, J, inj, wells, bhp, op, names = (inp[k] for k in ("well_i", "well_j", "inj", "wells", "bhp", "open", "names"))
    P, S = (np.load(src / "data" / f"{k}.npy", mmap_mode="r") for k in ("pressure", "swat"))
    W = np.load(src / "data" / "wells.npz")
    ok = np.where(W["ok"])[0]
    lo, hi = float(cfg.relperm.swc), 1 - float(cfg.relperm.sor)
    n_all = n_lo = n_hi = 0
    dist, by_step, worst = [], np.zeros(S.shape[1], int), []
    well_lo = {"injector": 0, "producer": 0}
    for c in ok:
        s = np.asarray(S[c])
        n_all += s[1:].size
        n_hi += int((s > hi + a.tol).sum())
        t, i, j = np.where(s < lo - a.tol)
        n_lo += len(t)
        by_step += np.bincount(t, minlength=S.shape[1])
        if len(t):
            sel = np.arange(len(t)) if len(t) <= 20000 else np.random.default_rng(0).choice(len(t), 20000, False)
            d = np.maximum(np.abs(i[sel, None] - I), np.abs(j[sel, None] - J))          # Chebyshev distance to the wells, cells
            k = d.argmin(1)
            dist.append(d.min(1))
            at = d.min(1) == 0
            well_lo["injector"] += int((at & inj[k]).sum())
            well_lo["producer"] += int((at & ~inj[k]).sum())
            m = s[t, i, j].argmin()
            q = int(np.maximum(np.abs(i[m] - I), np.abs(j[m] - J)).argmin())
            worst.append((float(s[t[m], i[m], j[m]]), c, t[m], i[m], j[m], q))
    logger.info(f"{len(ok)} cases; mobile range Sw {lo:g} - {hi:g}, tolerance {a.tol:g}")
    logger.info(f"Sw below the range: {n_lo} of {n_all} values ({100 * n_lo / n_all:.4f} %), in {len(worst)} cases; above: {n_hi} ({100 * n_hi / n_all:.4f} %)")
    if n_lo:
        d = np.concatenate(dist)
        logger.info(f"  distance to the nearest well (cells): 0: {100 * (d == 0).mean():.1f} %, 1-2: {100 * ((d > 0) & (d <= 2)).mean():.1f} %, "
                    f"3-10: {100 * ((d > 2) & (d <= 10)).mean():.1f} %, > 10: {100 * (d > 10).mean():.1f} %")
        logger.info(f"  in the well cell itself: injectors {well_lo['injector']}, producers {well_lo['producer']}")
        logger.info("  by report step: " + " ".join(str(v) for v in by_step))
        for v, c, t, i, j, q in sorted(worst)[:5]:
            r = {k: float(W[k][c, q, t - 1]) for k in ("WOPR", "WWPR", "WWIR")}
            logger.info(f"  {names[c]} step {t} cell ({i}, {j}): Sw {v:.3f}, step before {S[c, t - 1, i, j]:.3f}, p {P[c, t, i, j]:.1f} bar; nearest well {wells[q]} "
                        f"at ({I[q]}, {J[q]}), open {bool(op[c, q, t - 1])}, BHP {bhp[c, q, t - 1]:.0f}, cell p {P[c, t, I[q], J[q]]:.1f} bar, "
                        + ", ".join(f"{k} {x:.2f}" for k, x in r.items()))
    # wells whose cell pressure is on the wrong side of the BHP
    pw = np.stack([np.asarray(P[c])[1:, I, J].T for c in ok])
    o, b = op[ok], bhp[ok]
    for nm, sel, back in (("injectors", inj, pw > b), ("producers", ~inj, pw < b)):
        x = back[:, sel] & o[:, sel]
        q = {k: W[k][ok][:, sel][x] for k in ("WOPR", "WWPR", "WWIR")}
        logger.info(f"open {nm} with the pressure on the wrong side of the BHP: {x.sum()} of {o[:, sel].sum()} well-steps"
                    + ("; rates there: " + ", ".join(f"{k} {v.min():.2f} to {v.max():.2f}" for k, v in q.items()) if x.any() else ""))
    logger.info("smallest rates of all wells: " + ", ".join(f"{k} {np.nanmin(W[k][ok]):.3f}" for k in ("WOPR", "WWPR", "WWIR")) + " m3/d; "
                f"injectors: WWPR max {np.nanmax(W['WWPR'][ok][:, inj]):.2f}, WOPR max {np.nanmax(W['WOPR'][ok][:, inj]):.2f}")
    logger.info(f"written {src / 'check_sw.log'}")


if __name__ == "__main__":
    main()
