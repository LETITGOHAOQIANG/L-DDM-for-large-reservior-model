"""
Read one finished tNavigator case (Eclipse-format output).

    load_case(case_dir, nx, ny, wells, scfg, steps=None) -> dict
        time      (T,)              days, report steps 1..T
        wells     (nw,)             well names
        WOPR, WBHP, WOPT (nw, T)
        FOPR, FOPT, FPR  (T,)
        PRESSURE  (n_sel, nx, ny)   float32, field[i, j]; index 0 = initial state when steps is None
        p_steps   (n_sel,)          report step of every PRESSURE map (0 = initial)
    wall_time(case_dir)  -> seconds of the tNavigator run (DONE file of the SLURM scripts)

steps: report steps to keep (0 = initial state); None = all, with the initial state prepended
from p_init when tNavigator does not write it.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.simulation.ecl_io import at_report_steps, find_file, iter_records, read_summary

WELL_KEYS = ("WOPR", "WBHP", "WOPT")
FIELD_KEYS = ("FOPR", "FOPT", "FPR")


def _restart_maps(unrst, nx, ny):
    """Yield (seqnum, PRESSURE[i, j]) for every report step in the restart file."""
    seq = None
    for kw, _, v in iter_records(unrst, skip=("SWAT", "SGAS", "RS", "RV")):
        if kw == "SEQNUM":
            seq = int(v[0])
        elif kw == "PRESSURE":
            yield seq, np.asarray(v, np.float32).reshape(ny, nx).T


def load_case(case_dir, nx, ny, wells, scfg, steps=None, with_pressure=True):
    s = scfg.schedule
    T = int(s.n_steps)
    smspec, unsmry, unrst = (find_file(case_dir, x) for x in (".SMSPEC", ".UNSMRY", ".UNRST"))
    if smspec is None or unsmry is None:
        raise FileNotFoundError(f"no summary files in {case_dir}")
    summ = at_report_steps(read_summary(smspec, unsmry), float(s.dt_days), T)
    res = {"time": summ["TIME"], "wells": np.asarray(wells)}
    for k in WELL_KEYS:
        res[k] = np.stack([summ.get((k, w), np.full_like(summ["TIME"], np.nan)) for w in wells]).astype(np.float32)
    for k in FIELD_KEYS:
        if k in summ:
            res[k] = summ[k].astype(np.float32)
    if not with_pressure:
        return res
    if unrst is None:
        raise FileNotFoundError(f"no UNRST in {case_dir} (--ecl-unrst missing?)")

    # the restart steps: SEQNUM is the report step (0 = initial state, if written)
    maps = {}
    want = None if steps is None else set(int(x) for x in steps)
    seqs = []
    for seq, P in _restart_maps(unrst, nx, ny):
        seqs.append(seq)
        if want is None or seq in want:
            maps[seq] = P
    if steps is None:
        if 0 not in maps:
            maps[0] = np.full((nx, ny), float(s.p_init_bar), np.float32)
        missing = [t for t in range(T + 1) if t not in maps]
        if missing:
            raise ValueError(f"restart of {case_dir} has steps {sorted(seqs)}, missing {missing}")
        keep = list(range(T + 1))
    else:
        keep = [t for t in sorted(want) if t in maps or t == 0]
        if 0 in keep and 0 not in maps:
            maps[0] = np.full((nx, ny), float(s.p_init_bar), np.float32)
    res["PRESSURE"] = np.stack([maps[t] for t in keep])
    res["p_steps"] = np.array(keep)
    return res


def wall_time(case_dir):
    """Run time in s from the DONE file written by the SLURM scripts (last line 'NNNs')."""
    f = Path(case_dir) / "DONE"
    if not f.exists():
        return np.nan
    m = re.findall(r"(\d+)s\s*$", f.read_text().strip())
    return float(m[-1]) if m else np.nan
