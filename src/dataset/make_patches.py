"""
Step 1d - cut the collected source cases into P x P patches that contain wells.

    python -m src.dataset.make_patches --working_dir s1

One sample = one patch of one case over one report step t (p(t-1) -> p(t)):
for each (case, step) `per_step` patches; each is placed around a well open at step t,
at least `margin` cells from the patch edge (other wells may fall anywhere in the patch).
The split is by case (inputs.npz train / val / test of the source cases).

Written to runs/<wd>/patches/:
    <split>_fields.npy   (n, 7, P, P) float32, channels (meta.json "channels"):
        logk     ln k [ln mD]
        poro     porosity (-)
        p_prev   pressure at the start of the step (bar)
        p_next   pressure at the end of the step (bar)  -- target; its outer ring = Dirichlet data
        bhp      BHP of the open wells in the patch (bar), 0 elsewhere
        well_mask  1 at the open wells, 0 elsewhere
        well_cf  connection factor of the open wells (m3 cP / (d bar)), 0 elsewhere
    <split>_index.npz    case, step, i0, j0 (patch origin, 0-based), n_wells (per sample)
    meta.json            channels, P, dt, split sizes, normalisation statistics (train)
    patches.log
    figures/             patch_examples, patch_locations, stats (.png + .pdf)
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from src.dataset import plots
from src.geology.config import GeologyConfig, load_yaml, run_config
from src.simulation.eclipse import SimulationConfig
from src.simulation.wells import connection_factor
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)
CHANNELS = ["logk", "poro", "p_prev", "p_next", "bhp", "well_mask", "well_cf"]


def sample_origins(I, J, op_t, nx, ny, P, margin, n, rng):
    """n patch origins (i0, j0), each around a random well open at this step."""
    wells = np.where(op_t)[0]
    if len(wells) == 0:
        return np.zeros((0, 2), int)
    w = rng.choice(wells, size=n, replace=len(wells) < n)
    lo_i = np.clip(I[w] - (P - 1 - margin), 0, nx - P)
    hi_i = np.clip(I[w] - margin, 0, nx - P)
    lo_j = np.clip(J[w] - (P - 1 - margin), 0, ny - P)
    hi_j = np.clip(J[w] - margin, 0, ny - P)
    i0 = rng.integers(lo_i, hi_i + 1)
    j0 = rng.integers(lo_j, hi_j + 1)
    return np.stack([i0, j0], 1)


def main():
    p = argparse.ArgumentParser(description="Cut the source cases into training patches")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    a = p.parse_args()

    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    pc = load_yaml(a.working_dir, "dataset.yaml", a.config_dir)["patches"]
    out = gcfg.working_dir / "patches"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "patches.log")
    log_section(logger, "Patches of the source cases")

    src = gcfg.working_dir / "source"
    inp = np.load(src / "inputs.npz")
    wd = np.load(src / "data" / "wells.npz")
    Pr = np.load(src / "data" / "pressure.npy", mmap_mode="r")             # (N, T+1, nx, ny)
    N, T1, nx, ny = Pr.shape
    T = T1 - 1
    P, margin, per = int(pc["size"]), int(pc["margin"]), int(pc["per_step"])
    I, J = inp["well_i"], inp["well_j"]
    ok = wd["ok"]
    rng = np.random.default_rng(int(pc["seed"]))
    logger.info(f"{N} cases ({ok.sum()} simulated), {nx} x {ny}, {T} steps; patches {P} x {P}, "
                f"margin {margin}, {per} per (case, step)")

    meta = {"channels": CHANNELS, "P": P, "dt_days": float(scfg.schedule.dt_days), "splits": {}}
    for split in ("train", "val", "test"):
        cases = [int(c) for c in inp[split] if ok[c]]
        origins, index = [], []
        for c in cases:
            for t in range(1, T + 1):
                o = sample_origins(I, J, inp["open"][c][:, t - 1], nx, ny, P, margin, per, rng)
                origins.append(o)
                index += [(c, t)] * len(o)
        if not index:
            logger.warning(f"{split}: no samples")
            continue
        O = np.concatenate(origins)
        n = len(O)
        F = np.lib.format.open_memmap(out / f"{split}_fields.npy", mode="w+", dtype=np.float32,
                                      shape=(n, len(CHANNELS), P, P))
        nwell = np.zeros(n, np.int32)
        k = 0
        for c in cases:
            logk = np.log(inp["permx"][c]).astype(np.float32)
            poro = inp["poro"][c]
            cf_all = connection_factor(inp["permx"][c][I, J], gcfg, scfg).astype(np.float32)
            Pc = np.asarray(Pr[c])
            for t in range(1, T + 1):
                op = inp["open"][c][:, t - 1]
                bhp_map = np.zeros((nx, ny), np.float32)
                mask = np.zeros((nx, ny), np.float32)
                cf_map = np.zeros((nx, ny), np.float32)
                bhp_map[I[op], J[op]] = inp["bhp"][c][op, t - 1]
                mask[I[op], J[op]] = 1.0
                cf_map[I[op], J[op]] = cf_all[op]
                while k < n and index[k] == (c, t):
                    i0, j0 = O[k]
                    s = (slice(i0, i0 + P), slice(j0, j0 + P))
                    F[k] = np.stack([logk[s], poro[s], Pc[t - 1][s], Pc[t][s], bhp_map[s], mask[s], cf_map[s]])
                    nwell[k] = int(mask[s].sum())
                    k += 1
        F.flush()
        idx = np.array(index)
        np.savez_compressed(out / f"{split}_index.npz", case=idx[:, 0], step=idx[:, 1],
                            i0=O[:, 0], j0=O[:, 1], n_wells=nwell)
        meta["splits"][split] = {"n": int(n), "cases": cases}
        logger.info(f"{split}: {n} patches from {len(cases)} cases; wells per patch "
                    f"min {nwell.min()} / mean {nwell.mean():.2f} / max {nwell.max()}")

    # normalisation statistics on the training patches (per channel)
    Ft = np.load(out / "train_fields.npy", mmap_mode="r")
    sel = np.random.default_rng(0).choice(len(Ft), size=min(2000, len(Ft)), replace=False)
    X = np.asarray(Ft[np.sort(sel)])
    ti = np.load(out / "train_index.npz")
    stats = {}
    for c, nm in enumerate(CHANNELS):
        v = X[:, c]
        if nm in ("bhp", "well_cf"):
            v = v[X[:, CHANNELS.index("well_mask")] > 0]
        stats[nm] = {"mean": float(v.mean()), "std": float(v.std() + 1e-12),
                     "min": float(v.min()), "max": float(v.max())}
    dp = X[:, 3] - X[:, 2]
    stats["dp"] = {"mean": float(dp.mean()), "std": float(dp.std() + 1e-12),
                   "min": float(dp.min()), "max": float(dp.max())}
    meta["stats"] = stats
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    for nm, s in stats.items():
        logger.info(f"  {nm:9s} mean {s['mean']:10.4f}  std {s['std']:9.4f}  range [{s['min']:.3f}, {s['max']:.3f}]")

    fd = out / "figures"
    steps_x = ti["step"][np.sort(sel)]
    ex = [int(np.where(steps_x == t)[0][0]) for t in np.unique(np.linspace(1, steps_x.max(), 6).astype(int))
          if (steps_x == t).any()]
    plots.patch_examples(X[ex], CHANNELS, fd / "patch_examples", [f"step {steps_x[k]}" for k in ex])
    c0 = int(ti["case"][0])
    m0 = ti["case"] == c0
    plots.patch_locations(np.log(inp["permx"][c0]), ti["i0"][m0], ti["j0"][m0], P, I, J,
                          fd / "patch_locations", f"{str(inp['names'][c0])}: {m0.sum()} training patches")
    plots.stats_hist(X, CHANNELS, fd / "stats")
    logger.info(f"written {out}")


if __name__ == "__main__":
    main()
