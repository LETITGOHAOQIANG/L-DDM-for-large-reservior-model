"""
Cut the collected two-phase source cases into P x P patches (training data of the two-phase local solver).

    python -m src.twophase.make_patches --working_dir w1

One sample = one patch over one report step, (p, Sw)(t-1) -> (p, Sw)(t), around a well open at step t.
runs/<wd>/patches/<split>_fields.npy (n, 10, P, P) float32, channels
    perm (mD), poro, p_prev, p_next (bar), sw_prev, sw_next, bhp (open wells), prod_mask, inj_mask, well_cf
Sw is clipped to [swc, 1 - sor]: tNavigator leaves a few isolated cells outside (check_sw.py).
An injector counts as open only if it injects at the end of the step (WWIR > 0): tNavigator shuts an injector whose
cell pressure rises above its BHP and keeps it shut until its next control change.
(the outer rings of p_next and sw_next are the boundary data of the local problem),
<split>_index.npz (case, step, i0, j0), meta.json, patches.log, figures/patch_examples.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from src.dataset.make_patches import sample_origins
from src.geology.config import GeologyConfig, load_yaml, run_config
from src.twophase import plots
from src.twophase.model import TwoPhaseConfig, connection_factor
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)
CH = ["perm", "poro", "p_prev", "p_next", "sw_prev", "sw_next", "bhp", "prod_mask", "inj_mask", "well_cf"]


def main():
    ap = argparse.ArgumentParser(description="Two-phase training patches")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--config_dir", default="config_2p")
    a = ap.parse_args()
    cfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    pc = load_yaml(a.working_dir, "dataset.yaml", a.config_dir)["patches"]
    out, src = gcfg.working_dir / "patches", gcfg.working_dir / "source"
    out.mkdir(exist_ok=True)
    setup_logging(out / "patches.log")
    log_section(logger, "Two-phase patches")
    inp = {k: v for k, v in np.load(src / "inputs.npz").items()}
    wz = np.load(src / "data" / "wells.npz")
    ok = wz["ok"]
    Pr, Sr = (np.load(src / "data" / f"{k}.npy", mmap_mode="r") for k in ("pressure", "swat"))
    _, T1, nx, ny = Pr.shape
    flow = inp["open"] & (~inp["inj"][None, :, None] | (wz["WWIR"] > 0))      # really flowing at the end of the step
    n_shut = int((inp["open"] & ~flow)[ok].sum())
    logger.info(f"injectors shut by the simulator (cell p above BHP): {n_shut} of {int(inp['open'][ok][:, inp['inj']].sum())} open well-steps")
    lo, hi = float(cfg.relperm.swc), 1.0 - float(cfg.relperm.sor)
    P, per, I, J, inj = int(pc["size"]), int(pc["per_step"]), inp["well_i"], inp["well_j"], inp["inj"]
    rng = np.random.default_rng(int(pc["seed"]))
    meta = {"channels": CH, "P": P, "dt_days": float(cfg.schedule.dt_days), "splits": {}}
    for split in ("train", "val", "test"):
        cases = [int(c) for c in inp[split] if ok[c]]
        O, ix = [], []
        for c in cases:
            for t in range(1, T1):
                o = sample_origins(I, J, flow[c][:, t - 1], nx, ny, P, int(pc["margin"]), per, rng)
                O.append(o)
                ix += [(c, t)] * len(o)
        if not ix:
            logger.warning(f"{split}: no samples")
            continue
        O, ix = np.concatenate(O), np.array(ix)
        F = np.lib.format.open_memmap(out / f"{split}_fields.npy", mode="w+", dtype=np.float32, shape=(len(O), len(CH), P, P))
        for c in cases:
            pc_, sc = np.asarray(Pr[c]), np.clip(np.asarray(Sr[c]), lo, hi)
            cf = connection_factor(inp["permx"][c][I, J], gcfg, cfg)
            for t in range(1, T1):
                m = np.zeros((4, nx, ny), np.float32)
                for k, sel in ((1, ~inj), (2, inj)):
                    o = flow[c][:, t - 1] & sel
                    m[0, I[o], J[o]], m[k, I[o], J[o]], m[3, I[o], J[o]] = inp["bhp"][c][o, t - 1], 1.0, cf[o]
                full = np.concatenate([np.stack([inp["permx"][c], inp["poro"][c], pc_[t - 1], pc_[t], sc[t - 1], sc[t]]), m])
                for n in np.where((ix[:, 0] == c) & (ix[:, 1] == t))[0]:
                    i0, j0 = O[n]
                    F[n] = full[:, i0:i0 + P, j0:j0 + P]
        F.flush()
        np.savez_compressed(out / f"{split}_index.npz", case=ix[:, 0], step=ix[:, 1], i0=O[:, 0], j0=O[:, 1])
        meta["splits"][split] = {"n": len(O), "cases": cases}
        logger.info(f"{split}: {len(O)} patches from {len(cases)} cases, {F.nbytes / 1e9:.1f} GB")
        if split == "train":
            sel = np.sort(np.random.default_rng(0).choice(len(O), min(2000, len(O)), replace=False))
            X = np.asarray(F[sel])
            w = (X[:, 7] + X[:, 8]) > 0
            ds = X[:, 5] - X[:, 4]
            Q = {k: X[:, n] for n, k in enumerate(CH[:6])} | {"dp": X[:, 3] - X[:, 2], "dsw": ds, "bhp": X[:, 6][w], "well_cf": X[:, 9][w]}
            meta["stats"] = {k: {"mean": float(v.mean(dtype=float)), "std": float(v.std(dtype=float)), "min": float(v.min()), "max": float(v.max())} for k, v in Q.items()}
            for k, v in meta["stats"].items():
                logger.info(f"  {k:8s} mean {v['mean']:9.4f}  std {v['std']:9.4f}  range [{v['min']:.3f}, {v['max']:.3f}]")
            logger.info(f"  cells with |dSw| > 0.01 in a step: {100 * (np.abs(ds) > 0.01).mean():.1f} %")
            st = ix[sel, 1]
            ex = [int(np.where(st == t)[0][0]) for t in (1, 5, 10, 20, T1 - 1) if (st == t).any()]
            plots.patch_examples(X[ex], CH, [f"step {st[k]}" for k in ex], out / "figures" / "patch_examples")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    logger.info(f"written {out}")


if __name__ == "__main__":
    main()
