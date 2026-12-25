"""
Test the two-phase local solver on patches of cases never seen in training (true boundary data).

    python -m src.twophase.evaluate --working_dir w1 [--run_name unet2p] [--ckpt best]

Baseline: p from the boundary extension, Sw(t) = Sw(t-1).
front IoU: overlap of the swept areas, cells with Sw > swc + 0.05 (intersection / union).
Written to runs/<wd>/local/<run_name>/: test.log, test_metrics.json, figures/ test_examples, test_by_step, test_rates.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import torch

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.twophase import plots
from src.twophase.data import C_IN, Normaliser2P, PatchSet2P, make_inputs
from src.twophase.model import TwoPhaseConfig, well_rates
from src.twophase.net import TwoPhaseSolver
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def load_solver(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = TwoPhaseSolver(ck["cfg"]["model"]).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), Normaliser2P(ck["stats"], ck["cfg"], ck["P"], dev, ck["sw_range"]), ck


def iou(a, b, thr):
    x, y = a > thr, b > thr
    u = (x | y).sum()
    return float((x & y).sum() / u) if u else 1.0


@torch.no_grad()
def predict(model, data, norm, amp, bs=128):
    P, S = [], []
    for i in range(0, data.n, bs):
        r = data.batch(torch.arange(i, min(i + bs, data.n), device=data.X.device))
        x, ext, _, _ = make_inputs(norm, r)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            o = model(x, ext, norm.ring)
        p, s = norm.physical(o, r["p_prev"], r["sw_prev"])
        P.append(p.cpu()); S.append(s.cpu())
    return torch.cat(P).numpy(), torch.cat(S).numpy()


def main():
    ap = argparse.ArgumentParser(description="Test the two-phase local solver")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--config_dir", default="config_2p")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--ckpt", default="best", choices=["best", "final"])
    a = ap.parse_args()
    cfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    name = a.run_name or load_yaml(a.working_dir, "local.yaml", a.config_dir)["run_name"]
    out = gcfg.working_dir / "local" / name
    setup_logging(out / "test.log")
    log_section(logger, f"Two-phase local solver: test {name} ({a.ckpt}.pt)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, norm, ck = load_solver(out / f"{a.ckpt}.pt", dev)
    amp = dev.type == "cuda" and ck["cfg"]["train"].get("amp", "bf16") == "bf16"
    te = PatchSet2P(gcfg.working_dir / "patches", "test", dev)
    ph, sh = predict(model, te, norm, amp)
    base_p = np.concatenate([(r["p_prev"] + make_inputs(norm, r)[1][:, 0] * norm.dp_std).cpu().numpy()
                             for i in range(0, te.n, 128) for r in [te.batch(torch.arange(i, min(i + 128, te.n), device=dev))]])
    X = te.X.cpu().numpy()
    pp, pt, sp, st = X[:, 2], X[:, 3], X[:, 4], X[:, 5]
    inn = norm.interior.cpu().numpy() > 0
    prod, inj = (X[:, 7] > 0) & inn, (X[:, 8] > 0) & inn
    well, thr = prod | inj, norm.lo + 0.05
    P_ = norm.P
    rms = lambda e: float(np.sqrt((e.astype(float) ** 2).mean()))  # noqa: E731
    rel = lambda e, d: np.linalg.norm(e[:, inn], axis=1) / np.maximum(np.linalg.norm(d[:, inn], axis=1), 1e-6)  # noqa: E731

    def score(p, s):
        ep, es = p - pt, s - st
        lo8 = (ep * inn).reshape(len(ep), P_ // 8, 8, P_ // 8, 8).mean((2, 4))
        return {"p_block8_rmse_bar": rms(lo8), "p_block8_rmse_steps2_bar": rms(lo8[te.index["step"] > 1]), "p_rmse_bar": rms(ep[:, inn]), "p_max_bar": float(np.abs(ep[:, inn]).max()), "dp_rel_l2_median": float(np.median(rel(ep, pt - pp))),
                "p_well_mae_bar": float(np.abs(ep[well]).mean()), "sw_rmse": rms(es[:, inn]), "sw_mae": float(np.abs(es[:, inn]).mean()),
                "sw_p99": float(np.percentile(np.abs(es[:, inn]), 99)), "sw_max": float(np.abs(es[:, inn]).max()),
                "dsw_rel_l2_median": float(np.median(rel(es, st - sp))), "sw_well_mae": float(np.abs(es[well]).mean()),
                "front_iou": iou(s[:, inn], st[:, inn], thr)}

    m = {"net": score(ph, sh), "baseline": score(base_p, sp), "epoch": ck["epoch"], "n": te.n}
    for k in ("baseline", "net"):
        v = m[k]
        logger.info(f"{k:8s} p: RMSE {v['p_rmse_bar']:.3f}, max {v['p_max_bar']:.1f} bar, relative L2 of dp {v['dp_rel_l2_median']:.3f}, well cells MAE {v['p_well_mae_bar']:.3f} bar; "
                    f"8 x 8 block means RMSE {v['p_block8_rmse_bar']:.3f}, without step 1 {v['p_block8_rmse_steps2_bar']:.3f} bar")
        logger.info(f"{'':8s} Sw: RMSE {v['sw_rmse']:.4f}, MAE {v['sw_mae']:.4f}, P99 {v['sw_p99']:.3f}, max {v['sw_max']:.2f}, relative L2 of dSw {v['dsw_rel_l2_median']:.3f}, "
                    f"well cells MAE {v['sw_well_mae']:.4f}, front IoU {v['front_iou']:.4f}")
    # rates of the wells, from predicted and true cell p and Sw
    n, i, j = np.where(well)
    isinj, bhp, cf = X[n, 8, i, j] > 0, X[n, 6, i, j], X[n, 9, i, j]
    qt, qh = (well_rates(p[n, i, j].astype(float), s[n, i, j].astype(float), bhp, True, cf, isinj, cfg) for p, s in ((pt, st), (ph, sh)))
    pairs = []
    for nm, x, y in zip(("Oil", "Water", "Injection"), qt, qh):
        k = x > 1.0
        pairs.append((nm, x[k], y[k]))
        if k.any():
            e = np.abs(y[k] - x[k]) / x[k]
            m[f"rate_{nm.lower()}"] = {"median": float(np.median(e)), "p95": float(np.percentile(e, 95))}
            logger.info(f"  {nm:9s} rate (> 1 m3/d, n = {k.sum()}): relative error median {np.median(e):.2e}, P95 {np.percentile(e, 95):.2e}")
    step = te.index["step"]
    us = np.unique(step)
    by = {k: [f(step == q) for q in us] for k, f in (("p", lambda z: rms((ph - pt)[z][:, inn])), ("sw", lambda z: rms((sh - st)[z][:, inn])),
                                                      ("iou", lambda z: iou(sh[z][:, inn], st[z][:, inn], thr)))}
    m["by_step"] = {"step": us.tolist(), **by}
    # speed
    B = 512 if dev.type == "cuda" else 8
    P = norm.P
    x, ext = torch.randn(B, C_IN, P, P, device=dev), torch.zeros(B, 2, P, P, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for q in range(13):
            if q == 3:
                sync(); t0 = time.perf_counter()
            model(x, ext, norm.ring)
        sync()
    m["ms_per_patch"] = 1e3 * (time.perf_counter() - t0) / 10 / B
    logger.info(f"forward: {m['ms_per_patch']:.3f} ms per patch (batch {B}, {dev.type})")
    (out / "test_metrics.json").write_text(json.dumps(m, indent=1))
    rng, rows = np.random.default_rng(0), []
    for q in us[np.unique(np.linspace(0, len(us) - 1, 5).astype(int))]:
        rows.append((int(rng.choice(np.where(step == q)[0])), ""))
    rows.append((int(np.sqrt(((sh - st)[:, inn] ** 2).mean(1)).argmax()), " (worst Sw)"))
    plots.solver_examples([{"p": (pt[k], ph[k]), "s": (st[k], sh[k]), "prod": np.where(X[k, 7] > 0), "inj": np.where(X[k, 8] > 0),
                            "label": f"case {te.index['case'][k]}\nstep {step[k]}{t}"} for k, t in rows], out / "figures" / "test_examples")
    plots.by_step(us, by, out / "figures" / "test_by_step")
    plots.cross(pairs, out / "figures" / "test_rates", "Local solver (m³/d)")
    logger.info(f"written {out}")


if __name__ == "__main__":
    main()
