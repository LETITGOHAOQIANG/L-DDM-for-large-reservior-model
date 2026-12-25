"""
Step 3b - evaluate the local solver on the test patches (cases never seen in training).

    python -m src.local.evaluate --working_dir s1 [--run_name unet_base] [--ckpt best]

Single-patch accuracy with the TRUE boundary data (the upper bound of what the L-DDM can
reach; in the L-DDM the ring comes from the neighbouring subdomains):
    pressure error on the interior (RMSE, P99, max), relative L2 of dp, well-cell error,
    Peaceman well rates from the predicted vs true cell pressure, errors per report step.
Inference speed: forward time of a batch of B patches (B = 64 ... 1024), bf16 -> cost of one
Schwarz iteration on a large model (n_subdomains / B forward calls).

Written to runs/<wd>/local/<run_name>/: test_metrics.json, test.log,
figures/test_examples, test_error_by_step, test_error_hist, test_rates (.png + .pdf)
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import torch

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.local import plots
from src.local.data import C_IN, Normaliser, PatchSet, load_meta, make_inputs
from src.local.model import LocalSolver
from src.simulation.eclipse import SimulationConfig
from src.simulation.plots import rate_check
from src.simulation.wells import peaceman_rate
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict(model, data, norm, bs, amp):
    out = []
    for s in range(0, data.n, bs):
        ids = torch.arange(s, min(s + bs, data.n), device=data.X.device)
        x, ext, _, _ = make_inputs(norm, data.batch(ids))
        if model is None:                     # baseline: boundary extension only
            dp = ext
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                dp = model(x, ext, norm.ring)
        out.append((data.X[ids, 2] + dp * norm.dp_std).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def benchmark(model, norm, P, dev, amp, sizes=(64, 256, 1024), reps=20):
    res = {}
    if dev.type != "cuda":
        sizes, reps = (16,), 2
    for B in sizes:
        x = torch.randn(B, C_IN, P, P, device=dev)
        ext = torch.zeros(B, P, P, device=dev)
        try:
            for _ in range(3):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    model(x, ext, norm.ring)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    model(x, ext, norm.ring)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / reps
            res[B] = {"s_per_batch": dt, "ms_per_patch": 1e3 * dt / B, "Mcells_per_s": B * P * P / dt / 1e6}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            res[B] = None
    return res


def main():
    p = argparse.ArgumentParser(description="Evaluate the local solver on the test patches")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--run_name", default=None)
    p.add_argument("--ckpt", default="best", choices=["best", "final"])
    a = p.parse_args()

    cfg0 = load_yaml(a.working_dir, "local.yaml", a.config_dir)
    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    name = a.run_name or cfg0["run_name"]
    out = gcfg.working_dir / "local" / name
    setup_logging(out / "test.log")
    log_section(logger, f"Local solver: test {name} ({a.ckpt}.pt)")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(out / f"{a.ckpt}.pt", map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    root = gcfg.working_dir / "patches"
    meta = load_meta(root)
    P = int(meta["P"])
    if "perm_stats" not in ck:
        raise SystemExit(f"{name} was trained with the older ln k input: retrain it with this version (input k)")
    norm = Normaliser(meta, cfg, P, dev, ck["perm_stats"])
    model = LocalSolver(cfg["model"], C_IN).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    amp = cfg["train"].get("amp", "bf16") == "bf16" and dev.type == "cuda"
    te = PatchSet(root, "test", dev)
    logger.info(f"checkpoint epoch {ck['epoch']}; {te.n} test patches")

    p_hat = predict(model, te, norm, 128, amp)
    X = te.X.cpu().numpy()
    p_prev, p_true = X[:, 2], X[:, 3]
    interior = norm.interior.cpu().numpy().astype(bool)
    # baseline without the network: p(t) = p(t-1) + boundary extension of dp
    p_ext = predict(None, te, norm, 128, amp)
    e0 = (p_ext - p_true)[:, interior]
    w0 = (p_ext - p_true)[(X[:, 5] > 0) & interior[None]]
    r0 = np.linalg.norm(e0, axis=1) / np.maximum(np.linalg.norm((p_true - p_prev)[:, interior], axis=1), 1e-6)
    logger.info(f"baseline (boundary extension only): interior RMSE {np.sqrt((e0 ** 2).mean()):.3f} bar, "
                f"relative L2 of dp median {np.median(r0):.3f}, well-cell MAE {np.abs(w0).mean():.3f} bar")
    err = (p_hat - p_true)[:, interior]
    dp_t = (p_true - p_prev)[:, interior]
    rel = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(dp_t, axis=1), 1e-6)
    well = X[:, 5] > 0
    werr = (p_hat - p_true)[well & interior[None]]
    m = {"rmse_bar": float(np.sqrt((err ** 2).mean())), "mae_bar": float(np.abs(err).mean()),
         "p99_abs_bar": float(np.percentile(np.abs(err), 99)), "max_abs_bar": float(np.abs(err).max()),
         "rel_l2_dp_median": float(np.median(rel)), "rel_l2_dp_mean": float(rel.mean()),
         "rel_l2_p_mean": float((np.linalg.norm(err, axis=1) / np.linalg.norm(p_true[:, interior], axis=1)).mean()),
         "well_mae_bar": float(np.abs(werr).mean()), "well_p99_bar": float(np.percentile(np.abs(werr), 99)),
         "baseline_ext": {"rmse_bar": float(np.sqrt((e0 ** 2).mean())), "rel_l2_dp_median": float(np.median(r0)),
                          "well_mae_bar": float(np.abs(w0).mean())}}
    logger.info(f"interior p(t): RMSE {m['rmse_bar']:.3f}, MAE {m['mae_bar']:.3f}, P99 {m['p99_abs_bar']:.3f}, "
                f"max {m['max_abs_bar']:.2f} bar; relative L2 of p {m['rel_l2_p_mean']:.2e}")
    logger.info(f"relative L2 of dp: median {m['rel_l2_dp_median']:.3f}, mean {m['rel_l2_dp_mean']:.3f}")
    logger.info(f"well cells: MAE {m['well_mae_bar']:.3f}, P99 {m['well_p99_bar']:.3f} bar")

    # Peaceman rates of the open wells inside the interior
    q_t, q_h = [], []
    for k in range(te.n):
        wi, wj = np.where(well[k] & interior)
        if len(wi):
            cf, bhp = X[k, 6, wi, wj], X[k, 4, wi, wj]
            q_t.append(peaceman_rate(p_true[k, wi, wj], bhp, cf, scfg))
            q_h.append(peaceman_rate(p_hat[k, wi, wj], bhp, cf, scfg))
    q_t, q_h = np.concatenate(q_t), np.concatenate(q_h)
    mq = q_t > 1.0
    rq = np.abs(q_h[mq] - q_t[mq]) / q_t[mq]
    m.update({"rate_rel_median": float(np.median(rq)), "rate_rel_p95": float(np.percentile(rq, 95)),
              "rate_total_rel": float(abs(q_h.sum() - q_t.sum()) / q_t.sum())})
    logger.info(f"Peaceman well rates (q > 1 m3/d, n = {mq.sum()}): relative error median {m['rate_rel_median']:.2e}, "
                f"P95 {m['rate_rel_p95']:.2e}; total rate {m['rate_total_rel']:.2e}")

    steps = te.index["step"]
    us = np.unique(steps)
    by_rmse = [float(np.sqrt((err[steps == s] ** 2).mean())) for s in us]
    by_well = []
    for s in us:
        sel = steps == s
        e = (p_hat[sel] - p_true[sel])[(well[sel]) & interior[None]]
        by_well.append(float(np.abs(e).mean()) if e.size else np.nan)
    m["by_step"] = {"step": us.tolist(), "rmse_bar": by_rmse, "well_mae_bar": by_well}

    bench = benchmark(model, norm, P, dev, amp)
    m["benchmark"] = {str(k): v for k, v in bench.items()}
    for B, r in bench.items():
        if r is None:
            logger.info(f"  forward B = {B}: out of memory")
        else:
            logger.info(f"  forward B = {B:5d}: {1e3 * r['s_per_batch']:.2f} ms per batch, {r['ms_per_patch']:.3f} ms "
                        f"per patch, {r['Mcells_per_s']:.1f} M cells/s ({'GPU bf16' if amp else dev.type})")
    (out / "test_metrics.json").write_text(json.dumps(m, indent=1))

    fd = out / "figures"
    rng = np.random.default_rng(0)
    pick = []
    for s in np.unique(np.linspace(us.min(), us.max(), 5).astype(int)):
        c = np.where(steps == s)[0]
        if len(c):
            pick.append(int(rng.choice(c)))
    pick.append(int(np.argmax(np.abs(p_hat - p_true).reshape(te.n, -1).max(1))))
    rows = []
    for k in pick:
        wi, wj = np.where(well[k])
        rows.append({"p_true": p_true[k], "p_pred": p_hat[k], "dp_true": p_true[k] - p_prev[k],
                     "dp_pred": p_hat[k] - p_prev[k], "wells": (wi, wj),
                     "title": f"case {te.index['case'][k]}, step {steps[k]}" + (" (worst)" if k == pick[-1] else "")})
    plots.examples(rows, fd / "test_examples")
    plots.error_by_step(us, by_rmse, by_well, fd / "test_error_by_step")
    plots.error_hist(err.ravel()[:: max(1, err.size // 2_000_000)], fd / "test_error_hist")
    rate_check(q_t, q_h, fd / "test_rates", "Peaceman rate, tNavigator pressure (m³/d)",
               "Peaceman rate, local solver (m³/d)")
    logger.info(f"written {out}")


if __name__ == "__main__":
    main()
