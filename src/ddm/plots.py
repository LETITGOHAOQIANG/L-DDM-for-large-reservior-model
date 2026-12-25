"""Figures of the L-DDM runs (same conventions as the rest of the package)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors  # noqa: E402

from src.geology.plots import CMAP, _map, _norm, _save  # noqa: E402


def compare_maps(ref, hat, titles, path, I=None, J=None, max_px=1000):
    """Rows = times; columns tNavigator, L-DDM (shared scale), error (symmetric, P99.9)."""
    n = len(ref)
    fig, axes = plt.subplots(n, 3, figsize=(12.6, 3.8 * n), squeeze=False)
    for r in range(n):
        nm = _norm([ref[r], hat[r]])
        e = hat[r] - ref[r]
        v = float(np.percentile(np.abs(e), 99.9)) + 1e-6
        for ax, F, no, cm, ti in zip(axes[r], (ref[r], hat[r], e), (nm, nm, colors.Normalize(-v, v)),
                                     (CMAP, CMAP, "RdBu_r"), ("tNavigator", "L-DDM", "Error")):
            im = _map(ax, F, no, f"{ti}, {titles[r]}", I, J, cm, max_px, ms=3)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("Pressure (bar)" if ti != "Error" else "Error (bar)")
    fig.tight_layout()
    _save(fig, path)


def history(steps, sweeps, iters, err_steps, rmse, well_steps, rate_err, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    axes[0].plot(steps, iters, "ko-", ms=3, lw=1.2, label="Iterations")
    axes[0].plot(steps, sweeps, "rs-", ms=3, lw=1.2, label="Full sweeps (solves / subdomains)")
    axes[0].set_ylabel("Schwarz iterations (-)"); axes[0].set_ylim(bottom=0); axes[0].legend(frameon=False)
    if len(err_steps):
        axes[1].plot(err_steps, rmse, "ko-", ms=3, lw=1.2)
    axes[1].set_ylabel("Pressure RMSE (bar)"); axes[1].set_ylim(bottom=0)
    if len(well_steps):
        axes[2].plot(well_steps, 100 * np.asarray(rate_err), "ko-", ms=3, lw=1.2)
    axes[2].set_ylabel("Median well-rate error (%)"); axes[2].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xlabel("Report step"); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def field_rate(time, q_ref, q_hat, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(time, q_ref, "k-", lw=1.5, label="tNavigator")
    ax.plot(time, q_hat, "r--", lw=1.4, label="L-DDM")
    ax.set_xlabel("Time (days)"); ax.set_ylabel("Field oil rate (m³/d)")
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)
