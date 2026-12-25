"""
Figures of simulated cases. Conventions as in C-PINO: English labels, simulator
curves black, one panel per well, maps in jet with producers as black circles and
one shared colour bar, .png (dpi 200) + .pdf.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.geology.plots import _save, maps_row  # noqa: E402

LABEL = {"WOPR": "Oil rate (m³/d)", "WBHP": "BHP (bar)", "WOPT": "Cumulative oil (m³)"}


def pressure_snapshots(P, time, path, I=None, J=None, steps=None, max_px=1000):
    """P (T+1, nx, ny) with P[0] = initial state; maps at a few report steps."""
    T = len(P) - 1
    steps = steps or sorted({max(1, T // 4), T // 2, 3 * T // 4, T})
    maps_row([P[s] for s in steps], [f"t = {time[s]:.0f} d" for s in steps], path, "Pressure (bar)",
             I, J, max_px=max_px)


def well_curves(time, W, names, wells, path, key, extra=None, extra_label=None):
    """W (nw, T) of one quantity, panels for `wells`; extra (nw, T) red dashed (e.g. Peaceman)."""
    ncol = 3
    nrow = int(np.ceil(len(wells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), sharex=True, squeeze=False)
    names = list(names)
    for ax, w in zip(axes.ravel(), wells):
        k = names.index(w)
        ax.plot(time, W[k], "k-", lw=1.5, label="tNavigator")
        if extra is not None:
            ax.plot(time, extra[k], "r--", lw=1.3, label=extra_label)
        ax.set_title(w, fontsize=11)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(wells):]:
        ax.set_axis_off()
    for ax in axes[-1]:
        ax.set_xlabel("Time (days)")
    for ax in axes[:, 0]:
        ax.set_ylabel(LABEL.get(key, key))
    if extra is not None:
        axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _save(fig, path)


def rate_check(q_sim, q_pm, path, xlabel="WOPR, tNavigator (m³/d)",
               ylabel="Peaceman rate from cell pressure (m³/d)"):
    """Cross-plot of two sets of well rates (default: simulator vs Peaceman from the cell pressure)."""
    a, b = np.ravel(q_sim), np.ravel(q_pm)
    m = np.isfinite(a) & np.isfinite(b) & (a > 0)
    a, b = a[m], b[m]
    if len(a) > 200_000:
        sel = np.random.default_rng(0).choice(len(a), 200_000, replace=False)
        a, b = a[sel], b[sel]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot(a, b, ".", color="0.3", ms=1.5, alpha=0.4)
    hi = float(max(a.max(), b.max())) if len(a) else 1.0
    ax.plot([0, hi], [0, hi], "r-", lw=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    _save(fig, path)


def controls_examples(C, names_case, time, path, n_wells=6):
    """BHP controls of a few wells in a few cases; shut segments are gaps."""
    n = len(C)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 2.8), sharey=True, squeeze=False)
    cmap = plt.get_cmap("tab10")
    edges = np.concatenate([[0.0], time])
    for ax, c, nm in zip(axes[0], C, names_case):
        for w in range(min(n_wells, len(c["bhp"]))):
            v = np.where(c["open"][w], c["bhp"][w], np.nan)
            ax.step(edges, np.concatenate([v, v[-1:]]), where="post", color=cmap(w % 10), lw=1.3)
        ax.set_title(nm + (" (base)" if c["base"] else ""), fontsize=11)
        ax.set_xlabel("Time (days)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Producer BHP (bar)")
    fig.tight_layout()
    _save(fig, path)


def variogram_params(vgs, path):
    keys = [("azimuth_deg", "Azimuth (°)"), ("range_major", "Major range (cells)"),
            ("range_minor", "Minor range (cells)"), ("nugget", "Nugget (-)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.0))
    for ax, (k, lab) in zip(axes, keys):
        ax.hist([v[k] for v in vgs], bins=20, color="0.7")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Count")
    fig.tight_layout()
    _save(fig, path)
