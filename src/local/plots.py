"""Figures of the local solver (same conventions as the rest of the package)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors  # noqa: E402

from src.geology.plots import CMAP, _save  # noqa: E402


def loss_curves(hist, path):
    ep = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    ax = axes[0]
    ax.semilogy(ep, [h["train_loss"] for h in hist], "k-", lw=1.3, label="Train")
    v = [(h["epoch"], h["val_loss"]) for h in hist if "val_loss" in h]
    if v:
        ax.semilogy(*zip(*v), "r-", lw=1.3, label="Validation")
    ax.set_ylabel("Loss (-)"); ax.legend(frameon=False)
    ax = axes[1]
    if v:
        ax.plot([h["epoch"] for h in hist if "val_rmse_bar" in h], [h["val_rmse_bar"] for h in hist if "val_rmse_bar" in h], "r-", lw=1.3, label="Interior RMSE")
        ax.plot([h["epoch"] for h in hist if "val_well_mae_bar" in h], [h["val_well_mae_bar"] for h in hist if "val_well_mae_bar" in h], "b-", lw=1.3, label="Well-cell MAE")
    ax.set_ylabel("Validation error (bar)"); ax.legend(frameon=False); ax.set_yscale("log")
    ax = axes[2]
    if v:
        ax.plot([h["epoch"] for h in hist if "val_rel_l2" in h], [h["val_rel_l2"] for h in hist if "val_rel_l2" in h], "r-", lw=1.3)
    ax.set_ylabel("Validation relative L2 of Δp (-)"); ax.set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def examples(rows, path):
    """rows: list of dicts with p_true, p_pred, dp_true, dp_pred (P, P), wells (i, j), title."""
    n = len(rows)
    fig, axes = plt.subplots(n, 5, figsize=(3.2 * 5, 2.9 * n), squeeze=False)
    heads = ["p(t), tNavigator (bar)", "p(t), local solver (bar)", "Error (bar)", "Δp, tNavigator (bar)", "Δp, local solver (bar)"]
    for r, d in enumerate(rows):
        pn = colors.Normalize(float(min(d["p_true"].min(), d["p_pred"].min())), float(max(d["p_true"].max(), d["p_pred"].max())))
        v = float(np.abs(d["dp_true"]).max()) + 1e-6
        dn = colors.Normalize(-v, v)
        e = d["p_pred"] - d["p_true"]
        ev = float(np.abs(e).max()) + 1e-6
        F = [(d["p_true"], pn, CMAP), (d["p_pred"], pn, CMAP), (e, colors.Normalize(-ev, ev), "RdBu_r"),
             (d["dp_true"], dn, "RdBu_r"), (d["dp_pred"], dn, "RdBu_r")]
        for k, (f, nm, cm) in enumerate(F):
            ax = axes[r, k]
            im = ax.imshow(f.T, origin="lower", cmap=cm, norm=nm, interpolation="nearest")
            ax.plot(*d["wells"], "o", color="k", mec="w", mew=0.6, ms=4, ls="none")
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if r == 0:
                ax.set_title(heads[k], fontsize=10)
        axes[r, 0].set_ylabel(d["title"], fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def error_by_step(steps, rmse, well_mae, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(steps, rmse, "ko-", ms=3, lw=1.2, label="Interior RMSE")
    ax.plot(steps, well_mae, "rs-", ms=3, lw=1.2, label="Well-cell MAE")
    ax.set_xlabel("Report step"); ax.set_ylabel("Error (bar)")
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def error_hist(err, path):
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    lim = float(np.percentile(np.abs(err), 99.9))
    ax.hist(np.clip(err, -lim, lim), bins=100, color="0.6")
    ax.set_yscale("log")
    ax.set_xlabel("p(t) error, interior cells (bar)"); ax.set_ylabel("Count")
    fig.tight_layout()
    _save(fig, path)
