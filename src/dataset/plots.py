"""Figures of the patch dataset (same conventions as the other figures of the package)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src.geology.plots import CMAP, _save  # noqa: E402


def patch_examples(X, channels, path, row_labels=None):
    """Rows = samples; columns ln k, p(t-1), p(t), p(t) - p(t-1); open wells as black circles."""
    c = {nm: k for k, nm in enumerate(channels)}
    cols = [("logk", "ln k (ln mD)"), ("p_prev", "p(t-1) (bar)"), ("p_next", "p(t) (bar)"), ("dp", "Δp (bar)")]
    n = len(X)
    fig, axes = plt.subplots(n, 4, figsize=(3.3 * 4, 3.0 * n), squeeze=False)
    for r in range(n):
        wi, wj = np.where(X[r, c["well_mask"]] > 0)
        pp = X[r, [c["p_prev"], c["p_next"]]]
        pn = colors.Normalize(float(pp.min()), float(pp.max()))
        for k, (nm, lab) in enumerate(cols):
            ax = axes[r, k]
            F = X[r, c["p_next"]] - X[r, c["p_prev"]] if nm == "dp" else X[r, c[nm]]
            if nm == "dp":
                v = float(np.abs(F).max()) + 1e-6
                norm, cmap = colors.Normalize(-v, v), "RdBu_r"
            elif nm == "logk":
                norm, cmap = colors.Normalize(float(F.min()), float(F.max())), CMAP
            else:
                norm, cmap = pn, CMAP
            im = ax.imshow(F.T, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
            ax.plot(wi, wj, "o", color="k", mec="w", mew=0.6, ms=5, ls="none")
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if r == 0:
                ax.set_title(lab, fontsize=11)
            if k == 0 and row_labels is not None:
                ax.set_ylabel(row_labels[r], fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def patch_locations(logk, i0, j0, P, I, J, path, title):
    """Patches of one source case drawn on its ln k map."""
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(logk.T, origin="lower", cmap=CMAP, interpolation="nearest")
    ax.plot(I, J, "o", color="k", mec="w", mew=0.6, ms=4, ls="none")
    for a, b in zip(i0[:60], j0[:60]):
        ax.add_patch(Rectangle((a - 0.5, b - 0.5), P, P, fill=False, ec="w", lw=0.6, alpha=0.8))
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("ln k (ln mD)")
    _save(fig, path)


def stats_hist(X, channels, path):
    c = {nm: k for k, nm in enumerate(channels)}
    m = X[:, c["well_mask"]] > 0
    items = [("ln k (ln mD)", X[:, c["logk"]].ravel()),
             ("p(t) (bar)", X[:, c["p_next"]].ravel()),
             ("p(t) - p(t-1) (bar)", (X[:, c["p_next"]] - X[:, c["p_prev"]]).ravel()),
             ("BHP of open wells (bar)", X[:, c["bhp"]][m]),
             ("Open wells per patch", m.reshape(len(X), -1).sum(1))]
    fig, axes = plt.subplots(1, len(items), figsize=(3.2 * len(items), 2.8))
    for ax, (lab, v) in zip(axes, items):
        ax.hist(v, bins=40, color="0.6")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Count")
    fig.tight_layout()
    _save(fig, path)
