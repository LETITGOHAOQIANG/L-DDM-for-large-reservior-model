"""
Map figures. Conventions as in the C-PINO / SGS packages: English labels, jet
colour map, one shared colour bar per figure, producers as black circles, every
figure saved as .png (dpi 200) and .pdf.

Large fields are subsampled (stride) to at most `max_px` cells per side; wells are
drawn only when there are at most `max_wells` of them.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import cm, colors  # noqa: E402

CMAP = "jet"


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def stride_of(shape, max_px=1000):
    return max(1, int(np.ceil(max(shape) / max_px)))


def _wells(ax, I, J, stride=1, ms=5, max_wells=400):
    if I is None or len(I) == 0 or len(I) > max_wells:
        return
    ax.plot(np.asarray(I) / stride, np.asarray(J) / stride, "o", color="k", mec="w", mew=0.6, ms=ms, ls="none")


def _map(ax, F, norm, title, I=None, J=None, cmap=CMAP, max_px=1000, ms=5, ticks=False):
    s = stride_of(F.shape, max_px)
    im = ax.imshow(F[::s, ::s].T, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    _wells(ax, I, J, s, ms)
    ax.set_title(title, fontsize=11)
    if not ticks:
        ax.set_xticks([]); ax.set_yticks([])
    else:
        ax.set_xlabel("X"); ax.set_ylabel("Y")
    return im


def _norm(fields, lo=0.5, hi=99.5):
    v = np.concatenate([np.asarray(f)[::stride_of(np.shape(f)), ::stride_of(np.shape(f))].ravel() for f in fields])
    v = v[np.isfinite(v)]
    return colors.Normalize(float(np.percentile(v, lo)), float(np.percentile(v, hi)))


def maps_row(fields, titles, path, label, I=None, J=None, cmap=CMAP, norm=None, max_px=1000, ncol=None):
    """Several maps with one shared colour scale and colour bar."""
    n = len(fields)
    ncol = ncol or n
    nrow = int(np.ceil(n / ncol))
    norm = norm or _norm(fields)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.5 * nrow), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.set_axis_off()
            continue
        _map(ax, fields[k], norm, titles[k], I, J, cmap, max_px)
    fig.subplots_adjust(right=0.9, wspace=0.08, hspace=0.2)
    cax = fig.add_axes([0.92, 0.2, 0.012, 0.6])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax).set_label(label)
    _save(fig, path)


def field_map(F, path, title, label, I=None, J=None, cmap=CMAP, norm=None, max_px=1000):
    """One map with wells and its own colour bar."""
    norm = norm or _norm([F])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = _map(ax, F, norm, title, I, J, cmap, max_px, ticks=True)
    s = stride_of(F.shape, max_px)
    if s > 1:
        ax.set_xlabel(f"X (every {s}th cell)"); ax.set_ylabel(f"Y (every {s}th cell)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label(label)
    _save(fig, path)
