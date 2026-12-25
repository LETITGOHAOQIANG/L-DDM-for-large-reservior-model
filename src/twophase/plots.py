"""Figures of the two-phase cases (conventions of the package; producers black circles, injectors white triangles)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors  # noqa: E402

from src.geology.plots import CMAP, _map, _norm, _save, stride_of  # noqa: E402

SW_NORM = colors.Normalize(0.2, 0.8)


def mark_wells(ax, I, J, inj, stride=1, ms=4, max_wells=400):
    if len(I) > max_wells:
        return
    ax.plot(I[~inj] / stride, J[~inj] / stride, "o", color="k", mec="w", mew=0.6, ms=ms, ls="none")
    ax.plot(I[inj] / stride, J[inj] / stride, "^", color="w", mec="k", mew=0.6, ms=ms + 1, ls="none")


def grid_maps(rows, titles, path, wells=None, max_px=1000):
    """rows: list of (label, [fields], norm or None, cmap); one column per title, one colour bar per row."""
    nr, nc = len(rows), len(titles)
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 * nc + 0.8, 3.3 * nr), squeeze=False, constrained_layout=True)
    for r, (lab, F, norm, cmap) in enumerate(rows):
        norm = norm or _norm(F)
        for c in range(nc):
            im = _map(axes[r, c], F[c], norm, titles[c] if r == 0 else "", None, None, cmap, max_px)
            if wells is not None:
                mark_wells(axes[r, c], *wells, stride_of(F[c].shape, max_px))
        fig.colorbar(im, ax=axes[r].tolist(), fraction=0.03, pad=0.01).set_label(lab)
    _save(fig, path)


def snapshots(P, S, time, path, wells, max_px=1000):
    T = len(P) - 1
    st = sorted({max(1, T // 6), T // 3, 2 * T // 3, T})
    grid_maps([("Pressure (bar)", [P[t] for t in st], None, CMAP), ("Water saturation (-)", [S[t] for t in st], SW_NORM, CMAP)],
              [f"t = {time[t]:.0f} d" for t in st], path, wells, max_px)


def field_curves(time, curves, path):
    """curves: list of (label, style, dict FOPR / FWPR / FWIR (T,))."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for lab, sty, q in curves:
        axes[0].plot(time, q["FOPR"], sty, lw=1.4, label=lab)
        axes[1].plot(time, q["FWIR"], sty, lw=1.4)
        axes[2].plot(time, q["FWPR"] / np.maximum(q["FWPR"] + q["FOPR"], 1e-9), sty, lw=1.4)
    for ax, y in zip(axes, ("Field oil rate (m³/d)", "Field water injection (m³/d)", "Field water cut (-)")):
        ax.set_xlabel("Time (days)"); ax.set_ylabel(y); ax.grid(alpha=0.3)
    if len(curves) > 1:
        axes[0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def cross(pairs, path, ylabel="From cell p and Sw (m³/d)"):
    """pairs: list of (title, reference, estimate) well rates."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.0 * len(pairs), 3.8), squeeze=False)
    for ax, (ti, a, b) in zip(axes[0], pairs):
        a, b = np.ravel(a), np.ravel(b)
        if len(a) > 100_000:
            k = np.random.default_rng(0).choice(len(a), 100_000, replace=False)
            a, b = a[k], b[k]
        hi = float(max(a.max(), b.max())) if len(a) else 1.0
        ax.plot(a, b, ".", color="0.3", ms=1.5, alpha=0.4)
        ax.plot([0, hi], [0, hi], "r-", lw=1.1)
        ax.set_title(ti, fontsize=11); ax.set_xlabel("tNavigator (m³/d)"); ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(ylabel)
    fig.tight_layout()
    _save(fig, path)


def patch_examples(X, ch, labels, path):
    c = {k: i for i, k in enumerate(ch)}
    n = len(X)
    fig, axes = plt.subplots(n, 6, figsize=(18.5, 2.9 * n), squeeze=False)
    for r in range(n):
        x = X[r]
        pn = _norm([x[c["p_prev"]], x[c["p_next"]]])
        F = [("k (mD)", x[c["perm"]], colors.LogNorm(4, 1000), CMAP), ("p(t-1) (bar)", x[c["p_prev"]], pn, CMAP), ("p(t) (bar)", x[c["p_next"]], pn, CMAP),
             ("Sw(t-1)", x[c["sw_prev"]], SW_NORM, CMAP), ("Sw(t)", x[c["sw_next"]], SW_NORM, CMAP),
             ("ΔSw", x[c["sw_next"]] - x[c["sw_prev"]], colors.Normalize(0, 0.4), "Reds")]
        pi, pj = np.where(x[c["prod_mask"]] > 0)
        ii, ij = np.where(x[c["inj_mask"]] > 0)
        for ax, (ti, f, nm, cm) in zip(axes[r], F):
            im = ax.imshow(f.T, origin="lower", norm=nm, cmap=cm, interpolation="nearest")
            mark_wells(ax, np.r_[pi, ii], np.r_[pj, ij], np.r_[np.zeros(len(pi), bool), np.ones(len(ii), bool)])
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if r == 0:
                ax.set_title(ti, fontsize=11)
        axes[r, 0].set_ylabel(labels[r], fontsize=11)
    fig.tight_layout()
    _save(fig, path)


def loss_curves(hist, path):
    ep = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, k, y in zip(axes, ("loss", "p", "sw"), ("Total loss (-)", "Pressure MSE (normalised)", "Saturation MSE (normalised)")):
        ax.plot(ep, [h[f"train_{k}"] for h in hist], "b-", lw=1.2, label="Training")
        ax.plot(ep, [h[f"val_{k}"] for h in hist], "r-", lw=1.2, label="Validation")
        ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel(y); ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def _sym(e, q=99.9):
    v = float(np.percentile(np.abs(e), q)) + 1e-6
    return colors.Normalize(-v, v)


def solver_examples(rows, path):
    """rows: dicts p (true, pred), s (true, pred), prod / inj (i, j), label."""
    n = len(rows)
    fig, axes = plt.subplots(n, 6, figsize=(18.5, 2.9 * n), squeeze=False)
    for r, d in enumerate(rows):
        (pt, ph), (st, sh) = d["p"], d["s"]
        pn = _norm([pt, ph])
        F = [("p, tNavigator (bar)", pt, pn, CMAP), ("p, local solver (bar)", ph, pn, CMAP), ("p error (bar)", ph - pt, _sym(ph - pt), "RdBu_r"),
             ("Sw, tNavigator", st, SW_NORM, CMAP), ("Sw, local solver", sh, SW_NORM, CMAP), ("Sw error", sh - st, _sym(sh - st), "RdBu_r")]
        I, J = np.r_[d["prod"][0], d["inj"][0]], np.r_[d["prod"][1], d["inj"][1]]
        k = np.arange(len(I)) >= len(d["prod"][0])
        for ax, (ti, f, nm, cm) in zip(axes[r], F):
            im = ax.imshow(f.T, origin="lower", norm=nm, cmap=cm, interpolation="nearest")
            mark_wells(ax, I, J, k)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if r == 0:
                ax.set_title(ti, fontsize=11)
        axes[r, 0].set_ylabel(d["label"], fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def by_step(steps, by, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, k, y in zip(axes, ("p", "sw", "iou"), ("Pressure RMSE (bar)", "Saturation RMSE (-)", "Swept-area IoU (-)")):
        ax.plot(steps, by[k], "ko-", ms=3, lw=1.2)
        ax.set_xlabel("Report step"); ax.set_ylabel(y); ax.grid(alpha=0.3)
        if k != "iou":
            ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save(fig, path)


def compare(ref, hat, titles, path, wells, norm=None, label="", max_px=1000):
    """Rows tNavigator, L-DDM, error; columns = times."""
    n = len(ref)
    fig, axes = plt.subplots(3, n, figsize=(3.5 * n + 0.8, 10.2), squeeze=False, constrained_layout=True)
    norm = norm or _norm(list(ref) + list(hat))
    err = [h.astype(np.float32) - r for h, r in zip(hat, ref)]
    en = _sym(np.stack(err))
    for r, (nm, F, no, cm, lab) in enumerate((("tNavigator", ref, norm, CMAP, label), ("L-DDM", hat, norm, CMAP, label), ("Error", err, en, "RdBu_r", "Error"))):
        for c in range(n):
            im = _map(axes[r, c], F[c], no, f"{nm}, {titles[c]}", None, None, cm, max_px)
            mark_wells(axes[r, c], *wells, stride_of(F[c].shape, max_px))
        fig.colorbar(im, ax=axes[r].tolist(), fraction=0.03, pad=0.01).set_label(lab)
    _save(fig, path)


def producers(time, wells, pick, qr, q, path):
    """Oil rate (upper) and water cut (lower) of a few producers."""
    fig, axes = plt.subplots(2, len(pick), figsize=(3.1 * len(pick), 5.6), squeeze=False)
    for c, k in enumerate(pick):
        for x, sty, lab in ((qr, "k-", "tNavigator"), (q, "r--", "L-DDM")):
            liq = x[0][k] + x[1][k]
            axes[0, c].plot(time, x[0][k], sty, lw=1.4, label=lab)
            axes[1, c].plot(time, np.where(liq > 0, x[1][k] / np.maximum(liq, 1e-9), np.nan), sty, lw=1.4)
        axes[0, c].set_title(wells[k], fontsize=11); axes[1, c].set_xlabel("Time (days)"); axes[1, c].set_ylim(-0.02, 1)
        axes[0, c].set_ylim(bottom=0); axes[0, c].grid(alpha=0.3); axes[1, c].grid(alpha=0.3)
    axes[0, 0].set_ylabel("Oil rate (m³/d)"); axes[1, 0].set_ylabel("Water cut (-)"); axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def history(steps, sweeps, iters, E, path):
    k = sorted(E)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    axes[0].plot(steps, iters, "ko-", ms=3, lw=1.2, label="Iterations")
    axes[0].plot(steps, sweeps, "rs-", ms=3, lw=1.2, label="Full sweeps")
    axes[0].set_ylabel("Schwarz iterations (-)"); axes[0].legend(frameon=False)
    for ax, q, y in zip(axes[1:], ("p_rmse_bar", "sw_rmse", "front_iou"), ("Pressure RMSE (bar)", "Saturation RMSE (-)", "Swept-area IoU (-)")):
        ax.plot(k, [E[i][q] for i in k], "ko-", ms=3, lw=1.2); ax.set_ylabel(y)
    for ax in axes:
        ax.set_xlabel("Report step"); ax.grid(alpha=0.3)
    for ax in axes[:3]:
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save(fig, path)
