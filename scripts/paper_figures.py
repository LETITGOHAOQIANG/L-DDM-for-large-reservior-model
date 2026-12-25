#!/usr/bin/env python
"""
Paper figures, step 2 of 2 (CPU): every code-generated figure and table of the paper.

    python scripts/paper_figures.py [--only fig07 figB6 tables ...]

Reads config/paper.yaml and runs/paper/data/ (scripts/paper_export.py). Written to runs/paper/figures/*.{png,pdf},
runs/paper/tables/*.csv and, if python-docx is installed, runs/paper/tables/paper_tables.docx (three-line tables).
Numbering of the paper (the schematics are in L-DDM_paper_schematics.pptx, in this order):
    main text   Figs. 1-6 schematics, 7-17 here; Tables 1-5
    Appendix A  method and training details: Figs. A.1-A.3 schematics, A.4-A.7 here; Table A.1
    Appendix B  additional results: Figs. B.1-B.6 here; Table B.1
No titles in the figures (number and caption go in the manuscript). The figures are drawn at the printed width (190 mm).
A figure whose data are missing is skipped with a warning; the others are still produced.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib import colors  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src.utils.logging_utils import setup_logging  # noqa: E402

logger = logging.getLogger("paper_figures")
LET = "abcdefghijklmnopqrstuvwxyz"
W = 7.48                                                  # printed width (in) = 190 mm
C_SIM, C_DDM, C_BLUE, C_GREEN, C_GREY = "k", "#d62728", "#1f77b4", "#2ca02c", "0.55"
SIZE_STY = [("#1f77b4", "o"), ("#ff7f0e", "s"), ("#d62728", "^")]
DAYS = "Time (days)"
RATE = {"WOPR": "oil rate", "WWPR": "water rate", "WWIR": "injection rate"}


# ══ style and helpers ════════════════════════════════════════════════════════
class Ctx:
    def __init__(self, a):
        self.P = yaml.safe_load(open(a.config, encoding="utf-8"))
        o = Path(self.P["out"])
        self.out, self.dd, self.fd, self.td = o, o / "data", o / "figures", o / "tables"
        for d in (self.fd, self.td):
            d.mkdir(parents=True, exist_ok=True)
        self.st, self.cmap, self._c = self.P["style"], self.P["style"].get("cmap", "jet"), {}
        self.R = json.loads((self.dd / "runs.json").read_text())

    def npz(self, name):
        if name not in self._c:
            self._c[name] = dict(np.load(self.dd / f"{name}.npz", allow_pickle=False))
        return self._c[name]

    def cases(self, ph):
        return self.P[ph]["cases"]

    def summ(self, ph, case, run=None):
        return self.R[ph]["runs"].get(f"{case}/{run or self.P[ph]['run']}")

    def save(self, fig, name):
        for f in self.st.get("formats", ["png", "pdf"]):
            fig.savefig(self.fd / f"{name}.{f}", dpi=int(self.st.get("dpi", 500)))
        plt.close(fig)
        logger.info(f"  {name}")


def set_style(st):
    fs = float(st.get("font_size", 8))
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs, "legend.fontsize": fs - 1,
        "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1, "axes.linewidth": 0.7, "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.framealpha": 1.0, "legend.edgecolor": "0.8", "legend.fancybox": False,
        "mathtext.fontset": "dejavusans", "savefig.pad_inches": 0.03, "image.interpolation": "nearest", "pdf.fonttype": 42})


def new(nr, nc, h, **kw):
    """Grid of panels at the printed width; the sub-captions are the x labels."""
    fig, ax = plt.subplots(nr, nc, figsize=(W, h), constrained_layout=True, squeeze=False, **kw)
    return fig, ax


def cap(ax, k, text, xlabel=None):
    """Sub-caption '(a) text' below the axes, under the x label if there is one."""
    s = f"({LET[k]}) {text}"
    ax.set_xlabel(f"{xlabel}\n{s}" if xlabel else s, linespacing=1.5)


def label(case):
    n = "".join(c for c in case if c.isdigit())
    return f"{n} × {n}"


def fmap(ctx, ax, A, norm, cmap=None):
    im = ax.imshow(np.asarray(A).T, origin="lower", cmap=cmap or ctx.cmap, norm=norm, interpolation="nearest", rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def draw_wells(ax, I, J, inj=None, ms=2.6, off=(0, 0), stride=1, box=None):
    """Producers black circles, injectors white triangles; box = (i0, j0, size): only the wells inside."""
    I, J = np.asarray(I), np.asarray(J)
    inj = np.zeros(len(I), bool) if inj is None else np.asarray(inj)
    if box is not None:
        i0, j0, w = box
        m = (I >= i0) & (I < i0 + w) & (J >= j0) & (J < j0 + w)
        I, J, inj, off = I[m], J[m], inj[m], (i0, j0)
    x, y = (I - off[0]) / stride, (J - off[1]) / stride
    ax.plot(x[~inj], y[~inj], "o", ms=ms, mfc="k", mec="w", mew=0.4, ls="none", zorder=5)
    ax.plot(x[inj], y[inj], "^", ms=ms + 0.6, mfc="w", mec="k", mew=0.4, ls="none", zorder=5)


def frame(ax, x, y, w, c="k", lw=0.9, **kw):
    ax.add_patch(Rectangle((x, y), w, w, fill=False, ec=c, lw=lw, zorder=6, **kw))


def rng_norm(*F, lo=0.5, hi=99.5):
    v = np.concatenate([np.asarray(f).ravel()[::7] for f in F])
    return colors.Normalize(*np.percentile(v, [lo, hi]))


def sym(*E, q=99.5):
    v = float(np.percentile(np.abs(np.concatenate([np.asarray(e).ravel()[::7] for e in E])), q)) or 1e-6
    return colors.Normalize(-v, v)


def cbar(fig, im, ax, lab, **kw):
    cb = fig.colorbar(im, ax=ax, **{"fraction": 0.05, "pad": 0.02, **kw})
    cb.set_label(lab)
    cb.outline.set_linewidth(0.6)
    return cb


def stair(ax, time, dt, v, *a, **kw):
    """Value of step k held on (t_{k-1}, t_k]."""
    return ax.step(np.r_[time[0] - dt, time], np.r_[v[:1], v], *a, where="pre", **kw)


def dt_of(t):
    return float(t[1] - t[0]) if len(t) > 1 else float(t[0])


def r2(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 1 - ((y - x) ** 2).sum() / ((x - x.mean()) ** 2).sum()


def cross(ctx, ax, x, y, xl, yl, color=C_DDM, unit="m³/day"):
    k = np.random.default_rng(0).permutation(len(x))[:min(len(x), 30000)]
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    p = 0.03 * (hi - lo)
    ax.scatter(x[k], y[k], s=1.5, color=color, alpha=0.3, lw=0, rasterized=True)
    ax.plot([lo - p, hi + p], [lo - p, hi + p], "-", color=C_SIM, lw=0.9)
    ax.set_xlim(lo - p, hi + p); ax.set_ylim(lo - p, hi + p)
    ax.set_aspect("equal")
    ax.locator_params(nbins=5)
    ax.text(0.04, 0.96, f"$R^2$ = {r2(x, y):.4f}", transform=ax.transAxes, va="top", fontsize=plt.rcParams["legend.fontsize"])
    u = f" ({unit})" if unit else ""
    ax.set_ylabel(yl + u); ax.grid(alpha=0.3)
    return xl + u


def series(s, key):
    """{step: value} of a summary, single phase and two phase."""
    src = s.get("fields") or s.get("pressure")
    k = sorted(map(int, src))
    return np.array(k), np.array([src[str(i)][key] for i in k])


def last(s, key):
    k, v = series(s, key)
    return v[-1]


def step_days(ctx, ph):
    return float(ctx.R[ph]["simulation"]["schedule"]["dt_days"])


# ══ Models and training data ═════════════════════════════════════════════════
def figA4_source(ctx):
    """Permeability of source cases, linear scale: single phase (upper row) and two phase (lower row)."""
    Z = [ctx.npz("source_single"), ctx.npz("source_two")]
    n = min(len(z["poro"]) for z in Z)
    fig, ax = new(2, n, 4.55)
    k = 0
    for r, (z, ph) in enumerate(zip(Z, ("single", "two"))):
        g = ctx.R[ph]["geology"]["perm"]
        nm = colors.Normalize(0, 8 * g["K_ref"])            # 0-80 and 0-400 mD: the same colours for the same rock
        for c in range(n):
            im = fmap(ctx, ax[r, c], g["K_ref"] * np.exp(g["b"] * (z["poro"][c] - g["phi_ref"])), nm)
            draw_wells(ax[r, c], z["well_i"], z["well_j"], z.get("inj"), ms=2)
            cap(ax[r, c], k, f"{'Oil–water' if r else 'Single-phase'}, case {int(str(z['names'][c]).split('_')[-1])}"); k += 1
        cbar(fig, im, ax[r].tolist(), "Permeability (mD)", fraction=0.025, extend="max")
    ctx.save(fig, "figA4_source_permeability")


def figA5_controls(ctx):
    """BHP controls of one source case each and the relative permeability curves."""
    a, b = ctx.npz("source_single"), ctx.npz("source_two")
    fig, ax = new(2, 2, 4.6)
    cy = plt.cm.tab10(np.arange(10))

    def bh(x, z, sel, k, t):
        for m, w in enumerate(sel):
            v = np.where(z["open"][0][w], z["bhp"][0][w], np.nan)
            stair(x, z["time"], float(z["dt"]), v, color=cy[m], label=str(z["wells"][w]))
        x.set_ylabel("BHP (bar)"); x.grid(alpha=0.3); x.set_xlim(0, z["time"][-1])
        x.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.2, columnspacing=0.9)
        cap(x, k, t, DAYS)
    pick = lambda m: np.where(m)[0][np.linspace(0, m.sum() - 1, 5).astype(int)]  # noqa: E731
    inj = b["inj"]
    bh(ax[0, 0], a, pick(np.ones(len(a["wells"]), bool)), 0, "Producers, single-phase case")
    bh(ax[0, 1], b, pick(~inj), 1, "Producers, oil–water case")
    bh(ax[1, 0], b, pick(inj), 2, "Injectors, oil–water case")
    r = ctx.R["two"]["simulation"]["relperm"]
    x = ax[1, 1]
    s = np.linspace(0, 1, 101)
    sw = r["swc"] + s * (1 - r["swc"] - r["sor"])
    x.plot(sw, r["krw_max"] * s ** r["n_w"], color=C_BLUE, label="$k_{rw}$")
    x.plot(sw, r["kro_max"] * (1 - s) ** r["n_o"], color=C_DDM, ls="--", label="$k_{ro}$")
    x.set_xlim(0, 1); x.set_ylim(0, 1); x.set_ylabel("Relative permeability (-)"); x.grid(alpha=0.3); x.legend()
    cap(x, 3, "Relative permeability", "Water saturation (-)")
    ctx.save(fig, "figA5_controls_relperm")


def fig07_targets(ctx):
    """Permeability of the three oil-water target models (upper) and the enlarged windows with one subdomain (lower)."""
    ph = "two"
    M = [ctx.npz(f"model_{ph}_{c}") for c in ctx.cases(ph)]
    g = ctx.R[ph]["geology"]["grid"]["dx_m"] / 1000
    fig, ax = new(2, len(M), 5.1)
    nm = colors.Normalize(0, float(ctx.P.get("perm_max") or 8 * ctx.R[ph]["geology"]["perm"]["K_ref"]))      # linear
    for c, (m, case) in enumerate(zip(M, ctx.cases(ph))):
        n, s, (i0, j0, w) = int(m["n"]), int(m["stride"]), map(int, m["window"])
        im = fmap(ctx, ax[0, c], m["perm"], nm)
        frame(ax[0, c], i0 / s, j0 / s, w / s, "w", 1.4); frame(ax[0, c], i0 / s, j0 / s, w / s, "k", 0.7)
        cap(ax[0, c], c, f"{label(case)} cells ({n * g:g} km × {n * g:g} km)")
        fmap(ctx, ax[1, c], m["perm_zoom"], nm)
        draw_wells(ax[1, c], m["well_i"], m["well_j"], m.get("inj"), box=(i0, j0, w))
        q = (w - 80) / 2
        frame(ax[1, c], q, q, 80, "w", 2.2); frame(ax[1, c], q, q, 80, "k", 1.0)
        cap(ax[1, c], len(M) + c, f"Window of {w} × {w} cells")
    cbar(fig, im, ax.ravel().tolist(), "Permeability (mD)", fraction=0.025, extend="max")
    ctx.save(fig, "fig07_target_models")


# ══ Local solver ═════════════════════════════════════════════════════════════
def history(ctx, ph):
    rows = list(csv.DictReader(open(ctx.dd / f"history_{ph}.csv")))
    h = {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0]}
    w = int(ctx.P.get("loss_smooth") or 1)
    if w > 1:
        for k in h:
            if k != "epoch":
                v = np.lib.stride_tricks.sliding_window_view(np.pad(h[k], (w // 2, w - 1 - w // 2), mode="edge"), w)
                h[k] = np.median(v, axis=1)
    return h


def figA6_loss(ctx):
    """Training and validation loss; the available studies are drawn."""
    todo = [("single", "interior", "Single phase, pressure"), ("two", "p", "Oil–water, pressure"), ("two", "sw", "Oil–water, saturation")]
    todo = [t for t in todo if (ctx.dd / f"history_{t[0]}.csv").exists()]
    if not todo:
        raise FileNotFoundError("history_*.csv")
    fig, ax = plt.subplots(1, len(todo), figsize=(W if len(todo) == 3 else 3.54, 2.5), constrained_layout=True, squeeze=False)
    for k, (ph, q, t) in enumerate(todo):
        h, x = history(ctx, ph), ax[0, k]
        x.plot(h["epoch"], h[f"train_{q}"], color=C_BLUE, label="Training")
        x.plot(h["epoch"], h[f"val_{q}"], "--", color=C_DDM, label="Validation")
        x.set_yscale("log"); x.grid(alpha=0.3); x.set_xlim(0, h["epoch"][-1])
        cap(x, k, t, "Epoch")
    ax[0, 0].set_ylabel("Normalized mean squared error (-)"); ax[0, 0].legend()
    ctx.save(fig, "figA6_training_loss")


def fig08_patches(ctx):
    """One test patch each: tNavigator, local solver, error; pressure (single), pressure and saturation (two phase)."""
    a, b = ctx.npz("local_single"), ctx.npz("local_two")
    rows = [(a, "P", "Single phase"), (b, "P", "Oil–water"), (b, "S", "Oil–water")]
    fig, ax = new(3, 3, 7.0)
    sw = swn(ctx)
    for r, (z, q, t) in enumerate(rows):
        F = z[f"ex_{q}"]
        nm = sw if q == "S" else rng_norm(F[0], lo=0, hi=100)
        E = F[1] - F[0]
        for c, (A, n_, cm, lab) in enumerate(((F[0], nm, None, "tNavigator"), (F[1], nm, None, "local solver"), (E, sym(E, q=99.8), "RdBu_r", "error"))):
            im = fmap(ctx, ax[r, c], A, n_, cm)
            pi, ii = z["ex_prod"], z["ex_inj"]
            draw_wells(ax[r, c], np.r_[pi[0], ii[0]], np.r_[pi[1], ii[1]], np.r_[np.zeros(pi.shape[1], bool), np.ones(ii.shape[1], bool)], ms=3)
            u = "Water saturation (-)" if q == "S" else "Pressure (bar)"
            if c:
                cbar(fig, im, ax[r, :2].tolist() if c == 1 else ax[r, c], u if c == 1 else ("Error (-)" if q == "S" else "Error (bar)"), fraction=0.046)
            cap(ax[r, c], 3 * r + c, f"{'Saturation' if q == 'S' else 'Pressure'}, {lab}")
        ax[r, 0].set_ylabel(t)
    ctx.save(fig, "fig08_local_solver_patches")


def swn(ctx):
    r = ctx.R["two"]["simulation"]["relperm"]
    return colors.Normalize(r["swc"], 1 - r["sor"])


def figA7_local_error(ctx):
    """Test error of the local solver against time (upper) and well rates (lower)."""
    a, b = ctx.npz("local_single"), ctx.npz("local_two")
    fig, ax = new(2, 3, 4.9)
    for k, (z, q, t, u) in enumerate(((a, "P", "Single phase, pressure", "Pressure RMSE (bar)"), (b, "P", "Oil–water, pressure", "Pressure RMSE (bar)"),
                                      (b, "S", "Oil–water, saturation", "Saturation RMSE (-)"))):
        x = ax[0, k]
        x.fill_between(z["time"], z[f"p10_{q}"], z[f"p90_{q}"], color=C_DDM, alpha=0.18, lw=0, label="P$_{10}$–P$_{90}$ of the patches")
        x.plot(z["time"], z[f"rmse_{q}"], "o-", ms=2.5, color=C_DDM, label="All patches")
        x.set_ylabel(u); x.grid(alpha=0.3); x.set_ylim(bottom=0); x.set_xlim(left=0)
        cap(x, k, t, DAYS)
    ax[0, 0].legend()
    for k, (z, q, t) in enumerate(((a, "WOPR", "Single phase, oil"), (b, "WOPR", "Oil–water, oil"), (b, "WWPR", "Oil–water, water"))):
        v = z[f"rate_{q}"]
        xl = cross(ctx, ax[1, k], v[0], v[1], "tNavigator", "Local solver")
        cap(ax[1, k], 3 + k, t, xl)
    ctx.save(fig, "figA7_local_solver_error")


# ══ Schwarz iteration ════════════════════════════════════════════════════════
def fig09_convergence(ctx):
    """Distance from tNavigator after each iteration of one report step, and the ring change."""
    a, b = ctx.npz("conv_single"), ctx.npz("conv_two")
    fig, ax = new(2, 2, 4.9)
    cols = [C_BLUE, "#ff7f0e", C_DDM]

    def run(x, z, q, tag, **kw):
        for c, (s, t) in enumerate(zip(z["steps"], z["time"])):
            v = z[f"{q}_{tag}_{s}"]
            x.plot(np.arange(len(v)) + (1 if q == "ring" else 0), v if v.ndim == 1 else v[:, 0], color=cols[c % 3], label=f"{t:.0f} days", **kw)
        x.set_yscale("log"); x.grid(alpha=0.3); x.set_xlim(left=0)
        x.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    run(ax[0, 0], a, "p", "plain", marker="o", ms=2.5)
    ax[0, 0].set_ylabel("Pressure RMSE (bar)"); ax[0, 0].legend(); cap(ax[0, 0], 0, "Single phase, pressure", "Iteration")
    run(ax[0, 1], a, "ring", "plain", marker="o", ms=2.5)
    ax[0, 1].axhline(float(a["tol"]), color="0.3", ls=":", lw=1); ax[0, 1].text(0.99, float(a["tol"]) * 1.08, "tolerance", ha="right", va="bottom", fontsize=7, transform=ax[0, 1].get_yaxis_transform())
    ax[0, 1].set_ylabel("Largest ring change (bar)"); cap(ax[0, 1], 1, "Single phase, ring values", "Iteration")
    for k, (q, u, t) in enumerate((("p", "Pressure RMSE (bar)", "Oil–water, pressure"), ("s", "Saturation RMSE (-)", "Oil–water, saturation"))):
        x = ax[1, k]
        run(x, b, q, "coarse", marker="o", ms=2.5)
        run(x, b, q, "plain", ls="--", lw=1)
        x.set_ylabel(u); cap(x, 2 + k, t, "Iteration")
    h = [Line2D([], [], color=cols[c], label=f"{t:.0f} days") for c, t in enumerate(b["time"])] + \
        [Line2D([], [], color="0.3", marker="o", ms=2.5, label="with coarse correction"), Line2D([], [], color="0.3", ls="--", lw=1, label="without")]
    ax[1, 1].legend(handles=h, ncol=1, loc="upper right")
    ctx.save(fig, "fig09_schwarz_convergence")


def figB6_overlap(ctx):
    """Effect of the overlap on error, number of sweeps and time (first case of both studies)."""
    fig, ax = new(1, 3, 2.6)
    ok = 0
    for ph, c, m, t in (("single", C_BLUE, "o", "Single phase"), ("two", C_DDM, "s", "Oil–water")):
        case = ctx.cases(ph)[0]
        V = [(int(o), ctx.summ(ph, case, r)) for o, r in ctx.P[ph]["overlap"].items()]
        V = [(o, s) for o, s in V if s]
        if len(V) < 2:
            logger.warning(f"  figB6: fewer than two overlaps for {ph}")
            continue
        ok += 1
        o = [v[0] for v in V]
        key = "p_rmse_bar" if ph == "two" else "rmse_bar"
        ax[0, 0].plot(o, [last(v[1], key) for v in V], color=c, marker=m, label=t)
        ax[0, 1].plot(o, [np.mean(v[1]["sweeps"]) for v in V], color=c, marker=m)
        ax[0, 2].plot(o, [v[1]["time_s"]["solve"] for v in V], color=c, marker=m)
        for x in ax[0]:
            x.set_xticks(o)
    if not ok:
        plt.close(fig)
        raise FileNotFoundError("runs with other overlaps")
    for k, (u, t) in enumerate((("Final pressure RMSE (bar)", "Error"), ("Full sweeps per step (-)", "Number of solves"), ("Solution time (s)", "Time"))):
        ax[0, k].set_ylabel(u); ax[0, k].set_ylim(0, 1.05 * ax[0, k].get_ylim()[1]); ax[0, k].grid(alpha=0.3); cap(ax[0, k], k, t, "Overlap (cells)")
    ax[0, 0].legend()
    ctx.save(fig, "figB6_overlap")


def fig16_coarse(ctx):
    """Effect of the coarse pressure correction (first oil-water case)."""
    case, dt = ctx.cases("two")[0], step_days(ctx, "two")
    V = [(l_, ctx.summ("two", case, r)) for l_, r in ctx.P["two"]["coarse"]]
    V = [v for v in V if v[1]]
    if len(V) < 2:
        raise FileNotFoundError("runs with other coarse corrections")
    fig, ax = new(1, 3, 2.75)
    for (l_, s), c, m in zip(V, (C_GREY, C_BLUE, C_DDM), ("o", "s", "^")):
        for x, k in ((ax[0, 0], "p_rmse_bar"), (ax[0, 1], "sw_rmse")):
            t, v = series(s, k)
            x.plot(t * dt, v, color=c, marker=m, ms=2.5, label=l_)
        ax[0, 2].plot(dt * np.arange(1, len(s["sweeps"]) + 1), s["sweeps"], color=c, marker=m, ms=2.5)
    for k, (u, t) in enumerate((("Pressure RMSE (bar)", "Pressure"), ("Saturation RMSE (-)", "Saturation"), ("Full sweeps per step (-)", "Number of solves"))):
        ax[0, k].set_ylabel(u); ax[0, k].set_ylim(bottom=0); ax[0, k].set_xlim(left=0); ax[0, k].grid(alpha=0.3); cap(ax[0, k], k, t, DAYS)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    ctx.save(fig, "fig16_coarse_correction")


# ══ Target cases: maps ═══════════════════════════════════════════════════════
def map_rows(ctx, name, ph, case, q):
    """Rows tNavigator, L-DDM, error; columns = report steps."""
    z = ctx.npz(f"maps_{ph}_{case}")
    A, B, T = z[f"ref_{q}"], z[f"ddm_{q}"], z["time"]
    E, sat = B - A, q == "SWAT"
    nm, en = swn(ctx) if sat else rng_norm(A), sym(E)
    fig, ax = new(3, len(T), 7.5 if len(T) == 3 else 9.0)
    for r, (F, n_, cm, lab) in enumerate(((A, nm, None, "tNavigator"), (B, nm, None, "L-DDM"), (E, en, "RdBu_r", "error"))):
        for c, t in enumerate(T):
            im = fmap(ctx, ax[r, c], F[c], n_, cm)
            if len(z["well_i"]) <= 700:
                draw_wells(ax[r, c], z["well_i"], z["well_j"], z.get("inj"), ms=0.9, stride=int(z["stride"]))
            cap(ax[r, c], r * len(T) + c, f"{t:.0f} days, {lab}")
        cbar(fig, im, ax[r].tolist(), ("Error (-)" if sat else "Error (bar)") if r == 2 else ("Water saturation (-)" if sat else "Pressure (bar)"), fraction=0.03)
    ctx.save(fig, name)


def figB1_single_maps(ctx):
    map_rows(ctx, "figB1_single_pressure", "single", ctx.cases("single")[0], "PRESSURE")


def fig12_two_sw(ctx):
    map_rows(ctx, "fig12_two_saturation", "two", ctx.cases("two")[0], "SWAT")


def figB3_two_p(ctx):
    map_rows(ctx, "figB3_two_pressure", "two", ctx.cases("two")[0], "PRESSURE")


def big_rows(ctx, name, items):
    """items: (phase, case, field). Two rows each: whole model, enlarged window; columns tNavigator, L-DDM, error; last step."""
    fig, ax = new(2 * len(items), 3, 4.75 * len(items))
    k = 0
    for m, (ph, case, q) in enumerate(items):
        z = ctx.npz(f"maps_{ph}_{case}")
        s, (i0, j0, w), sat = int(z["stride"]), map(int, z["window"]), q == "SWAT"
        full, zoom = (z[f"ref_{q}"][-1], z[f"ddm_{q}"][-1]), (z[f"ref_{q}_zoom"], z[f"ddm_{q}_zoom"])
        nm, en = swn(ctx) if sat else rng_norm(full[0]), sym(full[1] - full[0])
        im = [None, None]
        for r, (F, t) in enumerate(((full, f"{label(case)}"), (zoom, "window"))):
            for c, (A, n_, cm, lab) in enumerate(((F[0], nm, None, "tNavigator"), (F[1], nm, None, "L-DDM"), (F[1] - F[0], en, "RdBu_r", "error"))):
                x = ax[2 * m + r, c]
                im[c == 2] = fmap(ctx, x, A, n_, cm)
                if r:
                    draw_wells(x, z["well_i"], z["well_j"], z.get("inj"), box=(i0, j0, w), ms=2.2)
                    frame(x, (w - 80) / 2, (w - 80) / 2, 80, "w", 2.0); frame(x, (w - 80) / 2, (w - 80) / 2, 80, "k", 0.9)
                else:
                    frame(x, i0 / s, j0 / s, w / s, "w", 1.8); frame(x, i0 / s, j0 / s, w / s, "k", 0.8)
                cap(x, k, f"{t}, {lab}"); k += 1
        R = ax[2 * m:2 * m + 2]
        cbar(fig, im[0], R[:, 1].tolist(), "Water saturation (-)" if sat else "Pressure (bar)", fraction=0.05)
        cbar(fig, im[1], R[:, 2].tolist(), "Error (-)" if sat else "Error (bar)", fraction=0.05)
    ctx.save(fig, name)


def fig10_single_large(ctx):
    big_rows(ctx, "fig10_single_large", [("single", ctx.cases("single")[-1], "PRESSURE")])


def fig13_two_large(ctx):
    c = ctx.cases("two")[-1]
    big_rows(ctx, "fig13_two_large", [("two", c, "SWAT"), ("two", c, "PRESSURE")])


def figB2_middle(ctx):
    big_rows(ctx, "figB2_middle_models", [("single", ctx.cases("single")[1], "PRESSURE"), ("two", ctx.cases("two")[1], "SWAT")])


# ══ Target cases: rates ══════════════════════════════════════════════════════
def unit(v):
    e = int(np.floor(np.log10(max(float(np.max(v)), 1e-9)) / 3) * 3)
    return 10.0 ** e, {0: "m³/day", 3: "10³ m³/day", 6: "10⁶ m³/day"}.get(e, f"1e{e} m³/day")


def field_panel(ctx, x, z, qs, leg):
    t, dt = z["time"], dt_of(z["time"])
    U, u = unit(max(z[f"ref_{q}"].sum(0).max() for q, *_ in qs))
    for q, lab, c1, c2 in qs:
        stair(x, t, dt, z[f"ref_{q}"].sum(0, dtype=float) / U, color=c1, lw=1.8, label=f"{lab}tNavigator")
        stair(x, t, dt, z[f"ddm_{q}"].sum(0, dtype=float) / U, color=c2, ls="--", lw=1.1, label=f"{lab}L-DDM")
    x.set_xlim(0, t[-1]); x.set_ylim(bottom=0); x.grid(alpha=0.3); x.set_ylabel(f"Field rate ({u})")
    if leg:
        x.legend()


def fig11_single_rates(ctx):
    """Field oil rate (upper) and well oil rates (lower) of the three single-phase models."""
    C = ctx.cases("single")
    Z = [ctx.npz(f"wells_single_{c}") for c in C]
    fig, ax = new(2, len(C), 4.9)
    for k, (c, z) in enumerate(zip(C, Z)):
        field_panel(ctx, ax[0, k], z, [("WOPR", "", C_SIM, C_DDM)], k == 0)
        cap(ax[0, k], k, f"{label(c)}, field", DAYS)
        m = z["open"][:, :z["ref_WOPR"].shape[1]]
        xl = cross(ctx, ax[1, k], z["ref_WOPR"][m], z["ddm_WOPR"][m], "tNavigator", "L-DDM")
        cap(ax[1, k], len(C) + k, f"{label(c)}, wells", xl)
    ctx.save(fig, "fig11_single_rates")


def pick_wells(ctx, z, inj, n=3):
    """Wells of paper.yaml, else n wells of the seeded random choice among those with more than half the median volume."""
    w = ctx.P.get("wells")
    names = [str(x) for x in z["wells"]]
    if w:
        return [names.index(v) for v in w["injectors" if inj else "producers"]][:n]
    v = z["ref_WWIR"].sum(1) if inj else z["ref_WOPR"].sum(1) + z["ref_WWPR"].sum(1)
    c = np.where((z["inj"] == inj) & (v > 0.5 * np.median(v[z["inj"] == inj])))[0]
    return sorted(np.random.default_rng(1).choice(c, n, replace=False).tolist())


def fig14_two_wells(ctx):
    """Three producers (oil, water) and three injectors of the first oil-water model."""
    z = ctx.npz(f"wells_two_{ctx.cases('two')[0]}")
    t, dt = z["time"], dt_of(z["time"])
    fig, ax = new(2, 3, 4.6)
    for r, inj in enumerate((False, True)):
        for c, w in enumerate(pick_wells(ctx, z, inj)):
            x = ax[r, c]
            for q, lab, c1, c2 in ([("WWIR", "", C_SIM, C_DDM)] if inj else [("WOPR", "Oil, ", C_SIM, C_DDM), ("WWPR", "Water, ", C_GREY, C_BLUE)]):
                stair(x, t, dt, z[f"ref_{q}"][w], color=c1, lw=1.8, label=f"{lab}tNavigator")
                stair(x, t, dt, z[f"ddm_{q}"][w], color=c2, ls="--", lw=1.1, label=f"{lab}L-DDM")
            x.set_xlim(0, t[-1]); x.set_ylim(bottom=0); x.grid(alpha=0.3)
            cap(x, 3 * r + c, f"{'Injector' if inj else 'Producer'} {z['wells'][w]}", DAYS)
        ax[r, 0].set_ylabel("Injection rate (m³/day)" if inj else "Production rate (m³/day)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    ctx.save(fig, "fig14_two_wells")


def figB4_two_field(ctx):
    """Field oil and water production, injection and water cut of the three oil-water models."""
    C = ctx.cases("two")
    fig, ax = new(3, len(C), 6.6)
    for k, c in enumerate(C):
        z = ctx.npz(f"wells_two_{c}")
        t, dt = z["time"], dt_of(z["time"])
        field_panel(ctx, ax[0, k], z, [("WOPR", "Oil, ", C_SIM, C_DDM), ("WWPR", "Water, ", C_GREY, C_BLUE)], False)
        cap(ax[0, k], k, f"{label(c)}, production", DAYS)
        field_panel(ctx, ax[1, k], z, [("WWIR", "", C_SIM, C_DDM)], False)
        cap(ax[1, k], len(C) + k, f"{label(c)}, injection", DAYS)
        x = ax[2, k]
        for s, col, ls, lw, lab in (("ref", C_SIM, "-", 1.8, "tNavigator"), ("ddm", C_DDM, "--", 1.1, "L-DDM")):
            o, w = z[f"{s}_WOPR"].sum(0, dtype=float), z[f"{s}_WWPR"].sum(0, dtype=float)
            stair(x, t, dt, w / np.maximum(o + w, 1e-9), color=col, ls=ls, lw=lw, label=lab)
        x.set_xlim(0, t[-1]); x.set_ylim(0, 1); x.grid(alpha=0.3); x.set_ylabel("Field water cut (-)")
        cap(x, 2 * len(C) + k, f"{label(c)}, water cut", DAYS)
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, [l_[0] + " (also injection, water cut)", l_[1] + " (also injection, water cut)", *l_[2:]], loc="outside upper center", ncol=4, frameon=False)
    ctx.save(fig, "figB4_two_field")


def figB5_two_cross(ctx):
    """Well rates of the oil-water models, tNavigator against L-DDM: rows = quantities, columns = models."""
    C = ctx.cases("two")
    fig, ax = new(3, len(C), 7.3)
    for k, c in enumerate(C):
        z = ctx.npz(f"wells_two_{c}")
        for r, (q, inj, col) in enumerate((("WOPR", False, C_DDM), ("WWPR", False, C_BLUE), ("WWIR", True, C_GREEN))):
            m = (z["inj"] == inj)[:, None] & z["open"][:, :z["ref_WOPR"].shape[1]]
            xl = cross(ctx, ax[r, k], z[f"ref_{q}"][m], z[f"ddm_{q}"][m], "tNavigator", "L-DDM", col)
            cap(ax[r, k], r * len(C) + k, f"{label(c)}, {RATE[q]}", xl)
    ctx.save(fig, "figB5_two_crossplots")


# ══ Error, cost, scaling ═════════════════════════════════════════════════════
def fig15_error_time(ctx):
    """Error and sweeps against time for the three model sizes; one-step error of the first model."""
    fig, ax = new(2, 3, 4.9)
    spec = [("single", "rmse_bar", "Pressure RMSE (bar)", "Single phase, pressure"), ("two", "p_rmse_bar", "Pressure RMSE (bar)", "Oil–water, pressure"),
            ("two", "sw_rmse", "Saturation RMSE (-)", "Oil–water, saturation"), ("single", None, "Full sweeps per step (-)", "Single phase, number of solves"),
            ("two", None, "Full sweeps per step (-)", "Oil–water, number of solves"), ("two", "front_iou", "Swept-area overlap (IoU, -)", "Oil–water, swept area")]
    for k, (ph, q, u, t) in enumerate(spec):
        x, dt = ax.flat[k], step_days(ctx, ph)
        for (c, m), case in zip(SIZE_STY, ctx.cases(ph)):
            s = ctx.summ(ph, case)
            if not s:
                continue
            i, v = series(s, q) if q else (np.arange(1, len(s["sweeps"]) + 1), np.array(s["sweeps"]))
            x.plot(i * dt, v, color=c, marker=m, ms=3 if len(i) > 1 else 6, label=label(case))
        o = ctx.summ(ph, ctx.cases(ph)[0], ctx.P[ph]["one_step"])
        if o and q and q != "front_iou":
            i, v = series(o, q)
            x.plot(i * dt, v, ":", color="k", lw=1.2, label=f"{label(ctx.cases(ph)[0])}, one-step error")
        x.set_ylabel(u); x.grid(alpha=0.3); x.set_xlim(left=0)
        if q != "front_iou":
            x.set_ylim(bottom=0)
        cap(x, k, t, DAYS)
    h, l_ = ax.flat[1].get_legend_handles_labels()
    fig.legend(h, l_, loc="outside upper center", ncol=4, frameon=False)
    ctx.save(fig, "fig15_error_vs_time")


def times(ctx, ph):
    """cells, L-DDM, tNavigator CPU, tNavigator GPU (nan = not finished)."""
    C = ctx.cases(ph)
    T = ctx.R[ph]["tnav"]
    n = np.array([int("".join(d for d in c if d.isdigit())) ** 2 for c in C], float)
    d = np.array([(ctx.summ(ph, c) or {"time_s": {"solve": np.nan}})["time_s"]["solve"] for c in C])
    g = lambda m: np.array([T[c].get(m, {}).get("solve", np.nan) for c in C], float)  # noqa: E731
    return n, d, g("cpu"), g("gpu")


def fig17_scaling(ctx):
    """Solution time, speed-up and memory against the number of cells."""
    fig, ax = new(2, 2, 5.4)
    for k, (ph, t) in enumerate((("single", "Single phase, 24 steps"), ("two", "Oil–water, 30 steps"))):
        x = ax[0, k]
        n, d, c, g = times(ctx, ph)
        for v, col, m, ls, lab in ((c, "k", "s", "-", "tNavigator, CPU (32 cores)"), (g, C_BLUE, "^", "--", "tNavigator, GPU"), (d, C_DDM, "o", "-", "L-DDM, GPU")):
            j = np.isfinite(v)
            x.plot(n[j], v[j], color=col, marker=m, ls=ls, ms=5, label=lab)
        i = n / n[0]
        x.plot(n, 0.55 * np.nanmin(d) * i, ":", color=C_GREY, lw=1, label="Slope 1")
        x.set_xscale("log"); x.set_yscale("log"); x.grid(alpha=0.3); x.set_ylabel("Solution time (s)")
        cap(x, k, t, "Number of cells")
    ax[0, 0].legend(loc="upper left")
    x = ax[1, 0]
    for ph, m, ls, nm in (("single", "o", "--", "single phase"), ("two", "s", "-", "oil–water")):
        n, d, c, g = times(ctx, ph)
        for v, col, lab in ((g, C_BLUE, "GPU"), (c, "k", "CPU")):
            j = np.isfinite(v)
            if j.any():
                x.plot(n[j], v[j] / d[j], color=col, marker=m, ls=ls, ms=4.5, label=f"vs {lab}, {nm}")
    x.set_xscale("log"); x.set_yscale("log"); x.set_yticks([2, 5, 10, 20, 50]); x.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    x.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); x.set_ylim(1, 120)
    x.grid(alpha=0.3); x.set_ylabel("Speed-up of the L-DDM (-)"); x.legend(ncol=2, loc="upper left"); cap(x, 2, "Speed-up", "Number of cells")
    x = ax[1, 1]
    M = ctx.P.get("tnav_memory_gb") or {}
    for ph, m, ls, nm in (("single", "o", "--", "single phase"), ("two", "s", "-", "oil–water")):
        C = ctx.cases(ph)
        n = times(ctx, ph)[0]
        d = np.array([(ctx.summ(ph, c) or {}).get("gpu_mem_gb", np.nan) for c in C], float)
        g = np.array([((M.get(ph) or {}).get(c) or {}).get("gpu", np.nan) for c in C], float)
        for v, col, lab in ((g, C_BLUE, "tNavigator"), (d, C_DDM, "L-DDM")):
            j = np.isfinite(v)
            if j.any():
                x.plot(n[j], v[j], color=col, marker=m, ls=ls, ms=4.5, label=f"{lab}, {nm}")
    x.set_xscale("log"); x.set_yscale("log"); x.set_yticks([1, 2, 5, 10, 20, 50, 100]); x.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    x.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); x.set_ylim(1, 300)
    x.grid(alpha=0.3); x.set_ylabel("Peak GPU memory (GB)"); x.legend(loc="upper left"); cap(x, 3, "GPU memory", "Number of cells")
    ctx.save(fig, "fig17_scaling")


# ══ Tables ═══════════════════════════════════════════════════════════════════
def f_(v, d=2):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def pct(v, d=1):
    return "-" if v is None else f"{100 * v:.{d}f}"


def spct(v, d=2):
    return "-" if v is None else f"{100 * v:+.{d}f}".replace("-", "−")


def tab1(ctx):
    a, b = ctx.R["single"], ctx.R["two"]
    A, B = a["simulation"], b["simulation"]
    r = lambda x: f"{x[0]:g}–{x[1]:g}"  # noqa: E731
    g = lambda R, k: R["geology"]["grid"][k]  # noqa: E731
    pr = a["geology"]["variogram_prior"]
    vg = a["geology"]["variogram"]
    pm = lambda R: f"{R['geology']['perm']['K_ref']:g} exp[{R['geology']['perm']['b']:g}(φ − {R['geology']['perm']['phi_ref']:g})]"  # noqa: E731
    ph = a["geology"]["porosity"]
    rp = B["relperm"]
    return "Reservoir models and simulation settings.", [
        ["Parameter", "Single phase", "Oil–water"],
        ["Cell size (m)"] + [f"{g(R, 'dx_m'):g} × {g(R, 'dy_m'):g} × {g(R, 'dz_m'):g}" for R in (a, b)],
        ["Porosity, mean ± standard deviation (range)"] + [f"{ph['mean']:g} ± {ph['std']:g} ({ph['lo']:g}–{ph['hi']:g})"] * 2,
        ["Permeability (mD)", pm(a), pm(b)],
        ["Variogram, source models: major / minor range (cells)"] + [f"{r(pr['range_major'])} / {r(pr['range_minor'])}"] * 2,
        ["Variogram, source models: azimuth (°)"] + [f"−90 to 90"] * 2,
        ["Variogram, target models: major / minor range (cells), azimuth (°)"] + [f"{vg['range_major']:g} / {vg['range_minor']:g}, {vg['azimuth_deg']:g}".replace("-", "−")] * 2,
        ["Initial pressure (bar)", f"{A['schedule']['p_init_bar']:g}", f"{B['schedule']['p_init_bar']:g}"],
        ["Oil / water viscosity (cP)", f"{A['fluid']['mu_oil_cp']:g} / –", f"{B['fluid']['mu_oil_cp']:g} / {B['fluid']['mu_water_cp']:g}"],
        ["Rock compressibility (1/bar)", f"{A['fluid']['c_rock_1_bar']:.1e}".replace("e-05", " × 10⁻⁵"), f"{B['fluid']['c_rock_1_bar']:.1e}".replace("e-05", " × 10⁻⁵")],
        ["Connate water / residual oil saturation (-)", "–", f"{rp['swc']:g} / {rp['sor']:g}"],
        ["Corey exponents, water / oil (-)", "–", f"{rp['n_w']:g} / {rp['n_o']:g}"],
        ["End-point relative permeability, water / oil (-)", "–", f"{rp['krw_max']:g} / {rp['kro_max']:g}"],
        ["Well pattern", "Regular, producers only", "Five-spot"],
        ["Well spacing (m)"] + [f"{R['simulation']['wells']['spacing'] * g(R, 'dx_m'):g}" for R in (a, b)],
        ["Producer BHP (bar)", r(A["controls"]["bhp_bar"]), r(B["controls"]["prod"]["bhp_bar"])],
        ["Injector BHP (bar)", "–", r(B["controls"]["inj"]["bhp_bar"])],
        ["Report steps"] + [f"{R['simulation']['schedule']['n_steps']} × {R['simulation']['schedule']['dt_days']} days" for R in (a, b)]], ""


def tab2(ctx):
    rows = [["Item", "Single phase", "Oil–water"]]
    a, b = ctx.R["single"], ctx.R["two"]
    L = [R["local_cfg"] for R in (a, b)]
    D = [R["dataset"] for R in (a, b)]
    sp = []
    for R, d in zip((a, b), D):
        p, s = R.get("patches", {}).get("splits"), d["source"]
        n = [int(round(s["split"][k] * s["n_cases"])) for k in ("train", "val", "test")]
        T = R["simulation"]["schedule"]["n_steps"]
        sp.append(" / ".join(str(p[k]["n"]) for k in ("train", "val", "test")) if p else " / ".join(str(m * T * d["patches"]["per_step"]) for m in n))
    sci = lambda v: f"{float(v):.0e}".replace("e-0", " × 10⁻").translate({ord("⁻"): "⁻"})  # noqa: E731
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    sci = lambda v: f"{float(v):.0e}".split("e-0")[0] + " × 10⁻" + f"{float(v):.0e}".split("e-0")[1].translate(sup)  # noqa: E731
    cs = lambda d: "{} ({} × {})".format(d["source"]["n_cases"], d["source"]["nx"], d["source"]["ny"])  # noqa: E731
    rows += [["Source models (cells)"] + [cs(d) for d in D],
             ["Source models, training / validation / test"] + [" / ".join(str(int(round(d["source"]["split"][k] * d["source"]["n_cases"]))) for k in ("train", "val", "test")) for d in D],
             ["Patch size (cells)"] + [f"{d['patches']['size']} × {d['patches']['size']}" for d in D],
             ["Patches, training / validation / test"] + sp,
             ["Input / output channels", "8 / 1", "11 / 2"],
             ["Channel widths"] + [", ".join(map(str, c["model"]["widths"])) for c in L],
             ["Residual blocks per level"] + [str(c["model"]["blocks"]) for c in L],
             ["Parameters (million)", params(L[0], 8, 1), params(L[1], 11, 2)],
             ["Optimizer", "AdamW", "AdamW"],
             ["Initial learning rate / weight decay"] + [f"{sci(c['train']['lr'])} / {sci(c['train']['weight_decay'])}" for c in L],
             ["Learning-rate schedule"] + [f"{c['train']['warmup_epochs']}-epoch warm-up, cosine decay" for c in L],
             ["Epochs / batch size"] + [f"{c['train']['epochs']} / {c['train']['batch_size']}" for c in L],
             ["Training time (min), GPU"] + [f"{f_(R.get('train_minutes'), 1)}, {(ctx.P.get('train_gpu') or {}).get(ph, '-')}" for R, ph in ((a, "single"), (b, "two"))]]
    return "Training data, network and training settings of the local solvers.", rows, ""


def params(cfg, ci, co):
    try:
        from src.local.model import LocalSolver
        return f"{sum(p.numel() for p in LocalSolver(cfg['model'], ci, co).parameters()) / 1e6:.2f}"
    except ImportError:
        return "-"


def tab3(ctx):
    a, b = ctx.R["single"].get("test"), ctx.R["two"].get("test")
    rows = [["Metric", "Single phase, extension only", "Single phase, local solver", "Oil–water, baseline", "Oil–water, local solver"]]
    n, z = (b or {}).get("net"), (b or {}).get("baseline")
    A, Z = a or {}, (a or {}).get("baseline_ext", {})
    q = lambda d, k, m=3: f_(d.get(k), m) if d else "-"  # noqa: E731
    p = lambda d, k, m=1: pct(d.get(k), m) if d else "-"  # noqa: E731
    rate = lambda nm: f"{pct(b[nm]['median'], 2)} / {pct(b[nm]['p95'], 1)}" if b and nm in b else "-"  # noqa: E731
    rows += [["Pressure RMSE (bar)", q(Z, "rmse_bar"), q(A, "rmse_bar"), q(z, "p_rmse_bar"), q(n, "p_rmse_bar")],
             ["Largest pressure error (bar)", "-", q(A, "max_abs_bar", 1), q(z, "p_max_bar", 1), q(n, "p_max_bar", 1)],
             ["Relative L2 error of Δp, median (%)", p(Z, "rel_l2_dp_median"), p(A, "rel_l2_dp_median"), p(z, "dp_rel_l2_median"), p(n, "dp_rel_l2_median")],
             ["Mean absolute pressure error at the wells (bar)", q(Z, "well_mae_bar"), q(A, "well_mae_bar"), q(z, "p_well_mae_bar"), q(n, "p_well_mae_bar")],
             ["Saturation RMSE (-)", "–", "–", q(z, "sw_rmse", 4), q(n, "sw_rmse", 4)],
             ["Swept-area IoU (-)", "–", "–", q(z, "front_iou"), q(n, "front_iou")],
             ["Oil-rate error, median / P95 (%)", "-", f"{pct(A.get('rate_rel_median'), 2)} / {pct(A.get('rate_rel_p95'), 1)}" if a else "-", "-", rate("rate_oil")],
             ["Water-rate error, median / P95 (%)", "–", "–", "-", rate("rate_water")],
             ["Injection-rate error, median / P95 (%)", "–", "–", "-", rate("rate_injection")]]
    return "Accuracy of the local solvers on the test patches with the true boundary values.", rows, \
        "Baseline: boundary extension for the pressure and, for oil–water flow, unchanged saturation. Rates below 1 m³/day are excluded from the relative errors."


def tab4(ctx):
    C = ctx.cases("single")
    S = [ctx.summ("single", c) for c in C]
    g = lambda f: ["-" if s is None else f(s) for s in S]  # noqa: E731
    return "Accuracy of the L-DDM for the single-phase target models.", [
        ["Metric"] + [label(c) for c in C],
        ["Subdomains"] + g(lambda s: str(s["subdomains"])),
        ["Full sweeps per step"] + g(lambda s: f_(np.mean(s["sweeps"]))),
        ["Final pressure RMSE (bar)"] + g(lambda s: f_(last(s, "rmse_bar"), 3)),
        ["Final pressure bias (bar)"] + g(lambda s: f_(last(s, "bias_bar"), 3).replace("-", "−")),
        ["P99 of the absolute pressure error (bar)"] + g(lambda s: f_(last(s, "p99_abs_bar"))),
        ["Largest pressure error (bar)"] + g(lambda s: f_(last(s, "max_abs_bar"), 1)),
        ["Relative L2 error of the drawdown (%)"] + g(lambda s: pct(last(s, "rel_l2_drawdown"), 2)),
        ["Well oil-rate error, median / P95 (%)"] + g(lambda s: f"{pct(s['rates']['median'], 2)} / {pct(s['rates']['p95'], 1)}"),
        ["Largest field oil-rate error (%)"] + g(lambda s: pct(s["rates"]["field_rate_max"], 2)),
        ["Cumulative oil error (%)"] + g(lambda s: pct(s["rates"]["field_cum"], 2))], "Errors relative to tNavigator. Final: last report step."


def tab5(ctx):
    C = ctx.cases("two")
    S = [ctx.summ("two", c) for c in C]
    g = lambda f: ["-" if s is None else f(s) for s in S]  # noqa: E731
    rt = lambda k: g(lambda s: f"{pct(s['rates'][k]['median'], 1)} / {pct(s['rates'][k]['p95'], 1)}")  # noqa: E731
    cu = lambda k: g(lambda s: spct(s["rates"][k]["cumulative"]))  # noqa: E731
    return "Accuracy of the L-DDM for the oil–water target models.", [
        ["Metric"] + [label(c) for c in C],
        ["Subdomains"] + g(lambda s: str(s["subdomains"])),
        ["Full sweeps per step"] + g(lambda s: f_(np.mean(s["sweeps"]))),
        ["Final pressure RMSE (bar)"] + g(lambda s: f_(last(s, "p_rmse_bar"))),
        ["Final pressure bias (bar)"] + g(lambda s: f_(last(s, "p_bias_bar")).replace("-", "−")),
        ["Largest pressure error (bar)"] + g(lambda s: f_(last(s, "p_max_bar"), 1)),
        ["Final saturation RMSE (-)"] + g(lambda s: f_(last(s, "sw_rmse"), 4)),
        ["Final swept-area IoU (-)"] + g(lambda s: f_(last(s, "front_iou"), 3)),
        ["Oil-rate error, median / P95 (%)"] + rt("oil"), ["Water-rate error, median / P95 (%)"] + rt("water"), ["Injection-rate error, median / P95 (%)"] + rt("injection"),
        ["Cumulative oil error (%)"] + cu("oil"), ["Cumulative water error (%)"] + cu("water"), ["Cumulative injection error (%)"] + cu("injection"),
        ["Largest field water-cut error (-)"] + g(lambda s: f_(s["water_cut_max_error"], 4)),
        ["Water-balance error, L-DDM / tNavigator (%)"] + g(lambda s: f"{spct(s['water_balance']['l_ddm'])} / {spct(s['water_balance']['tnavigator'])}")], \
        "Errors relative to tNavigator. The injectors that tNavigator shuts because the cell pressure exceeds their BHP are shut at the same steps in the L-DDM."


def tab6(ctx):
    rows = [["Model", "Cells", "Wells", "tNavigator CPU (s)", "tNavigator GPU (s)", "L-DDM (s)", "Speed-up vs CPU", "Speed-up vs GPU", "GPU memory (GB), tNavigator / L-DDM"]]
    M = ctx.P.get("tnav_memory_gb") or {}
    dev = set()
    for ph, t in (("single", "Single phase"), ("two", "Oil–water")):
        n, d, c, g = times(ctx, ph)
        for k, case in enumerate(ctx.cases(ph)):
            w = ctx.R[ph]["simulation"]["wells"]
            nw = len(range(w["offset"], int(np.sqrt(n[k])), w["spacing"])) ** 2
            s = ctx.summ(ph, case) or {}
            dev.add(s.get("device", "-"))
            e = int(np.floor(np.log10(n[k])))
            rows.append([f"{t}, {int(np.sqrt(n[k]))}²", f"{n[k] / 10 ** e:.1f}\u00a0×\u00a010{str(e).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}", str(nw), f_(c[k], 0), f_(g[k], 0), f_(d[k], 1),
                         f_(c[k] / d[k], 1), f_(g[k] / d[k], 1), f"{f_(((M.get(ph) or {}).get(case) or {}).get('gpu'), 1)} / {f_(s.get('gpu_mem_gb'), 1)}"])
    return "Solution time and GPU memory.", rows, f"Time without reading and writing. L-DDM on {', '.join(sorted(dev))}; tNavigator CPU mode with 32 cores. Each run was timed once. A dash means that the value is not available."


def tab7(ctx):
    rows = [["Case and setting", "Full sweeps per step", "Final pressure RMSE (bar)", "Final saturation RMSE (-)", "Solution time (s)"]]
    seen = set()

    def add(ph, name, run):
        s = ctx.summ(ph, ctx.cases(ph)[0], run)
        two = ph == "two"
        rows.append([name] + (["-"] * 4 if s is None else [f_(np.mean(s["sweeps"])), f_(last(s, "p_rmse_bar" if two else "rmse_bar"), 2 if two else 3),
                                                            f_(last(s, "sw_rmse"), 4) if two else "–", f_(s["time_s"]["solve"], 1)]))
        if s:
            seen.add(s["device"])
    for l_, r in ctx.P["single"]["variants"]:
        add("single", f"Single phase: {l_}", r)
    for o, r in ctx.P["single"]["overlap"].items():
        add("single", f"Single phase: overlap {o} cells", r)
    for l_, r in ctx.P["two"]["coarse"]:
        add("two", f"Oil–water: {l_[0].lower() + l_[1:]}", r)
    for o, r in ctx.P["two"]["overlap"].items():
        add("two", f"Oil–water: overlap {o} cells", r)
    return f"Effect of the settings of the L-DDM ({label(ctx.cases('single')[0])} models).", rows, f"Devices: {', '.join(sorted(seen))}."


TABLES = [("1", "models", tab1), ("2", "local_accuracy", tab3), ("3", "single_accuracy", tab4), ("4", "two_accuracy", tab5), ("5", "time_memory", tab6),
          ("A.1", "training", tab2), ("B.1", "settings", tab7)]


def tables(ctx):
    T = []
    for k, name, fn in TABLES:
        try:
            t, rows, note = fn(ctx)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"  table {k} skipped: {type(e).__name__}: {e}")
            logger.debug(traceback.format_exc())
            continue
        with open(ctx.td / f"table{k.replace('.', '')}_{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(rows)
        T.append((k, t, rows, note))
        logger.info(f"  Table {k}: {name}")
    try:
        docx_tables(T, ctx.td / "paper_tables.docx")
    except ImportError:
        logger.warning("  paper_tables.docx skipped: pip install --user python-docx")


def docx_tables(T, path):
    """Three-line tables, Times New Roman, one after the other."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    D = Document()
    s = D.sections[0]
    s.page_width, s.page_height, s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(21), Cm(29.7), Cm(2), Cm(2), Cm(2), Cm(2)
    st = D.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(0)

    def rule(cell, **e):
        b = OxmlElement("w:tcBorders")
        for side in ("top", "bottom"):
            if side in e:
                x = OxmlElement(f"w:{side}")
                for a, v in (("val", "single"), ("sz", str(e[side])), ("space", "0"), ("color", "000000")):
                    x.set(qn(f"w:{a}"), v)
                b.append(x)
        cell._tc.get_or_add_tcPr().append(b)
    for k, t, rows, note in T:
        p = D.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.space_after, p.paragraph_format.keep_with_next = Pt(16), Pt(4), True
        p.add_run(f"Table {k}. ").bold = True
        p.add_run(t)
        nc, wide = len(rows[0]), max(4.2 if len(rows[0]) > 5 else 6.0, 0)
        tb = D.add_table(len(rows), nc)
        tb.autofit = False
        w = [2.9, 1.9, 1.4, 2.0, 2.0, 1.5, 1.6, 1.6, 2.1] if nc == 9 else [wide] + [(17 - wide) / (nc - 1)] * (nc - 1)
        for r, row in enumerate(rows):
            trp = tb.rows[r]._tr.get_or_add_trPr()
            trp.append(OxmlElement("w:cantSplit"))
            if r == 0:
                trp.append(OxmlElement("w:tblHeader"))
            for c, v in enumerate(row):
                x = tb.cell(r, c)
                x.width = Cm(w[c])
                q = x.paragraphs[0]
                q.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                q.paragraph_format.space_before = q.paragraph_format.space_after = Pt(1.5)
                q.paragraph_format.keep_with_next = r < len(rows) - 1 or bool(note)
                u = q.add_run("–" + v[1:] if v == "-" or v.startswith("- /") else v)
                u.font.size, u.bold = Pt(9), r == 0
                e = ({"top": 12, "bottom": 6} if r == 0 else {}) | ({"bottom": 12} if r == len(rows) - 1 else {})
                if e:
                    rule(x, **e)
        for c, v in enumerate(w):
            tb.columns[c].width = Cm(v)
        if note:
            q = D.add_paragraph()
            q.paragraph_format.space_before = Pt(3)
            q.add_run(note).font.size = Pt(8.5)
    for z in D.settings.element.iter(qn("w:zoom")):
        z.set(qn("w:percent"), "100")
    D.save(path)
    logger.info(f"  {path.name}")


FIGS = [("fig07", fig07_targets), ("fig08", fig08_patches), ("fig09", fig09_convergence), ("fig10", fig10_single_large),
        ("fig11", fig11_single_rates), ("fig12", fig12_two_sw), ("fig13", fig13_two_large), ("fig14", fig14_two_wells),
        ("fig15", fig15_error_time), ("fig16", fig16_coarse), ("fig17", fig17_scaling), ("figA4", figA4_source),
        ("figA5", figA5_controls), ("figA6", figA6_loss), ("figA7", figA7_local_error), ("figB1", figB1_single_maps),
        ("figB2", figB2_middle), ("figB3", figB3_two_p), ("figB4", figB4_two_field), ("figB5", figB5_two_cross),
        ("figB6", figB6_overlap), ("tables", tables)]


def main():
    ap = argparse.ArgumentParser(description="Paper figures, step 2 (CPU)")
    ap.add_argument("--config", default="config/paper.yaml")
    ap.add_argument("--only", nargs="+", default=None, help=f"subset of: {' '.join(k for k, _ in FIGS)}")
    a = ap.parse_args()
    ctx = Ctx(a)
    setup_logging(ctx.out / "figures.log")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    set_style(ctx.st)
    ok, bad = [], []
    for key, fn in FIGS:
        if a.only and key not in a.only:
            continue
        try:
            fn(ctx)
            ok.append(key)
        except Exception as e:  # noqa: BLE001
            plt.close("all")
            bad.append(key)
            logger.warning(f"{key} skipped: {type(e).__name__}: {e}")
            if not isinstance(e, FileNotFoundError):
                logger.warning(traceback.format_exc())
    logger.info(f"done: {len(ok)} items written to {ctx.out}; skipped: {bad or 'none'}")


if __name__ == "__main__":
    main()
