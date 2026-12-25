"""
Step 3d - animation: the trained local solver solves a whole target model (single phase).

    python -m src.ddm.animate --working_dir s1 --case TARGET_1000 --run_name unet_k
    ... --steps 3              only the first 3 report steps (quick look)
    ... --render_only          draw again from record.pkl (other --lang / --clim / --scan), no network, no GPU
    ... --lang en              English labels (chosen automatically when no Chinese font is found)
    ... --font /path/msyh.ttc  a font file, e.g. Microsoft YaHei copied from a Windows PC

What is shown
  step 1, iteration 1   every subdomain is solved once; they are revealed one group after the other
  step 1, iteration 2+  the subdomains whose ring values still change (white boxes), before and after the solve
  step 2 ... T          one frame per Schwarz iteration
The solver itself treats all active subdomains of an iteration at once in GPU batches; the
one-by-one order of the first iteration is only a way to display it.

The iteration is the one of src/ddm/solver.py (same operations, plus copies of the
intermediate fields); overlap, tol, max_iter come from ddm.yaml unless given here.

Written to runs/<wd>/ddm/<case>/<run_name>_anim/:
    ldm_solve.mp4 (needs ffmpeg), ldm_solve.gif, last_frame.png, record.pkl, animate.log
"""

from __future__ import annotations

import argparse
import logging
import pickle
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from src.ddm.solver import SchwarzSolver
from src.geology.config import GeologyConfig, load_yaml, run_config
from src.local.data import C_IN, Normaliser, load_meta, ring_mask
from src.local.model import LocalSolver
from src.simulation.eclipse import SimulationConfig
from src.simulation.wells import connection_factor, peaceman_rate
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------- solve + record
class RecordingSolver(SchwarzSolver):
    """SchwarzSolver.step that also hands every iteration to `rec(it, active, focus, U, p, ring_change)`."""

    @torch.no_grad()
    def step_rec(self, local, p_prev, bhp_map, well_map, p_init, tol, max_iter, batch, rec):
        pp = self.extend(p_prev).reshape(-1)
        bh, wl = self.extend(bhp_map).reshape(-1), self.extend(well_map).reshape(-1)
        p = pp.clone() if p_init is None else self.extend(p_init).reshape(-1).clone()
        all_ids = torch.arange(self.n, device=self.dev)
        ring_used = torch.empty(self.n, len(self.ring_idx), device=self.dev)
        U = torch.empty(self.n, self.P, self.P, device=self.dev)
        active, solves = all_ids, 0
        ch = None
        for it in range(1, max_iter + 1):
            first = it == 1
            focus = None if first else int(ch.argmax())            # the subdomain shown in detail
            acc = torch.zeros_like(p) if first else p.clone()
            for ids in active.split(batch):
                r = self._ring(p, ids)
                u = local(self._patch(self.perm, ids), self._patch(self.poro, ids), self._patch(pp, ids), r,
                          self._patch(bh, ids), self._patch(wl, ids), self._patch(self.cf, ids), ids).float()
                d = u if first else u - U[ids]
                w = self.wx[self.gx[ids]][:, :, None] * self.wy[self.gy[ids]][:, None, :]
                acc.index_add_(0, (self.origin[ids, None] + self.local_idx).reshape(-1), (w * d).reshape(-1))
                U[ids], ring_used[ids] = u, r
            solves += len(active)
            p = self.extend(self.crop(acc)).reshape(-1)
            ch = torch.cat([((self._ring(p, i) - ring_used[i]) ** 2).mean(1).sqrt() for i in all_ids.split(8192)])
            rec(it, active, focus, U, ring_used, self.crop(p), float(ch.max()))
            active = all_ids[ch > tol]
            if len(active) == 0:
                break
        return self.crop(p).clone(), {"iterations": it, "sweeps": solves / self.n}


def solve(a, root, cfg, gcfg, scfg):
    from src.ddm.run import NetLocal

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tdir = root / "targets" / a.case
    inp = np.load(tdir / "inputs.npz")
    perm, poro, I, J = inp["permx"], inp["poro"], inp["well_i"], inp["well_j"]
    bhp, op = inp["bhp"], inp["open"]
    nx, ny = perm.shape
    T = min(a.steps or 10 ** 9, int(scfg.schedule.n_steps))
    cf = connection_factor(perm[I, J], gcfg, scfg).astype(np.float32)
    cf_map = np.zeros((nx, ny), np.float32)
    cf_map[I, J] = cf
    ck = torch.load(root / "local" / a.run_name / "best.pt", map_location=dev, weights_only=False)
    if "perm_stats" not in ck:
        raise SystemExit(f"{a.run_name} was trained with the older ln k input")
    meta = load_meta(root / "patches")
    P = int(meta["P"])
    norm = Normaliser(meta, ck["cfg"], P, dev, ck["perm_stats"])
    model = LocalSolver(ck["cfg"]["model"], C_IN).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    local = NetLocal(model, norm, cfg.get("amp", "bf16") == "bf16" and dev.type == "cuda")
    S = RecordingSolver(perm, poro, cf_map, P, int(cfg["overlap"]), int(cfg["pad"]), dev)
    logger.info(f"device {dev}; {nx} x {ny} cells, {S.n} subdomains, overlap {cfg['overlap']}, tol {a.tol} bar, first guess {a.init}")

    q = max(1, round(max(nx, ny) / a.map_px))                       # stored maps: every q-th cell
    ox, oy = (S.origin // S.ey).cpu().numpy() - S.lx, (S.origin % S.ey).cpu().numpy() - S.ly
    R = {"case": a.case, "run_name": a.run_name, "n": S.n, "m": S.m, "P": P, "nx": nx, "ny": ny, "q": q, "tol": a.tol,
         "ox": ox, "oy": oy, "I": I, "J": J, "times": np.asarray(scfg.times[:T], float), "p0": float(scfg.schedule.p_init_bar), "it": []}
    f = lambda x: x.float().cpu().numpy().copy()  # noqa: E731   (copy: on the CPU .numpy() shares memory with the solver)
    ti, tj = torch.as_tensor(I, device=dev), torch.as_tensor(J, device=dev)
    pt = torch.full((nx, ny), R["p0"], device=dev)
    prev2, pw = None, []
    t0 = time.perf_counter()
    for t in range(1, T + 1):
        o = torch.as_tensor(op[:, t - 1], device=dev)
        bm, wm = torch.zeros((nx, ny), device=dev), torch.zeros((nx, ny), device=dev)
        bm[ti[o], tj[o]], wm[ti[o], tj[o]] = torch.as_tensor(bhp[:, t - 1], dtype=torch.float32, device=dev)[o], 1.0
        guess = 2.0 * pt - prev2 if (a.init == "extrap" and prev2 is not None) else None

        def rec(it, active, focus, U, ring_used, p, ch):
            e = {"t": t, "it": it, "active": active.cpu().numpy(), "ring": ch, "p": f(p[::q, ::q])}
            if t == 1 and it == 1:                                  # everything needed to reveal the first iteration
                e["U"], e["rings"] = f(U), f(ring_used)
                w = S.wx[S.gx][:, :, None] * S.wy[S.gy][:, None, :]
                e["w"] = f(w)
                e["K"] = f(S._patch(S.perm, torch.arange(S.n, device=dev)))
            else:
                k = focus if focus is not None else int(active[len(active) // 2])
                i = torch.tensor([k], device=dev)
                e.update(focus=k, u=f(U[k]), r=f(ring_used[k]), k=f(S._patch(S.perm, i)[0]))
            R["it"].append(e)

        new, info = S.step_rec(local, pt, bm, wm, guess, a.tol, int(cfg["max_iter"]), int(cfg["batch_size"]), rec)
        prev2, pt = pt, new
        pw.append(new[ti, tj].cpu().numpy())
        if t <= 3 or t % 6 == 0 or t == T:
            logger.info(f"  step {t:3d}: {info['iterations']:2d} iterations, {info['sweeps']:.2f} sweeps")
    R["FOPR"] = (peaceman_rate(np.stack(pw, 1), bhp[:, :T], cf[:, None], scfg) * op[:, :T]).sum(0)
    logger.info(f"solved and recorded in {time.perf_counter() - t0:.0f} s (with copies, not a timing of the solver)")
    rp = tdir / "reference.npz"
    if rp.exists():
        ref = np.load(rp)
        for md in ("gpu", "cpu"):
            if f"WOPR_{md}" in ref.files:
                R["FOPR_ref"] = ref[f"WOPR_{md}"][:, :T].sum(0)
                e = (1 - R["FOPR"] / R["FOPR_ref"])
                logger.info(f"field rate vs tNavigator: largest relative difference {np.abs(e).max():.2e}")
                break
    return R


# ---------------------------------------------------------------------------------- drawing
TXT = {
    "zh": dict(title="L-DDM 求解大模型：{nx}×{ny} 网格，{n} 个子区域共用一个局部求解器", step="第 {t}/{T} 步（{d:.0f} 天）", it="第 {it} 次迭代",
               solve="正在求解 {a}/{n} 个子区域", done="全部子区域收敛，进入下一步", field="全局压力场 (bar)", k="子区域渗透率 k", ring="边界压力（取自全局解）",
               out="输出：子区域压力", net="局部\n求解器", conv="本时间步的收敛过程", xit="迭代次数", yit="边界压力最大变化 (bar)", tol="容差", rate="全区产油量",
               xt="时间 (天)", yt="产油量 (10³ m³/d)", ref="tNavigator", ddm="L-DDM", time="时间", end="求解完成：{T} 个时间步，共 {N} 次迭代",
               note="第 1 次迭代：子区域逐组显示；实际计算时所有子区域在 GPU 上同时求解", paste="加权拼接回全局"),
    "en": dict(title="L-DDM on a large model: {nx}×{ny} cells, {n} subdomains, one local solver", step="step {t}/{T} ({d:.0f} days)", it="iteration {it}",
               solve="solving {a}/{n} subdomains", done="all subdomains converged, next step", field="global pressure (bar)", k="permeability k", ring="ring pressure (from global)",
               out="output: pressure", net="local\nsolver", conv="convergence of this step", xit="iteration", yit="largest ring change (bar)", tol="tolerance", rate="field oil rate",
               xt="time (days)", yt="oil rate (10³ m³/d)", ref="tNavigator", ddm="L-DDM", time="time", end="finished: {T} report steps, {N} iterations",
               note="iteration 1: subdomains revealed group by group; the GPU solves them all at once", paste="blended into the global field"),
}


def pick_font(path):
    """Font family for Chinese text, or None."""
    from matplotlib import font_manager as fm
    if path:
        fm.fontManager.addfont(path)
        return fm.FontProperties(fname=path).get_name()
    have = {f.name for f in fm.fontManager.ttflist}
    for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "Source Han Sans SC", "SimHei", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei"):
        if n in have:
            return n
    return None


class Scene:
    """One matplotlib figure whose artists are updated frame by frame."""

    def __init__(self, R, lang, font, clim, dpi):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        self.R, self.L, self.Rect, self.PC = R, TXT[lang], Rectangle, PatchCollection
        plt.rcParams.update({"font.family": [font, "DejaVu Sans"] if font else ["DejaVu Sans"], "axes.unicode_minus": False, "font.size": 11})
        nx, ny, P = R["nx"], R["ny"], R["P"]
        self.ext = (0, nx, 0, ny)
        self.lo, self.hi = clim
        fig = self.fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="white")
        W, H = 12.8, 7.2
        A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
        T = lambda x, y, s, **k: fig.text(x / W, y / H, s, **k)  # noqa: E731
        T(.35, 6.85, self.L["title"].format(nx=nx, ny=ny, n=R["n"]), fontsize=16, fontweight="bold", va="center")
        self.status = T(.35, 6.45, "", fontsize=13.5, color="#C00000", fontweight="bold", va="center")
        self.note = T(.35, .16, "", fontsize=10, color="#666666", va="center")

        # global field
        ax = self.ax = A(.35, .72, 5.45, 5.45)
        kw = dict(origin="lower", cmap="jet", vmin=self.lo, vmax=self.hi, interpolation="nearest")
        self.im = ax.imshow(np.full((2, 2), R["p0"]), extent=self.ext, **kw)
        ax.plot(R["I"] + .5, R["J"] + .5, "o", ms=1.3, color="k", mec="none")
        ax.set(xlim=(0, nx), ylim=(0, ny), xticks=[], yticks=[])
        self.boxes, self.fbox = None, ax.add_patch(Rectangle((0, 0), P, P, fill=False, ec="#FF00FF", lw=2.2, visible=False, zorder=6))
        cb = fig.colorbar(self.im, cax=A(5.88, .72, .14, 5.45))
        cb.ax.tick_params(labelsize=10)
        T(3.07, .52, self.L["field"], ha="center", va="center", fontsize=11.5)

        # one subdomain through the network
        y0, s = 4.3, 1.45
        x = (6.95, 8.6, 11.15)
        self.sub = []
        for x0, nm in zip(x, ("k", "ring", "out")):
            b = A(x0, y0, s, s)
            b.set(xticks=[], yticks=[])
            b.set_facecolor("white")
            for sp in b.spines.values():
                sp.set(color="#FF00FF", lw=1.8)
            z = np.full((P, P), np.nan)
            self.sub.append(b.imshow(z, origin="lower", cmap="jet", interpolation="nearest", vmin=0 if nm == "k" else self.lo, vmax=80 if nm == "k" else self.hi))
            T(x0 + s / 2, y0 + s + .17, self.L[nm], ha="center", va="center", fontsize=10.5)
        T(8.5, y0 + s / 2, "+", ha="center", va="center", fontsize=15)
        g = A(10.07, y0, 1.06, s)
        g.axis("off")
        g.set(xlim=(0, 1), ylim=(0, 1))
        g.annotate("", (1.0, .5), (0.0, .5), arrowprops=dict(arrowstyle="-|>", lw=2, color="k"))
        g.text(.45, .5, self.L["net"], ha="center", va="center", fontsize=8.4, fontweight="bold", linespacing=1.35, bbox=dict(boxstyle="square,pad=.45", fc="#FBE5D6", ec="k", lw=1.2))
        ar = A(6.12, y0 - .44, 6.5, .38)
        ar.axis("off")
        ar.set(xlim=(6.12, 12.62), ylim=(0, 1))
        ar.plot([11.875, 11.875, 6.75], [1, .4, .4], color="#FF00FF", lw=1.8, clip_on=False)
        ar.annotate("", (6.45, .4), (6.85, .4), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#FF00FF"))
        ar.text(9.1, .42, self.L["paste"], ha="center", va="center", fontsize=10.5, color="#C000C0", bbox=dict(fc="white", ec="none", pad=2))

        # convergence and rate
        c = self.ac = A(7.0, 1.32, 2.35, 1.95)
        self.cl, = c.plot([], [], "-o", color="#1F77B4", ms=5, lw=1.6)
        c.axhline(R["tol"], color="#C00000", ls="--", lw=1.2)
        c.set_yscale("log")
        ch = [e["ring"] for e in R["it"]]
        lo = 10 ** np.floor(np.log10(max(min(ch), 1e-3)))
        top = 10 ** np.ceil(np.log10(max(ch)))
        nit = max(e["it"] for e in R["it"])
        c.set(xlim=(.5, nit + .5), ylim=(lo, top))
        c.text(nit + .4, R["tol"] * 1.12, self.L["tol"], color="#C00000", ha="right", va="bottom", fontsize=9.5)
        c.set_xlabel(self.L["xit"], fontsize=10)
        c.set_ylabel(self.L["yit"], fontsize=10)
        c.set_title(self.L["conv"], fontsize=11)
        d = A(10.25, 1.32, 2.35, 1.95)
        tt = R["times"]
        ref = R.get("FOPR_ref")
        if ref is not None:
            d.plot(tt, ref / 1e3, "-", color="k", lw=1.6, label=self.L["ref"])
        self.rl, = d.plot([], [], "o", color="#D62728", ms=4.5, label=self.L["ddm"])
        d.set(xlim=(0, tt[-1] * 1.03), ylim=(0, 1.12 * max(R["FOPR"].max(), 0 if ref is None else ref.max()) / 1e3))
        d.legend(frameon=False, fontsize=9.5, loc="upper right")
        d.set_xlabel(self.L["xt"], fontsize=10)
        d.set_ylabel(self.L["yt"], fontsize=10)
        d.set_title(self.L["rate"], fontsize=11)
        for q in (c, d):
            q.tick_params(labelsize=9.5)
            q.grid(color="#E3E3E3", lw=.7)
            q.set_axisbelow(True)

        # time bar
        b = A(7.0, .42, 5.6, .16)
        b.set(xlim=(0, tt[-1]), ylim=(0, 1), yticks=[], xticks=[])
        self.bar = b.add_patch(Rectangle((0, 0), 0, 1, color="#C00000"))
        T(6.92, .5, self.L["time"], ha="right", va="center", fontsize=10.5)
        m = ring_mask(P)
        self.ri, self.rj = np.where(m)
        k = 4                                                       # ring drawn k cells wide, otherwise invisible
        ii, jj = np.indices((P, P))
        dd = np.stack([ii, P - 1 - ii, jj, P - 1 - jj])
        near = dd.argmin(0)
        ci = np.where(near == 0, 0, np.where(near == 1, P - 1, ii))
        cj = np.where(near == 2, 0, np.where(near == 3, P - 1, jj))
        self.rim, self.ci, self.cj = dd.min(0) < k, ci, cj

    def ring_img(self, r):
        P = self.R["P"]
        z = np.full((P, P), np.nan)
        z[self.ri, self.rj] = r
        return np.where(self.rim, z[self.ci, self.cj], np.nan)

    def draw(self, p, status, ids=(), focus=None, detail=None, conv=(), nt=0, t_now=0.0, note=""):
        R = self.R
        self.im.set_data(p.T)
        if self.boxes is not None:
            self.boxes.remove()
            self.boxes = None
        if len(ids):
            self.boxes = self.ax.add_collection(self.PC([self.Rect((R["ox"][i], R["oy"][i]), R["P"], R["P"]) for i in ids],
                                                        facecolor="none", edgecolor="white", linewidth=1.0 if len(ids) < 60 else .5, zorder=5))
        self.fbox.set_visible(focus is not None)
        if focus is not None:
            self.fbox.set_xy((R["ox"][focus], R["oy"][focus]))
        if detail is not None:
            k, r, u = detail
            self.sub[0].set_data(k.T)
            self.sub[1].set_data(self.ring_img(r).T)
            self.sub[2].set_data(np.full_like(k, np.nan) if u is None else u.T)
        self.status.set_text(status)
        self.note.set_text(note)
        self.cl.set_data(np.arange(1, len(conv) + 1), conv)
        self.rl.set_data(R["times"][:nt], R["FOPR"][:nt] / 1e3)
        self.bar.set_width(t_now)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def frames(R, sc, scan, hold):
    """Generator of (rgb image, duration in s)."""
    L, T, n, P, q = sc.L, len(R["times"]), R["n"], R["P"], R["q"]
    nx, ny = R["nx"], R["ny"]
    f = 1.0 / hold["fps"]
    p = np.full((len(range(0, nx, q)), len(range(0, ny, q))), R["p0"], np.float32)
    conv, last_t = [], 0
    for m, e in enumerate(R["it"]):
        t, it, ids = e["t"], e["it"], e["active"]
        d = R["times"][t - 1]
        d0 = R["times"][t - 2] if t > 1 else 0.0
        if t != last_t:
            conv, last_t = [], t
        S = lambda k: "　".join([L["step"].format(t=t, T=T, d=d), L["it"].format(it=it), L["solve"].format(a=k, n=n)])  # noqa: E731
        if "U" in e:                                                # reveal the first iteration group by group
            lx, ly = -R["ox"].min(), -R["oy"].min()
            ex, ey = R["ox"].max() + P + lx, R["oy"].max() + P + ly
            acc, wt = np.zeros((ex, ey), np.float32), np.zeros((ex, ey), np.float32)
            m0, m1 = R["m"]
            order = [i * m1 + j for j in range(m1 - 1, -1, -1) for i in (range(m0) if (m1 - 1 - j) % 2 == 0 else range(m0 - 1, -1, -1))]
            groups = [order[:1], order[1:2], order[2:3]] + [order[k:k + scan] for k in range(3, n, scan)]
            for g, grp in enumerate(groups):
                k = grp[0]
                det = (e["K"][k], e["rings"][k])
                cur = p0 = np.where(wt > 0, acc + (1 - np.minimum(wt, 1)) * R["p0"], R["p0"])[lx:lx + nx, ly:ly + ny][::q, ::q]
                if g < 3:                                           # the first three slowly: input, then output
                    yield sc.draw(p0, S(g + 1), grp, k, (*det, None), conv, 0, 0.0, L["note"]), hold["slow"]
                for i in grp:
                    a, b = R["ox"][i] + lx, R["oy"][i] + ly
                    acc[a:a + P, b:b + P] += e["w"][i] * e["U"][i]
                    wt[a:a + P, b:b + P] += e["w"][i]
                cur = np.where(wt > 0, acc + (1 - np.minimum(wt, 1)) * R["p0"], R["p0"])[lx:lx + nx, ly:ly + ny][::q, ::q]
                done = min(n, sum(len(x) for x in groups[:g + 1]))
                yield sc.draw(cur, S(done), grp, k, (*det, e["U"][k]), conv, 0, 0.0, L["note"]), hold["slow"] if g < 3 else f
            p = e["p"]
            conv.append(e["ring"])
            yield sc.draw(p, S(n), (), None, None, conv, 0, 0.0), hold["slow"]
            continue
        if t == 1:                                                  # before the solve: which subdomains, which ring values
            yield sc.draw(p, S(len(ids)), ids, e["focus"], (e["k"], e["r"], None), conv, 0, 0.0), hold["mid"]
        p = e["p"]
        conv.append(e["ring"])
        last = m + 1 == len(R["it"]) or R["it"][m + 1]["t"] != t
        yield sc.draw(p, S(len(ids)), ids if len(ids) < n else (), e["focus"], (e["k"], e["r"], e["u"]), conv, t if last else t - 1,
                      d if last else d0), hold["mid"] if t == 1 else f
        if last and t == 1:
            yield sc.draw(p, "　".join([L["step"].format(t=t, T=T, d=d), L["done"]]), (), None, None, conv, t, d), hold["slow"]
    yield sc.draw(p, L["end"].format(T=T, N=len(R["it"])), (), None, None, conv, T, R["times"][-1]), hold["end"]


# ---------------------------------------------------------------------------------- writing
def write(out, it, fps, gif_width):
    """Frames -> mp4 (constant rate, frames repeated) and gif (own duration per frame)."""
    from PIL import Image
    ff = shutil.which("ffmpeg")
    if ff is None:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            logger.warning("no ffmpeg: only the gif is written (pip install imageio-ffmpeg for the mp4)")
    proc, gif, dur, n, last = None, [], [], 0, None
    for img, s in it:
        if ff and proc is None:
            h, w = img.shape[:2]
            proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                                     "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart",
                                     str(out / "ldm_solve.mp4")], stdin=subprocess.PIPE)
        if proc:
            for _ in range(max(1, round(s * fps))):
                proc.stdin.write(img.tobytes())
        im = Image.fromarray(img)
        if gif_width and gif_width < im.width:
            im = im.resize((gif_width, round(im.height * gif_width / im.width)), Image.LANCZOS)
        gif.append(im)
        dur.append(max(20, int(round(100 * s)) * 10))
        last, n = img, n + 1
        if n % 50 == 0:
            logger.info(f"  {n} frames drawn")
    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            logger.warning("ffmpeg failed, use the gif")
    pick = [gif[i] for i in np.linspace(0, len(gif) - 1, 8).astype(int)]     # one palette for all frames: no flicker
    sheet = Image.new("RGB", (gif[0].width, gif[0].height * len(pick)))
    for i, im in enumerate(pick):
        sheet.paste(im, (0, i * im.height))
    pal = sheet.quantize(255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    G = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in gif]
    G[0].save(out / "ldm_solve.gif", save_all=True, append_images=G[1:], duration=dur, loop=0, optimize=False)
    Image.fromarray(last).save(out / "last_frame.png")
    for nm in ("ldm_solve.mp4", "ldm_solve.gif"):
        if (out / nm).exists():
            logger.info(f"{nm}: {(out / nm).stat().st_size / 1e6:.1f} MB")
    logger.info(f"{n} frames, {sum(dur) / 1000:.0f} s, written to {out}")


def main():
    p = argparse.ArgumentParser(description="animation of the L-DDM solving a target case")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--run_name", required=True, help="local solver, runs/<wd>/local/<run_name>")
    p.add_argument("--config_dir", default="config")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--tol", type=float, default=0.1)
    p.add_argument("--init", choices=["prev", "extrap"], default="extrap")
    p.add_argument("--render_only", action="store_true")
    p.add_argument("--lang", choices=["zh", "en"], default=None)
    p.add_argument("--font", default=None)
    p.add_argument("--clim", type=float, nargs=2, default=None, help="pressure colour scale in bar")
    p.add_argument("--scan", type=int, default=6, help="subdomains revealed per frame in the first iteration")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--dpi", type=int, default=100, help="100 -> 1280 x 720, 150 -> 1920 x 1080")
    p.add_argument("--gif_width", type=int, default=960)
    p.add_argument("--map_px", type=int, default=1000)
    a = p.parse_args()

    wd = a.working_dir
    root = Path("runs") / wd
    out = root / "ddm" / a.case / f"{a.run_name}_anim"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "animate.log")
    log_section(logger, f"L-DDM animation: {a.case}, local solver {a.run_name}")
    if a.render_only:
        R = pickle.loads((out / "record.pkl").read_bytes())
    else:
        cfg = load_yaml(wd, "ddm.yaml", a.config_dir)
        gcfg = GeologyConfig(run_config(wd, "geology.yaml", a.config_dir), f"runs/{wd}")
        scfg = SimulationConfig(run_config(wd, "simulation.yaml", a.config_dir))
        R = solve(a, gcfg.working_dir, cfg, gcfg, scfg)
        (out / "record.pkl").write_bytes(pickle.dumps(R, protocol=4))
    font = pick_font(a.font)
    lang = a.lang or ("zh" if font else "en")
    if lang == "zh" and font is None:
        logger.warning("no Chinese font on this machine: use --font /path/msyh.ttc or --lang en")
    clim = a.clim or (np.floor(np.percentile(R["it"][-1]["p"], .5) / 10) * 10, R["p0"])
    logger.info(f"language {lang}, font {font}, colour scale {clim[0]:.0f} - {clim[1]:.0f} bar")
    sc = Scene(R, lang, font, clim, a.dpi)
    hold = {"fps": a.fps, "slow": 1.0, "mid": .6, "end": 3.0}
    write(out, frames(R, sc, a.scan, hold), a.fps, a.gif_width)


if __name__ == "__main__":
    main()
