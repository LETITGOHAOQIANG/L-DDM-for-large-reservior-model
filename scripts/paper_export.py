#!/usr/bin/env python
"""
Paper figures, step 1 of 2: collect everything the figures need in small files.

    python scripts/paper_export.py [--parts collect fields local conv] [--device cuda]

Settings: config/paper.yaml. Written to runs/paper/data/:
    runs.json                   collect   summaries of all L-DDM runs, tNavigator times, test metrics, training time
    history_<ph>.csv            collect   training history of the local solvers
    source_<ph>.npz             collect   porosity, wells and controls of a few source cases
    model_<ph>_<case>.npz       collect   permeability (subsampled + enlarged window) and wells of the target cases
    wells_<ph>_<case>.npz       fields    well rates, tNavigator and L-DDM
    maps_<ph>_<case>.npz        fields    p (and Sw), tNavigator and L-DDM: whole model subsampled + enlarged window
    local_<ph>.npz              local     test patches: errors per step, cross-plot points, example patches   (network)
    conv_<ph>.npz               conv      error and ring change after every Schwarz iteration, all subdomains
                                          solved in every iteration                                           (network)
ph = single | two. collect and fields need no GPU. A file whose inputs are missing is skipped with a warning.
Then (CPU is enough): python scripts/paper_figures.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.geology.config import GeologyConfig, load_yaml, run_config  # noqa: E402
from src.utils.logging_utils import log_section, setup_logging  # noqa: E402

logger = logging.getLogger("paper_export")
PH = ("single", "two")


class Npz:
    """np.load of an uncompressed .npz whose arrays are memory-mapped: one map of a 6000^2 case is read without the
    other 30 (compressed files fall back to np.load)."""

    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as z:
            self.info = {i.filename[:-4]: i for i in z.infolist()}
        self.files = list(self.info)

    def __contains__(self, k):
        return k in self.info

    def __getitem__(self, k):
        i = self.info[k]
        if i.compress_type != zipfile.ZIP_STORED:
            return np.load(self.path)[k]
        with open(self.path, "rb") as f:
            f.seek(i.header_offset + 26)
            a, b = struct.unpack("<HH", f.read(4))
            f.seek(i.header_offset + 30 + a + b)
            v = np.lib.format.read_magic(f)
            shape, fort, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            off = f.tell()
        if dt.hasobject or not np.prod(shape):
            return np.load(self.path)[k]
        return np.memmap(self.path, dtype=dt, mode="r", offset=off, shape=shape, order="F" if fort else "C")


class Study:
    """Paths and configuration of one study (single | two)."""

    def __init__(self, P, ph):
        self.ph, self.c = ph, P[ph]
        self.wd = self.c["working_dir"]
        self.root = Path("runs") / self.wd
        cd = self.c["config_dir"]
        from src.simulation.eclipse import SimulationConfig
        from src.twophase.model import TwoPhaseConfig
        self.gcfg = GeologyConfig(run_config(self.wd, "geology.yaml", cd), str(self.root))
        self.scfg = (TwoPhaseConfig if ph == "two" else SimulationConfig)(run_config(self.wd, "simulation.yaml", cd))
        self.data = load_yaml(self.wd, "dataset.yaml", cd)
        self.fields = ("PRESSURE", "SWAT") if ph == "two" else ("PRESSURE",)
        self.rates = ("WOPR", "WWPR", "WWIR") if ph == "two" else ("WOPR",)

    def target(self, case):
        return self.root / "targets" / case

    def ddm(self, case, run):
        return self.root / "ddm" / case / run


def guarded(name, fn, *a):
    try:
        fn(*a)
    except (FileNotFoundError, KeyError) as e:
        logger.warning(f"  {name} skipped: {type(e).__name__}: {e}")


def window(P, n):
    z = min(int(P["zoom_cells"]), n)
    o = P.get("zoom_origin") or [(n - z) // 2] * 2
    return min(int(o[0]), n - z), min(int(o[1]), n - z), z


def stride(n, px=1000):
    return max(1, int(np.ceil(n / px)))


# ── collect: logs, histories, geology ────────────────────────────────────────
def minutes(log):
    """Training time printed by the last epoch line."""
    if not log.exists():
        return None
    m = re.findall(r"\[(\d+\.?\d*) min\]", log.read_text(errors="replace"))
    return float(m[-1]) if m else None


def collect(P, S, out):
    from src.ddm.run import tnav_times
    R = {}
    for ph, st in S.items():
        c, r = st.c, {"runs": {}, "tnav": {}}
        first = c["cases"][0]
        want = [(k, c["run"]) for k in c["cases"]] + [(first, c["one_step"])] + [(first, d) for d in c["overlap"].values()] + \
               [(first, v[1]) for v in c.get("variants", []) + c.get("coarse", [])]
        for case, run in dict.fromkeys(want):
            f = st.ddm(case, run) / "summary.json"
            if f.exists():
                r["runs"][f"{case}/{run}"] = json.loads(f.read_text())
            else:
                logger.warning(f"  no run {f.parent}")
        for case in c["cases"]:
            r["tnav"][case] = {}
            for m in ("cpu", "gpu"):
                t = tnav_times(st.target(case) / m / "tnav.log")
                done = (st.target(case) / m / "DONE").exists()
                if "solve" in t and done:
                    r["tnav"][case][m] = t
                else:
                    v = ((P["tnav_solve_s"].get(ph) or {}).get(case) or {}).get(m)
                    if v is not None:
                        r["tnav"][case][m] = {"solve": v, "source": "config/paper.yaml"}
                logger.info(f"  tNavigator {case} {m}: {r['tnav'][case].get(m, 'not finished')}")
        ld = st.root / "local" / c["local"]
        for k, f in (("test", ld / "test_metrics.json"), ("patches", st.root / "patches" / "meta.json")):
            if f.exists():
                r[k] = json.loads(f.read_text())
        r["train_minutes"] = minutes(ld / "train.log")
        for k, nm in (("local_cfg", "local.yaml"),):
            u = ld / "config_used.yaml"
            r[k] = yaml.safe_load(u.read_text()) if u.exists() else load_yaml(st.wd, nm, c["config_dir"])
        r["dataset"], r["simulation"], r["geology"] = st.data, st.scfg.raw, st.gcfg.raw
        if (ld / "history.csv").exists():
            shutil.copy(ld / "history.csv", out / f"history_{ph}.csv")
        else:
            logger.warning(f"  no {ld / 'history.csv'}")
        R[ph] = r
        guarded(f"source_{ph}", source, P, st, out)
        for case in c["cases"]:
            guarded(f"model_{ph}_{case}", model, P, st, case, out)
    (out / "runs.json").write_text(json.dumps(R, indent=1))
    logger.info(f"written {out / 'runs.json'}")


def source(P, st, out):
    z = np.load(st.root / "source" / "inputs.npz")
    n = int(P["n_source_examples"])
    tr = [int(k) for k in z["train"] if not z["base"][k]][:n]
    d = {k: z[k] for k in ("well_i", "well_j", "wells")}
    if "inj" in z.files:
        d["inj"] = z["inj"]
    np.savez_compressed(out / f"source_{st.ph}.npz", poro=z["poro"][tr], bhp=z["bhp"][tr], open=z["open"][tr],
                        names=z["names"][tr], time=st.scfg.times, dt=float(st.scfg.schedule.dt_days), **d)
    logger.info(f"  source_{st.ph}: cases {[str(x) for x in z['names'][tr]]}")


def model(P, st, case, out):
    z = Npz(st.target(case) / "inputs.npz")
    k, s = z["permx"], stride(z["permx"].shape[0])
    i0, j0, w = window(P, k.shape[0])
    d = {q: np.asarray(z[q]) for q in ("well_i", "well_j", "wells")}
    if "inj" in z:
        d["inj"] = np.asarray(z["inj"])
    np.savez_compressed(out / f"model_{st.ph}_{case}.npz", perm=np.asarray(k[::s, ::s]), perm_zoom=np.asarray(k[i0:i0 + w, j0:j0 + w]),
                        n=k.shape[0], stride=s, window=(i0, j0, w), **d)
    logger.info(f"  model_{st.ph}_{case}")


# ── fields: maps and well rates of the target cases ──────────────────────────
def fields(P, S, out):
    for ph, st in S.items():
        for k, case in enumerate(st.c["cases"]):
            log_section(logger, f"Fields: {ph}, {case}")
            guarded(f"wells_{ph}_{case}", wells, P, st, case, out)
            guarded(f"maps_{ph}_{case}", maps, P, st, case, out, k == 0)


def pair(st, case):
    ref, res = Npz(st.target(case) / "reference.npz"), Npz(st.ddm(case, st.c["run"]) / "result.npz")
    mode = "gpu" if "PRESSURE_gpu" in ref else "cpu"
    return ref, res, mode


def wells(P, st, case, out):
    ref, res, mode = pair(st, case)
    inp = Npz(st.target(case) / "inputs.npz")
    d = {f"ref_{k}": np.asarray(ref[f"{k}_{mode}"], np.float32) for k in st.rates} | {f"ddm_{k}": np.asarray(res[k], np.float32) for k in st.rates}
    d |= {k: np.asarray(inp[k]) for k in ("well_i", "well_j", "wells", "open", "bhp")}
    if "inj" in inp:
        d["inj"] = np.asarray(inp["inj"])
    np.savez_compressed(out / f"wells_{st.ph}_{case}.npz", time=np.asarray(res["time"]), mode=mode, **d)
    logger.info(f"  wells_{st.ph}_{case}: {d['ref_WOPR'].shape[0]} wells")


def maps(P, st, case, out, first):
    ref, res, mode = pair(st, case)
    rs = [int(s) for s in ref["p_steps"]]
    ds = [int(s) for s in res["p_steps"]] if "p_steps" in res else list(range(1, res["PRESSURE"].shape[0] + 1))
    both = sorted(set(rs) & set(ds) - {0})
    pick = [min(both, key=lambda b: abs(b - s)) for s in (st.c["map_steps"] if first else [both[-1]])]
    n = res["PRESSURE"].shape[1]
    s, (i0, j0, w) = stride(n), window(P, n)
    lim = (float(st.scfg.relperm.swc), 1 - float(st.scfg.relperm.sor)) if st.ph == "two" else None
    d = {}
    for q in st.fields:
        A = {"ref": (ref[f"{q}_{mode}"], rs), "ddm": (res[q], ds)}
        for k, (F, ix) in A.items():
            f = lambda x: np.round(np.clip(x, *lim) if q == "SWAT" else x, 4 if q == "SWAT" else 3).astype(np.float32)  # noqa: E731, B023
            G = [np.asarray(F[ix.index(t)]) for t in pick]
            d[f"{k}_{q}"] = np.stack([f(g[::s, ::s]) for g in G])
            d[f"{k}_{q}_zoom"] = f(G[-1][i0:i0 + w, j0:j0 + w])
    inp = Npz(st.target(case) / "inputs.npz")
    d |= {k: np.asarray(inp[k]) for k in ("well_i", "well_j")}
    if "inj" in inp:
        d["inj"] = np.asarray(inp["inj"])
    np.savez_compressed(out / f"maps_{st.ph}_{case}.npz", steps=pick, time=np.asarray(st.scfg.times)[np.array(pick) - 1], n=n, stride=s,
                        window=(i0, j0, w), **d)
    logger.info(f"  maps_{st.ph}_{case}: steps {pick}, every {s}. cell")


# ── local: test patches ──────────────────────────────────────────────────────
def load_net(st, dev):
    """(local solver for the Schwarz iteration, normaliser, network, amp) of one study."""
    import torch
    p = st.root / "local" / st.c["local"] / "best.pt"
    amp = dev.type == "cuda"
    if st.ph == "two":
        from src.twophase.evaluate import load_solver
        net, norm, _ = load_solver(p, dev)

        def local(perm, poro, pp, sp, pr, sr, b, pm, im, c):
            x, ext = norm.features(perm, poro, pp, sp, pr, sr, b, pm, im, c)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                o = net(x, ext, norm.ring)
            return torch.stack(norm.physical(o, pp, sp), 1)
        return local, norm, net, amp
    from src.ddm.run import NetLocal
    from src.local.data import C_IN, Normaliser, load_meta
    from src.local.model import LocalSolver
    ck = torch.load(p, map_location=dev, weights_only=False)
    meta = load_meta(st.root / "patches")
    norm = Normaliser(meta, ck["cfg"], int(meta["P"]), dev, ck["perm_stats"])
    net = LocalSolver(ck["cfg"]["model"], C_IN).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    return NetLocal(net, norm, amp), norm, net, amp


def local(P, S, out, dev):
    for ph, st in S.items():
        log_section(logger, f"Local solver, test patches: {ph}")
        guarded(f"local_{ph}", local_one, P, st, out, dev)


def local_one(P, st, out, dev):
    root = st.root / "patches"
    if not (root / "test_fields.npy").exists():
        raise FileNotFoundError(root / "test_fields.npy")
    _, norm, net, amp = load_net(st, dev)
    if st.ph == "two":
        from src.twophase.data import PatchSet2P
        from src.twophase.evaluate import predict
        from src.twophase.model import well_rates
        te = PatchSet2P(root, "test", dev)
        ph, sh = predict(net, te, norm, amp)
        X = te.X.cpu().numpy()
        F = {"P": (X[:, 2], X[:, 3], ph), "S": (X[:, 4], X[:, 5], sh)}
        well, inj = X[:, 7] + X[:, 8] > 0, X[:, 8] > 0
        cb, cc = 6, 9
    else:
        from src.local.data import PatchSet
        from src.local.evaluate import predict
        from src.simulation.wells import peaceman_rate
        te = PatchSet(root, "test", dev)
        ph = predict(net, te, norm, 128, amp)
        X = te.X.cpu().numpy()
        F = {"P": (X[:, 2], X[:, 3], ph)}
        well, inj = X[:, 5] > 0, np.zeros(X[:, 5].shape, bool)
        cb, cc = 4, 6
    inn = norm.interior.cpu().numpy() > 0
    step = te.index["step"]
    us = np.unique(step)
    rng = np.random.default_rng(0)
    d = {"step": us, "time": np.asarray(st.scfg.times)[us - 1]}
    want = P["patch_step"][st.ph]
    t0 = int(us[np.argmin(np.abs(us - want))])
    e = {q: np.sqrt(((h - t)[:, inn].astype(float) ** 2).mean(1)) for q, (_, t, h) in F.items()}
    c = np.where(step == t0)[0]
    key = e["S" if st.ph == "two" else "P"][c]
    k = int(c[np.argsort(key)[int(round(float(P["patch_quantile"]) * (len(c) - 1)))]])
    for q, (_, t, h) in F.items():
        d[f"rmse_{q}"] = np.array([np.sqrt((e[q][step == s] ** 2).mean()) for s in us])
        for p_ in (10, 90):
            d[f"p{p_}_{q}"] = np.array([np.percentile(e[q][step == s], p_) for s in us])
        a, b = t[:, inn].ravel(), h[:, inn].ravel()
        d[f"r2_{q}"] = 1 - ((b - a).astype(float) ** 2).sum() / ((a - a.mean(dtype=float)).astype(float) ** 2).sum()
        i = rng.choice(len(a), min(int(P["n_cross"]), len(a)), replace=False)
        d[f"pts_{q}"] = np.stack([a[i], b[i]]).astype(np.float32)
        d[f"ex_{q}"] = np.stack([t[k], h[k]]).astype(np.float32)
    n, i, j = np.where(well & inn[None])
    bhp, cf, iw = X[n, cb, i, j].astype(float), X[n, cc, i, j].astype(float), inj[n, i, j]
    if st.ph == "two":
        A, B = (well_rates(F["P"][w][n, i, j].astype(float), F["S"][w][n, i, j].astype(float), bhp, True, cf, iw, st.scfg) for w in (1, 2))
        for nm, a, b in zip(("WOPR", "WWPR", "WWIR"), A, B):
            m = iw if nm == "WWIR" else ~iw
            d[f"rate_{nm}"] = np.stack([a[m], b[m]]).astype(np.float32)
    else:
        d["rate_WOPR"] = np.stack([peaceman_rate(F["P"][w][n, i, j], bhp, cf, st.scfg) for w in (1, 2)]).astype(np.float32)
    pi, ii = np.where(well[k] & ~inj[k]), np.where(inj[k])
    np.savez_compressed(out / f"local_{st.ph}.npz", ex_step=t0, ex_case=te.index["case"][k], ex_id=k, ex_prod=np.stack(pi), ex_inj=np.stack(ii),
                        ex_perm=X[k, 0], n_test=te.n, **d)
    logger.info(f"  local_{st.ph}: {te.n} test patches; example: patch {k}, step {t0}; " +
                ", ".join(f"{q} RMSE {np.sqrt((e[q] ** 2).mean()):.4f}, R2 {float(d[f'r2_{q}']):.5f}" for q in F))


# ── conv: Schwarz convergence ────────────────────────────────────────────────
def conv(P, S, out, dev):
    for ph, st in S.items():
        log_section(logger, f"Schwarz convergence: {ph}, {st.c['cases'][0]}")
        guarded(f"conv_{ph}", conv_one, P, st, out, dev)


def conv_one(P, st, out, dev, nit=20):
    """Step t is started from tNavigator's fields at t-1 (and t-2 for the first guess); every subdomain is solved in every
    iteration. Error: distance of the global field from tNavigator's after each iteration."""
    import torch
    case, two = st.c["cases"][0], st.ph == "two"
    ref, inp = Npz(st.target(case) / "reference.npz"), Npz(st.target(case) / "inputs.npz")
    mode = "gpu" if "PRESSURE_gpu" in ref else "cpu"
    ix = {int(s): k for k, s in enumerate(ref["p_steps"])}
    fn, norm, _, _ = load_net(st, dev)
    sf = st.ddm(case, st.c["run"]) / "summary.json"
    dc = json.loads(sf.read_text())["config"] if sf.exists() else load_yaml(st.wd, "ddm.yaml", st.c["config_dir"])
    from src.simulation.wells import connection_factor
    I, J = np.asarray(inp["well_i"]), np.asarray(inp["well_j"])
    perm, poro = np.array(inp["permx"]), np.array(inp["poro"])
    cf = np.zeros(perm.shape, np.float32)
    cf[I, J] = connection_factor(perm[I, J], st.gcfg, st.scfg)
    f = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=dev)  # noqa: E731
    lo, hi = (float(st.scfg.relperm.swc), 1 - float(st.scfg.relperm.sor)) if two else (0, 1)
    Pr = lambda t: f(ref[f"PRESSURE_{mode}"][ix[t]])  # noqa: E731
    Sr = lambda t: f(np.clip(ref[f"SWAT_{mode}"][ix[t]], lo, hi))  # noqa: E731
    args = (perm, poro, cf, norm.P, int(dc["overlap"]), int(dc["pad"]), dev)
    if two:
        from src.twophase.coarse import CoarseCorrection
        from src.twophase.model import kr_table
        from src.twophase.schwarz import Schwarz2P
        S_, g, fl = Schwarz2P(*args), st.gcfg.grid, st.scfg.fluid
        CC = CoarseCorrection(perm, cf, (g.dx_m, g.dy_m, g.dz_m), kr_table(st.scfg), (fl.mu_water_cp, fl.mu_oil_cp), int(dc["coarse_spacing"]), dev)
        inj = np.asarray(inp["inj"])
    else:
        from src.ddm.solver import SchwarzSolver
        S_ = SchwarzSolver(*args)
    steps = [t for t in st.c["conv_steps"] if t in ix and t - 1 in ix and t - 2 in ix]
    if not steps:
        raise KeyError("conv_steps, the two steps before them are needed in reference.npz")
    res = {}
    for t in steps:
        op = np.asarray(inp["open"][:, t - 1]).copy()
        bhp = np.asarray(inp["bhp"][:, t - 1])
        if two:
            op &= ~inj | (np.asarray(ref[f"WWIR_{mode}"][:, t - 1]) > 0)
        put = lambda sel, v: f(_put(perm.shape, I[sel], J[sel], v))  # noqa: E731
        b = put(op, bhp[op])
        p0, p1 = Pr(t - 1), Pr(t)
        guess = 2 * p0 - Pr(t - 2) if dc["init"] == "extrap" else p0
        for tag in (("coarse", "plain") if two else ("plain",)):
            ep, es, ch = [float((guess - p1).pow(2).mean().sqrt())], [], None
            if two:
                S_.coarse = CC if tag == "coarse" else None
                es = [float((Sr(t - 1) - Sr(t)).pow(2).mean().sqrt())]
            G = _iterates(S_, nit)
            if two:
                _, _, info = S_.step(fn, p0, Sr(t - 1), b, put(op & ~inj, 1.0), put(op & inj, 1.0), guess, 0.0, 0.0, nit, 256)
            else:
                _, info = S_.step(fn, p0, b, put(op, 1.0), guess, 0.0, nit, 256)
            _restore(S_)
            for x in G:
                ep.append(float((x[0].to(dev) - p1).pow(2).mean().sqrt()))
                if two:
                    es.append(float((x[1].to(dev) - Sr(t)).pow(2).mean().sqrt()))
            ch = np.array(info["ring_change"])
            res |= {f"p_{tag}_{t}": np.array(ep), f"ring_{tag}_{t}": ch}
            if two:
                res[f"s_{tag}_{t}"] = np.array(es)
            logger.info(f"  step {t}, {tag}: p RMSE {ep[0]:.3f} -> {ep[1]:.3f} -> {ep[-1]:.3f} bar in {len(ep) - 1} iterations")
    np.savez_compressed(out / f"conv_{st.ph}.npz", steps=steps, time=np.asarray(st.scfg.times)[np.array(steps) - 1], tol=float(dc["tol_bar"]), **res)


def _put(shape, i, j, v):
    m = np.zeros(shape, np.float32)
    m[i, j] = v
    return m


def _iterates(S_, nit):
    """Record the global field after every iteration: the solver calls extend() on the assembled fields once per iteration."""
    G, base, state = [], type(S_).extend, {"buf": [], "on": False}
    two = hasattr(S_, "coarse")
    crop0 = type(S_).crop

    def crop(F):
        state["on"] = True                      # extend() directly after crop() is the end of an iteration
        return crop0(S_, F)

    def extend(F):
        if state["on"] and F.shape == (S_.nx, S_.ny):
            state["buf"].append(F.detach().cpu().clone())
            if len(state["buf"]) == (2 if two else 1):
                G.append(tuple(state["buf"]))
                state["buf"], state["on"] = [], False
        return base(S_, F)
    S_.crop, S_.extend = crop, extend
    return G


def _restore(S_):
    del S_.crop, S_.extend


def main():
    ap = argparse.ArgumentParser(description="Paper figures, step 1: data")
    ap.add_argument("--config", default="config/paper.yaml")
    ap.add_argument("--parts", nargs="+", default=["collect", "fields", "local", "conv"], choices=["collect", "fields", "local", "conv"])
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"])
    a = ap.parse_args()
    P = yaml.safe_load(open(a.config, encoding="utf-8"))
    out = Path(P["out"]) / "data"
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out.parent / "export.log")
    S = {ph: Study(P, ph) for ph in PH}
    logger.info(f"parts {a.parts}")
    if "collect" in a.parts:
        log_section(logger, "Collect: summaries, histories, geology")
        collect(P, S, out)
    if "fields" in a.parts:
        fields(P, S, out)
    if {"local", "conv"} & set(a.parts):
        import torch
        dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info(f"device {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}")
        if "local" in a.parts:
            local(P, S, out, dev)
        if "conv" in a.parts:
            conv(P, S, out, dev)
    logger.info("next: python scripts/paper_figures.py")


if __name__ == "__main__":
    main()
