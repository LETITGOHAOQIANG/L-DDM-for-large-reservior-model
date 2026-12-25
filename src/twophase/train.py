"""
Train the two-phase local solver on the patches.

    python -m src.twophase.train --working_dir w1 [--run_name unet2p] [--epochs N] [--max_n N]

Written to runs/<wd>/local/<run_name>/: best.pt (lowest validation loss), final.pt, config_used.yaml, history.csv,
train.log, figures/loss_curves. All patches stay on the GPU (train ~3.7 GB).
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import time

import torch
import torch.nn.functional as F
import yaml

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.local.data import load_meta
from src.local.model import n_params
from src.twophase import plots
from src.twophase.data import Normaliser2P, PatchSet2P, make_inputs
from src.twophase.model import TwoPhaseConfig
from src.twophase.net import TwoPhaseSolver
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


def loss_terms(pred, y, well, interior, c):
    """Total loss and its parts (floats of the parts are only for the log)."""
    e, w = pred - y, well * interior
    m = interior.sum() * len(y)
    nw = w.sum().clamp_min(1.0)
    p, s = (e[:, 0] ** 2 * interior).sum() / m, (e[:, 1] ** 2 * interior).sum() / m
    l1 = (e[:, 1].abs() * interior).sum() / m
    wp, ws = (e[:, 0] ** 2 * w).sum() / nw, (e[:, 1] ** 2 * w).sum() / nw
    low = (F.avg_pool2d((e[:, :1] * interior).float(), int(c.get("low_block", 8))) ** 2).mean()
    a = float(c["w_sw"])
    return float(c.get("w_low", 0.0)) * low + p + a * (s + float(c["w_l1"]) * l1) + float(c["w_well"]) * (wp + a * ws), {"p": p, "sw": s, "sw_l1": l1, "well_p": wp, "well_sw": ws, "p_low": low}


@torch.no_grad()
def validate(model, data, norm, cfg, bs, amp):
    model.eval()
    tot, n = {}, 0
    for i in range(0, data.n, bs):
        r = data.batch(torch.arange(i, min(i + bs, data.n), device=data.X.device))
        x, ext, y, well = make_inputs(norm, r)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pred = model(x, ext, norm.ring)
        L, parts = loss_terms(pred, y, well, norm.interior, cfg["loss"])
        p, s = norm.physical(pred, r["p_prev"], r["sw_prev"])
        k = norm.interior.sum() * len(y)
        v = {"loss": L, **parts, "p_mse": ((p - r["p_next"]) ** 2 * norm.interior).sum() / k, "sw_mse": ((s - r["sw_next"]) ** 2 * norm.interior).sum() / k}
        for q in v:
            tot[q] = tot.get(q, 0.0) + float(v[q]) * len(y)
        n += len(y)
    model.train()
    v = {q: t / n for q, t in tot.items()}
    v["rmse_bar"], v["rmse_sw"] = v.pop("p_mse") ** 0.5, v.pop("sw_mse") ** 0.5
    return v


def main():
    ap = argparse.ArgumentParser(description="Train the two-phase local solver")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--config_dir", default="config_2p")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max_n", type=int, default=None, help="only the first N training patches (tests)")
    ap.add_argument("--widths", type=int, nargs="+", default=None)
    a = ap.parse_args()
    cfg = load_yaml(a.working_dir, "local.yaml", a.config_dir)
    scfg = TwoPhaseConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), f"runs/{a.working_dir}")
    name = a.run_name or cfg["run_name"]
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.widths:
        cfg["model"]["widths"] = a.widths
    out, root = gcfg.working_dir / "local" / name, gcfg.working_dir / "patches"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "train.log")
    log_section(logger, f"Two-phase local solver: train {name}")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    dev = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    meta = load_meta(root)
    tr, va = PatchSet2P(root, "train", dev, a.max_n), PatchSet2P(root, "val", dev, None if a.max_n is None else max(a.max_n // 8, 8))
    sw_range = (float(scfg.relperm.swc), 1.0 - float(scfg.relperm.sor))
    if float(tr.X[:, 4:6].min()) < sw_range[0] - 1e-4:
        raise SystemExit("the patches contain Sw below swc: run make_patches again with this version of the package")
    norm = Normaliser2P(meta["stats"], cfg, int(meta["P"]), dev, sw_range)
    model = TwoPhaseSolver(cfg["model"]).to(dev)
    t = cfg["train"]
    E, bs = int(t["epochs"]), int(t["batch_size"])
    amp = t.get("amp", "bf16") == "bf16" and dev.type == "cuda"
    logger.info(f"device {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}; train {tr.n}, val {va.n} patches; dp_std {norm.dp_std:.3f} bar, "
                f"dSw_std {norm.ds_std:.4f}; widths {cfg['model']['widths']}, {n_params(model) / 1e6:.2f} M parameters; loss {cfg['loss']}")
    opt = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    ns = math.ceil(tr.n / bs)
    warm, total = int(t["warmup_epochs"]) * ns, E * ns
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else
                                              0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm))))

    def ck(ep, v):
        return {"model": model.state_dict(), "cfg": cfg, "epoch": ep, "val": v, "stats": meta["stats"], "P": int(meta["P"]), "sw_range": sw_range}

    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(1, E + 1):
        order, acc = torch.randperm(tr.n, generator=gen).to(dev), None
        for i in range(0, tr.n, bs):
            x, ext, y, well = make_inputs(norm, tr.batch(order[i:i + bs], bool(t["augment"]), gen))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                pred = model(x, ext, norm.ring)
            L, parts = loss_terms(pred, y, well, norm.interior, cfg["loss"])
            opt.zero_grad(set_to_none=True)
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t["grad_clip"]))
            opt.step(); sched.step()
            z = torch.stack([L.detach(), *[q.detach() for q in parts.values()]])
            acc = z if acc is None else acc + z
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], **{f"train_{k}": q for k, q in zip(["loss", *parts], (acc / ns).tolist())}}
        if not math.isfinite(row["train_loss"]):
            raise SystemExit(f"loss is not finite at epoch {ep}")
        v = validate(model, va, norm, cfg, 4 * bs, amp)
        row.update({f"val_{k}": q for k, q in v.items()})
        hist.append(row)
        if v["loss"] < best:
            best = v["loss"]
            torch.save(ck(ep, v), out / "best.pt")
        if ep == 1 or ep % 10 == 0 or ep == E:
            logger.info(f"ep {ep:4d}  train {row['train_loss']:.3e}  val {v['loss']:.3e} (p {v['p']:.2e}, Sw {v['sw']:.2e}, L1 {v['sw_l1']:.2e}, well p {v['well_p']:.2e}, "
                        f"well Sw {v['well_sw']:.2e}, block p {v['p_low']:.2e})  RMSE p {v['rmse_bar']:.3f} bar, Sw {v['rmse_sw']:.4f}  [{(time.time() - t0) / 60:.1f} min]")
    torch.save(ck(E, v), out / "final.pt")
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[-1]))
        w.writeheader(); w.writerows(hist)
    plots.loss_curves(hist, out / "figures" / "loss_curves")
    logger.info(f"best val loss {best:.4e}; written {out}")
    logger.info(f"next: python -m src.twophase.evaluate --working_dir {a.working_dir} --run_name {name}")


if __name__ == "__main__":
    main()
