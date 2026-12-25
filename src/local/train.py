"""
Step 3a - train the local solver on the patches.

    python -m src.local.train --working_dir s1 [--run_name unet_base] [--epochs N] [--max_n N]

loss = MSE(dp_hat - dp) / dp_std^2 on the interior (ring excluded)
     + w_well * MSE on the well cells
     + (with --physics) w_cell * MSE of the cell residual + w_balance * MSE of the block mass balance,
       both in bar / dp_std (src/local/physics.py), ramped up over the first epochs
All patches of train / val are kept on the GPU (train ~2.5 GB); augmentation = random
rotation / flip of the batch.

Written to runs/<wd>/local/<run_name>/:
    best.pt (lowest validation loss), final.pt, norm.json, config_used.yaml,
    history.csv, train.log, figures/loss_curves (.png + .pdf)
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time

import numpy as np
import torch
import yaml

from src.geology.config import GeologyConfig, load_yaml, run_config
from src.local import plots
from src.local.data import C_IN, Normaliser, PatchSet, load_meta, make_inputs
from src.local.model import LocalSolver, n_params
from src.local.physics import Physics, label_check
from src.simulation.eclipse import SimulationConfig
from src.utils.logging_utils import log_section, setup_logging

logger = logging.getLogger(__name__)


PHYS = {"w_cell": 5.0, "w_balance": 0.05, "ramp_epochs": 30, "label_tol_bar": 0.05}


def loss_terms(pred, y, well, interior, w_well):
    e2 = (pred - y) ** 2
    l_int = (e2 * interior).sum() / (interior.sum() * len(y))
    nw = (well * interior).sum()
    l_w = (e2 * well * interior).sum() / nw.clamp_min(1.0)
    return l_int + w_well * l_w, l_int, l_w


@torch.no_grad()
def validate(model, data, norm, cfg, bs, max_batches=None, phys=None):
    model.eval()
    amp = cfg["train"].get("amp", "bf16") == "bf16"
    tot = {"loss": 0.0, "interior": 0.0, "well": 0.0, "rmse_bar": 0.0, "well_mae_bar": 0.0, "rel_l2": 0.0,
           "bias_bar": 0.0, "balance_bar": 0.0}
    nb = 0
    for s in range(0, data.n, bs):
        if max_batches is not None and nb >= max_batches:
            break
        ids = torch.arange(s, min(s + bs, data.n), device=data.X.device)
        x, ext, y, well = make_inputs(norm, data.batch(ids))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and x.is_cuda):
            pred = model(x, ext, norm.ring)
        l, li, lw = loss_terms(pred, y, well, norm.interior, float(cfg["loss"]["w_well"]))
        err = (pred - y) * norm.dp_std * norm.interior
        dp = y * norm.dp_std * norm.interior
        tot["loss"] += float(l); tot["interior"] += float(li); tot["well"] += float(lw)
        tot["rmse_bar"] += float(torch.sqrt((err ** 2).sum() / (norm.interior.sum() * len(y))))
        tot["bias_bar"] += float(err.sum() / (norm.interior.sum() * len(y)))
        if phys is not None:
            raw = data.batch(ids)
            tot["balance_bar"] += float(phys.terms(raw, raw["p_prev"] + pred.float() * norm.dp_std)[1][0].mean())
        wm = well * norm.interior
        tot["well_mae_bar"] += float((err.abs() * wm).sum() / wm.sum().clamp_min(1.0))
        tot["rel_l2"] += float((err.flatten(1).norm(dim=1) / dp.flatten(1).norm(dim=1).clamp_min(1e-6)).mean())
        nb += 1
    model.train()
    return {k: v / max(nb, 1) for k, v in tot.items()}


def main():
    p = argparse.ArgumentParser(description="Train the local solver")
    p.add_argument("--working_dir", required=True)
    p.add_argument("--config_dir", default="config")
    p.add_argument("--run_name", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max_n", type=int, default=None, help="use only the first N training patches (tests)")
    p.add_argument("--physics", action="store_true", help="add the physics loss")
    p.add_argument("--widths", type=int, nargs="+", default=None, help="override model.widths, e.g. 48 96 192 384")
    a = p.parse_args()

    cfg = load_yaml(a.working_dir, "local.yaml", a.config_dir)
    run = f"runs/{a.working_dir}"
    gcfg = GeologyConfig(run_config(a.working_dir, "geology.yaml", a.config_dir), run)
    name = a.run_name or cfg["run_name"]
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.widths:
        cfg["model"]["widths"] = a.widths
    cfg["loss"]["physics"] = {**PHYS, **(cfg["loss"].get("physics") or {})} if a.physics else None
    out = gcfg.working_dir / "local" / name
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_logging(out / "train.log")
    log_section(logger, f"Local solver: train {name}")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    dev = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg.get("seed", 0)))
    gen = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    root = gcfg.working_dir / "patches"
    meta = load_meta(root)
    P = int(meta["P"])
    tr = PatchSet(root, "train", dev, a.max_n)
    va = PatchSet(root, "val", dev, None if a.max_n is None else max(a.max_n // 8, 8))
    norm = Normaliser(meta, cfg, P, dev, tr.perm_stats())
    (out / "norm.json").write_text(json.dumps(norm.state(), indent=1))
    logger.info(f"device {dev}; patches {P} x {P}: train {tr.n}, val {va.n}; dp_std {norm.dp_std:.3f} bar; "
                f"input k [mD]: mean {norm.s['perm'][0]:.2f}, std {norm.s['perm'][1]:.2f}")

    scfg = SimulationConfig(run_config(a.working_dir, "simulation.yaml", a.config_dir))
    phys, ph = Physics(gcfg, scfg, dev), cfg["loss"]["physics"]
    lab = label_check(phys, tr)
    st = torch.as_tensor(tr.index["step"], device=dev)
    logger.info(f"mass-balance error of the tNavigator labels (our equations, bar): median {float(lab.median()):.4f}, "
                f"P95 {float(torch.quantile(lab.float(), 0.95)):.4f}; step 1 median {float(lab[st == 1].median()):.4f}")
    use = None
    if ph:
        use = (lab < float(ph["label_tol_bar"])).double()
        logger.info(f"physics loss: {ph}; applied to {100 * float(use.mean()):.1f} % of the patches (label error below label_tol_bar)")
        if float(use.mean()) < 0.7:
            logger.warning("many labels do not satisfy our equations: check the discretisation before trusting this run")
    model = LocalSolver(cfg["model"], C_IN).to(dev)
    logger.info(f"model: widths {cfg['model']['widths']}, {cfg['model']['blocks']} blocks/level, "
                f"{n_params(model) / 1e6:.2f} M parameters")
    t = cfg["train"]
    E, bs = int(t["epochs"]), int(t["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]))
    steps_ep = math.ceil(tr.n / bs)
    warm = int(t.get("warmup_epochs", 0)) * steps_ep
    total = E * steps_ep

    def lr_at(it):
        if it < warm:
            return (it + 1) / warm
        q = (it - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * q))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    amp = t.get("amp", "bf16") == "bf16" and dev.type == "cuda"
    w_well = float(cfg["loss"]["w_well"])
    best, hist, it = float("inf"), [], 0
    t0 = time.time()
    for ep in range(1, E + 1):
        perm = torch.randperm(tr.n, generator=gen).to(dev)
        run_l = run_i = run_w = run_c = run_b = 0.0
        ramp = min(1.0, ep / max(1, int(ph["ramp_epochs"]))) if ph else 0.0
        for s in range(0, tr.n, bs):
            ids = perm[s:s + bs]
            raw = tr.batch(ids, bool(t.get("augment", True)), gen)
            x, ext, y, well = make_inputs(norm, raw)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                pred = model(x, ext, norm.ring)
            loss, li, lw = loss_terms(pred, y, well, norm.interior, w_well)
            if ph:
                rc, rb = phys.terms(raw, raw["p_prev"].double() + pred.double() * norm.dp_std)
                u = use[ids] / use[ids].sum().clamp_min(1.0) / norm.dp_std ** 2
                lc = ((rc ** 2).mean((1, 2)) * u).sum()
                lb = sum(((b ** 2).mean((1, 2)) * u).sum() for b in rb) / len(rb)
                loss = loss + (ramp * (float(ph["w_cell"]) * lc + float(ph["w_balance"]) * lb)).float()
                run_c += lc.item(); run_b += lb.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.get("grad_clip", 1.0)))
            opt.step(); sched.step(); it += 1
            run_l += loss.item(); run_i += li.item(); run_w += lw.item()
        n_b = steps_ep
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": run_l / n_b,
               "train_interior": run_i / n_b, "train_well": run_w / n_b,
               "train_cell": run_c / n_b, "train_balance": run_b / n_b}
        if ep % int(t.get("val_every", 1)) == 0 or ep == E:
            v = validate(model, va, norm, cfg, 4 * bs, t.get("num_val_batches"), phys)
            row.update({f"val_{k}": v[k] for k in v})
            if v["loss"] < best:
                best = v["loss"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep, "val": v, "perm_stats": norm.s["perm"]}, out / "best.pt")
        hist.append(row)
        if ep == 1 or ep % 10 == 0 or ep == E:
            logger.info(f"ep {ep:4d}  train {row['train_loss']:.4e} (int {row['train_interior']:.3e}, well "
                        f"{row['train_well']:.3e})  val {row.get('val_loss', float('nan')):.4e}  "
                        f"rmse {row.get('val_rmse_bar', float('nan')):.3f} bar  well MAE "
                        f"{row.get('val_well_mae_bar', float('nan')):.3f} bar  rel L2(dp) "
                        f"{row.get('val_rel_l2', float('nan')):.3f}  balance {row.get('val_balance_bar', float('nan')):+.4f} bar"
                        + (f"  phys cell {row['train_cell']:.2e} bal {row['train_balance']:.2e}" if ph else "") + f"  [{(time.time() - t0) / 60:.1f} min]")
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": E, "perm_stats": norm.s["perm"]}, out / "final.pt")
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[-1].keys()))
        w.writeheader()
        for r in hist:
            w.writerow({k: r.get(k, "") for k in hist[-1].keys()})
    plots.loss_curves(hist, out / "figures" / "loss_curves")
    logger.info(f"best val loss {best:.4e}; written {out}")
    logger.info(f"next: python -m src.local.evaluate --working_dir {a.working_dir} --run_name {name}")


if __name__ == "__main__":
    main()
