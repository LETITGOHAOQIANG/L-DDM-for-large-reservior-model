"""
Table and scaling figure over the target cases.

    python -m src.ddm.summarize --working_dir s1 --tag ex --run_names unet_k unet_k_phys

Reads ddm/<case>/<run_name>_<tag>/summary.json and the CURRENT targets/<case>/{cpu,gpu}/tnav.log (so a repeated
tNavigator run is picked up without running the L-DDM again; summary.json is the fallback when a log is missing).
Solve time: L-DDM = all time steps on the GPU; tNavigator = calculating - results writing.
Written to runs/<wd>/ddm/: summary_table.csv, figures/scaling (.png + .pdf). tNavigator GPU runs on another GPU
model than the L-DDM are drawn as open markers.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.ddm.run import tnav_times  # noqa: E402
from src.geology.plots import _save  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Scaling table and figure")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--tag", default="ex")
    ap.add_argument("--run_names", nargs="+", default=["unet_k"], help="the first one is drawn")
    a = ap.parse_args()
    wd = Path("runs") / a.working_dir
    rows = []
    for d in sorted((wd / "ddm").glob("TARGET_*"), key=lambda p: int(p.name.split("_")[-1])):
        for rn in a.run_names:
            f = d / (f"{rn}_{a.tag}" if a.tag else rn) / "summary.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            tn = {m: tnav_times(wd / "targets" / d.name / m / "tnav.log") for m in ("cpu", "gpu")}
            tn = {m: t if "solve" in t else s["tnavigator"].get(m, {}) for m, t in tn.items()}
            p = s["pressure"][max(s["pressure"], key=int)]
            gm = tn["gpu"].get("gpu", "")
            rows.append({"case": d.name, "cells": int(d.name.split("_")[-1]) ** 2, "run_name": rn, "subdomains": s["subdomains"],
                         "sweeps_per_step": np.mean(s["sweeps"]), "lddm_solve_s": s["time_s"]["solve"],
                         "tnav_gpu_solve_s": tn["gpu"].get("solve", np.nan), "tnav_gpu": gm, "tnav_cpu_solve_s": tn["cpu"].get("solve", np.nan),
                         "speedup_vs_gpu": tn["gpu"].get("solve", np.nan) / s["time_s"]["solve"],
                         "speedup_vs_cpu": tn["cpu"].get("solve", np.nan) / s["time_s"]["solve"],
                         "same_gpu": gm[:11] == s["device"][:11], "p_rmse_bar": p["rmse_bar"], "p_bias_bar": p["bias_bar"],
                         "rate_median": s["rates"]["median"], "rate_p95": s["rates"]["p95"], "cum_oil_error": s["rates"]["field_cum"],
                         "gpu_mem_gb": s["gpu_mem_gb"]})
    if not rows:
        raise SystemExit("no results with this tag / run name")
    with open(wd / "ddm" / "summary_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for r in rows:
        print(f"{r['case']:12s} {r['run_name']:12s} L-DDM {r['lddm_solve_s']:7.1f} s | tNavigator GPU {r['tnav_gpu_solve_s']:6.0f} s "
              f"({r['tnav_gpu']}) x{r['speedup_vs_gpu']:.2f}{'' if r['same_gpu'] else ' (other GPU)'} | CPU {r['tnav_cpu_solve_s']:6.0f} s "
              f"x{r['speedup_vs_cpu']:.2f} | p RMSE {r['p_rmse_bar']:.3f} bar, cumulative oil {100 * r['cum_oil_error']:.2f} %")

    R = [r for r in rows if r["run_name"] == a.run_names[0]]
    n = np.array([r["cells"] for r in R], float)
    same = np.array([r["same_gpu"] for r in R])
    v = lambda k: np.array([r[k] for r in R], float)  # noqa: E731
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    S = [("tNavigator, 32 CPU cores", "tnav_cpu_solve_s", "speedup_vs_cpu", "0.45", "s", "--"),
         ("tNavigator, 1 GPU", "tnav_gpu_solve_s", "speedup_vs_gpu", "k", "o", "-")]
    for lab, kt, ks, c, mk, ls in S:
        full = same if "GPU" in lab else np.ones(len(n), bool)
        for A, k, l2 in ((ax[0], kt, lab), (ax[1], ks, "vs " + lab)):
            A.plot(n, v(k), ls, color=c, lw=1.4)
            A.plot(n[full], v(k)[full], mk, color=c, ms=6)
            A.plot(n[~full], v(k)[~full], mk, color=c, mfc="w", ms=6)
            A.plot([], [], ls, marker=mk, color=c, lw=1.4, ms=6, label=l2)
    ax[0].plot(n, v("lddm_solve_s"), "r-^", lw=1.8, ms=6, label="L-DDM, 1 GPU")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Solve time (s)")
    ax[1].axhline(1, color="0.7", lw=1)
    ax[1].set_ylim(0, 1.55 * np.nanmax(v("speedup_vs_cpu")))
    ax[1].set_ylabel("Speed-up of the L-DDM (-)")
    if (~same).any():
        for A in ax:
            A.plot([], [], "o", color="k", mfc="w", ms=6, label="open: tNavigator on " + "/".join(sorted({r["tnav_gpu"].split()[1] for r in R if not r["same_gpu"]})))
    for A in ax:
        A.set_xscale("log")
        A.set_xticks(n)
        A.set_xticklabels([f"{x / 1e6:g}M" for x in n])
        A.minorticks_off()
        A.set_xlim(n[0] / 1.5, n[-1] * 1.5)
        A.set_xlabel("Number of cells")
        A.grid(alpha=0.3)
        A.legend(frameon=False, fontsize=7, loc="upper left")
    ax[0].set_yticks([10, 100, 1000])
    ax[0].set_ylim(4, 1.2e4)
    _save(fig, wd / "ddm" / "figures" / "scaling")
    print(f"written {wd / 'ddm' / 'summary_table.csv'} and figures/scaling")


if __name__ == "__main__":
    main()
