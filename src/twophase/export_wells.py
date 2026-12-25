"""
Collect the small results of finished L-DDM runs (well rates, summaries, logs, png figures) in one zip; fields stay on the cluster.

    python -m src.twophase.export_wells --working_dir w1 --run unet2p_a100
Written: runs/<working_dir>/ddm/<run>_results.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Zip the small results of the L-DDM runs")
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--run", default="unet2p_a100")
    a = ap.parse_args()
    root = Path("runs") / a.working_dir
    out = root / "ddm" / f"{a.run}_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in sorted((root / "ddm").glob(f"*/{a.run}")):
            case = d.parent.name
            for f in [d / "ddm.log", d / "summary.json", *sorted((d / "figures").glob("*.png"))]:
                if f.exists():
                    z.write(f, f"{case}/{f.name}")
            res, ref, inp = np.load(d / "result.npz"), np.load(root / "targets" / case / "reference.npz"), np.load(root / "targets" / case / "inputs.npz")
            w = {f"ddm_{k}": res[k] for k in res.files if k not in ("PRESSURE", "SWAT", "p", "sw")}
            w |= {f"ref_{k}": ref[k] for k in ref.files if k.startswith("W")}
            w |= {k: inp[k] for k in ("well_i", "well_j", "inj", "open", "bhp")}
            tmp = d / "wells_small.npz"
            np.savez_compressed(tmp, **w)
            z.write(tmp, f"{case}/wells.npz")
            tmp.unlink()
            print(f"{case}: added ({', '.join(sorted(k for k in w if k.startswith('ddm_')))})")
    print(f"written {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
