# L-DDM — learning-based domain decomposition for large reservoir models (step 1: single-phase oil flow)

Idea (Wu, Kovachki & Liu, CMAME 453 (2026) 118799): train ONE local solver on small patches,
then solve a large model by overlapping additive Schwarz iterations with that solver on every
subdomain. Here: single-phase oil (tNavigator needs 2 phases: OIL + WATER deck with Sw = 0 and immobile water), depletion with BHP-controlled producers,
porosity Gaussian random field, k = K_ref exp(b (phi - phi_ref)).
Reference and timing: tNavigator, CPU and GPU mode.

```
L-DDM/
├── config/        geology.yaml, simulation.yaml, dataset.yaml, targets.yaml   (copied to runs/<wd>/config/ on first use)
├── src/
│   ├── geology/     Gaussian random fields (FFT, any size), k from phi, map figures
│   ├── simulation/  Eclipse / tNavigator writers and readers, well pattern, BHP controls, Peaceman check
│   ├── dataset/     patches of the source cases (training data of the local solver)
│   └── utils/       logging
├── scripts/       SLURM wrappers
└── runs/<wd>/     everything a working_dir produces
```

Run every command from this directory. Index convention: field[i, j] (i = Eclipse I, j = J, 0-based).

## Step 1 — training data (source cases -> patches)

| step | command | output |
|---|---|---|
| 1a. source cases (60 x 400², 100 wells each, own variogram, random BHP) | `python -m src.simulation.make_source --working_dir s1` | `runs/s1/source/cases/`, `inputs.npz`, `figures/` |
| 1b. tNavigator (CPU, job array) | `sbatch --export=ALL,WD=s1 scripts/run_cases.slurm` | `SRC_xxxx/` results + DONE |
| 1c. collect + well-model check | `python -m src.simulation.collect_source --working_dir s1` | `runs/s1/source/data/` (pressure.npy, wells.npz), `figures/rate_check` |
| 1d. patches (80², around open wells, split by case) | `python -m src.dataset.make_patches --working_dir s1` | `runs/s1/patches/` (`<split>_fields.npy`, `<split>_index.npz`, meta.json) |

Check in `source.log` after 1c: the Peaceman rate CF (p_cell - BHP) / (Bo mu) from the restart pressure
must match WOPR (median relative error well below 1 %). The local solver predicts pressure only and the
L-DDM gets the well rates this way, so this is the floor of its rate error. If it does not match,
the CF formula or the PVT interpolation in `src/simulation/wells.py` differs from tNavigator.

Patch channels (n, 7, P, P): logk (ln k; converted to k when the local solver loads it), poro, p_prev, p_next (target; its outer ring = Dirichlet data),
bhp, well_mask, well_cf. One sample = one report step p(t-1) -> p(t).

## Step 2 — large target cases (tNavigator reference and timing)

| step | command | output |
|---|---|---|
| 2a. target cases (1000², 3000², 10000²) | `sbatch --export=ALL,WD=s1 scripts/make_targets.slurm` | `runs/s1/targets/<CASE>/{cpu,gpu}/`, `inputs.npz` |
| 2b. CPU run | `sbatch --constraint="CLASS:SH3_CBASE" --cpus-per-task=32 --mem=250G --export=ALL,WD=s1,CASE=TARGET_1000,MODE=cpu scripts/run_target.slurm` | `targets/TARGET_1000/cpu/` + DONE (wall time) |
| 2b. GPU run (`--use-gpu --gpu-num=1`) | `sbatch --partition=serc,gpu --gpus=1 --constraint="GPU_MEM:80GB" --cpus-per-task=16 --mem=250G --export=ALL,WD=s1,CASE=TARGET_1000,MODE=gpu scripts/run_target.slurm` | `targets/TARGET_1000/gpu/` |
| 2c. read + compare CPU / GPU | `python -m src.simulation.read_target --working_dir s1 --case TARGET_1000` | `targets/TARGET_1000/reference.npz`, `figures/` |

TARGET_10000: add `--time=5-00:00` on the sbatch line;
for timing set `restart: last` in `runs/s1/config/targets.yaml` before 2a (no per-step restart output).

## Step 3 — local solver (3a, 3b) + L-DDM (3c)

### 3a, 3b. Local solver

| step | command (GPU session) | output |
|---|---|---|
| 3a. train | `python -m src.local.train --working_dir s1 --run_name unet_k` | `runs/s1/local/unet_k/` (best.pt, history.csv, train.log, figures/) |
| 3b. test | `python -m src.local.evaluate --working_dir s1 --run_name unet_k` | test.log, test_metrics.json, figures/ |

With the physics loss (src/local/physics.py: cell residual + mass balance of blocks), same network and epochs:
`python -m src.local.train --working_dir s1 --run_name unet_k_phys --widths 48 96 192 384 --physics`
The log first reports how well the tNavigator labels satisfy these equations; patches whose label error is above
label_tol_bar (e.g. steps that tNavigator splits into smaller ones) get the data loss only.

or both as a job: `sbatch --export=ALL,WD=s1,RUN=unet_k scripts/train_local.slurm`

U-Net with residual blocks + GroupNorm (config/local.yaml). Input 8 channels: k (mD), phi, p(t-1), boundary
extension of dp(t) from the ring, ring mask, well mask, drawdown, CF. Output dp(t) = extension + network
correction; the ring keeps its given values. test.log reports the baseline "boundary extension only" next to
the network and times the forward pass for batches of 64 - 1024 patches.

### 3c. L-DDM on the target cases

| command | output |
|---|---|
| `python -m src.ddm.run --working_dir s1 --case TARGET_1000 --run_name unet_k` | `runs/s1/ddm/TARGET_1000/unet_k/` (result.npz, summary.json, ddm.log, figures/) |
| add `--true_prev` | one-step error: p(t-1) of every step from tNavigator (no accumulation in time) |
| add `--overlap 40 --tag ov40` (also `--tol`, `--init extrap`) | variants of config/ddm.yaml |

Overlapping subdomains (80^2, overlap 20), warm start from p(t-1), additive Schwarz with partition of unity;
only subdomains whose ring still changes by more than tol are solved again. The closed outer boundary is
handled by mirror cells (exact no-flow condition for TPFA). With an exact local solver the iteration
reproduces the global implicit solution. Compare the "solve" time with tNavigator calculating - writing
time, on the same GPU model.

### 3d. Table and scaling figure over the target cases

`python -m src.ddm.summarize --working_dir s1 --tag ex --run_names unet_k unet_k_phys` -> `runs/s1/ddm/summary_table.csv`,
`runs/s1/ddm/figures/scaling` (reads the current tnav.log files; no new L-DDM run needed after repeating tNavigator).

### Baseline without learning

`python -m src.ddm.fv_baseline --working_dir s1 --case TARGET_1000` solves the same equations by finite volumes
(TPFA, Jacobi-CG) in PyTorch on the same GPU: `runs/s1/ddm/TARGET_1000/fv_cg/`. The L-DDM has to beat this too.

## Two-phase study (oil-water, five-spot, all wells BHP) — config_2p/, src/twophase/

Use a NEW working_dir (e.g. w1). Channels: k (mD), phi, p and Sw at t-1 and t, BHP, producer / injector mask, CF.

| step | command | output |
|---|---|---|
| 1. source cases (60 x 400^2) | `python -m src.twophase.make_cases source --working_dir w1` | `runs/w1/source/` |
| 2. tNavigator | `sbatch --export=ALL,WD=w1 scripts/run_cases.slurm` | DONE markers |
| 3. read + check well model | `python -m src.twophase.collect source --working_dir w1` | `source/data/`, source.log |
| 4. patches | `python -m src.twophase.make_patches --working_dir w1` | `runs/w1/patches/` |
| 5. target 1000^2 | `python -m src.twophase.make_cases targets --working_dir w1` | `runs/w1/targets/TARGET_1000/` |
| 6. tNavigator CPU / GPU | `scripts/run_target.slurm` with WD=w1 (see step 2b above) | DONE markers |
| 7. reference | `python -m src.twophase.collect target --working_dir w1 --case TARGET_1000` | reference.npz |
| 8. local solver | `python -m src.twophase.train --working_dir w1` | `runs/w1/local/unet2p/` |
| 9. test | `python -m src.twophase.evaluate --working_dir w1` | test.log, figures |
| 10. L-DDM, one-step error | `python -m src.twophase.run_ddm --working_dir w1 --run_name unet2p --true_prev` | `runs/w1/ddm/TARGET_1000/unet2p_trueprev/` |
| 11. L-DDM | `python -m src.twophase.run_ddm --working_dir w1 --run_name unet2p` | `runs/w1/ddm/TARGET_1000/unet2p/` |

Two-phase notes: Sw is clipped to [swc, 1 - sor]; an injector whose cell pressure exceeds its BHP is shut until its next
control change, as tNavigator does. 60-day steps are nearly steady state for the pressure, so the Schwarz iteration needs
more sweeps than in single phase and amplifies smooth pressure errors of the local solver (block means in test.log).

## Paper figures and tables — config/paper.yaml

| step | command | output |
|---|---|---|
| 1. collect the data (GPU for the parts local, conv) | `sbatch scripts/paper_export.slurm` | `runs/paper/data/` |
| 2. draw (CPU) | `python scripts/paper_figures.py [--only fig07 tables]` | `runs/paper/figures/`, `runs/paper/tables/` |

Figures and tables whose runs are missing are skipped or show "-"; run the two steps again when they are finished.
