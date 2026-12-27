# Percentile Monte Carlo + regression bands + GPU timing (PARAM Shakti)

Three pieces of work. GAOT prediction runs on the **GPU** (`sgpu`); Ansys solves run on **CPU** (`small`).

## Task 1 — regression band plots (local / any node, no GPU/Ansys needed)
How the boundary-stress UQ errors vary with the field relative-L2 error, as a
least-squares line + 95% confidence band (instead of connecting points).

```
python boundary_regression_plots.py
```
Outputs -> `.results/boundary_stress/regression/`:
`mu_error_abs.png`, `mu_error_rel.png`, `sigma_error_abs.png`, `sigma_error_rel.png`,
`kl_error.png`, `regression_overview.png`. (μ and σ get absolute [MPa] and relative
[% of Ansys]; PDF error = KL in nats only.)

## Task 2 + Task 3 — percentile Monte Carlo (0=best case ... 100=worst case)
Percentiles: 0, 20, 25, 30, 45, 50, 60, 75, 80, 100 of the per-case test-set L2 error.
Each percentile's test geometry (a, b, xh, yh) becomes the Normal **means**; each std is
a fixed % of its mean: **a 2%, b 3%, xh 4%, yh 4.5%** (set in `pick_percentile_cases.py`,
`STD_FRAC`). M = 1000 samples per percentile.

**Stage 0 (GPU) — pick the base geometries.** Submit from the repo root:
```
sbatch mc_percentiles_pick.slurm
```
-> `pipeline/mc_dists/pctNNN.json` and `pipeline/percentile_cases.csv`
(percentile, test_index, a/b/xh/yh, rel_l2_percent, per-parameter std).

**Stage A (CPU + Ansys) — mesh + solve.** Submit from `pipeline/`, split for speed
(license-safe, one MAPDL server per job):
```
sbatch --export=ALL,PCT=0,20,25      mc_percentiles_ansys.slurm
sbatch --export=ALL,PCT=30,45,50     mc_percentiles_ansys.slurm
sbatch --export=ALL,PCT=60,75,80,100 mc_percentiles_ansys.slurm
```
-> `pipeline/runs/pctNNN/dataset.nc`. Resumable (a finished percentile is skipped).

**Stage B (GPU) — GAOT prediction + plots (also does Task 3 timing).** After Stage A,
submit from `pipeline/`:
```
sbatch mc_percentiles_gaot.slurm
```
Per percentile -> `pipeline/runs/pctNNN/infer/`:
- `vm_compare_hist.png` — GAOT vs Ansys peak-von-Mises Normal overlay, annotated on the
  side with the percentile and the base-case L2 error.
- `vm_compare_summary.json` — μ, σ, errors, KL, base_case_l2_percent, l2_percentile.
- `timing.json` — **Task 3**: `total_prediction_seconds`, `per_case_seconds`
  (= total / N), measured on the GPU (warm-up excluded, CUDA-synchronized, pure forward).

### Task 3 at a glance
Every Stage-B run records the GAOT GPU prediction time for its N samples. Read, e.g.:
```
cat pipeline/runs/pct050/infer/timing.json
```
`per_case_seconds = total_prediction_seconds / N`.

## Notes
- GAOT model used throughout: `.ckpt/time_indep/ellipse.pt` (train split 5997).
- The GAOT step uses `--device cuda:0` (GPU) everywhere in this flow.
- Percentile index: rank = round(p/100 * (N-1)) over the 1000 test cases sorted by L2
  (ascending), so 0 = smallest L2 (best), 100 = largest L2 (worst).
