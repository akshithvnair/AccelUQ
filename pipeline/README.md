# GAOT Ellipse automation pipeline

Given a number of samples **N**, this pipeline:

1. **Generates** N random valid ellipse geometries on the fixed 50×50 mm plate
   (each of `a, b, x, y` drawn uniformly and **rejection-sampled** until the
   ellipse fits inside the plate, so no samples are lost).
2. **Meshes + solves** each in Ansys MAPDL at **mesh size 1.0 mm** (the mesh the
   trained GAOT model was built on), sampling a fixed **2048 nodes/case**.
3. Produces a **GAOT-format `dataset.nc`** with `x` (coords), `c` (signed
   distance to the hole) and `u` (the **Ansys** stress solution `[σxx,σyy,σxy]`).
4. On the cluster, the **trained GAOT model predicts `u` from `(x, c)`** and its
   prediction is compared to the Ansys `u`.

> **Mesh size:** the convergence study's "optimal" is 0.5 mm, but the trained
> model was built at **1.0 mm / 2048 nodes**. The pipeline uses **1.0 mm** so the
> model sees in-distribution data and Ansys↔GAOT are compared node-for-node.

## Layout

```
pipeline/
  src/plate_hole_fea/     # copied from PyMAPDL_Tutorials (geometry, meshing, solver, ...)
  scripts/                # copied build/generate/merge scripts (reused by pipeline_run.py)
  pipeline_run.py         # STAGE 1 (local, needs Ansys): generate + mesh + solve -> dataset.nc
  infer_gaot.py           # STAGE 2 (cluster): trained GAOT predicts u, compares to Ansys
  README.md
```

## Stage 1 — local, Ansys (this PC)

```bash
python pipeline_run.py            # asks for N interactively
python pipeline_run.py -n 1000 --name study1 --nproc 2   # scripted
```

Outputs under `pipeline/runs/<name>/`:
`geometry.csv`, `parts/case_*.npz` (resumable), and `dataset.nc`.

**Requires a working Ansys license.** The local machine has **ANSYS Student
v252**, whose license **expired 31‑Jul‑2026** — renew the (free, annual) Student
license before running. PyMAPDL here is 0.73, whose default gRPC transport is
broken; the scripts/driver assume `PYMAPDL_GRPC_TRANSPORT=insecure` is set (or
pin `ansys-mapdl-core>=0.72,<0.73`). The Student MAPDL exe is
`C:\Program Files\ANSYS Inc\ANSYS Student\v252\ANSYS\bin\winx64\ANSYS252.exe`;
pass it with `--exec-file` if auto-discovery fails.

## Stage 2 — cluster, GAOT inference (PARAM Shakti)

Upload `dataset.nc` to `~/GAOT-old/`, then on a **compute node** (CPU is fine —
avoids competing with the sgpu scaling-study job):

```bash
module load mldl_modules/pytorch_gpu
python pipeline/infer_gaot.py --cases-nc pipeline/runs/<name>/dataset.nc \
    --ckpt .ckpt/time_indep/ellipse.pt --device cpu
```

It builds a temporary `[Ellipse.nc train split | new cases]` dataset so the
model gets the **exact training-time normalization**, loads the trained weights
(`map_location`, so CPU works), predicts, de-normalizes to MPa, and writes
`.results/pipeline_infer/predictions.npz` + `per_sample_error.csv` with the
per-sample **relative-L2** error vs Ansys and the median **relative-L1** metric.

Run it as a short CPU job (`--partition small`) so it does not queue behind the
running sgpu job.

## Monte Carlo uncertainty study (next stage)

Propagates input-geometry uncertainty through GAOT. Given a prior pipeline run's
`geometry.csv` (its N samples), it fits an independent **Normal(mean, std)** to
each of `a, b, xh, yh`, draws **M** valid samples from those Normals (same
`validate_geometry` rejection: 0.5 mm clearance + center-range), Ansys-solves
each, runs GAOT inference, and fits a Normal to the resulting per-sample
relative-L2 error.

```bash
# Stage A (local, Ansys): fit Normals -> draw M -> solve -> dataset.nc
python montecarlo_run.py --from-run <prior_run_name> -m 500 --name mc1
# Stage B (cluster): GAOT predict + per-sample error vs Ansys
python infer_gaot.py --cases-nc runs/mc1/dataset.nc \
    --ckpt .ckpt/time_indep/ellipse.pt --device cpu --out-dir runs/mc1/infer
# Stage C (anywhere): fit Normal to the errors + histogram
python montecarlo_analyze.py --infer-dir runs/mc1/infer
```

On PARAM Shakti, submit Stage A as a batch job (uses the gRPC-server MAPDL
launch, same recipe as `gaot_pipeline_shakti.slurm`):

```bash
sbatch --export=ALL,FROM=<prior_run_name>,M=500,NAME=mc1 montecarlo_shakti.slurm
# then, same cluster:
python infer_gaot.py --cases-nc runs/mc1/dataset.nc \
    --ckpt .ckpt/time_indep/ellipse.pt --device cpu --out-dir runs/mc1/infer
python montecarlo_analyze.py --infer-dir runs/mc1/infer
```

Stage A writes `fit_params.json` (fitted input Normals), `mc_geometry.csv` (the
drawn samples) and `dataset.nc`. Stage C writes `mc_error_summary.json` (error
`N(mu,sigma)` + Shapiro-Wilk normality check) and `mc_error_hist.png` (histogram
with the fitted Normal overlaid).
