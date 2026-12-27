#!/bin/bash
#SBATCH --job-name=scn_regress
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=scn_regress.%J.out
#SBATCH --error=scn_regress.%J.err

# ---------------------------------------------------------------------------
# Regression plots of peak-vM UQ errors (mu/sigma/PDF, abs + rel) vs the field
# relative-L2 error over the 20 hand-picked scenarios. Reads each scenario's
# runs/scnNN/infer/predictions.npz (for the mean field L2) + vm_compare_summary.json
# (for the errors), fits vs log10(L2), and writes CSV + 7 PNGs to
#   runs/mc_summary/regression/
# CPU only, light. Submit FROM pipeline/:  sbatch scenario_regression.slurm
# ---------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR" || exit 1
PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python

echo "=== scenario regression on $(hostname) ==="
$PY -u scenario_regression_plots.py
echo "=== done ==="
