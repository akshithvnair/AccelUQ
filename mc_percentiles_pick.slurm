#!/bin/bash
#SBATCH --job-name=mc_pct_pick
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=mc_pct_pick.%J.out
#SBATCH --error=mc_pct_pick.%J.err

# ---------------------------------------------------------------------------
# Task 2, stage 0 (GPU): choose the Monte Carlo base geometries by PERCENTILE of
# the per-case test-set L2 error, under the MC GAOT model (.ckpt/time_indep/
# ellipse.pt). Writes pipeline/mc_dists/pctNNN.json and pipeline/percentile_cases.csv.
#
# Submit FROM THE REPO ROOT:   sbatch mc_percentiles_pick.slurm
# ---------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python
"$PY" -c "import torch; print('cuda available:', torch.cuda.is_available())"
"$PY" -u pick_percentile_cases.py
echo "=== pick done ==="
