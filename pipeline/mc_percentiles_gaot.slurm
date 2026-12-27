#!/bin/bash
#SBATCH --job-name=mc_pct_gpu
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=mc_pct_gpu.%J.out
#SBATCH --error=mc_pct_gpu.%J.err

# ---------------------------------------------------------------------------
# Task 2, stage B (GPU) + Task 3: for each percentile, run GAOT prediction on the
# SAME Ansys cases ON THE GPU (infer_gaot.py --device cuda:0, which TIMES the pure
# forward pass and writes runs/pctNNN/infer/timing.json), then build the
# GAOT-vs-Ansys peak-von-Mises Normal overlay plot annotated with the percentile
# and the base-case L2 error.
#
# Run AFTER the Ansys stage (mc_percentiles_ansys.slurm). One GPU job does all 10.
# Submit FROM pipeline/:   sbatch mc_percentiles_gaot.slurm
#   (optionally a subset:  sbatch --export=ALL,PCT=0,50,100 mc_percentiles_gaot.slurm)
# ---------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python
PCT=${PCT:-all}
"$PY" -c "import torch; print('cuda available:', torch.cuda.is_available())"
$PY -u run_mc_percentiles.py --stage gaot --percentiles "$PCT" --device cuda:0
echo "=== done PCT=$PCT ==="
