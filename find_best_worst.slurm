#!/bin/bash
#SBATCH --job-name=find_bw
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=find_bw.%J.out
#SBATCH --error=find_bw.%J.err

# Find the best (least L2) and worst (most L2) test cases under ellipse.pt and
# print their a,b,xh,yh (mm). Uses the conda env python by full path (no lmod).
# Submit:  sbatch find_best_worst.slurm

cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python
"$PY" -c "import torch; print('cuda available:', torch.cuda.is_available())"
"$PY" -u find_best_worst_case.py
