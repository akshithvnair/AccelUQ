#!/bin/bash
#SBATCH --job-name=gaot_ellipse
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=47:59:00
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err

# ---------------------------------------------------------------------------
# PARAM Shakti (SLURM) submission script for GAOT training on Ellipse.nc.
# Submit from the project root:  sbatch gaot_ellipse_shakti.slurm
# The AQUA PBS script (gaot_elasticity.cmd) is kept separately for that cluster.
# ---------------------------------------------------------------------------

# Environment: prebuilt shared conda env (Python 3.10.13, torch 2.2.1, CUDA 11.8)
# plus the extra deps we installed into ~/.local with `pip install --user`.
module purge
module load mldl_modules/pytorch_gpu

# Run from the directory the job was submitted from.
cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

# Let PyTorch dataloader workers match the requested CPUs.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# Sanity check: confirm the GPU is visible before training starts.
python -c "import torch; print('cuda available:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# Launch training (Ellipse dataset config).
python -u main.py --config config/examples/time_indep/ellipse.json
