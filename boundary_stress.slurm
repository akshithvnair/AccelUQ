#!/bin/bash
#SBATCH --job-name=boundary_stress
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=boundary_stress.%J.out
#SBATCH --error=boundary_stress.%J.err

# ---------------------------------------------------------------------------
# Boundary-stress analysis: for each training size and each loss (L2, H1), load
# the trained model, predict the test set, read the von Mises stress at the
# leftmost hole-boundary point of every test case, and compare the GAOT vs Ansys
# distributions (error in mean, std, and KL). Produces the CSV + 6 plots.
#
# Run AFTER the L2 scaling study and the H1 scaling study have produced their
# checkpoints (.ckpt/scaling/ and .ckpt/scaling_h1/).
#
# Submit:  sbatch boundary_stress.slurm
# ---------------------------------------------------------------------------

module purge
module load mldl_modules/pytorch_gpu
cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

python -c "import torch; print('cuda available:', torch.cuda.is_available())"
python -u boundary_stress_pipeline.py --device cuda:0
