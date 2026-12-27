#!/bin/bash
#SBATCH --job-name=gaot_h1_scaling
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=47:59:00
#SBATCH --output=job_h1.%J.out
#SBATCH --error=job_h1.%J.err

# ---------------------------------------------------------------------------
# H1 learning-curve study: train goat2d_vx with the H1 (gradient-aware) loss for
# each training size 100..5997 (1000 epochs each), single GPU. Auto-chains across
# the 48h walltime: each job submits a successor (afterany) that resumes where
# this one left off. The chain stops once h1_scaling.py writes the ALL_DONE marker.
#
# Submit ONCE:  sbatch gaot_h1_scaling_shakti.slurm
# ---------------------------------------------------------------------------

module purge
module load mldl_modules/pytorch_gpu
cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

DONE_MARKER=".results/scaling_h1/ALL_DONE"
if [ -f "$DONE_MARKER" ]; then
    echo "All H1 sizes complete ($DONE_MARKER exists) -- nothing to do."
    exit 0
fi

# Queue a successor to continue after THIS job ends (walltime kill or normal exit).
for attempt in 1 2 3 4 5; do
    if sbatch --dependency=afterany:${SLURM_JOB_ID} gaot_h1_scaling_shakti.slurm; then
        echo "queued successor (afterany:${SLURM_JOB_ID})"
        break
    fi
    echo "successor submit blocked (attempt ${attempt}); retrying in 60s..."
    sleep 60
done

python -c "import torch; print('cuda available:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

python -u h1_scaling.py
