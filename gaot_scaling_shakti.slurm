#!/bin/bash
#SBATCH --job-name=gaot_scaling
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=47:59:00
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err

# ---------------------------------------------------------------------------
# Learning-curve study (train size 100..5997, 1000 epochs each), single GPU.
# Auto-chains across the 48h walltime: each job submits a successor that starts
# after it ends (afterany) and resumes where this one left off. The chain stops
# once scaling_study.py writes the ALL_DONE marker.
#
# Submit ONCE:  sbatch gaot_scaling_shakti.slurm
# ---------------------------------------------------------------------------

module purge
module load mldl_modules/pytorch_gpu
cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

DONE_MARKER=".results/scaling/ALL_DONE"
if [ -f "$DONE_MARKER" ]; then
    echo "All sizes complete ($DONE_MARKER exists) -- nothing to do."
    exit 0
fi

# Queue a successor to continue after THIS job ends (walltime kill or normal exit).
# Best-effort: the shared-account submit quota may be temporarily full, so retry a
# few times but never fail the run over it.
for attempt in 1 2 3 4 5; do
    if sbatch --dependency=afterany:${SLURM_JOB_ID} gaot_scaling_shakti.slurm; then
        echo "queued successor (afterany:${SLURM_JOB_ID})"
        break
    fi
    echo "successor submit blocked (attempt ${attempt}); retrying in 60s..."
    sleep 60
done

python -c "import torch; print('cuda available:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

python -u scaling_study.py
