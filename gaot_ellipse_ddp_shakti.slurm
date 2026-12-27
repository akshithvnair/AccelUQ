#!/bin/bash
#SBATCH --job-name=gaot_ellipse_ddp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=47:59:00
#SBATCH --output=job.%J.out
#SBATCH --error=job.%J.err

# ---------------------------------------------------------------------------
# PARAM Shakti (SLURM) MULTI-GPU (DDP) submission script for GAOT on Ellipse.nc.
# 2 GPUs on one node, torchrun spawns 1 process per GPU (world_size=2, NCCL).
# The DistributedSampler shards the 5997 training samples ~2999 per GPU.
# Submit from the project root:  sbatch gaot_ellipse_ddp_shakti.slurm
#
# Single-GPU counterpart: gaot_ellipse_shakti.slurm (partition sgpu, 1 GPU).
# Outputs use the *_ddp.* paths so the two jobs never overwrite each other.
# ---------------------------------------------------------------------------

module purge
module load mldl_modules/pytorch_gpu

cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

# torchrun launches nproc_per_node processes; keep per-process threads modest.
export OMP_NUM_THREADS=4
# Optional: surface NCCL setup issues in the log.
export NCCL_DEBUG=WARN

# Sanity check: both GPUs must be visible.
python -c "import torch; print('cuda available:', torch.cuda.is_available(), '| #gpus visible:', torch.cuda.device_count())"

# Launch 2-way DDP on a single node.
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    main.py --config config/examples/time_indep/ellipse_ddp.json
