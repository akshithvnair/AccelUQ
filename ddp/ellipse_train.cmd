#!/bin/bash
# =============================================================================
# ellipse_train.cmd -- Train + test the Ellipse (plate-with-hole stress) dataset
# with GAOT-old on a SINGLE GPU, surviving the 24h walltime limit.
#
# Auto-resume mechanism:
#   * The training loop saves a full-state checkpoint (model+optimizer+scheduler+
#     epoch) to .ckpt/time_indep/ellipse.pt.resume every few epochs, and resumes
#     from it automatically on restart.
#   * At startup this job submits its OWN successor (depend=afterany), so a fresh
#     job picks up where this one left off after each 24h kill -- the chain runs
#     until the FINAL checkpoint (.ckpt/time_indep/ellipse.pt) exists.
#
# Submit ONCE (kicks off the whole chain):
#     qsub ddp/ellipse_train.cmd
# =============================================================================
#PBS -N ellipse_tr
#PBS -q gpuq
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -l walltime=24:00:00

cd "$PBS_O_WORKDIR"

FINAL_CKPT=".ckpt/time_indep/ellipse.pt"
# The final checkpoint is written only when training fully completes -> stop here.
if [ -f "$FINAL_CKPT" ]; then
    echo "Final checkpoint $FINAL_CKPT exists -> training already complete. Exiting."
    exit 0
fi

# Not done: queue a successor to continue after THIS job ends (24h kill, bad node, etc.)
qsub -W depend=afterany:"$PBS_JOBID" ddp/ellipse_train.cmd

# --- GAOT env (same recipe as the poisson runs) ---
source /lfs/sware/modules/init/bash 2>/dev/null
module purge
module load anaconda3_2023.09
module load cuda12.1
source /lfs/sware/anaconda3_2023.09/etc/profile.d/conda.sh
conda activate gaot
mkdir -p "$HOME/cuda_driver_fix"
ln -sf /usr/lib64/libcuda.so.1 "$HOME/cuda_driver_fix/libcuda.so.1" 2>/dev/null; true
export LD_LIBRARY_PATH="$HOME/cuda_driver_fix:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1

# Bail fast on a bad-driver node (e.g. gpu005/gpu011); the successor retries elsewhere.
if ! python -c "import torch; torch.zeros(1).cuda()" 2>/dev/null; then
    echo "GPU/driver unusable on $(hostname) -> exiting; successor will retry on another node."
    exit 1
fi

echo "=== training on $(hostname), job $PBS_JOBID ==="
python main.py --config config/examples/time_indep/ellipse.json 2>&1 | tee -a live_train_ellipse.log
echo "=== job $PBS_JOBID ended ==="
