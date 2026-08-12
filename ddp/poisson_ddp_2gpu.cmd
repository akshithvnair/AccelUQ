#!/bin/bash
#PBS -N gaot_ddp_2g
#PBS -q gpuq
#PBS -o logfile_ddp_2g.log
#PBS -e errorfile_ddp_2g.err
#PBS -l select=1:ncpus=4:ngpus=2
###############################################################################
# Job 2: 2 GPUs on ONE node (DDP world_size = 2). 2048 samples split 1024/GPU.
# Needs a node with BOTH GPUs free + good driver. Submit e.g.:
#   qsub -l select=1:ncpus=4:ngpus=2:host=gpu009 ddp/poisson_ddp_2gpu.cmd
###############################################################################
cd "$PBS_O_WORKDIR"
module purge
module load anaconda3_2023.09
module load cuda12.1
source /lfs/sware/anaconda3_2023.09/etc/profile.d/conda.sh
conda activate gaot
# AQUA libcuda fix
mkdir -p "$HOME/cuda_driver_fix"
ln -sf /usr/lib64/libcuda.so.1 "$HOME/cuda_driver_fix/libcuda.so.1"
export LD_LIBRARY_PATH="$HOME/cuda_driver_fix:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1

python -c "import torch; print('cuda:', torch.cuda.is_available(), '| #gpus visible:', torch.cuda.device_count())"

torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    main.py --config config/examples/time_indep/poisson_gauss_ddp.json \
    2>&1 | tee "$PBS_O_WORKDIR/live_train_ddp_2gpu.log"
