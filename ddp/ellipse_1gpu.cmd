#!/bin/bash
# =============================================================================
# ellipse_1gpu.cmd  --  Single-GPU training of GAOT (goat2d_vx) on the PyMAPDL
#                       plate-with-hole stress dataset (Ellipse.nc, 8000 samples,
#                       output u = [sigma_xx, sigma_yy, sigma_xy]).
# Submit (pin to a free good-driver gpuq node), e.g.:
#   qsub -l select=1:ncpus=4:ngpus=1:host=gpu026 ddp/ellipse_1gpu.cmd
# =============================================================================
#PBS -N gaot_ellipse_1g
#PBS -q gpuq
#PBS -o ellipse_logfile.log
#PBS -e ellipse_errorfile.err
#PBS -l select=1:ncpus=4:ngpus=1
#PBS -l walltime=24:00:00

cd "$PBS_O_WORKDIR"
source /lfs/sware/modules/init/bash 2>/dev/null
module purge
module load anaconda3_2023.09
module load cuda12.1
source /lfs/sware/anaconda3_2023.09/etc/profile.d/conda.sh
conda activate gaot

# AQUA libcuda fix (shadow the stale driver stub with the real one)
mkdir -p "$HOME/cuda_driver_fix"
ln -sf /usr/lib64/libcuda.so.1 "$HOME/cuda_driver_fix/libcuda.so.1"
export LD_LIBRARY_PATH="$HOME/cuda_driver_fix:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1

python -c "import torch; print('cuda:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# Single GPU, plain python (ellipse.json has distributed=false -> no torchrun/DDP)
python main.py --config config/examples/time_indep/ellipse.json 2>&1 | tee live_train_ellipse.log
