#!/bin/bash
###############################################################################
# PBS job script for running GAOT-old on the IITM AQUA cluster (GPU)
# Submit from the project root with:   qsub aqua/gaot_poisson.cmd
###############################################################################
#PBS -N gaot_poisson
#PBS -q gpuq
#PBS -l select=1:ncpus=6:ngpus=1
#PBS -l walltime=06:00:00
#PBS -j oe
#PBS -o gaot_poisson.log
### #PBS -M your_email@smail.iitm.ac.in     # <-- uncomment + edit for email alerts
### #PBS -m abe

# --- Move to the directory you ran qsub from (= GAOT-old project root) ---
cd "$PBS_O_WORKDIR"
echo "Running in: $PBS_O_WORKDIR"
echo "Host: $(hostname)   Date: $(date)"

# --- Load CUDA toolkit ---
module load cuda12.1

# --- Activate the conda env you created (see aqua/setup_aqua_env.sh) ---
# Adjust this path if your conda lives elsewhere (run `which conda` to check):
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gaot

# --- AQUA libcuda fix --------------------------------------------------------
# module load cuda12.1 puts a STALE driver lib (R470 -> CUDA 11.4) ahead of the
# node's real driver, so torch reports "driver too old (found version 11040)"
# and torch.cuda.is_available()=False. Prepend a private symlink to the REAL
# driver so only libcuda.so.1 is overridden.
mkdir -p "$HOME/cuda_driver_fix"
ln -sf /usr/lib64/libcuda.so.1 "$HOME/cuda_driver_fix/libcuda.so.1"
export LD_LIBRARY_PATH="$HOME/cuda_driver_fix:$LD_LIBRARY_PATH"
# -----------------------------------------------------------------------------

# --- Sanity check: confirm the GPU is actually visible to PyTorch ---
python -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# --- Run training ---
python main.py -c config/examples/time_indep/poisson_gauss_gpu.json

echo "Job finished: $(date)"
