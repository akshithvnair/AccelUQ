#!/bin/bash
#PBS -N gaot_old
#PBS -q gpuq
#PBS -o logfile_old.log
#PBS -e errorfile_old.err
#PBS -l select=1:ncpus=1:ngpus=1
tpdir=$(echo $PBS_JOBID | cut -f1 -d.)
tempdir=/lscratch/$USER/job$tpdir
mkdir -p "$tempdir"
cd "$tempdir"
cp -R "$PBS_O_WORKDIR"/* .
module purge
module load anaconda3_2023.09
module load cuda12.1
source /lfs/sware/anaconda3_2023.09/etc/profile.d/conda.sh
conda activate gaot
# FIX: the cuda12.1 module puts a stale libcuda.so.1 -> libcuda.so.470.57.02 (CUDA 11.4)
# on LD_LIBRARY_PATH, which shadows the node's real driver (/usr/lib64/libcuda.so.535.54.03,
# CUDA 12.2) and makes torch.cuda.is_available() False. Prepend a dir holding only a symlink
# to the real driver so libcuda.so.1 resolves to 535 first; toolkit libs (nvJitLink etc.) still load.
mkdir -p "$HOME/cuda_driver_fix"
ln -sf /usr/lib64/libcuda.so.1 "$HOME/cuda_driver_fix/libcuda.so.1"
export LD_LIBRARY_PATH="$HOME/cuda_driver_fix:$LD_LIBRARY_PATH"
# sanity check that the GPU is visible
python -c "import torch; print('cuda available:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
python -u main.py --config config/examples/time_indep/poisson_gauss_aqua.json 2>&1 | tee "$PBS_O_WORKDIR/live_train_old.log"
status=${PIPESTATUS[0]}
cp -R ./* "$PBS_O_WORKDIR"/
cd "$HOME"
rm -rf "$tempdir"
exit $status
