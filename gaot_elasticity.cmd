#!/bin/bash
#PBS -N gaot_elast
#PBS -q gpuq
#PBS -o logfile_elast.log
#PBS -e errorfile_elast.err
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
# AQUA libcuda fix (stale cuda12.1 driver shadows the real 535 driver)
mkdir -p "$HOME/cuda_driver_fix"
ln -sf /usr/lib64/libcuda.so.1 "$HOME/cuda_driver_fix/libcuda.so.1"
export LD_LIBRARY_PATH="$HOME/cuda_driver_fix:$LD_LIBRARY_PATH"
# sanity check that the GPU is visible
python -c "import torch; print('cuda available:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
python -u main.py --config config/examples/time_indep/elasticity_aqua.json 2>&1 | tee "$PBS_O_WORKDIR/live_train_elast.log"
status=${PIPESTATUS[0]}
cp -R ./* "$PBS_O_WORKDIR"/
cd "$HOME"
rm -rf "$tempdir"
exit $status
