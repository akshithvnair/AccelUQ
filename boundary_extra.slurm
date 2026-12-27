#!/bin/bash
#SBATCH --job-name=boundary_extra
#SBATCH --partition=sgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=boundary_extra.%J.out
#SBATCH --error=boundary_extra.%J.err

# ---------------------------------------------------------------------------
# Extra boundary-stress plots, L2-trained model only. For each training size,
# loads the L2 checkpoint, predicts the test set, computes the field-level
# relative L2 and H1 errors of the predicted stress, reads mu/sigma/pdf errors
# from boundary_stress_results.csv, then makes 5 vs-size + 6 scatter plots.
#
# NOTE: lmod ('module load') is NOT available in Shakti batch shells, so this
# calls the conda-env Python by full path instead (the same interpreter the
# montecarlo Shakti job used). boundary_extra_plots.py defaults to cuda:0 when
# a GPU is visible and falls back to CPU otherwise, so no --device is forced.
#
# Run AFTER boundary_stress_results.csv and the L2 checkpoints exist.
# Submit:  sbatch boundary_extra.slurm
# ---------------------------------------------------------------------------

cd "$SLURM_SUBMIT_DIR" || exit 1
ulimit -n 65535 2>/dev/null || true

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python

"$PY" -c "import torch; print('cuda available:', torch.cuda.is_available())"
"$PY" -u boundary_extra_plots.py
