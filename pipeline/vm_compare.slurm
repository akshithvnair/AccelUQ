#!/bin/bash
#SBATCH --job-name=gaot_vm_compare
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=vm_compare.%J.out
#SBATCH --error=vm_compare.%J.err
# ---------------------------------------------------------------------------
# Monte Carlo output analysis (Stage C): peak von Mises stress distribution for
# GAOT vs Ansys -- fits a Normal to each, plots both histograms with fitted
# curves, and reports error-in-mean, error-in-std, and KL divergence between the
# two Normals. Submit from the pipeline/ folder:
#     sbatch --export=ALL,NAME=mc1 vm_compare.slurm
# Writes runs/<NAME>/infer/vm_compare_hist.png and vm_compare_summary.json
# ---------------------------------------------------------------------------
cd $HOME/GAOT-old
PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python
NAME=${NAME:?set NAME=<mc run name, e.g. mc1>}
$PY pipeline/montecarlo_vm_compare.py --infer-dir pipeline/runs/$NAME/infer
