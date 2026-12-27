#!/bin/bash
#SBATCH --job-name=mc_scn
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:59:00
#SBATCH --output=mc_scn.%J.out
#SBATCH --error=mc_scn.%J.err

# ---------------------------------------------------------------------------
# Peak-von-Mises Monte Carlo over a RANGE of the 20 scenarios (mc_scenarios.py).
# Each scenario: draw M=1000 valid samples -> Ansys solve -> GAOT predict ->
# titled GAOT-vs-Ansys peak-vM histogram + mu/sigma/KL. Resumable.
#
# Run 4 jobs in parallel (license-safe: 1 MAPDL server per job at a time):
#   sbatch --export=ALL,SCN=1-5   mc_scenarios.slurm
#   sbatch --export=ALL,SCN=6-10  mc_scenarios.slurm
#   sbatch --export=ALL,SCN=11-15 mc_scenarios.slurm
#   sbatch --export=ALL,SCN=16-20 mc_scenarios.slurm
# Then, once all finish:  python aggregate_mc.py
# ---------------------------------------------------------------------------

export ANSYSLMD_LICENSE_FILE=1055@cclicserver.iitm.ac.in
export ANSYSLI_SERVERS=2325@cclicserver.iitm.ac.in
export PYMAPDL_GRPC_TRANSPORT=insecure

A=/home/apps/iitms/ansys2024r1/ansys_inc/v241
export LD_LIBRARY_PATH=$HOME/ansys_xlibs/lib:$A/ansys/syslib/ubuntu:$A/Electronics/Linux64/defer:$A/polyflow/polyflow24.1.0/lnamd64/libs:$A/tp/qt/5.9.6/linx64/lib:$A/Framework/bin/Linux64/Mesa:$A/Framework/bin/Linux64:$LD_LIBRARY_PATH

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python

SCN=${SCN:-1-20}
M=${M:-1000}
PORT=$((50000 + SLURM_JOB_ID % 2000))   # unique-ish per job to avoid port clashes
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "=== MC scenarios SCN=$SCN  M=$M on $(hostname)  port=$PORT ==="
$PY run_mc_scenarios.py --scenarios "$SCN" -m "$M" \
    --exec-file "$A/ansys/bin/ansys241" --nproc 4 \
    --scratch "/tmp/mc_scn_$SLURM_JOB_ID" --port "$PORT"
echo "=== done SCN=$SCN ==="
