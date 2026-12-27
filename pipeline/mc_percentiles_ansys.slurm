#!/bin/bash
#SBATCH --job-name=mc_pct_ans
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:59:00
#SBATCH --output=mc_pct_ans.%J.out
#SBATCH --error=mc_pct_ans.%J.err

# ---------------------------------------------------------------------------
# Task 2, stage A (CPU + Ansys license): for a range of L2-error percentiles,
# draw M=1000 valid samples around each percentile's geometry and mesh+solve
# them in MAPDL -> runs/pctNNN/dataset.nc. Resumable.
#
# Run pick_percentile_cases.py (mc_percentiles_pick.slurm) FIRST.
# Split across parallel jobs (license-safe, one MAPDL server per job at a time):
#   sbatch --export=ALL,PCT=0,20,25      mc_percentiles_ansys.slurm
#   sbatch --export=ALL,PCT=30,45,50     mc_percentiles_ansys.slurm
#   sbatch --export=ALL,PCT=60,75,80,100 mc_percentiles_ansys.slurm
# Submit FROM pipeline/.
# ---------------------------------------------------------------------------
export ANSYSLMD_LICENSE_FILE=1055@cclicserver.iitm.ac.in
export ANSYSLI_SERVERS=2325@cclicserver.iitm.ac.in
export PYMAPDL_GRPC_TRANSPORT=insecure

A=/home/apps/iitms/ansys2024r1/ansys_inc/v241
export LD_LIBRARY_PATH=$HOME/ansys_xlibs/lib:$A/ansys/syslib/ubuntu:$A/Electronics/Linux64/defer:$A/polyflow/polyflow24.1.0/lnamd64/libs:$A/tp/qt/5.9.6/linx64/lib:$A/Framework/bin/Linux64/Mesa:$A/Framework/bin/Linux64:$LD_LIBRARY_PATH

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python

PCT=${PCT:-all}
M=${M:-1000}
PORT=$((50000 + SLURM_JOB_ID % 2000))   # unique-ish per job to avoid port clashes
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "=== MC percentiles (Ansys) PCT=$PCT  M=$M on $(hostname)  port=$PORT ==="
$PY run_mc_percentiles.py --stage ansys --percentiles "$PCT" -m "$M" \
    --exec-file "$A/ansys/bin/ansys241" --nproc 4 \
    --scratch "/tmp/mc_pct_$SLURM_JOB_ID" --port "$PORT"
echo "=== done PCT=$PCT ==="
