#!/bin/bash
#SBATCH --job-name=gaot_montecarlo
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=montecarlo.%J.out
#SBATCH --error=montecarlo.%J.err
# ---------------------------------------------------------------------------
# Monte Carlo uncertainty study (Ansys stage) on PARAM Shakti.
# USER-SPECIFIED input Normals: edit mc_input_dist.json with the mean/std for
# a, b, x, y. Draws M valid in-domain samples, meshes 1.0mm + solves in MAPDL,
# writes dataset.nc. Submit from this pipeline/ folder:
#
#   sbatch --export=ALL,DIST=mc_input_dist.json,M=1000,NAME=mc1 montecarlo_shakti.slurm
#
#   DIST  path to the input-distribution JSON (default mc_input_dist.json)
#   M     number of Monte Carlo samples       (default 1000)
#   NAME  output run name                      (default mc_job<jobid>)
# Output: runs/<NAME>/dataset.nc  (+ dist_params.json, mc_geometry.csv)
#
# Same verified Shakti recipe as gaot_pipeline_shakti.slurm (Ansys 2024R1,
# license 1055@cclicserver, LD_LIBRARY_PATH for MAPDL's libs; MAPDL launched via
# its own gRPC server in montecarlo_run_shakti.py because launch_mapdl() scrubs it).
# ---------------------------------------------------------------------------

export ANSYSLMD_LICENSE_FILE=1055@cclicserver.iitm.ac.in
export ANSYSLI_SERVERS=2325@cclicserver.iitm.ac.in
export PYMAPDL_GRPC_TRANSPORT=insecure

A=/home/apps/iitms/ansys2024r1/ansys_inc/v241
export LD_LIBRARY_PATH=$HOME/ansys_xlibs/lib:$A/ansys/syslib/ubuntu:$A/Electronics/Linux64/defer:$A/polyflow/polyflow24.1.0/lnamd64/libs:$A/tp/qt/5.9.6/linx64/lib:$A/Framework/bin/Linux64/Mesa:$A/Framework/bin/Linux64:$LD_LIBRARY_PATH

PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python

DIST=${DIST:-mc_input_dist.json}
M=${M:-1000}
NAME=${NAME:-mc_job$SLURM_JOB_ID}
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "cuda-free CPU job on $(hostname); DIST=$DIST M=$M NAME=$NAME"
$PY montecarlo_run_shakti.py --dist-file "$DIST" -m "$M" --name "$NAME" \
    --seed "$SLURM_JOB_ID" \
    --exec-file "$A/ansys/bin/ansys241" --nproc 4 \
    --scratch "/tmp/mc_pipe_$SLURM_JOB_ID" --port 50098
