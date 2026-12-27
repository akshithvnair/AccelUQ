#!/bin/bash
#SBATCH --job-name=gaot_pipeline
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=pipeline.%J.out
#SBATCH --error=pipeline.%J.err
# ---------------------------------------------------------------------------
# GAOT automation pipeline (Ansys stage) on PARAM Shakti.
# Generate N random ellipses, mesh at 1.0mm + solve in MAPDL, write dataset.nc.
# Submit from this pipeline/ folder:   sbatch --export=ALL,N=<n> gaot_pipeline_shakti.slurm
#   (N defaults to 3 if unset). Output: runs/job<jobid>/dataset.nc
#
# Uses the verified Shakti recipe: Ansys 2024R1 at /home/apps/iitms, license
# 1055@cclicserver, and the system libs MAPDL needs (conda X11/Mesa env
# ~/ansys_xlibs + Ansys-bundled libXp/libXm/libpng12/libjpeg). MAPDL is launched
# by starting its gRPC server ourselves (pipeline_run_shakti.py) because
# pymapdl's launch_mapdl() scrubs LD_LIBRARY_PATH.
# ---------------------------------------------------------------------------

export ANSYSLMD_LICENSE_FILE=1055@cclicserver.iitm.ac.in
export PYMAPDL_GRPC_TRANSPORT=insecure

A=/home/apps/iitms/ansys2024r1/ansys_inc/v241
export LD_LIBRARY_PATH=$HOME/ansys_xlibs/lib:$A/ansys/syslib/ubuntu:$A/Electronics/Linux64/defer:$A/polyflow/polyflow24.1.0/lnamd64/libs:$A/tp/qt/5.9.6/linx64/lib:$A/Framework/bin/Linux64/Mesa:$A/Framework/bin/Linux64:$LD_LIBRARY_PATH

# module load does NOT work in Shakti batch jobs (lmod not initialized); call the
# env python by full path -- its user-site sees the ~/.local pymapdl we installed.
PY=/home/apps/MLDL/DL-CondaPy3/envs/Pytorch-gpu/bin/python

N=${N:-3}
cd "$SLURM_SUBMIT_DIR" || exit 1

echo "cuda-free CPU job on $(hostname); N=$N"
$PY pipeline_run_shakti.py -n "$N" --name "job$SLURM_JOB_ID" --seed "$SLURM_JOB_ID" \
    --exec-file "$A/ansys/bin/ansys241" --nproc 4 \
    --scratch "/tmp/mapdl_pipe_$SLURM_JOB_ID" --port 50098
