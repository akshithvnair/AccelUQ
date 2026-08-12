#!/bin/bash
#PBS -N gaot_ddp_4g
#PBS -q gpuq
#PBS -o logfile_ddp_4g.log
#PBS -e errorfile_ddp_4g.err
#PBS -l select=2:ncpus=4:ngpus=2
###############################################################################
# Job 3: 4 GPUs across 2 nodes (2 GPUs each) -> DDP world_size = 4.
# Multi-node is the fragile one; test Job 1 & Job 2 FIRST.
# Runs from the SHARED home dir (PBS_O_WORKDIR) so BOTH nodes see the code
# (unlike /lscratch, which is node-local). Launches torchrun on each node via ssh.
#
# NOTE: verify the hostname format PBS gives ($PBS_NODEFILE) matches what ssh /
# NCCL expect; adjust if needed.
###############################################################################
cd "$PBS_O_WORKDIR"

# --- unique node hostnames allocated to this job ---
NODES=$(sort -u "$PBS_NODEFILE")
MASTER=$(echo "$NODES" | head -1)
NNODES=$(echo "$NODES" | wc -l)
PORT=29500
echo "Nodes: $NODES | master: $MASTER | nnodes: $NNODES"

SETUP='cd '"$PBS_O_WORKDIR"' && source /lfs/sware/modules/init/bash && module purge && module load anaconda3_2023.09 && module load cuda12.1 && source /lfs/sware/anaconda3_2023.09/etc/profile.d/conda.sh && conda activate gaot && mkdir -p $HOME/cuda_driver_fix && ln -sf /usr/lib64/libcuda.so.1 $HOME/cuda_driver_fix/libcuda.so.1 && export LD_LIBRARY_PATH=$HOME/cuda_driver_fix:$LD_LIBRARY_PATH && export OMP_NUM_THREADS=1'

i=0
for node in $NODES; do
    CMD="$SETUP && torchrun --nnodes=$NNODES --node_rank=$i --nproc_per_node=2 --rdzv_backend=c10d --rdzv_id=gaot4g --rdzv_endpoint=$MASTER:$PORT main.py --config config/examples/time_indep/poisson_gauss_ddp.json"
    echo "launching node_rank=$i on $node"
    ssh -o BatchMode=yes "$node" "$CMD" > "$PBS_O_WORKDIR/live_train_ddp_4gpu_node${i}.log" 2>&1 &
    i=$((i+1))
done
wait
echo "all nodes finished"
