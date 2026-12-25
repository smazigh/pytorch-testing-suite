#!/bin/bash
# Check the GPUs of several nodes and the network between them.
# Not yet run on a real Slurm cluster.
#
#   sbatch --nodes=4 several-nodes.sbatch
#
# Submit it from a folder that all nodes share: the sharded checkpoint test writes there.

#SBATCH --job-name=torch-suite
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=torch-suite-%j.log

set -euo pipefail

# Change this line to the environment in which you installed the suite.
# shellcheck source=/dev/null
source "${TORCH_SUITE_VENV:-$HOME/torch-suite}/bin/activate"

first_node=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
gpus=${SLURM_GPUS_ON_NODE:-8}

# One task for each node: torchrun starts one process for each GPU on it.
srun torchrun \
    --nnodes="$SLURM_JOB_NUM_NODES" \
    --nproc-per-node="$gpus" \
    --rdzv-id="$SLURM_JOB_ID" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$first_node:29500" \
    -m torch_suite run --all \
    --require-gpus "$gpus" \
    --workdir "$SLURM_SUBMIT_DIR" \
    --json "torch-suite-${SLURM_JOB_ID}.json" \
    --report "torch-suite-${SLURM_JOB_ID}.md"
