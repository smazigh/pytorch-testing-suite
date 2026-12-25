#!/bin/bash
# Check every GPU of one node. Not yet run on a real Slurm cluster.
#
#   sbatch one-node.sbatch
#
# The job fails if a test fails, so 'sbatch --dependency=afterok:JOBID train.sbatch' starts your
# training only on a node that passed.

#SBATCH --job-name=torch-suite
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=torch-suite-%j.log

set -euo pipefail

# Change this line to the environment in which you installed the suite.
# shellcheck source=/dev/null
source "${TORCH_SUITE_VENV:-$HOME/torch-suite}/bin/activate"

torch-suite run --all \
    --require-gpus "${SLURM_GPUS_ON_NODE:-8}" \
    --json "torch-suite-${SLURM_JOB_ID}.json" \
    --report "torch-suite-${SLURM_JOB_ID}.md"
