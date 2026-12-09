#!/bin/bash
#SBATCH --job-name=sam
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sam_%j.out
#SBATCH --error=logs/sam_%j.err
#
# Usage:
#   mkdir -p ~/ML_project/sam/logs
#   cd ~/ML_project/sam
#   sbatch tools/sam_job.sh val
#   sbatch tools/sam_job.sh train
#
# Watch it:   squeue -u $USER        tail -f logs/sam_<jobid>.out
# Kill it:    scancel <jobid>
# After:      seff <jobid>           # real memory + GPU use, to right-size next time

set -euo pipefail

SPLIT="${1:-val}"

source ~/ML_project/sam/env.sh
cd ~/ML_project/sam

echo "host     : $(hostname)"
echo "split    : ${SPLIT}"
echo "python   : $(which python)"
python -c "import torch; print('gpu      :', torch.cuda.get_device_name(0))"
echo "started  : $(date)"
echo

python tools/sam_batch.py --split="${SPLIT}"

echo
echo "finished : $(date)"