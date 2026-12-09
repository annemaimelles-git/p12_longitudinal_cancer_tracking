#!/bin/bash
# Step 1 as a Slurm job array: one array task = one patient (all its BL and FU scans).
# Patients that are already done are skipped, so the same command can simply be resubmitted.
#
#   test run, first 10 training patients:   sbatch --array=0-9 segment_anatomy.sh
#   all train + val patients (270):         sbatch --array=0-269%1 segment_anatomy.sh
#   the 30 test patients:                    sbatch --array=0-29%1 segment_anatomy.sh --splits test
#   (%1 = one task at a time, i.e. one A100; raise it if more GPUs may be used)
#
#SBATCH --job-name=totalseg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/helios/home/oskartel/ML_project/work_v02/logs/totalseg/totalseg_%A_%a.out

module load miniconda3/25.5.1
source activate totalseg

cd "$HOME/ML_project/work_v02/landmark_box"
echo "task $SLURM_ARRAY_TASK_ID on $(hostname), $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
python segment_anatomy.py --task-index "$SLURM_ARRAY_TASK_ID" "$@"
