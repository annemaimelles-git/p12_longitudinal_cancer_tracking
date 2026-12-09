#!/bin/bash
#SBATCH --job-name=ll_probs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=/gpfs/helios/home/melles/ML_project/work_v02/logs/%x_%A_%a.out
set -e
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate lesionlocator
export LL_SAVE_PROBS=1

DATA=/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT/inputsTr
CKPT=/gpfs/helios/home/melles/ML_project/work_v02/checkpoints/LesionLocatorCheckpoint
PIDS=(0e01938fc4 2ba100d604)
PID=${PIDS[$SLURM_ARRAY_TASK_ID]}
OUT=/gpfs/helios/home/melles/ML_project/work_v02/results/ll_probs/$PID

PAIRS=$(python - "$DATA/$PID.csv" << 'PYEOF'
import csv, sys
pairs = set()
for r in csv.DictReader(open(sys.argv[1])):
    if not r["img_id_bl"].strip():
        continue
    bl = int(float(r["img_id_bl"]))
    fu = int(float(r["img_id_fu"])) if r["img_id_fu"].strip() else bl
    pairs.add(f"{bl:02d}:{fu:02d}")
print(" ".join(sorted(pairs)))
PYEOF
)
echo "$PID pairs: $PAIRS"
for PAIR in $PAIRS; do
    BL=${PAIR%%:*}; FU=${PAIR##*:}
    LesionLocator_track -bl $DATA/${PID}_BL_img_${BL}.nii.gz -fu $DATA/${PID}_FU_img_${FU}.nii.gz \
      -p $DATA/${PID}_BL_mask_${BL}.nii.gz -t prev_mask -o $OUT -m $CKPT
done
echo "done $(date)"
