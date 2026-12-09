#!/bin/bash
# LesionLocator on the crops made by make_ll_crops.py. One array task = one patient (all its lesion crops).
#   N=$(wc -l < crops_ll/box/patients.txt)
#   sbatch --array=0-$((N-1))%5 --export=ALL,MODE=box jobs/ll_crops.sh
# Finished lesions are skipped, so the same command can be resubmitted.
#SBATCH --job-name=ll_crops
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/helios/home/melles/ML_project/work_v02/logs/%x_%A_%a.out

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate lesionlocator

MODE=${MODE:-box}
ROOT=/gpfs/helios/home/melles/ML_project/work_v02
CROPS=$ROOT/crops_ll/$MODE
OUT=$ROOT/results/ll_crops/$MODE
CKPT=$ROOT/checkpoints/LesionLocatorCheckpoint

PID=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $CROPS/patients.txt)
echo "task $SLURM_ARRAY_TASK_ID: patient $PID, mode $MODE, started $(date)"

for D in $CROPS/${PID}_L*/; do
    NAME=$(basename "$D")
    if ls $OUT/$NAME/*_lesion_*.nii.gz > /dev/null 2>&1; then
        echo "$NAME: done before, skipped"; continue
    fi
    BL=$(ls $D/*_BL_img_*.nii.gz); FU=$(ls $D/*_FU_img_*.nii.gz); MSK=$(ls $D/*_BL_mask_*.nii.gz)
    echo "--- $NAME"
    LesionLocator_track -bl $BL -fu $FU -p $MSK -t prev_mask -o $OUT/$NAME -m $CKPT \
        || echo "!! $NAME failed"
done
echo "finished $PID at $(date)"
