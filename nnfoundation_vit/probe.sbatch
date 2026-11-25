#!/bin/bash
#SBATCH --job-name=vit_probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:b200-180g:1
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --output=/gpfs/helios/home/hellrand/nnfoundation/logs/%x_%j.out

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate nnfound
export DATA_DIR=$HOME/Longitudinal_CT
cd ~/nnfoundation/p12_longitudinal_cancer_tracking/nnfoundation_vit
python probe.py ../work_v02/lists/train_patients.txt --n-lesions 40
