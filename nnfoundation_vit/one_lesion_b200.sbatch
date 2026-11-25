#!/bin/bash
#SBATCH --job-name=vit_one
#SBATCH --partition=gpu
#SBATCH --gres=gpu:b200-180g:1
#SBATCH --time=00:20:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=/gpfs/helios/home/hellrand/nnfoundation/logs/%x_%j.out

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate nnfound
export DATA_DIR=$HOME/Longitudinal_CT
cd ~/nnfoundation/p12_longitudinal_cancer_tracking/nnfoundation_vit
python one_lesion.py 006f52e910 1
