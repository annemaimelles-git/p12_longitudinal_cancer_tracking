#!/bin/bash
#SBATCH --job-name=vit_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --time=00:20:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=/gpfs/helios/home/hellrand/nnfoundation/logs/%x_%j.out

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate nnfound
cd ~/nnfoundation/p12_longitudinal_cancer_tracking/nnfoundation_vit
python smoke_test.py
