#!/bin/bash
#SBATCH -J nanogpt_h200_align
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 2-00:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err

set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs

source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu

cd /scratch/h99859yz/nanoGPT
export HF_HOME=/scratch/h99859yz/hf_cache
export HF_DATASETS_CACHE=/scratch/h99859yz/hf_cache/datasets
export HUGGINGFACE_HUB_CACHE=/scratch/h99859yz/hf_cache/hub
export PYTHONUNBUFFERED=1

nvidia-smi
python train.py config/train_h200_align.py
