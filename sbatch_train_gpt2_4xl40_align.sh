#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_4xl40
#SBATCH -p gpuL
#SBATCH --gres=gpu:4
#SBATCH -c 16
#SBATCH --mem=240G
#SBATCH -t 1-00:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err

set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /scratch/h99859yz/nanoGPT
export WANDB_RUN_NAME=qwen_compat_gpt2small_4xl40_b090095
export OMP_NUM_THREADS=8

torchrun --standalone --nnodes=1 --nproc_per_node=4 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-4xl40-b090095 \
  --wandb_run_name=qwen_compat_gpt2small_4xl40_b090095
