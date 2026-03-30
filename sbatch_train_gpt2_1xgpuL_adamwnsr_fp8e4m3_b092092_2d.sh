#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_l40_n92f8
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 2-00:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /scratch/h99859yz/nanoGPT
export OMP_NUM_THREADS=8
torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-l40-adamwnsr-fp8e4m3-b092092 \
  --wandb_run_name=qwen_compat_gpt2small_l40_adamwnsr_fp8e4m3_b092092 \
  --optimizer_name=adamw_nsr \
  --optimizer_y_dtype=float8_e4m3fn \
  --optimizer_y_max=400 \
  --beta1=0.92 \
  --beta2=0.92
