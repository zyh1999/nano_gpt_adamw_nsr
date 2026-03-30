#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h_oursf8s
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --qos=gpu-h200-fse
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 24:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /mnt/iusers01/fatpou01/compsci01/h99859yz/scratch/nanoGPT
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0

python train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-h100-adamwours-fp8e4m3-scaled-b092092-24h \
  --wandb_run_name=qwen_compat_gpt2small_h100_adamwours_fp8e4m3_scaled_b092092_24h \
  --batch_size=64 \
  --gradient_accumulation_steps=8 \
  --beta1=0.92 \
  --beta2=0.92 \
  --optimizer_name=custom_adamw_pertensor_fp8 \
  --optimizer_fp8_format=float8_e4m3fn
