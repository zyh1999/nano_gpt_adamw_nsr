#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_l_signum
#SBATCH -A gpu-aifun
#SBATCH -p gpuL
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1-00:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /mnt/iusers01/fatpou01/compsci01/h99859yz/scratch/nanoGPT
export OMP_NUM_THREADS=8

torchrun --standalone --nproc_per_node=2 train.py \
  config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-2xgpul-signum-b090-1d \
  --wandb_run_name=qwen_compat_gpt2small_2xgpul_signum_b090_1d \
  --batch_size=2 \
  --gradient_accumulation_steps=8 \
  --optimizer_name=signum \
  --optimizer_momentum=0.9 \
  --max_iters=50000 \
  --lr_decay_iters=50000
