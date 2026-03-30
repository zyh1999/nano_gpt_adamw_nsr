#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h_tfp4one0
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --qos=gpu-h200-fse
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 0-12:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /mnt/iusers01/fatpou01/compsci01/h99859yz/scratch/nanoGPT
export OMP_NUM_THREADS=8
torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --dataset=fineweb10B \
  --wandb_project=nanogpt_web10B \
  --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-h100-tablefp4one-eps0-b092092-m32a16 \
  --wandb_run_name=web10b_gpt2small_h100_tablefp4one_eps0_b092092_m32a16 \
  --optimizer_name=adamw_nsr_tablefp4_one \
  --optimizer_eps=0 \
  --learning_rate=0.003 \
  --weight_decay=0.1 \
  --beta1=0.92 \
  --beta2=0.92 \
  --batch_size=32 \
  --gradient_accumulation_steps=16 \
  --max_iters=10000 \
  --warmup_iters=1024 \
  --lr_decay_iters=3000 \
  --lr_scheduler=wsd
