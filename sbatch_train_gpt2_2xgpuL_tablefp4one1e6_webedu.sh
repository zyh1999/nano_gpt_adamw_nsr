#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_l_t1m_edu
#SBATCH -A MLMI-federated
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
torchrun --standalone --nnodes=1 --nproc_per_node=2 train.py config/train_gpt2_4xl40_align.py \
  --dataset=finewebedu10B \
  --wandb_project=nanogpt \
  --out_dir=/scratch/h99859yz/nanoGPT/out-webedu10b-gpt2small-2xL40-tablefp4one1e6-b092092-m2a128 \
  --wandb_run_name=webedu10b_gpt2small_2xL40_tablefp4one1e6_b092092_m2a128 \
  --optimizer_name=adamw_nsr_tablefp4_one \
  --learning_rate=0.003 \
  --weight_decay=0.1 \
  --beta1=0.92 \
  --beta2=0.92 \
  --batch_size=2 \
  --gradient_accumulation_steps=128 \
  --max_iters=10000 \
  --warmup_iters=1024 \
  --lr_decay_iters=3000 \
  --lr_scheduler=wsd
