#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h2_web10b_ours
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --qos=gpu-h200-fse
#SBATCH --gres=gpu:2
#SBATCH -c 16
#SBATCH --mem=144G
#SBATCH -t 1-00:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /mnt/iusers01/fatpou01/compsci01/h99859yz/scratch/nanoGPT
export OMP_NUM_THREADS=8
python3 -m py_compile train.py model.py optim.py

torchrun --standalone --nnodes=1 --nproc_per_node=2 train.py   config/train_gpt2_4xl40_align.py   --dataset=fineweb10B   --wandb_project=nanogpt_web10B   --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-2xh100-adamwours-b09095-m64a8   --wandb_run_name=web10b_gpt2small_2xh100_adamwours_b09095_m64a8   --optimizer_name=custom_adamw   --optimizer_state_dtype=float32   --optimizer_compute_dtype=float32   --learning_rate=0.003   --weight_decay=0.1   --beta1=0.9   --beta2=0.95   --batch_size=64   --gradient_accumulation_steps=8   --block_size=1024   --max_iters=19073   --warmup_iters=1024   --lr_decay_iters=3000   --lr_scheduler=wsd
