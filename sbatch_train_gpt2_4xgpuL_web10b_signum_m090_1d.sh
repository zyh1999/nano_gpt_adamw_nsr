#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_l4_web10b_signum
#SBATCH -A gpu-aifun
#SBATCH -p gpuL
#SBATCH --gres=gpu:4
#SBATCH -c 32
#SBATCH --mem=192G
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

torchrun --standalone --nnodes=1 --nproc_per_node=4 train.py   config/train_gpt2_4xl40_align.py   --dataset=fineweb10B   --wandb_project=nanogpt_web10B   --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-4xl40-signum-m090-m16a32   --wandb_run_name=web10b_gpt2small_4xl40_signum_m090_m16a32   --optimizer_name=signum   --optimizer_momentum=0.9   --learning_rate=0.001   --weight_decay=0.1   --beta1=0.9   --beta2=0.95   --batch_size=16   --gradient_accumulation_steps=32   --block_size=1024   --max_iters=19073   --warmup_iters=1024   --lr_decay_iters=3000   --lr_scheduler=wsd
