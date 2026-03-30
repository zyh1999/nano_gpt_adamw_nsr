#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h100_ours_2up
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu-h200-fse
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 0-12:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /scratch/h99859yz/nanoGPT
export OMP_NUM_THREADS=4

python3 -m py_compile train.py model.py optim.py

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-h100-adamwours-b0909-12h-rerun \
  --wandb_run_name=qwen_compat_gpt2small_h100_adamwours_b0909_12h_rerun \
  --optimizer_name=custom_adamw \
  --optimizer_state_dtype=float32 \
  --optimizer_compute_dtype=float32 \
  --beta1=0.9 \
  --beta2=0.9 \
  > /scratch/h99859yz/nanoGPT/logs/qwen_compat_gpt2small_h100_adamwours_b0909_12h_rerun_${SLURM_JOB_ID}.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-h100-adamwours-b09095-12h-rerun \
  --wandb_run_name=qwen_compat_gpt2small_h100_adamwours_b09095_12h_rerun \
  --optimizer_name=custom_adamw \
  --optimizer_state_dtype=float32 \
  --optimizer_compute_dtype=float32 \
  --beta1=0.9 \
  --beta2=0.95 \
  > /scratch/h99859yz/nanoGPT/logs/qwen_compat_gpt2small_h100_adamwours_b09095_12h_rerun_${SLURM_JOB_ID}.log 2>&1 &
PID2=$!

echo "started PID1=$PID1 PID2=$PID2 on GPU $CUDA_VISIBLE_DEVICES"
wait $PID1 $PID2
