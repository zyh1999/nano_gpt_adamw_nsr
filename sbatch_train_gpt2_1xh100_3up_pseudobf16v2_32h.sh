#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h100_3up_pb16v2
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu-h200-fse
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 1-08:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /scratch/h99859yz/nanoGPT
export OMP_NUM_THREADS=2
python3 -m py_compile train.py model.py optim.py

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-gpt2small-h100-ours-b09095-pseudobf16v-32h \
  --wandb_run_name=exp_gpt2small_h100_ours_b09095_pseudobf16v_32h \
  --optimizer_name=custom_adamw_pseudobf16v \
  --beta1=0.9 --beta2=0.95 \
  --batch_size=4 --gradient_accumulation_steps=128 \
  > /scratch/h99859yz/nanoGPT/logs/exp_gpt2small_h100_ours_b09095_pseudobf16v_${SLURM_JOB_ID}.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-gpt2small-h100-ours-b092092-pseudobf16v-32h \
  --wandb_run_name=exp_gpt2small_h100_ours_b092092_pseudobf16v_32h \
  --optimizer_name=custom_adamw_pseudobf16v \
  --beta1=0.92 --beta2=0.92 \
  --batch_size=4 --gradient_accumulation_steps=128 \
  > /scratch/h99859yz/nanoGPT/logs/exp_gpt2small_h100_ours_b092092_pseudobf16v_${SLURM_JOB_ID}.log 2>&1 &
PID2=$!

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py config/train_gpt2_4xl40_align.py \
  --out_dir=/scratch/h99859yz/nanoGPT/out-gpt2small-h100-nsr-b092092-pseudobf16y-32h \
  --wandb_run_name=exp_gpt2small_h100_nsr_b092092_pseudobf16y_32h \
  --optimizer_name=adamw_nsr_pseudobf16y \
  --beta1=0.92 --beta2=0.92 \
  --batch_size=4 --gradient_accumulation_steps=128 \
  > /scratch/h99859yz/nanoGPT/logs/exp_gpt2small_h100_nsr_b092092_pseudobf16y_${SLURM_JOB_ID}.log 2>&1 &
PID3=$!

echo "started PID1=$PID1 PID2=$PID2 PID3=$PID3"
wait $PID1 $PID2 $PID3
