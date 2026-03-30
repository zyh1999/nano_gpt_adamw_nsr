#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_a_webmix
#SBATCH -A gpu-aifun
#SBATCH -p gpuA
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 1-00:00:00
#SBATCH -o /scratch/h99859yz/nanoGPT/logs/%x_%j.out
#SBATCH -e /scratch/h99859yz/nanoGPT/logs/%x_%j.err
set -euo pipefail
mkdir -p /scratch/h99859yz/nanoGPT/logs
source /mnt/iusers01/fatpou01/compsci01/h99859yz/miniconda3/etc/profile.d/conda.sh
conda activate /scratch/h99859yz/conda/envs/nanogpt-gpu
cd /mnt/iusers01/fatpou01/compsci01/h99859yz/scratch/nanoGPT
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0

COMMON_ARGS=(
  config/train_gpt2_4xl40_align.py
  --batch_size=8
  --gradient_accumulation_steps=64
  --max_iters=10000
  --warmup_iters=1024
  --lr_decay_iters=3000
  --lr_scheduler=wsd
)

python train.py "${COMMON_ARGS[@]}" \
  --dataset=fineweb10B \
  --wandb_project=nanogpt_web10B \
  --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-a100-adamwnsr-fp8e4m3-b0909-m8a64 \
  --wandb_run_name=web10b_gpt2small_a100_adamwnsr_fp8e4m3_b0909_m8a64 \
  --optimizer_name=adamw_nsr \
  --optimizer_y_dtype=float32 \
  --optimizer_fp8_format=float8_e4m3fn \
  --optimizer_y_max=400.0 \
  --learning_rate=0.003 \
  --weight_decay=0.1 \
  --beta1=0.9 \
  --beta2=0.9 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_a_webmix_nsrfp8_${SLURM_JOB_ID}.log 2>&1 &
PID1=$!

python train.py "${COMMON_ARGS[@]}" \
  --dataset=finewebedu10B \
  --wandb_project=nanogpt \
  --out_dir=/scratch/h99859yz/nanoGPT/out-webedu10b-gpt2small-a100-signum-m090-noscale-m8a64 \
  --wandb_run_name=webedu10b_gpt2small_a100_signum_m090_noscale_m8a64 \
  --optimizer_name=signum \
  --optimizer_momentum=0.9 \
  --learning_rate=0.001 \
  --weight_decay=0.1 \
  --beta1=0.9 \
  --beta2=0.95 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_a_webmix_signum_${SLURM_JOB_ID}.log 2>&1 &
PID2=$!

echo "PID1=$PID1 nsrfp8_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_a_webmix_nsrfp8_${SLURM_JOB_ID}.log"
echo "PID2=$PID2 signum_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_a_webmix_signum_${SLURM_JOB_ID}.log"

wait $PID1
S1=$?
wait $PID2
S2=$?
echo "EXIT_CODES nsrfp8=$S1 signum=$S2"
exit $(( S1 != 0 || S2 != 0 ))
