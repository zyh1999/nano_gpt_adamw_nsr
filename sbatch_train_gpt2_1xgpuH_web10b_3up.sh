#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h_web10b3
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --qos=gpu-h200-fse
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
  --dataset=fineweb10B
  --wandb_project=nanogpt_web10B
  --batch_size=8
  --gradient_accumulation_steps=64
  --max_iters=10000
  --warmup_iters=1024
  --lr_decay_iters=3000
  --lr_scheduler=wsd
)

python train.py "${COMMON_ARGS[@]}" \
  --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-h100-adamwours-b090095-m8a64 \
  --wandb_run_name=web10b_gpt2small_h100_adamwours_b090095_m8a64 \
  --optimizer_name=custom_adamw \
  --optimizer_state_dtype=float32 \
  --optimizer_compute_dtype=float32 \
  --learning_rate=0.003 \
  --weight_decay=0.1 \
  --beta1=0.9 \
  --beta2=0.95 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_web10b3_ours_${SLURM_JOB_ID}.log 2>&1 &
PID1=$!

python train.py "${COMMON_ARGS[@]}" \
  --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-h100-signum-m090-m8a64 \
  --wandb_run_name=web10b_gpt2small_h100_signum_m090_m8a64 \
  --optimizer_name=signum \
  --optimizer_momentum=0.9 \
  --learning_rate=0.001 \
  --weight_decay=0.1 \
  --beta1=0.9 \
  --beta2=0.95 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_web10b3_signum_${SLURM_JOB_ID}.log 2>&1 &
PID2=$!

python train.py "${COMMON_ARGS[@]}" \
  --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-h100-adammini-c8-m8a64 \
  --wandb_run_name=web10b_gpt2small_h100_adammini_c8_m8a64 \
  --optimizer_name=adam_mini \
  --learning_rate=0.003 \
  --weight_decay=0.1 \
  --beta1=0.9 \
  --beta2=0.95 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_web10b3_adammini_${SLURM_JOB_ID}.log 2>&1 &
PID3=$!

echo "PID1=$PID1 ours_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_web10b3_ours_${SLURM_JOB_ID}.log"
echo "PID2=$PID2 signum_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_web10b3_signum_${SLURM_JOB_ID}.log"
echo "PID3=$PID3 adammini_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_web10b3_adammini_${SLURM_JOB_ID}.log"

wait $PID1
S1=$?
wait $PID2
S2=$?
wait $PID3
S3=$?
echo "EXIT_CODES ours=$S1 signum=$S2 adammini=$S3"
exit $(( S1 != 0 || S2 != 0 || S3 != 0 ))
