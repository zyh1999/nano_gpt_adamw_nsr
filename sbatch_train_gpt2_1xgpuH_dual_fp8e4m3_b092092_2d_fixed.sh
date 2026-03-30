#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h_dualf8_fix
#SBATCH -A gpu-h200-fse-pgdr
#SBATCH -p gpuH
#SBATCH --qos=gpu-h200-fse
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 12:00:00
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
  --batch_size=32
  --gradient_accumulation_steps=16
  --beta1=0.92
  --beta2=0.92
)

python train.py "${COMMON_ARGS[@]}" \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-a100-adamwours-fp8e4m3-b092092-dual-fixed \
  --wandb_run_name=qwen_compat_gpt2small_a100_adamwours_fp8e4m3_b092092_dual_fixed \
  --optimizer_name=custom_adamw_pertensor_fp8 \
  --optimizer_fp8_format=float8_e4m3fn \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_dualf8_fix_ours_${SLURM_JOB_ID}.log 2>&1 &
PID1=$!

python train.py "${COMMON_ARGS[@]}" \
  --out_dir=/scratch/h99859yz/nanoGPT/out-qwen-compat-gpt2small-a100-adamwnsr-fp8e4m3-b092092-dual-fixed \
  --wandb_run_name=qwen_compat_gpt2small_a100_adamwnsr_fp8e4m3_b092092_dual_fixed \
  --optimizer_name=adamw_nsr \
  --optimizer_y_dtype=float32 \
  --optimizer_fp8_format=float8_e4m3fn \
  --optimizer_y_max=400.0 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_dualf8_fix_nsr_${SLURM_JOB_ID}.log 2>&1 &
PID2=$!

echo "PID1=$PID1 ours_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_dualf8_fix_ours_${SLURM_JOB_ID}.log"
echo "PID2=$PID2 nsr_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_dualf8_fix_nsr_${SLURM_JOB_ID}.log"

wait $PID1
S1=$?
wait $PID2
S2=$?
echo "EXIT_CODES ours=$S1 nsr=$S2"
exit $(( S1 != 0 || S2 != 0 ))
