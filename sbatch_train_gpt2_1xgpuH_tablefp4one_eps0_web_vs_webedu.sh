#!/usr/bin/env bash
#SBATCH -J ngpt_gpt2_h_t1e0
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
  --optimizer_name=adamw_nsr_tablefp4_one
  --optimizer_eps=0
  --learning_rate=0.003
  --weight_decay=0.1
  --beta1=0.92
  --beta2=0.92
  --batch_size=16
  --gradient_accumulation_steps=32
  --max_iters=10000
  --warmup_iters=1024
  --lr_decay_iters=3000
  --lr_scheduler=wsd
)

python train.py "${COMMON_ARGS[@]}" \
  --dataset=fineweb10B \
  --wandb_project=nanogpt_web10B \
  --out_dir=/scratch/h99859yz/nanoGPT/out-web10b-gpt2small-h100-tablefp4one-eps0-b092092-m16a32 \
  --wandb_run_name=web10b_gpt2small_h100_tablefp4one_eps0_b092092_m16a32 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_t1e0_web_${SLURM_JOB_ID}.log 2>&1 &
PID1=$!

python train.py "${COMMON_ARGS[@]}" \
  --dataset=finewebedu10B \
  --wandb_project=nanogpt \
  --out_dir=/scratch/h99859yz/nanoGPT/out-webedu10b-gpt2small-h100-tablefp4one-eps0-b092092-m16a32 \
  --wandb_run_name=webedu10b_gpt2small_h100_tablefp4one_eps0_b092092_m16a32 \
  > /scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_t1e0_webedu_${SLURM_JOB_ID}.log 2>&1 &
PID2=$!

echo "PID1=$PID1 web10b_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_t1e0_web_${SLURM_JOB_ID}.log"
echo "PID2=$PID2 webedu10b_log=/scratch/h99859yz/nanoGPT/logs/ngpt_gpt2_h_t1e0_webedu_${SLURM_JOB_ID}.log"

wait $PID1
S1=$?
wait $PID2
S2=$?
echo "EXIT_CODES web10b=$S1 webedu10b=$S2"
exit $(( S1 != 0 || S2 != 0 ))
