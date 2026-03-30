# 4x L40 aligned config for GPT-small style pretraining on fineweb10B
out_dir = "/scratch/h99859yz/nanoGPT/out-gpt2-4xl40-align"
eval_interval = 250
log_interval = 10
eval_iters = 50
eval_only = False
always_save_checkpoint = True
init_from = "scratch"

wandb_log = True
wandb_project = "nanogpt"
wandb_run_name = "gpt2-small-4xl40-align"

dataset = "finewebedu10B"

gradient_accumulation_steps = 8
batch_size = 64
block_size = 1024

n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

optimizer_name = "custom_adamw"
optimizer_state_dtype = "float32"
optimizer_compute_dtype = "float32"
optimizer_eps = 1e-8
use_fused_adamw = False

learning_rate = 0.003
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# approximate WSD via warmup + hold + decay (requires patched train.py support)
lr_scheduler = "wsd"
decay_lr = True
warmup_iters = 1024
lr_decay_iters = 3000
min_lr = 0.0003
max_iters = 10000

device = "cuda"
dtype = "bfloat16"
compile = True
