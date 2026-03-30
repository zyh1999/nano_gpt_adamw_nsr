# single-H200 alignment config (approximate to 8-GPU recipe)
out_dir = 'out-h200-align'
wandb_log = True
wandb_project = 'owt'
wandb_run_name = 'modded-gpt2-small-h200-1gpu'

dataset = 'fineweb10B'
init_from = 'scratch'

# model: GPT-2 small / modded-gpt2-small baseline
n_layer = 12
n_head = 12
n_embd = 768
block_size = 1024
bias = False
dropout = 0.0

# optimizer
optimizer_name = 'custom_adamw'
optimizer_state_dtype = 'float32'
optimizer_compute_dtype = 'float32'
use_fused_adamw = False
learning_rate = 0.003
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# single gpu batch alignment: 16 * 32 * 1 = 512 sequences/update
batch_size = 16
gradient_accumulation_steps = 32

max_iters = 10000
lr_scheduler = 'wsd'
decay_lr = True
warmup_iters = 1024
lr_decay_iters = 3000
min_lr = 0.0003

eval_interval = 250
eval_iters = 50
log_interval = 10
always_save_checkpoint = True

# system
device = 'cuda'
dtype = 'bfloat16'
compile = True
