import torch


class AdamMiniCoarse(torch.optim.Optimizer):
    """Coarse Adam-mini baseline with one shared second moment per row/last-dim slice."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, model_sharding=False):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.model_sharding = model_sharding

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            weight_decay = group['weight_decay']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamMiniCoarse does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if p.dim() > 1 and p.size(-1) > 32:
                        state['exp_avg_sq'] = torch.zeros(
                            p.shape[:-1] + (1,),
                            dtype=p.dtype,
                            device=p.device,
                        )
                        state['is_mini'] = True
                    else:
                        state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state['is_mini'] = False

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                if state['is_mini']:
                    grad_sq = grad.pow(2).mean(dim=-1, keepdim=True)
                    exp_avg_sq.mul_(beta2).add_(grad_sq, alpha=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr)
                else:
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr)

        return loss



class AdamMini(torch.optim.Optimizer):
    """Adam-mini inspired optimizer with chunk-wise second moment sharing.

    For large 2D+ tensors, the second moment is shared in chunk_size groups along
    the last dimension. Smaller tensors keep standard elementwise Adam behavior.
    Weight decay is decoupled AdamW-style.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, model_sharding=False, chunk_size=8):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if chunk_size <= 0:
            raise ValueError(f"Invalid chunk_size value: {chunk_size}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            chunk_size=chunk_size,
        )
        super().__init__(params, defaults)
        self.model_sharding = model_sharding

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            weight_decay = group['weight_decay']
            eps = group['eps']
            chunk_size = group['chunk_size']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamMini does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if p.dim() > 1 and p.size(-1) > 32:
                        n_chunks = (p.size(-1) + chunk_size - 1) // chunk_size
                        state['exp_avg_sq'] = torch.zeros(
                            p.shape[:-1] + (n_chunks,),
                            dtype=p.dtype,
                            device=p.device,
                        )
                        state['is_mini'] = True
                    else:
                        state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state['is_mini'] = False

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                if state['is_mini']:
                    last_dim = grad.size(-1)
                    n_chunks = exp_avg_sq.size(-1)
                    flat_grad = grad.reshape(-1, last_dim)
                    chunk_means = []
                    for i in range(n_chunks):
                        start = i * chunk_size
                        end = min((i + 1) * chunk_size, last_dim)
                        chunk_means.append(flat_grad[:, start:end].pow(2).mean(dim=-1, keepdim=True))
                    grad_sq = torch.cat(chunk_means, dim=-1).reshape(exp_avg_sq.shape)
                    exp_avg_sq.mul_(beta2).add_(grad_sq, alpha=1.0 - beta2)
                    denom_chunks = exp_avg_sq.sqrt().add_(eps)
                    denom = torch.repeat_interleave(denom_chunks, chunk_size, dim=-1)[..., :last_dim]
                    p.addcdiv_(exp_avg, denom, value=-lr)
                else:
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr)

        return loss
