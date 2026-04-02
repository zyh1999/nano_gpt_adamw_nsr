import math
import torch


def _fp8_qmax(fp8_format: str) -> float:
    qmax = {
        'float8_e4m3fn': 448.0,
        'float8_e5m2': 57344.0,
    }.get(fp8_format)
    if qmax is None:
        raise ValueError(f'Unsupported fp8_format={fp8_format}')
    return qmax


class CustomAdamW(torch.optim.Optimizer):
    """A minimal AdamW implementation with configurable state/update precision."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 state_dtype='float32', compute_dtype='float32'):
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
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            state_dtype=state_dtype, compute_dtype=compute_dtype,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _resolve_dtype(dtype_name):
        return {
            'float32': torch.float32,
            'float16': torch.float16,
            'bfloat16': torch.bfloat16,
            'float8_e4m3fn': torch.float8_e4m3fn,
            'float8_e5m2': torch.float8_e5m2,
        }[dtype_name]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            state_dtype = self._resolve_dtype(group['state_dtype'])
            compute_dtype = self._resolve_dtype(group['compute_dtype'])

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('CustomAdamW does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=state_dtype, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, dtype=state_dtype, memory_format=torch.preserve_format)

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1
                step = state['step']

                grad_c = grad.detach().to(dtype=compute_dtype)
                param_c = p.data.detach().to(dtype=compute_dtype)
                exp_avg_c = exp_avg.to(dtype=compute_dtype)
                exp_avg_sq_c = exp_avg_sq.to(dtype=compute_dtype)

                exp_avg_c.mul_(beta1).add_(grad_c, alpha=1.0 - beta1)
                exp_avg_sq_c.mul_(beta2).addcmul_(grad_c, grad_c, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                denom = exp_avg_sq_c.sqrt() / math.sqrt(bias_correction2)
                denom.add_(eps)
                step_size = lr / bias_correction1

                if weight_decay != 0:
                    param_c.add_(param_c, alpha=-lr * weight_decay)
                param_c.addcdiv_(exp_avg_c, denom, value=-step_size)

                p.data.copy_(param_c.to(dtype=p.data.dtype))
                exp_avg.copy_(exp_avg_c.to(dtype=state_dtype))
                exp_avg_sq.copy_(exp_avg_sq_c.to(dtype=state_dtype))

        return loss




class CustomAdamWPerTensorFP8(torch.optim.Optimizer):
    """AdamW variant: exp_avg/exp_avg_sq kept in fp32 storage, but fake-quantized
    through FP8 with simplest per-tensor absmax scaling before/after update."""

    _QMAX = {
        "float8_e4m3fn": 448.0,
        "float8_e5m2": 57344.0,
    }

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 fp8_format="float8_e4m3fn"):
        if fp8_format not in self._QMAX:
            raise ValueError(f"Unsupported fp8_format={fp8_format}; expected one of {list(self._QMAX)}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fp8_format=fp8_format)
        super().__init__(params, defaults)

    @staticmethod
    def _fake_quant_per_tensor_fp8(x: torch.Tensor, fp8_format: str) -> torch.Tensor:
        qdtype = getattr(torch, fp8_format)
        qmax = _fp8_qmax(fp8_format)
        amax = x.abs().max().clamp_min(1e-12)
        scale = qmax / amax
        return (x * scale).to(qdtype).float() / scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            fp8_format = group['fp8_format']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('CustomAdamWPerTensorFP8 does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32)
                    state['exp_avg_sq'] = torch.zeros_like(p, dtype=torch.float32)

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)

                qmax = _fp8_qmax(fp8_format)
                exp_avg_q = self._fake_quant_per_tensor_fp8(exp_avg, fp8_format)
                exp_avg_sq_q = self._fake_quant_per_tensor_fp8(exp_avg_sq, fp8_format)

                exp_avg_q.mul_(beta1).add_(grad_fp32, alpha=1 - beta1)
                exp_avg_sq_q.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1 - beta2)

                exp_avg_q = torch.nan_to_num(exp_avg_q, nan=0.0, posinf=qmax, neginf=-qmax).clamp(min=-qmax, max=qmax)
                exp_avg_sq_q = torch.nan_to_num(exp_avg_sq_q, nan=qmax, posinf=qmax, neginf=0.0).clamp(min=0.0, max=qmax)

                exp_avg_q = self._fake_quant_per_tensor_fp8(exp_avg_q, fp8_format)
                exp_avg_sq_q = self._fake_quant_per_tensor_fp8(exp_avg_sq_q, fp8_format)

                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                denom = exp_avg_sq_q.sqrt() / math.sqrt(bias_correction2)
                denom.add_(eps)
                step_size = lr / bias_correction1

                if weight_decay != 0:
                    param_fp32.add_(param_fp32, alpha=-lr * weight_decay)
                param_fp32.addcdiv_(exp_avg_q, denom, value=-step_size)

                exp_avg.copy_(exp_avg_q)
                exp_avg_sq.copy_(exp_avg_sq_q)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss


class CustomAdamWExpAvgSqPerTensorFP8(torch.optim.Optimizer):
    """AdamW variant where exp_avg stays fp32, while exp_avg_sq is stored as
    per-tensor scaled FP8 (default e5m2). All optimizer math is done in fp32.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0,
                 fp8_format="float8_e5m2"):
        if fp8_format not in {"float8_e4m3fn", "float8_e5m2"}:
            raise ValueError(f"Unsupported fp8_format={fp8_format}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fp8_format=fp8_format)
        super().__init__(params, defaults)

    @staticmethod
    def _quantize_per_tensor_fp8(x: torch.Tensor, fp8_format: str):
        qdtype = getattr(torch, fp8_format)
        qmax = _fp8_qmax(fp8_format)
        amax = x.abs().max().clamp_min(1e-12)
        scale = amax / qmax
        x_q = (x / scale).to(qdtype)
        return x_q, scale.to(dtype=torch.float32)

    @staticmethod
    def _dequantize_per_tensor_fp8(x_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x_q.float() * scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']
            fp8_format = group['fp8_format']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('CustomAdamWExpAvgSqPerTensorFP8 does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
                    state['exp_avg_sq_q'] = torch.zeros_like(p, dtype=getattr(torch, fp8_format), memory_format=torch.preserve_format)
                    state['exp_avg_sq_scale'] = torch.tensor(1.0, dtype=torch.float32, device=p.device)

                exp_avg = state['exp_avg']
                exp_avg_sq_q = state['exp_avg_sq_q']
                exp_avg_sq_scale = state['exp_avg_sq_scale']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)
                exp_avg_fp32 = exp_avg
                exp_avg_sq_fp32 = self._dequantize_per_tensor_fp8(exp_avg_sq_q, exp_avg_sq_scale)

                exp_avg_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                denom = exp_avg_sq_fp32.sqrt() / math.sqrt(bias_correction2)
                denom.add_(eps)
                step_size = lr / bias_correction1

                if weight_decay != 0:
                    param_fp32.add_(param_fp32, alpha=-lr * weight_decay)
                param_fp32.addcdiv_(exp_avg_fp32, denom, value=-step_size)

                exp_avg_sq_q_new, exp_avg_sq_scale_new = self._quantize_per_tensor_fp8(exp_avg_sq_fp32, fp8_format)
                exp_avg_sq_q.copy_(exp_avg_sq_q_new)
                exp_avg_sq_scale.copy_(exp_avg_sq_scale_new)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss


class AdamW_NSR(torch.optim.Optimizer):
    """AdamW y_t / NSR-style variant with equal betas and post-hoc bad-value masking.
    When fp8_format is set, y_t uses fp8-aware clipping/quantization thresholds.
    """

    def __init__(self, params, lr=1e-3, betas=(0.92, 0.92), eps=1e-8, weight_decay=0.0,
                 y_dtype='float32', y_max=400.0, fp8_format=None):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if betas[0] != betas[1]:
            raise ValueError(f"AdamW_NSR requires equal betas, got betas={betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            y_dtype=y_dtype,
            y_max=float(y_max),
            fp8_format=fp8_format,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _resolve_dtype(dtype_name):
        return {
            'float32': torch.float32,
            'float16': torch.float16,
            'bfloat16': torch.bfloat16,
        }[dtype_name]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta = group['betas'][0]
            eps = group['eps']
            weight_decay = group['weight_decay']
            y_dtype = self._resolve_dtype(group['y_dtype'])
            y_max = group['y_max']
            fp8_format = group.get('fp8_format', None)
            if fp8_format is not None:
                fp8_qmax = _fp8_qmax(fp8_format)
                y_clip_max = min(float(y_max), float(fp8_qmax))
            else:
                fp8_qmax = None
                y_clip_max = float(y_max)

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamW_NSR does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
                    state['y_t'] = torch.zeros_like(p, dtype=y_dtype, memory_format=torch.preserve_format)

                m = state['exp_avg']
                y = state['y_t']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)
                m_old = m.clone()
                m.mul_(beta).add_(grad_fp32, alpha=1.0 - beta)

                y_work = y.to(torch.float32)
                if step == 1:
                    y_work.fill_(1.0)
                    bad_mask = torch.zeros_like(y_work, dtype=torch.bool)
                else:
                    x_t = m_old / m
                    y_raw = beta * x_t.square() * y_work + (1.0 - x_t).square()
                    bad_mask = (~torch.isfinite(y_raw)) | (y_raw < 0.0) | (y_raw > y_clip_max)
                    y_work = torch.nan_to_num(y_raw, nan=y_clip_max, posinf=y_clip_max, neginf=0.0)
                    y_work = y_work.clamp(min=0.0, max=y_clip_max)

                if fp8_format:
                    qmax = _fp8_qmax(fp8_format)
                    qdtype = getattr(torch, fp8_format)
                    if step <= 2:
                        print(f"[FP8_BRANCH_HIT][NSR] step={step} fmt={fp8_format} qdtype={qdtype} y_clip_max={y_clip_max} y_absmax_before={y_work.abs().max().item():.6g}", flush=True)
                    y_work = torch.nan_to_num(y_work, nan=y_clip_max, posinf=y_clip_max, neginf=0.0).clamp(min=0.0, max=qmax)
                    y.copy_(y_work.to(dtype=qdtype).to(torch.float32))
                else:
                    y.copy_(y_work.to(dtype=y_dtype))
                y_work = y.to(torch.float32)

                bc = 1.0 - beta ** step
                r_work = (beta / (1.0 - beta)) * y_work
                scale = torch.sqrt((1.0 + r_work) / bc)
                update = m.sign() / (scale + eps)
                if step > 1:
                    update = torch.where(bad_mask, torch.zeros_like(update), update)

                if weight_decay != 0:
                    param_fp32.mul_(1.0 - lr * weight_decay)
                param_fp32.add_(update, alpha=-lr)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss



class AdamW_NSR_TableFP4(torch.optim.Optimizer):
    """AdamW_NSR variant with unsigned 4-bit table-lookup quantized y_t."""

    _Y_TABLE = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
                6.0, 8.0, 12.0, 16.0, 24.0, 48.0, 64.0, 96.0]

    def __init__(self, params, lr=1e-3, betas=(0.92, 0.92), eps=1e-8, weight_decay=0.0, y_max=400.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if betas[0] != betas[1]:
            raise ValueError(f"AdamW_NSR_TableFP4 requires equal betas, got betas={betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, y_max=float(y_max))
        super().__init__(params, defaults)
        self._table = None

    def _table_tensor(self, ref):
        if self._table is None or self._table.device != ref.device or self._table.dtype != torch.float32:
            self._table = torch.tensor(self._Y_TABLE, device=ref.device, dtype=torch.float32)
        return self._table

    def _quantize_y(self, y_work, y_clip_max):
        table = self._table_tensor(y_work)
        y_work = torch.nan_to_num(y_work, nan=y_clip_max, posinf=y_clip_max, neginf=0.0)
        y_work = y_work.clamp(min=0.0, max=min(float(y_clip_max), float(table[-1].item())))
        flat = y_work.reshape(-1, 1)
        idx = torch.argmin(torch.abs(flat - table.view(1, -1)), dim=1)
        return table[idx].reshape_as(y_work)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta = group['betas'][0]
            eps = group['eps']
            weight_decay = group['weight_decay']
            y_max = group['y_max']
            y_clip_max = min(float(y_max), float(self._Y_TABLE[-1]))

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamW_NSR_TableFP4 does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
                    state['y_t'] = torch.full_like(p, fill_value=self._Y_TABLE[0], dtype=torch.float32, memory_format=torch.preserve_format)

                m = state['exp_avg']
                y = state['y_t']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)
                m_old = m.clone()
                m.mul_(beta).add_(grad_fp32, alpha=1.0 - beta)

                y_work = y.to(torch.float32)
                if step == 1:
                    y_work.fill_(1.0)
                    bad_mask = torch.zeros_like(y_work, dtype=torch.bool)
                else:
                    x_t = m_old / m
                    y_raw = beta * x_t.square() * y_work + (1.0 - x_t).square()
                    bad_mask = (~torch.isfinite(y_raw)) | (y_raw < 0.0) | (y_raw > y_clip_max)
                    y_work = torch.nan_to_num(y_raw, nan=y_clip_max, posinf=y_clip_max, neginf=0.0)
                    y_work = y_work.clamp(min=0.0, max=y_clip_max)

                y.copy_(self._quantize_y(y_work, y_clip_max))
                y_work = y.to(torch.float32)

                bc = 1.0 - beta ** step
                r_work = (beta / (1.0 - beta)) * y_work
                scale = torch.sqrt((1.0 + r_work) / bc)
                update = m.sign() / (scale + eps)
                if step > 1:
                    update = torch.where(bad_mask, torch.zeros_like(update), update)

                if weight_decay != 0:
                    param_fp32.mul_(1.0 - lr * weight_decay)
                param_fp32.add_(update, alpha=-lr)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss


class AdamW_NSR_TableFP4_One(torch.optim.Optimizer):
    """AdamW_NSR variant with y_t forced through a single-value lookup table [1e6]."""

    _Y_TABLE = [1000000.0]

    def __init__(self, params, lr=1e-3, betas=(0.92, 0.92), eps=1e-8, weight_decay=0.0, y_max=400.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if betas[0] != betas[1]:
            raise ValueError(f"AdamW_NSR_TableFP4_One requires equal betas, got betas={betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, y_max=float(y_max))
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta = group['betas'][0]
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamW_NSR_TableFP4_One does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
                    state['y_t'] = torch.ones_like(p, dtype=torch.float32, memory_format=torch.preserve_format)

                m = state['exp_avg']
                y = state['y_t']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)
                m_old = m.clone()
                m.mul_(beta).add_(grad_fp32, alpha=1.0 - beta)

                # Force y_t through the singleton lookup table.
                y.fill_(1000000.0)
                y_work = y
                bad_mask = torch.zeros_like(y_work, dtype=torch.bool)

                bc = 1.0 - beta ** step
                r_work = (beta / (1.0 - beta)) * y_work
                scale = torch.sqrt((1.0 + r_work) / bc)
                update = m.sign() / scale
                if step > 1:
                    update = torch.where(bad_mask, torch.zeros_like(update), update)

                if weight_decay != 0:
                    param_fp32.mul_(1.0 - lr * weight_decay)
                param_fp32.add_(update, alpha=-lr)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss


class CustomAdamWPseudoBF16V(torch.optim.Optimizer):
    """AdamW variant: exp_avg kept in fp32; exp_avg_sq computed in fp32 but quantized via bf16->fp32 on store."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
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

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('CustomAdamWPseudoBF16V does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)

                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)

                exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                exp_avg_sq.copy_(exp_avg_sq.to(torch.bfloat16).to(torch.float32))

                bias_correction1 = 1.0 - beta1 ** step
                bias_correction2 = 1.0 - beta2 ** step
                denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction2)
                denom.add_(eps)
                step_size = lr / bias_correction1

                if weight_decay != 0:
                    param_fp32.add_(param_fp32, alpha=-lr * weight_decay)
                param_fp32.addcdiv_(exp_avg, denom, value=-step_size)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss



class Signum(torch.optim.Optimizer):
    """Sign-based optimizer with decoupled weight decay and momentum buffer.

    Momentum update uses: m <- (1 - beta) * m + beta * g
    Parameter update uses: p <- p - lr * sign(m)
    Weight decay is decoupled AdamW-style.
    """

    def __init__(self, params, lr=1e-6, momentum=0.9, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('Signum does not support sparse gradients')

                if weight_decay != 0.0:
                    p.data.mul_(1.0 - lr * weight_decay)

                if momentum == 0.0:
                    p.data.add_(grad.sign(), alpha=-lr)
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                momentum_buffer = state['momentum_buffer']
                momentum_buffer.mul_(momentum).add_(grad, alpha=1.0 - momentum)
                p.data.add_(momentum_buffer.sign(), alpha=-lr)

        return loss


class AdamW_NSR_PseudoBF16Y(torch.optim.Optimizer):
    """AdamW_NSR variant: exp_avg kept in fp32; y_t computed in fp32 but quantized via bf16->fp32 on store. Overflow/clip threshold follows target fp8 max finite."""

    def __init__(self, params, lr=1e-3, betas=(0.92, 0.92), eps=1e-8, weight_decay=0.0, y_max=400.0, fp8_format='float8_e4m3fn'):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if betas[0] != betas[1]:
            raise ValueError(f"AdamW_NSR_PseudoBF16Y requires equal betas, got betas={betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, y_max=float(y_max), fp8_format=fp8_format)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta = group['betas'][0]
            eps = group['eps']
            weight_decay = group['weight_decay']
            y_max = group['y_max']
            fp8_qmax = _fp8_qmax(group['fp8_format'])
            y_clip_max = min(float(y_max), float(fp8_qmax))

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('AdamW_NSR_PseudoBF16Y does not support sparse gradients')

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)
                    state['y_t'] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.preserve_format)

                m = state['exp_avg']
                y = state['y_t']
                state['step'] += 1
                step = state['step']

                grad_fp32 = grad.detach().to(torch.float32)
                param_fp32 = p.data.detach().to(torch.float32)
                m_old = m.clone()
                m.mul_(beta).add_(grad_fp32, alpha=1.0 - beta)

                y_work = y.clone()
                if step == 1:
                    y_work.fill_(1.0)
                    bad_mask = torch.zeros_like(y_work, dtype=torch.bool)
                else:
                    x_t = m_old / m
                    y_raw = beta * x_t.square() * y_work + (1.0 - x_t).square()
                    bad_mask = (~torch.isfinite(y_raw)) | (y_raw < 0.0) | (y_raw > y_clip_max)
                    y_work = torch.nan_to_num(y_raw, nan=y_clip_max, posinf=y_clip_max, neginf=0.0)
                    y_work = y_work.clamp(min=0.0, max=y_clip_max)

                y.copy_(y_work.to(torch.bfloat16).to(torch.float32))
                y_work = y

                bc = 1.0 - beta ** step
                r_work = (beta / (1.0 - beta)) * y_work
                scale = torch.sqrt((1.0 + r_work) / bc)
                update = m.sign() / (scale + eps)
                if step > 1:
                    update = torch.where(bad_mask, torch.zeros_like(update), update)

                if weight_decay != 0:
                    param_fp32.mul_(1.0 - lr * weight_decay)
                param_fp32.add_(update, alpha=-lr)
                p.data.copy_(param_fp32.to(dtype=p.data.dtype))

        return loss
