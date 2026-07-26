import math

import torch


class AdamWFromScratch(torch.optim.Optimizer):
    """AdamW with decoupled weight decay, implemented for Phase 3 inspection."""

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                m = state["m"]
                v = state["v"]
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                m_hat = m / (1 - beta1 ** state["step"])
                v_hat = v / (1 - beta2 ** state["step"])
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss


class ManualLossScaler:
    """Minimal dynamic loss scaler, deliberately independent of torch.cuda.amp."""

    def __init__(self, enabled: bool, init_scale: float = 2.0**12, growth_interval: int = 200):
        self.enabled = enabled
        self.scale = init_scale
        self.growth_interval = growth_interval
        self.good_steps = 0

    def scale_loss(self, loss):
        return loss * self.scale if self.enabled else loss

    def unscale_(self, parameters):
        if not self.enabled:
            return False
        found_inf = False
        inv = 1.0 / self.scale
        for p in parameters:
            if p.grad is None:
                continue
            p.grad.mul_(inv)
            if not torch.isfinite(p.grad).all():
                found_inf = True
        return found_inf

    def update(self, found_inf: bool):
        if not self.enabled:
            return
        if found_inf:
            self.scale = max(1.0, self.scale / 2.0)
            self.good_steps = 0
        else:
            self.good_steps += 1
            if self.good_steps >= self.growth_interval:
                self.scale *= 2.0
                self.good_steps = 0


def configure_adamw(model, learning_rate: float, weight_decay: float, betas=(0.9, 0.95)):
    decay = set()
    no_decay = set()
    whitelist = (torch.nn.Linear,)
    blacklist = (torch.nn.LayerNorm, torch.nn.Embedding)

    for module_name, module in model.named_modules():
        for param_name, _ in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if param_name.endswith("bias"):
                no_decay.add(full_name)
            elif param_name.endswith("weight") and isinstance(module, whitelist):
                decay.add(full_name)
            elif param_name.endswith("weight") and isinstance(module, blacklist):
                no_decay.add(full_name)

    param_dict = {name: param for name, param in model.named_parameters()}
    decay = decay & param_dict.keys()
    no_decay = no_decay & param_dict.keys()
    missing = param_dict.keys() - decay - no_decay
    if missing:
        no_decay.update(missing)

    groups = [
        {"params": [param_dict[name] for name in sorted(decay)], "weight_decay": weight_decay},
        {"params": [param_dict[name] for name in sorted(no_decay)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)


def configure_custom_adamw(model, learning_rate: float, weight_decay: float, betas=(0.9, 0.95)):
    groups = configure_adamw(model, learning_rate, weight_decay, betas).param_groups
    return AdamWFromScratch(groups, lr=learning_rate, betas=betas)


def cosine_lr(step: int, base_lr: float, warmup_steps: int, max_steps: int, min_lr: float):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr + coeff * (base_lr - min_lr)
