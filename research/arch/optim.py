"""Optimizers and schedulers for small-transformer research: AdamW, Muon, and cosine warmup scheduling."""
import math
import torch
from torch.optim import AdamW, Optimizer

# Parameter name substrings that must stay in AdamW rather than high-LR orthogonalized Muon
_ADAMW_ONLY_SUBSTRINGS = (
    "emb",
    "lm_head",
    "router",
    "mod_router",
    "mhc",
    "mixers",
    "attnres",
    "aggs",
    "lora",
    "kind_head",
    "dir_head",
    "bank_head",
    "span_head",
    "norm",
)


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize 2D matrix G via quintic Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon optimizer for 2D hidden linear matrices, paired with AdamW for 1D/embedding/router/control params."""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.95, weight_decay: float = 0.01, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            ns = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(mu).add_(g)
                g_nesterov = g.add(buf, alpha=mu)
                if g_nesterov.ndim == 2:
                    u = zeropower_via_newtonschulz5(g_nesterov, steps=ns)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * scale)
                else:
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(g_nesterov, alpha=-lr)
        return loss


class HybridOptimizer:
    """Thin wrapper combining Muon (2D hidden matrices) and AdamW (embeddings, norms, routers, LoRA, heads)."""

    def __init__(self, opts: list[Optimizer]):
        self.opts = opts
        self._base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]

    @property
    def param_groups(self) -> list[dict]:
        return [g for o in self.opts for g in o.param_groups]

    def set_lr_scale(self, scale: float):
        for o, base_lrs in zip(self.opts, self._base_lrs):
            for g, base_lr in zip(o.param_groups, base_lrs):
                g["lr"] = base_lr * scale

    def zero_grad(self, set_to_none: bool = True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()


def is_muon_param(pname: str, p: torch.Tensor) -> bool:
    """True iff `p` is a genuine hidden 2D weight matrix suited for Newton-Schulz Muon."""
    if p.ndim != 2 or min(p.shape) < 32:
        return False
    low = pname.lower()
    return not any(sub in low for sub in _ADAMW_ONLY_SUBSTRINGS)


def build_optimizer(model: torch.nn.Module, name: str = "adamw", lr: float = 3e-4, weight_decay: float = 0.01):
    if name == "adamw":
        # Exclude 1D norms/biases from weight decay
        decay, no_decay = [], []
        for _, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.ndim >= 2 else no_decay).append(p)
        opt = AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
        )
        return HybridOptimizer([opt])

    if name == "muon":
        muon_params, adam_decay, adam_no_decay = [], [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if is_muon_param(pname, p):
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)
        opts = []
        if muon_params:
            opts.append(Muon(muon_params, lr=lr * 15.0, weight_decay=weight_decay))
        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
        if adam_no_decay:
            adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0})
        if adam_groups:
            opts.append(AdamW(adam_groups, lr=lr))
        return HybridOptimizer(opts)

    raise ValueError(f"Unknown optimizer: {name}")


def cosine_warmup_scale(step: int, total_steps: int, warmup_frac: float = 0.05, min_lr_ratio: float = 0.05) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    total = max(1, total_steps)
    warmup = max(1, int(total * warmup_frac)) if warmup_frac > 0 else 0
    if warmup > 0 and step < warmup:
        return max(1e-3, (step + 1) / warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
