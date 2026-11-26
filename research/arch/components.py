"""Modular modern transformer building blocks (2020-2026 papers).

Implements:
- RMSNorm, RoPE (with offset support for KV caching), SwiGLU, GQA + QK-Norm
- BitLinear (BitNet b1.58 ternary QAT, arXiv:2402.17764)
- DifferentialAttention (Diff Transformer, arXiv:2410.05258) with per-half RoPE
- GatedValue (input-dependent bounded sigmoid value gate)
- FineGrainedMoE (DeepSeekMoE arXiv:2401.06066 + Aux-Loss-Free balancing arXiv:2408.15664, padding-safe)
- DepthwiseLoRA (Relaxed Recursive Transformers, arXiv:2410.20672, zero dead slots)
- MixtureOfDepths (MoD, arXiv:2404.02258, causally valid + true token skipping + padding-safe)
- mHCStreamMixer (Manifold-Constrained Hyper-Connections, arXiv:2512.24880, dynamic + non-negative H_pre/H_post)
- AttnResAggregator (Attention Residuals, arXiv:2603.15031, softmax over preceding layer outputs)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PocketConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class BitLinear(nn.Linear):
    """1.58-bit ternary linear layer (BitNet b1.58, Ma et al. 2024) using STE."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.in_norm = RMSNorm(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.in_norm(x)
        # Per-token absmax 8-bit activation quantization with STE
        x_scale = 127.0 / x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_q = (x_norm * x_scale).round().clamp(-128, 127) / x_scale
        x_ste = x_norm + (x_q - x_norm).detach()

        # Absmean ternary weight quantization {-1, 0, +1} with STE
        w_scale = self.weight.abs().mean().clamp(min=1e-5)
        w_q = (self.weight / w_scale).round().clamp(-1, 1) * w_scale
        w_ste = self.weight + (w_q - self.weight).detach()

        return F.linear(x_ste, w_ste, self.bias)


def make_linear(in_f: int, out_f: int, use_bitnet: bool = False, bias: bool = False) -> nn.Module:
    return BitLinear(in_f, out_f, bias=bias) if use_bitnet else nn.Linear(in_f, out_f, bias=bias)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 1024, theta: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, f"RoPE dim must be even, got {dim}"
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int, pos_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        end = pos_offset + seq_len
        if end > self.cos_cached.shape[2]:
            self._build_cache(end)
        return (
            self.cos_cached[:, :, pos_offset:end, :].type_as(x),
            self.sin_cached[:, :, pos_offset:end, :].type_as(x),
        )


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class DepthwiseLoRA(nn.Module):
    """Per-loop low-rank specialization adapter (Relaxed Recursive Transformers, 2410.20672).

    Allocates exactly `num_slots` adapters (typically `cfg.num_loops`) so zero parameters are dead,
    and clamps test-time extrapolation (`loop_idx >= num_slots`) to the final trained adapter.
    """

    def __init__(self, d_model: int, rank: int, num_slots: int = 4):
        super().__init__()
        self.rank = rank
        self.num_slots = max(1, num_slots)
        self.A = nn.ParameterList([
            nn.Parameter(torch.randn(d_model, rank) * (0.02 / math.sqrt(rank)))
            for _ in range(self.num_slots)
        ])
        self.B = nn.ParameterList([
            nn.Parameter(torch.zeros(rank, d_model))
            for _ in range(self.num_slots)
        ])

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        idx = min(loop_idx, self.num_slots - 1)
        return (x @ self.A[idx]) @ self.B[idx]


class Attention(nn.Module):
    """GQA Attention with KV-cache, QK-Norm, bounded GatedV, and RoPE-correct Differential Attention."""

    def __init__(self, cfg: PocketConfig, layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        assert cfg.n_heads % cfg.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.use_diff = cfg.use_diff_attn
        if self.use_diff:
            assert self.head_dim % 4 == 0, (
                f"head_dim ({self.head_dim}) must be divisible by 4 for RoPE-preserving Differential Attention"
            )

        self.q_proj = make_linear(cfg.d_model, cfg.n_heads * self.head_dim, cfg.use_bitnet)
        self.k_proj = make_linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.use_bitnet)
        self.v_proj = make_linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.use_bitnet)
        self.o_proj = make_linear(cfg.n_heads * self.head_dim, cfg.d_model, cfg.use_bitnet)

        if cfg.use_gated_v:
            # Input-dependent bounded gate in (0, 1) preserving value sign and scale
            self.v_gate = make_linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, cfg.use_bitnet)
        else:
            self.v_gate = None

        qk_norm_dim = (self.head_dim // 2) if self.use_diff else self.head_dim
        self.q_norm = RMSNorm(qk_norm_dim) if cfg.use_qk_norm else nn.Identity()
        self.k_norm = RMSNorm(qk_norm_dim) if cfg.use_qk_norm else nn.Identity()

        if self.use_diff:
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
            d_half = self.head_dim // 2
            self.lambda_q1 = nn.Parameter(torch.randn(d_half) * 0.1)
            self.lambda_k1 = nn.Parameter(torch.randn(d_half) * 0.1)
            self.lambda_q2 = nn.Parameter(torch.randn(d_half) * 0.1)
            self.lambda_k2 = nn.Parameter(torch.randn(d_half) * 0.1)
            self.diff_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.v_gate is not None:
            gate = torch.sigmoid(self.v_gate(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2))
            v = v * gate

        if not self.use_diff:
            q = apply_rope(self.q_norm(q), cos, sin)
            k = apply_rope(self.k_norm(k), cos, sin)
        else:
            # Apply QK-Norm and half-dim RoPE independently to each Differential Attention sub-head
            # so q1·k1 and q2·k2 remain strictly relative-position invariant.
            d_half = self.head_dim // 2
            q1 = apply_rope(self.q_norm(q[..., :d_half]), cos, sin)
            q2 = apply_rope(self.q_norm(q[..., d_half:]), cos, sin)
            k1 = apply_rope(self.k_norm(k[..., :d_half]), cos, sin)
            k2 = apply_rope(self.k_norm(k[..., d_half:]), cos, sin)
            q = torch.cat([q1, q2], dim=-1)
            k = torch.cat([k1, k2], dim=-1)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        k_att = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_att = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        if not self.use_diff:
            drop_p = self.cfg.dropout if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, dropout_p=drop_p)
        else:
            d_half = self.head_dim // 2
            q1, q2 = q[..., :d_half], q[..., d_half:]
            k1, k2 = k_att[..., :d_half], k_att[..., d_half:]
            scale = 1.0 / math.sqrt(d_half)
            scores1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale
            scores2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale
            if attn_mask is not None:
                mask_fill = torch.where(attn_mask, 0.0, float("-inf")).type_as(scores1)
                scores1 = scores1 + mask_fill
                scores2 = scores2 + mask_fill
            a1 = F.softmax(scores1, dim=-1)
            a2 = F.softmax(scores2, dim=-1)
            lam = (
                torch.exp((self.lambda_q1 * self.lambda_k1).sum())
                - torch.exp((self.lambda_q2 * self.lambda_k2).sum())
                + self.lambda_init
            )
            out = torch.matmul(a1 - lam * a2, v_att)
            out = self.diff_norm(out) * (1.0 - self.lambda_init)

        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out), present_kv


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, use_bitnet: bool = False):
        super().__init__()
        self.gate = make_linear(d_model, d_ff, use_bitnet)
        self.up = make_linear(d_model, d_ff, use_bitnet)
        self.down = make_linear(d_ff, d_model, use_bitnet)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class FineGrainedMoE(nn.Module):
    """DeepSeekMoE-style shared + fine-grained routed experts with padding-safe aux-loss-free balancing."""

    def __init__(self, cfg: PocketConfig):
        super().__init__()
        self.num_shared = cfg.num_shared_experts
        self.num_routed = cfg.num_routed_experts
        self.top_k = min(cfg.top_k_experts, cfg.num_routed_experts)
        self.bias_lr = cfg.aux_free_bias_lr

        self.shared_experts = nn.ModuleList([
            SwiGLU(cfg.d_model, cfg.moe_d_ff, cfg.use_bitnet) for _ in range(self.num_shared)
        ])
        self.routed_experts = nn.ModuleList([
            SwiGLU(cfg.d_model, cfg.moe_d_ff, cfg.use_bitnet) for _ in range(self.num_routed)
        ])
        self.router = nn.Linear(cfg.d_model, self.num_routed, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.num_routed))

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        bias_scale: float = 1.0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        out = sum(exp(x) for exp in self.shared_experts) if self.num_shared > 0 else torch.zeros_like(x)

        logits = self.router(x)  # (B, T, E)
        # DeepSeek-V3 aux-loss-free balancing uses sigmoid affinity scores in (0, 1)
        scores = torch.sigmoid(logits)
        biased_scores = scores + self.router_bias
        _, top_idx = torch.topk(biased_scores, self.top_k, dim=-1)  # (B, T, K)
        top_w = scores.gather(-1, top_idx)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        flat_x = x.reshape(-1, D)
        flat_out = torch.zeros_like(flat_x)
        flat_idx = top_idx.reshape(-1, self.top_k)
        flat_w = top_w.reshape(-1, self.top_k)
        flat_valid = valid_mask.reshape(-1) if valid_mask is not None else None

        counts = torch.zeros(self.num_routed, device=x.device, dtype=torch.float32)
        for e_id, expert in enumerate(self.routed_experts):
            mask = (flat_idx == e_id)  # (N, K)
            if flat_valid is not None:
                mask = mask & flat_valid.unsqueeze(-1)
            tok_pos, slot_pos = mask.nonzero(as_tuple=True)
            if tok_pos.numel() == 0:
                continue
            counts[e_id] = tok_pos.numel()
            y = expert(flat_x[tok_pos]) * flat_w[tok_pos, slot_pos].unsqueeze(-1)
            flat_out.index_add_(0, tok_pos, y)

        if self.training and self.bias_lr > 0 and counts.sum() > 0:
            with torch.no_grad():
                avg = counts.mean()
                step = self.bias_lr * bias_scale
                self.router_bias.add_(step * torch.sign(avg - counts))
                self.router_bias.clamp_(-2.0, 2.0)

        return out + flat_out.view(B, T, D)


class mHCStreamMixer(nn.Module):
    """Manifold-Constrained Hyper-Connections (arXiv:2512.24880): dynamic non-negative H_pre/H_post + Sinkhorn H_res."""

    def __init__(self, d_model: int, n_streams: int = 2, n_iters: int = 10):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams
        self.n_iters = n_iters
        self.norm = RMSNorm(d_model)
        # Dynamic projections initialized at zero so training starts at the exact identity/uniform manifold point
        self.proj_pre = nn.Linear(d_model, n_streams, bias=False)
        self.proj_post = nn.Linear(d_model, n_streams, bias=False)
        self.proj_res = nn.Linear(d_model, n_streams * n_streams, bias=False)
        nn.init.zeros_(self.proj_pre.weight)
        nn.init.zeros_(self.proj_post.weight)
        nn.init.zeros_(self.proj_res.weight)

        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))  # 2 * sigmoid(0) = 1.0
        self.H_logits = nn.Parameter(torch.eye(n_streams) * 3.0)

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: (..., S, S) -> doubly stochastic on Birkhoff polytope
        M = torch.exp(logits - logits.amax(dim=(-2, -1), keepdim=True))
        for _ in range(self.n_iters):
            M = M / M.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            M = M / M.sum(dim=-2, keepdim=True).clamp(min=1e-6)
        return M

    def _doubly_stochastic(self, x_summary: torch.Tensor | None = None) -> torch.Tensor:
        if x_summary is None:
            return self._sinkhorn(self.H_logits)
        dyn = self.proj_res(self.norm(x_summary)).view(*x_summary.shape[:-1], self.n_streams, self.n_streams)
        return self._sinkhorn(self.H_logits + 0.1 * dyn)

    def collapse(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: (B, T, S, D) -> (B, T, D) using non-negative normalized H_pre
        summary = streams.mean(dim=2)
        h_pre = F.softmax(self.b_pre + 0.1 * self.proj_pre(self.norm(summary)), dim=-1)  # (B, T, S) >= 0
        return (streams * h_pre.unsqueeze(-1)).sum(dim=2)

    def update(self, streams: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        # H_res is doubly stochastic, H_post = 2*sigmoid(...) >= 0 in (0, 2)
        summary = streams.mean(dim=2)
        M = self._doubly_stochastic(summary)  # (B, T, S, S)
        mixed = torch.einsum("btij,btjd->btid", M, streams)
        h_post = 2.0 * torch.sigmoid(self.b_post + 0.1 * self.proj_post(self.norm(summary)))  # (B, T, S) > 0
        return mixed + delta.unsqueeze(2) * h_post.unsqueeze(-1)


class AttnResAggregator(nn.Module):
    """Attention Residuals (arXiv:2603.15031): softmax attention over preceding layer outputs."""

    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d_model))
        self.key_norm = RMSNorm(d_model)

    def forward(self, history: list[torch.Tensor]) -> torch.Tensor:
        # history: list of L tensors each (B, T, D) where history[0] = tok_emb and history[i] = layer_output_i
        H = torch.stack(history, dim=2)  # (B, T, L, D)
        K = self.key_norm(H)
        logits = torch.einsum("btld,d->btl", K, self.query) / math.sqrt(H.shape[-1])
        weights = F.softmax(logits, dim=-1)
        return torch.einsum("btl,btld->btd", weights, H)


class TransformerBlock(nn.Module):
    """Unified Transformer block supporting Dense/MoE, DiffAttn, GatedV, KV-cache, causally valid MoD, Depthwise LoRA."""

    def __init__(self, cfg: PocketConfig, layer_idx: int = 0, allow_moe: bool = True, allow_lora: bool = False):
        super().__init__()
        self.cfg = cfg
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = FineGrainedMoE(cfg) if (cfg.use_moe and allow_moe) else SwiGLU(cfg.d_model, cfg.d_ff, cfg.use_bitnet)

        if cfg.mod_capacity < 1.0:
            self.mod_router = nn.Linear(cfg.d_model, 1, bias=False)
            self.register_buffer("mod_threshold", torch.tensor(0.0))
        else:
            self.mod_router = None

        self.lora = (
            DepthwiseLoRA(cfg.d_model, cfg.relaxed_lora_rank, num_slots=cfg.effective_loop_slots())
            if (allow_lora and cfg.relaxed_lora_rank > 0)
            else None
        )

    def _compute_delta(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        loop_idx: int | None = None,
        valid_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        moe_bias_scale: float = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        x_n1 = self.norm1(x)
        h, present_kv = self.attn(x_n1, cos, sin, attn_mask, past_kv=past_kv, use_cache=use_cache)
        if self.lora is not None and loop_idx is not None:
            h = h + self.lora(x_n1, loop_idx)
        x_mid = x + F.dropout(h, p=self.cfg.dropout, training=self.training)
        if isinstance(self.ffn, FineGrainedMoE):
            f = self.ffn(self.norm2(x_mid), valid_mask=valid_mask, bias_scale=moe_bias_scale)
        else:
            f = self.ffn(self.norm2(x_mid))
        return h + F.dropout(f, p=self.cfg.dropout, training=self.training), present_kv

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
        loop_idx: int | None = None,
        valid_mask: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        moe_bias_scale: float = 1.0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, D = x.shape

        # No MoD or tiny sequence -> standard dense block
        if self.mod_router is None or (past_kv is None and T <= 4):
            return self._compute_delta(
                x, cos, sin, attn_mask, loop_idx=loop_idx, valid_mask=valid_mask,
                past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
            )

        # Single-token autoregressive decode with KV-cache
        if past_kv is not None and T == 1:
            if self.cfg.use_prefix_lm:
                # Prefix-only MoD: all target tokens are processed (100% consistent with training & zero leakage)
                return self._compute_delta(
                    x, cos, sin, attn_mask, loop_idx=loop_idx, valid_mask=valid_mask,
                    past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
                )
            # Causal-only MoD: threshold router (zero future leakage, skips compute & KV append when below threshold)
            r = self.mod_router(x).squeeze(-1)  # (B, 1)
            keep = r > self.mod_threshold
            if not keep.any():
                return torch.zeros_like(x), past_kv if use_cache else None
            delta, present_kv = self._compute_delta(
                x, cos, sin, attn_mask, loop_idx=loop_idx, valid_mask=valid_mask,
                past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
            )
            gate = torch.sigmoid(r - self.mod_threshold).unsqueeze(-1).type_as(delta)
            gate = torch.where(keep.unsqueeze(-1), gate, torch.zeros_like(gate))
            return delta * gate, present_kv

        # True token-skipping MoD (gathers only kept tokens before attention + FFN)
        r_scores = self.mod_router(x).squeeze(-1)  # (B, T)
        valid = valid_mask if valid_mask is not None else torch.ones(B, T, device=x.device, dtype=torch.bool)
        is_bidir = self.cfg.task_head == "extractor" or (self.cfg.use_prefix_lm and prefix_lens is not None)

        kept_lists: list[torch.Tensor] = []
        gate_lists: list[torch.Tensor] = []

        if is_bidir:
            # Bidirectional prefix (or full SMS in extractor): top-k strictly within valid prefix; all valid target tokens kept.
            for b in range(B):
                v_idx = valid[b].nonzero(as_tuple=False).squeeze(-1)
                if v_idx.numel() == 0:
                    kept_lists.append(torch.tensor([0], device=x.device, dtype=torch.long))
                    gate_lists.append(torch.tensor([0.0], device=x.device, dtype=x.dtype))
                    continue
                if self.cfg.task_head == "extractor":
                    p_idx = v_idx
                    t_idx = v_idx[:0]
                else:
                    p_len = int(prefix_lens[b].item())
                    p_idx = v_idx[v_idx < p_len]
                    t_idx = v_idx[v_idx >= p_len]

                if p_idx.numel() > 1:
                    k_p = max(1, int(math.ceil(p_idx.numel() * self.cfg.mod_capacity)))
                    top_vals, rel_idx = torch.topk(r_scores[b, p_idx], k_p)
                    sel_p, order = torch.sort(p_idx[rel_idx])
                    g_p = torch.sigmoid(top_vals[order]).type_as(x)
                else:
                    sel_p = p_idx
                    g_p = torch.ones(sel_p.numel(), device=x.device, dtype=x.dtype)

                if t_idx.numel() > 0:
                    sel = torch.cat([sel_p, t_idx], dim=0)
                    g = torch.cat([g_p, torch.ones(t_idx.numel(), device=x.device, dtype=x.dtype)], dim=0)
                else:
                    sel, g = sel_p, g_p
                kept_lists.append(sel)
                gate_lists.append(g)
        else:
            # Causal-only MoD: strictly per-token threshold using PREVIOUS step's EMA threshold -> zero future leakage!
            thresh = self.mod_threshold.clone()
            keep_mask = (r_scores > thresh) & valid
            keep_mask[:, 0] = valid[:, 0]  # always keep BOS so attention is never empty
            for b in range(B):
                sel = keep_mask[b].nonzero(as_tuple=False).squeeze(-1)
                if sel.numel() == 0:
                    sel = torch.tensor([0], device=x.device, dtype=torch.long)
                    g = torch.tensor([0.0], device=x.device, dtype=x.dtype)
                else:
                    g = torch.sigmoid(r_scores[b, sel] - thresh).type_as(x)
                kept_lists.append(sel)
                gate_lists.append(g)

            if self.training and valid.any():
                with torch.no_grad():
                    v_scores = r_scores[valid].float()
                    q = max(0.0, min(1.0, 1.0 - self.cfg.mod_capacity))
                    batch_thresh = torch.quantile(v_scores, q)
                    self.mod_threshold.mul_(0.95).add_(0.05 * batch_thresh)

        max_m = max(sel.numel() for sel in kept_lists)
        sub_x = torch.zeros(B, max_m, D, device=x.device, dtype=x.dtype)
        sub_cos = torch.zeros(B, 1, max_m, cos.shape[-1], device=x.device, dtype=cos.dtype)
        sub_sin = torch.zeros(B, 1, max_m, sin.shape[-1], device=x.device, dtype=sin.dtype)
        sub_valid = torch.zeros(B, max_m, device=x.device, dtype=torch.bool)
        sub_mask = torch.zeros(B, 1, max_m, max_m, device=x.device, dtype=torch.bool)

        for b, sel in enumerate(kept_lists):
            m = sel.numel()
            sub_x[b, :m] = x[b, sel]
            sub_cos[b, 0, :m] = cos[0, 0, sel]
            sub_sin[b, 0, :m] = sin[0, 0, sel]
            sub_valid[b, :m] = True
            if attn_mask is not None:
                mb = attn_mask[0, 0] if attn_mask.shape[0] == 1 else attn_mask[b, 0]
                sub_mask[b, 0, :m, :m] = mb[sel][:, sel]
            else:
                sub_mask[b, 0, :m, :m] = True
            # Prevent NaN softmax on padded rows of sub_x (masked out before scatter)
            if m < max_m:
                sub_mask[b, 0, m:, 0] = True

        sub_delta, present_kv = self._compute_delta(
            sub_x, sub_cos, sub_sin, sub_mask, loop_idx=loop_idx, valid_mask=sub_valid,
            past_kv=past_kv, use_cache=use_cache, moe_bias_scale=moe_bias_scale,
        )

        out = torch.zeros_like(x)
        for b, (sel, g) in enumerate(zip(kept_lists, gate_lists)):
            m = sel.numel()
            out[b, sel] = sub_delta[b, :m] * g.unsqueeze(-1)
        return out, present_kv
