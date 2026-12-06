"""Sequence encoders for the scheduler: Mamba (paper), LSTM and Transformer (Fig. 10).

Mamba here is a minimal pure-PyTorch Mamba-2 block (Dao & Gu, ICML 2024, the
paper's ref. [38]); the official `mamba_ssm` package needs CUDA.

Mamba-2 state-space recurrence per head h (scalar decay A_h < 0):
    H_t = exp(Δ_t A_h) · H_{t-1} + Δ_t · x_t B_tᵀ        (state, size head_dim × d_state)
    y_t = H_t C_t + D_h · x_t
Δ_t, B_t, C_t are computed from the input ("selective"). The scan below is the
chunked SSD algorithm: inside a chunk it uses the closed form (a masked
matrix product), across chunks it carries H. Cost is linear in sequence length.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def ssd_scan(x, dt, A, B, C, chunk: int = 64):
    """Chunked selective scan.

    x: [b, L, h, p]   dt: [b, L, h]   A: [h] (negative)   B, C: [b, L, n]
    returns y: [b, L, h, p]
    """
    b, L, h, p = x.shape
    n = B.shape[-1]
    H = x.new_zeros(b, h, p, n)                              # carried state
    ys = []
    for s in range(0, L, chunk):
        xs, dts, Bs, Cs = x[:, s:s + chunk], dt[:, s:s + chunk], B[:, s:s + chunk], C[:, s:s + chunk]
        l = xs.shape[1]
        cum = torch.cumsum(dts * A, dim=1)                   # [b, l, h] log-decay up to each step

        # (1) contribution of the state carried in from previous chunks
        y_carry = torch.einsum("bhpn,bln->blhp", H, Cs) * cum.exp().unsqueeze(-1)

        # (2) within-chunk: y_t = Σ_{s<=t} exp(cum_t − cum_s) · dt_s · (C_t·B_s) · x_s
        seg = cum.unsqueeze(2) - cum.unsqueeze(1)            # [b, t, s, h]
        causal = torch.tril(torch.ones(l, l, dtype=torch.bool, device=x.device))
        decay = torch.where(causal[None, :, :, None], seg, torch.full_like(seg, -math.inf)).exp()
        CB = torch.einsum("btn,bsn->bts", Cs, Bs)
        W = decay * CB.unsqueeze(-1) * dts.unsqueeze(1)      # [b, t, s, h]
        ys.append(y_carry + torch.einsum("btsh,bshp->bthp", W, xs))

        # (3) state at the end of this chunk
        last = cum[:, -1]                                    # [b, h]
        w = (last.unsqueeze(1) - cum).exp() * dts            # [b, l, h]
        H = H * last.exp()[..., None, None] + torch.einsum("blh,blhp,bln->bhpn", w, xs, Bs)
    return torch.cat(ys, dim=1)


class Mamba2Block(nn.Module):
    def __init__(self, d_model, d_state=16, head_dim=32, expand=2, d_conv=4):
        super().__init__()
        self.d_inner = expand * d_model
        self.head_dim = head_dim
        self.n_heads = self.d_inner // head_dim
        self.d_state = d_state
        # one projection produces z (gate), x, B, C and Δ
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.n_heads)
        # Causal depthwise convolution over time on x, B and C together (as in the reference
        # Mamba-2 block, mamba_ssm/modules/mamba2_simple.py), written as a sum of shifted copies:
        # nn.Conv1d(groups=conv_dim) is equivalent but its backward pass is ~30x slower on CPU/MPS.
        self.d_conv = d_conv
        self.conv_dim = self.d_inner + 2 * d_state
        self.conv_weight = nn.Parameter(torch.randn(d_conv, self.conv_dim) / d_conv)
        self.conv_bias = nn.Parameter(torch.zeros(self.conv_dim))
        self.A_log = nn.Parameter(torch.log(torch.linspace(1, 16, self.n_heads)))
        self.dt_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def causal_conv(self, x):                                # x: [b, L, conv_dim]
        """y_t = bias + Σ_k w_k ⊙ x_{t-(d_conv-1)+k}  (zero padding before t = 0)."""
        L = x.shape[1]
        xp = F.pad(x, (0, 0, self.d_conv - 1, 0))
        return self.conv_bias + sum(xp[:, k:k + L] * self.conv_weight[k] for k in range(self.d_conv))

    def forward(self, u):                                    # u: [b, L, d_model]
        b, L, _ = u.shape
        z, xBC, dt = torch.split(
            self.in_proj(u), [self.d_inner, self.conv_dim, self.n_heads], dim=-1)
        xBC = F.silu(self.causal_conv(xBC))                  # conv + SiLU on x, B, C (reference order)
        x, B, C = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt + self.dt_bias)
        A = -torch.exp(self.A_log)
        xh = x.view(b, L, self.n_heads, self.head_dim)
        y = ssd_scan(xh, dt, A, B, C) + xh * self.D[None, None, :, None]
        y = self.norm(y.reshape(b, L, self.d_inner) * F.silu(z))
        return self.out_proj(y)


class MambaEncoder(nn.Module):
    """Stack of pre-norm residual Mamba-2 blocks."""

    def __init__(self, d_model, n_layers, d_state=16, head_dim=32):
        super().__init__()
        self.norms = nn.ModuleList(RMSNorm(d_model) for _ in range(n_layers))
        self.blocks = nn.ModuleList(Mamba2Block(d_model, d_state, head_dim) for _ in range(n_layers))
        self.final = RMSNorm(d_model)

    def forward(self, x):
        for norm, block in zip(self.norms, self.blocks):
            x = x + block(norm(x))
        return self.final(x)


class LSTMEncoder(nn.Module):
    def __init__(self, d_model, n_layers):
        super().__init__()
        self.lstm = nn.LSTM(d_model, d_model, n_layers, batch_first=True)

    def forward(self, x):
        return self.lstm(x)[0]


class TransformerEncoder(nn.Module):
    """Causal Transformer (so the last token sees the whole sequence, like the others)."""

    def __init__(self, d_model, n_layers, n_heads=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)

    def forward(self, x):
        L = x.shape[1]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
        return self.enc(x, mask=mask)


def build_encoder(kind: str, d_model: int, n_layers: int, cfg) -> nn.Module:
    if kind == "mamba":
        return MambaEncoder(d_model, n_layers, cfg.MAMBA_STATE_DIM, cfg.MAMBA_HEAD_DIM)
    if kind == "lstm":
        return LSTMEncoder(d_model, n_layers)
    if kind == "transformer":
        return TransformerEncoder(d_model, n_layers)
    raise ValueError(f"unknown encoder {kind}")
