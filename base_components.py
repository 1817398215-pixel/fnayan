import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        mask_value = -torch.finfo(dots.dtype).max
        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            assert mask.shape[-1] == dots.shape[-1]
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, mask_value)
            del mask
        attn = dots.softmax(dim=-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_head, dropout, num_channel=None, mode='CAF'):
        super().__init__()
        mode_norm = mode.lower()
        valid_modes = {'vit', 'caf', 'skip_add', 'skip_proj_add', 'skip_gated', 'skip_dense'}
        if mode_norm not in valid_modes:
            raise ValueError(f"Unsupported mode: {mode}")

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout))),
                Residual(PreNorm(dim, FeedForward(dim, mlp_head, dropout=dropout))),
            ]))

        self.mode = mode_norm
        self.skipcat = nn.ModuleList([])
        self.skip_gates = nn.ModuleList([])

        if self.mode == 'caf':
            for _ in range(max(depth - 2, 0)):
                self.skipcat.append(nn.Linear(dim * 2, dim))
        elif self.mode == 'skip_proj_add':
            for _ in range(max(depth - 2, 0)):
                self.skipcat.append(nn.Linear(dim, dim))
        elif self.mode == 'skip_gated':
            for _ in range(max(depth - 2, 0)):
                self.skip_gates.append(nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid()))
        elif self.mode == 'skip_dense':
            for i in range(1, depth):
                self.skipcat.append(nn.Linear(dim * (i + 1), dim))

    def forward(self, x, mask=None):
        if self.mode == 'vit':
            for attn, ff in self.layers:
                x = attn(x, mask=mask)
                x = ff(x)
            return x

        layer_inputs = []
        for i, (attn, ff) in enumerate(self.layers):
            layer_inputs.append(x)
            if self.mode == 'caf' and i > 1:
                x = self.skipcat[i - 2](torch.cat([x, layer_inputs[i - 2]], dim=2))
            elif self.mode == 'skip_add' and i > 1:
                x = x + layer_inputs[i - 2]
            elif self.mode == 'skip_proj_add' and i > 1:
                x = x + self.skipcat[i - 2](layer_inputs[i - 2])
            elif self.mode == 'skip_gated' and i > 1:
                gate = self.skip_gates[i - 2](torch.cat([x, layer_inputs[i - 2]], dim=2))
                x = gate * x + (1.0 - gate) * layer_inputs[i - 2]
            elif self.mode == 'skip_dense' and i > 0:
                x = self.skipcat[i - 1](torch.cat(layer_inputs, dim=2))
            x = attn(x, mask=mask)
            x = ff(x)
        return x
