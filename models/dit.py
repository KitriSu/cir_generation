import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        t: [B]
        return: [B, dim]
        """
        device = t.device
        half = self.dim // 2

        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=device).float() / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))

        return emb


class MLP(nn.Module):
    def __init__(self, hidden, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        inner = int(hidden * mlp_ratio)
        self.fc1 = nn.Linear(hidden, inner)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(inner, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


def modulate(x, shift, scale):
    """
    x:     [B, N, H]
    shift: [B, H]
    scale: [B, H]
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNZero(nn.Module):
    """
    Full adaLN-Zero modulation for one DiT block.

    Produces 9 vectors from conditioning:
      - self-attn:  shift_sa, scale_sa, gate_sa
      - cross-attn: shift_ca, scale_ca, gate_ca
      - ffn:        shift_ff, scale_ff, gate_ff
    """
    def __init__(self, hidden, cond_dim):
        super().__init__()
        self.act = nn.SiLU()
        self.linear = nn.Linear(cond_dim, hidden * 9)

        # zero init => block starts near identity
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, cond):
        h = self.linear(self.act(cond))
        return h.chunk(9, dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, cond_dim, mlp_ratio=4.0, dropout=0.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.norm3 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)

        self.adaLN = AdaLNZero(hidden, cond_dim)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

        self.mlp = MLP(hidden, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x, text, cond, text_key_padding_mask=None):
        (
            shift_sa, scale_sa, gate_sa,
            shift_ca, scale_ca, gate_ca,
            shift_ff, scale_ff, gate_ff,
        ) = self.adaLN(cond)

        # Self-attn
        h = modulate(self.norm1(x), shift_sa, scale_sa)
        h, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + gate_sa.unsqueeze(1) * h

        # Cross-attn
        h = modulate(self.norm2(x), shift_ca, scale_ca)
        h, _ = self.cross_attn(
            h,
            text,
            text,
            key_padding_mask=text_key_padding_mask,
            need_weights=False,
        )
        x = x + gate_ca.unsqueeze(1) * h

        # FFN
        h = modulate(self.norm3(x), shift_ff, scale_ff)
        h = self.mlp(h)
        x = x + gate_ff.unsqueeze(1) * h

        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden, out_channels, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden * 2)
        )
        self.linear = nn.Linear(hidden, out_channels)

        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, cond):
        shift, scale = self.adaLN(cond).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        x = self.linear(x)
        return x


class LatentDiT(nn.Module):
    def __init__(
        self,
        latent_channels=8,
        hidden=512,
        depth=8,
        heads=8,
        cond_dim=256,
        text_dim=512,
        mlp_ratio=4.0,
        dropout=0.0,
        max_hw=(10, 125),
        schema_gain=0.1,
        cond_clip=10.0,
    ):
        super().__init__()

        self.latent_channels = latent_channels
        self.hidden = hidden
        self.cond_dim = cond_dim
        self.max_h, self.max_w = max_hw
        self.schema_gain = schema_gain
        self.cond_clip = cond_clip

        self.in_proj = nn.Linear(latent_channels, hidden)
        self.text_proj = nn.Linear(text_dim, hidden)
        self.text_norm = nn.LayerNorm(hidden)

        self.time_embed = TimeEmbedding(cond_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim * 4),
            nn.SiLU(),
            nn.Linear(cond_dim * 4, cond_dim),
        )
        self.time_norm = nn.LayerNorm(cond_dim)

        self.pos_embed = nn.Parameter(
            torch.randn(1, self.max_h * self.max_w, hidden) * 0.02
        )

        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden=hidden,
                    heads=heads,
                    cond_dim=cond_dim,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        self.final_layer = FinalLayer(
            hidden=hidden,
            out_channels=latent_channels,
            cond_dim=cond_dim,
        )

    def forward(self, z, t, text_feat, schema_feat, text_attn_mask=None):
        """
        z: [B, C, H, W]
        t: [B]
        text_feat: [B, Nt, text_dim]
        schema_feat: [B, cond_dim]
        text_attn_mask: [B, Nt], True means valid token
        """
        B, C, H, W = z.shape
        if H > self.max_h or W > self.max_w:
            raise ValueError(
                f"Input latent spatial size {(H, W)} exceeds max_hw {(self.max_h, self.max_w)}"
            )

        x = z.permute(0, 2, 3, 1).reshape(B, H * W, C)
        x = self.in_proj(x)
        x = x + self.pos_embed[:, : H * W]

        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)
        t_emb = self.time_norm(t_emb)

        # calmer conditioning
        cond = t_emb + self.schema_gain * schema_feat
        cond = torch.clamp(cond, min=-self.cond_clip, max=self.cond_clip)

        text = self.text_proj(text_feat)
        text = self.text_norm(text)

        key_padding_mask = None
        if text_attn_mask is not None:
            # input mask True=valid token, PyTorch expects True=masked token
            key_padding_mask = ~text_attn_mask.bool()

        for blk in self.blocks:
            x = blk(x, text, cond, text_key_padding_mask=key_padding_mask)

        x = self.final_layer(x, cond)
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return x