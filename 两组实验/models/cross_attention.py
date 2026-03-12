"""
Cross-Modal Attention Fusion Module.

Adapted from: sleep-staging-models-main/multimodal_model_crossattn.py

Allows PPG features to attend to GSR features (and vice versa),
enabling the model to leverage autonomic nervous system information
from GSR when PPG features alone are insufficient (e.g., for REM detection).
"""

import torch
import torch.nn as nn
import math


class CrossModalAttention(nn.Module):
    """Multi-head cross-attention: one modality queries another.

    Args:
        d_model: Feature dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
    """

    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, query, key_value):
        """
        Args:
            query:     (B, T, D) — the modality that "asks"
            key_value: (B, T, D) — the modality that "answers"
        Returns:
            out: (B, T, D)
        """
        B, T, D = query.shape

        Q = self.q_proj(query).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key_value).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(key_value).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.o_proj(out)
        return out


class CrossModalFusionBlock(nn.Module):
    """Bidirectional cross-modal fusion: PPG ↔ GSR.

    PPG attends to GSR, and the result is added back to PPG features
    via residual connection + layer norm.
    """

    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
        super().__init__()

        # PPG queries GSR
        self.ppg_cross_attn = CrossModalAttention(d_model, n_heads, dropout)

        # Feed-forward for PPG after fusion
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ppg_features, gsr_features):
        """
        Args:
            ppg_features: (B, D, T) — PPG encoder output (channels-first)
            gsr_features: (B, D, T) — GSR encoder output (channels-first)
        Returns:
            fused: (B, D, T) — enhanced PPG features
        """
        # Transpose to (B, T, D) for attention
        ppg = ppg_features.transpose(1, 2)
        gsr = gsr_features.transpose(1, 2)

        # Cross-attention: PPG queries GSR
        attended = self.ppg_cross_attn(ppg, gsr)
        ppg = self.norm1(ppg + self.dropout(attended))

        # FFN
        ppg = self.norm2(ppg + self.dropout(self.ffn(ppg)))

        # Transpose back to (B, D, T)
        return ppg.transpose(1, 2)
