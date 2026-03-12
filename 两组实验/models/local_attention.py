"""
Local Attention module for signal quality-aware weighting.
Extracted from: InsightSleepNet-main/src/model.py (UNCHANGED logic)
Source: InsightSleepNet (SCI Zone 3)

This module learns to weight different segments of the PPG signal
based on their quality/importance via a large-kernel causal convolution
followed by Sigmoid activation.

The attention weights are interpretable — they can be visualized
to show which PPG segments the model considers most informative.
"""

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class Chomp1d(nn.Module):
    """Remove trailing padding from causal convolution output."""

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class LocalAttention(nn.Module):
    """Local Attention module for PPG signal quality weighting.

    Uses a large-kernel causal convolution to compute attention weights
    for each temporal position. The Sigmoid activation produces weights
    in [0, 1] that indicate signal quality/importance.

    Architecture:
        input (B, 1, T) -> CausalConv1D(1->8, k=7168) -> Chomp -> Conv1D(8->1, k=1) -> Sigmoid -> weights (B, 1, T)
        output = input * weights

    The large kernel (7168 ≈ 7 seconds at 1024 Hz) allows the attention
    to consider local context when assessing signal quality.
    """

    def __init__(self, kernel_size=7168, n_channels=8):
        super(LocalAttention, self).__init__()
        padding = kernel_size - 1
        self.causal_conv = weight_norm(nn.Conv1d(
            1, n_channels, kernel_size=kernel_size,
            stride=1, padding=padding, dilation=1))
        self.chomp = Chomp1d(padding)
        self.downsample = nn.Conv1d(n_channels, 1, 1)
        self.attention_net = nn.Sequential(
            self.causal_conv, self.chomp, self.downsample)

    def forward(self, x):
        """
        Args:
            x: shape [B, 1, T] — single-channel PPG signal
        Returns:
            weighted_x: shape [B, 1, T] — attention-weighted signal
            attention_weights: shape [B, 1, T] — attention map (for visualization)
        """
        att = self.attention_net(x)
        att = torch.sigmoid(att)
        weighted_x = x * att
        return weighted_x, att
