"""
InceptionBlock module for multi-scale feature extraction.
Extracted from: InsightSleepNet-main/external_modules/inception.py (UNCHANGED)
Source: InsightSleepNet (SCI Zone 3)

This module applies parallel convolutions with different kernel sizes
to capture features at multiple temporal scales simultaneously.
Output channels = n_filters * 4 (3 conv branches + 1 maxpool branch).
"""

import torch
import torch.nn as nn


class InceptionBlock(nn.Module):
    """Multi-scale convolutional block inspired by GoogLeNet Inception.

    Architecture:
        input ──┬── Bottleneck ── Conv(k=kernel_sizes[0]) ──┐
                ├── Bottleneck ── Conv(k=kernel_sizes[1]) ──├── Concat ── BN ── (+residual) ── Activation
                ├── Bottleneck ── Conv(k=kernel_sizes[2]) ──┤
                └── MaxPool ── Conv(1×1)                   ──┘

    Output channels: n_filters * 4  (one n_filters per branch)
    """

    def __init__(self, in_channels, n_filters=32, kernel_sizes=[9, 19, 39],
                 bottleneck_channels=32, activation=nn.ReLU(), use_residual=True):
        super(InceptionBlock, self).__init__()
        self.use_residual = use_residual
        self.activation = activation
        self.use_bottleneck = bottleneck_channels > 0
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(
                in_channels=in_channels, out_channels=bottleneck_channels,
                kernel_size=1, bias=False)
        else:
            self.bottleneck = nn.Identity()
            bottleneck_channels = in_channels

        self.conv_layers = nn.ModuleList()
        for kernel_size in kernel_sizes:
            self.conv_layers.append(
                nn.Conv1d(
                    in_channels=bottleneck_channels, out_channels=n_filters,
                    kernel_size=kernel_size, padding=kernel_size // 2, bias=False))

        self.max_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(
            in_channels=in_channels, out_channels=n_filters,
            kernel_size=1, bias=False)

        self.batch_norm = nn.BatchNorm1d(num_features=n_filters * 4)

        # Residual connection
        if self.use_residual:
            self.residual = nn.Sequential(
                nn.Conv1d(in_channels=in_channels, out_channels=n_filters * 4,
                          kernel_size=1, bias=False),
                nn.BatchNorm1d(n_filters * 4)
            )

    def forward(self, x):
        org_x = x
        x = self.bottleneck(x)

        # Multi-scale convolutions
        outputs = [layer(x) for layer in self.conv_layers]

        # Max Pooling branch
        pool_out = self.max_pool(org_x)
        pool_out = self.conv_pool(pool_out)
        outputs.append(pool_out)

        # Concatenate all branches
        x = torch.cat(outputs, dim=1)
        x = self.batch_norm(x)

        if self.use_residual:
            x = x + self.residual(org_x)

        return self.activation(x)
