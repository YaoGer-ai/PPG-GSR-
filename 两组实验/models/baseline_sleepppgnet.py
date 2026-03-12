"""
SleepPPG-Net baseline model.
Extracted from: Wav2SleepNet/src/wav2sleep/models/ppgnet.py (unchanged)
Source: K. Kotzen et al., IEEE J-BHI 2023

The SleepPPG-Net architecture:
    1. WindowEncoder: 8 residual conv blocks that progressively downsample the raw PPG
    2. DenseBlock: Time-distributed dense layer (reshapes 4800 -> 1200 epochs)
    3. DilatedConvBlock x2: TCN-style sequence modeling with dilations [1,2,4,8,16,32]
    4. Classifier: Linear layer for sleep stage classification
"""

import torch
from torch import Tensor, nn

from .blocks import ConvBlock1D, ConvLayer1D
from .utils import get_activation


class SleepPPGNet(nn.Module):
    """Baseline SleepPPG-Net model.

    Input:  (batch_size, 1228800) — 10 hours of PPG at ~34.13 Hz (1024/30)
    Output: (batch_size, 1200, n_classes) — one prediction per 30-second epoch
    """

    INPUT_LENGTH: int = 1228800

    def __init__(
        self,
        n_classes: int = 4,
        feature_dim: int = 128,
        dropout: float = 0.2,
        activation: str = 'leaky',
        norm: str = 'batch',
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.conv_block = WindowEncoder(activation=activation, norm=norm)
        self.dense = DenseBlock(in_dim=1024, out_dim=feature_dim)
        self.dilated_convs = nn.Sequential(
            DilatedConvBlock(feature_dim=feature_dim, dropout=dropout,
                             activation=activation, norm=norm),
            DilatedConvBlock(feature_dim=feature_dim, dropout=dropout,
                             activation=activation, norm=norm),
        )
        self.classifier = nn.Linear(in_features=feature_dim, out_features=n_classes)

    def encode(self, x_BT: Tensor) -> Tensor:
        """Encode PPG waveform into feature representation.

        Args:
            x_BT: shape [N, 1228800]
        Returns:
            Tensor: shape [N, 1200, feature_dim]
        """
        if x_BT.size(1) != self.INPUT_LENGTH:
            raise ValueError(f'Input tensor had unexpected shape: {x_BT.size()}')
        x_B1T = torch.unsqueeze(x_BT, dim=1)
        x_BCT = self.conv_block(x_B1T)
        x_BFS = self.dense(x_BCT)
        x_BFS = self.dilated_convs(x_BFS)
        x_BSF = x_BFS.transpose(-1, -2)
        return x_BSF

    def forward(self, x_BT: Tensor) -> Tensor:
        """
        Args:
            x_BT: shape [N, 1228800]
        Returns:
            Tensor: shape [N, 1200, n_classes]
        """
        x_BSF = self.encode(x_BT)
        return self.classifier(x_BSF)


class WindowEncoder(nn.Module):
    """Sleep window encoder — 8 residual conv blocks.
    Progressively downsamples: 1228800 -> 4800 (each block halves via MaxPool(2)).
    Channel progression: 1 -> 16 -> 16 -> 32 -> 32 -> 64 -> 64 -> 128 -> 256
    """

    CHANNELS = [16, 16, 32, 32, 64, 64, 128, 256]

    def __init__(self, activation: str = 'leaky', norm: str = 'batch') -> None:
        super().__init__()
        blocks = []
        in_channels = 1
        for out_channels in self.CHANNELS:
            blocks.append(ConvBlock1D(in_channels, out_channels,
                                      activation=activation, norm=norm))
            in_channels = out_channels
        self.model = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:  x: shape [N, 1, 1228800]
        Returns: Tensor: shape [N, 256, 4800]
        """
        return self.model(x)


class DenseBlock(nn.Module):
    """Time-distributed dense layer.
    Reshapes encoder output from 4800 timesteps to 1200 epochs,
    each epoch being a 1024-dim vector (256 channels * 4 timesteps).
    Then applies linear projection to feature_dim.
    """

    def __init__(self, in_dim: int = 1024, out_dim: int = 128,
                 activation: str = 'leaky') -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.activation = get_activation(activation)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:  x: shape [N, 256, 4800]
        Returns: Tensor: shape [N, out_dim, 1200]
        """
        out = x.transpose(-1, -2).reshape(-1, 1200, 1024)
        out = self.linear(out)
        out = self.activation(out)
        return out.transpose(-1, -2)


class DilatedConvBlock(nn.Module):
    """Dilated Convolutional Block for sequence-level temporal modeling.
    Uses progressively wider dilations [1,2,4,8,16,32] with residual connection.
    """

    DILATIONS = [1, 2, 4, 8, 16, 32]

    def __init__(
        self,
        feature_dim: int = 128,
        dropout: float = 0.2,
        activation: str = 'leaky',
        norm: str = 'batch',
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        blocks = []
        self.kernel_size = kernel_size
        for dilation in self.DILATIONS:
            k_eff = kernel_size + (kernel_size - 1) * (dilation - 1)
            padding = k_eff // 2
            blocks.append(
                ConvLayer1D(
                    input_dim=feature_dim, output_dim=feature_dim,
                    kernel_size=kernel_size, stride=1,
                    dilation=dilation, padding=padding,
                    activation=activation, norm=norm,
                )
            )
        self.dropout = nn.Dropout(p=dropout)
        self.conv_layers = nn.Sequential(*blocks)
        self.activation = get_activation(activation)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:  x: shape [N, F, S]
        Returns: Tensor: shape [N, F, S]
        """
        out = self.conv_layers(x)
        out = self.dropout(out)
        out = out + x  # Residual connection
        out = self.activation(out)
        return out
