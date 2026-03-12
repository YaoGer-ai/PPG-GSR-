"""
Utility functions for model building.
Extracted from: Wav2SleepNet/src/wav2sleep/models/utils.py (unchanged)
Source: wav2sleep (ML4H 2024)
"""

import torch
from torch import Tensor, nn


class ConvLayerNorm(nn.Module):
    """Layer norm for convolutional layers.
    Permute the input to have the channel dimension last, apply layer norm, and permute back.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(num_features, eps=eps, elementwise_affine=True)

    def forward(self, x_NCT: Tensor) -> Tensor:
        x_NTC = x_NCT.permute(0, 2, 1)
        x_NTC_norm = self.norm(x_NTC)
        return x_NTC_norm.permute(0, 2, 1)


def get_activation(name: str, **kwargs):
    """Return an activation function from its name."""
    if name == 'relu':
        return nn.ReLU(**kwargs)
    elif name == 'leaky':
        return nn.LeakyReLU(**kwargs)
    elif name == 'gelu':
        return nn.GELU(**kwargs)
    elif name == 'linear':
        return nn.Identity()
    else:
        raise ValueError(f'{name=} is unsupported.')


def get_norm(name=None, *args, **kwargs) -> nn.Module:
    if name == 'batch':
        return nn.BatchNorm1d(*args, **kwargs)
    elif name == 'instance':
        return nn.InstanceNorm1d(*args, **kwargs)
    elif name == 'layer':
        return ConvLayerNorm(*args, **kwargs)
    elif name is None:
        return nn.Identity()
    else:
        raise ValueError(f'Normalisation with {name=} unknown.')
