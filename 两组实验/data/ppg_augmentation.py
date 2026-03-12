"""
PPG Data Augmentation Module for Sleep Staging.

Adapted from: sleep-staging-models-main/ppg_with_noise_baseline.py

Augmentation techniques:
    1. Gaussian white noise — simulates sensor noise
    2. Baseline drift — simulates low-frequency motion artifacts
    3. Random time scaling — simulates heart rate variability
    4. Random amplitude scaling — simulates signal amplitude changes
"""

import torch
import torch.nn.functional as F
import numpy as np


class PPGAugmentor:
    """On-the-fly PPG signal augmentation during training.

    Usage:
        augmentor = PPGAugmentor()
        ppg_aug = augmentor(ppg_tensor)  # (B, L) -> (B, L)
    """

    def __init__(self, p=0.5, noise_level=0.05, drift_amplitude=0.08,
                 scale_range=(0.9, 1.1), time_shift_max=64):
        """
        Args:
            p: Probability of applying each augmentation
            noise_level: Gaussian noise std
            drift_amplitude: Max baseline drift amplitude
            scale_range: Random amplitude scaling range
            time_shift_max: Max samples to shift in time
        """
        self.p = p
        self.noise_level = noise_level
        self.drift_amplitude = drift_amplitude
        self.scale_range = scale_range
        self.time_shift_max = time_shift_max

    def __call__(self, ppg):
        """Apply augmentations to PPG tensor.

        Args:
            ppg: (B, L) tensor, already on device
        Returns:
            Augmented PPG tensor (B, L)
        """
        if not self.training_mode:
            return ppg

        batch_size, length = ppg.shape
        device = ppg.device

        # 1. Gaussian noise
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(ppg) * self.noise_level
            ppg = ppg + noise

        # 2. Baseline drift (low-frequency sinusoidal)
        if torch.rand(1).item() < self.p:
            t = torch.linspace(0, 1, length, device=device).unsqueeze(0)
            freq = torch.rand(1).item() * 0.3 + 0.05  # 0.05~0.35 Hz
            amp = torch.rand(1).item() * self.drift_amplitude
            drift = amp * torch.sin(2 * np.pi * freq * t)
            ppg = ppg + drift

        # 3. Random amplitude scaling
        if torch.rand(1).item() < self.p:
            lo, hi = self.scale_range
            scale = torch.empty(batch_size, 1, device=device).uniform_(lo, hi)
            ppg = ppg * scale

        # 4. Random time shift (circular)
        if torch.rand(1).item() < self.p:
            shift = torch.randint(-self.time_shift_max, self.time_shift_max + 1, (1,)).item()
            ppg = torch.roll(ppg, shifts=shift, dims=-1)

        return ppg

    @property
    def training_mode(self):
        return True  # Always active when called

    def __repr__(self):
        return (f"PPGAugmentor(p={self.p}, noise={self.noise_level}, "
                f"drift={self.drift_amplitude}, scale={self.scale_range})")


class GSRAugmentor:
    """On-the-fly GSR/EDA signal augmentation during training.

    GSR is a slow-changing signal, so augmentation is intentionally conservative:
      - Small noise to mimic measurement instability
      - Conservative amplitude scaling
      - No baseline drift, because drift would distort tonic physiology
    """

    def __init__(self, p=0.5, noise_level=0.01, scale_range=(0.98, 1.02)):
        self.p = p
        self.noise_level = noise_level
        self.scale_range = scale_range

    def __call__(self, gsr):
        """Apply augmentations to GSR tensor. (B, L) -> (B, L)"""
        batch_size, length = gsr.shape
        device = gsr.device

        # 1. Small Gaussian noise
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(gsr) * self.noise_level
            gsr = gsr + noise

        # 2. Random amplitude scaling (conservative)
        if torch.rand(1).item() < self.p:
            lo, hi = self.scale_range
            scale = torch.empty(batch_size, 1, device=device).uniform_(lo, hi)
            gsr = gsr * scale

        return gsr

    def __repr__(self):
        return (f"GSRAugmentor(p={self.p}, noise={self.noise_level}, "
                f"scale={self.scale_range})")
