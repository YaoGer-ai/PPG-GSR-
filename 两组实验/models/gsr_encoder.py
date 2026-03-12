"""
Advanced GSR/EDA Encoder inspired by cvxEDA and deep Multi-modal fusion.

EDA signaling contains two main components:
1. Tonic (Skin Conductance Level, SCL): Slow-varying baseline. Reflects general arousal.
2. Phasic (Skin Conductance Response, SCR): Fast-varying spikes. Reflects sympathetic nervous system (SNS) activations.

cvxEDA separates these using convex optimization.
Here, we implement a fast, neural network equivalent that approximates this separation
using multi-scale average pooling and differences, then extracts robust statistical 
features normalized by InstanceNorm, preventing the vanishing/exploding gradients seen 
in previous unscaled statistical extractors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GSRFeatureExtractor(nn.Module):
    """
    CVX-Inspired GSR Encoder.
    
    1. Tonic/Phasic Separation (Neural Approximation of cvxEDA):
       - Tonic = Low-pass filtered GSR (very large kernel smoothing)
       - Phasic = High-pass filtered GSR (Original - Low-passed)
       
    2. Epoch-level Feature Extraction:
       Extracted exactly at the 1200 epoch resolution (per 30 seconds).
       
    3. Proper Normalization:
       Applies InstanceNorm1d so that vastly different feature scales 
       (e.g., ranges vs means) do not destabilize the CNN weights.
    """

    # 64Hz * 30s = 1920 samples per epoch
    SAMPLES_PER_EPOCH = 1920

    def __init__(self, feat_dim=32, n_stat_features=6):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_stat_features = n_stat_features

        # We must normalize the extracted features across the temporal dimension 
        # so they have similar scales before feeding to the CNN.
        self.feature_norm = nn.InstanceNorm1d(n_stat_features, affine=False)

        # Lightweight CNN to encode the 1200-length sequence of 6 features
        self.encoder = nn.Sequential(
            nn.Conv1d(n_stat_features, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Conv1d(64, feat_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feat_dim),
            nn.GELU(),
        )

    def _approximate_cvx_eda_features(self, gsr):
        """
        Extracts cvxEDA-inspired features.
        
        Args:
            gsr: (B, L) raw GSR signal
        Returns:
            features: (B, n_stat_features, 1200)
        """
        B, L = gsr.shape
        epoch_size = L // 1200
        n_epochs = 1200

        # Reshape to (B, n_epochs, epoch_size) for per-epoch calculations
        gsr_trimmed = gsr[:, :n_epochs * epoch_size]
        epochs = gsr_trimmed.view(B, n_epochs, epoch_size)

        # --- 1. Tonic Component (SCL) ---
        # Tonic is slow-moving. The epoch mean is a great proxy for Tonic level.
        tonic_level = epochs.mean(dim=2)  # (B, 1200)

        # Tonic Derivative: change of SCL between epochs (useful for state transitions)
        tonic_shifted = torch.cat([tonic_level[:, :1], tonic_level[:, :-1]], dim=1)
        tonic_delta = tonic_level - tonic_shifted  # (B, 1200)

        # --- 2. Phasic Component (SCR) ---
        # Phasic is the rapid spike on top of the Tonic level.
        # We approximate the Phasic signal within the epoch by subtracting the epoch's Tonic level.
        tonic_expanded = tonic_level.unsqueeze(-1)  # (B, 1200, 1)
        phasic_signal = epochs - tonic_expanded     # (B, 1200, epoch_size)

        # Phasic features:
        # A) Phasic Energy (L1 norm approx): absolute sum of phasic responses
        phasic_energy = phasic_signal.abs().mean(dim=2)  # (B, 1200)

        # B) Phasic Variance / Power (L2 norm approx)
        phasic_power = phasic_signal.std(dim=2)  # (B, 1200)

        # C) Phasic Max Amplitude (Height of the largest SCR in the 30s window)
        phasic_max = phasic_signal.max(dim=2).values  # (B, 1200)

        # D) Phasic Activation Count (Proxy for sparsity/SMNA driver in cvxEDA)
        # We measure how much of the phasic signal is strongly positive (above a small threshold)
        # Phasic signal only goes 'up' in skin conductance.
        threshold = phasic_power.unsqueeze(-1) * 1.0 + 1e-6
        scr_activations = (phasic_signal > threshold).float().mean(dim=2)  # (B, 1200)

        # Stack into (B, 6, 1200)
        features = torch.stack([
            tonic_level,      # Feature 0: Overall arousal level
            tonic_delta,      # Feature 1: Arousal change
            phasic_energy,    # Feature 2: High frequency sympathetic activity
            phasic_power,     # Feature 3: Phasic variability
            phasic_max,       # Feature 4: Peak SCR response intensity
            scr_activations   # Feature 5: SCR frequency / sparsity duration
        ], dim=1)

        return features

    def forward(self, gsr):
        # 1. Extract CVX-inspired interpretable features: (B, 6, 1200)
        epoch_features = self._approximate_cvx_eda_features(gsr)
        
        # 2. **CRITICAL FIX**: Normalize the handcrafted features along the temporal dim!
        # Different features have wildly different magnitudes (e.g. max vs activations).
        # Without this, the Conv1d gradients collapse/explode.
        epoch_features = self.feature_norm(epoch_features)

        # 3. Encode into high-dimensional space
        encoded = self.encoder(epoch_features)  # (B, feat_dim, 1200)

        return encoded
