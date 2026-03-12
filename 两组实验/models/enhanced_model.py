"""
SleepPPGNet Enhanced — Fusion Model (A+B)

Combines SleepPPGNet baseline with:
    A) InceptionBlock (multi-scale feature extraction from InsightSleepNet)
    B) LocalAttention (signal quality weighting from InsightSleepNet)

Supports configurations for ablation study:
    - 'baseline':       SleepPPGNet only
    - 'attention':      SleepPPGNet + LocalAttention
    - 'inception':      SleepPPGNet + InceptionBlock
    - 'full':           SleepPPGNet + LocalAttention + InceptionBlock
    - 'inception_gsr':  SleepPPGNet + InceptionBlock + GSR Auxiliary Target (Multi-task)
"""

import torch
from torch import Tensor, nn

from .baseline_sleepppgnet import WindowEncoder, DenseBlock, DilatedConvBlock
from .inception_block import InceptionBlock
from .local_attention import LocalAttention
from .gsr_encoder import GSRFeatureExtractor


class SleepPPGNetEnhanced(nn.Module):
    """Enhanced SleepPPG-Net with LocalAttention + InceptionBlock."""

    INPUT_LENGTH: int = 1228800

    def __init__(
        self,
        n_classes: int = 4,
        feature_dim: int = 128,
        dropout: float = 0.2,
        activation: str = 'leaky',
        norm: str = 'batch',
        use_local_attention: bool = True,
        attention_kernel_size: int = 7168,
        attention_channels: int = 8,
        use_inception: bool = True,
        inception_n_filters: int = 32,
        inception_kernel_sizes: list = None,
        inception_bottleneck: int = 24,
        n_inception_blocks: int = 2,
        use_gsr: bool = False,
        gsr_n_heads: int = 4,
        gsr_dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.use_local_attention = use_local_attention
        self.use_inception = use_inception
        self.use_gsr = use_gsr
        self.feature_dim = feature_dim

        if inception_kernel_sizes is None:
            inception_kernel_sizes = [7, 15, 31]

        # === Module B: LocalAttention (optional) ===
        if self.use_local_attention:
            self.local_attention = LocalAttention(
                kernel_size=attention_kernel_size,
                n_channels=attention_channels,
            )

        # === Baseline: WindowEncoder ===
        self.window_encoder = WindowEncoder(activation=activation, norm=norm)

        # === Module A: InceptionBlocks (optional) ===
        if self.use_inception:
            inception_layers = []
            in_ch = 256
            for i in range(n_inception_blocks):
                inception_layers.append(InceptionBlock(
                    in_channels=in_ch,
                    n_filters=inception_n_filters,
                    kernel_sizes=inception_kernel_sizes,
                    bottleneck_channels=inception_bottleneck,
                    activation=nn.LeakyReLU(negative_slope=0.01),
                    use_residual=True,
                ))
                in_ch = inception_n_filters * 4
            self.inception_blocks = nn.Sequential(*inception_layers)

            self.channel_adapter = nn.Sequential(
                nn.Conv1d(in_ch, 256, kernel_size=1, bias=False),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(negative_slope=0.01),
            )

        # === Module C: GSR Auxiliary Head (Knowledge Distillation) ===
        if self.use_gsr:
            self.gsr_stat_features = 6  # match GSRFeatureExtractor outputs (Tonic, Phasic etc)
            self.gsr_feature_extractor = GSRFeatureExtractor(feat_dim=32, n_stat_features=self.gsr_stat_features)
            
            # This head tries to predict the 6 physiological GSR features 
            # using ONLY the PPG representation. Using a Mini-TCN to expand 
            # receptive field and capture long-term physiological trends like Tonic Level.
            self.gsr_aux_head = nn.Sequential(
                nn.Conv1d(feature_dim, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.1),
                
                nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.1),
                
                nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4),
                nn.BatchNorm1d(64),
                nn.GELU(),
                
                nn.Conv1d(64, self.gsr_stat_features, kernel_size=1)
            )

        # === Baseline: DenseBlock ===
        self.dense = DenseBlock(in_dim=1024, out_dim=feature_dim)

        # === Baseline: DilatedConvBlocks (TCN) ===
        self.dilated_convs = nn.Sequential(
            DilatedConvBlock(feature_dim=feature_dim, dropout=dropout,
                             activation=activation, norm=norm),
            DilatedConvBlock(feature_dim=feature_dim, dropout=dropout,
                             activation=activation, norm=norm),
        )

        # === Classifier ===
        self.classifier = nn.Linear(
            in_features=feature_dim, out_features=n_classes)

    @torch.no_grad()
    def extract_gsr_targets(self, gsr: Tensor) -> Tensor:
        """Build normalized epoch-level GSR supervision targets."""
        if not self.use_gsr:
            raise RuntimeError('GSR targets are only available when use_gsr=True.')

        gsr_targets = self.gsr_feature_extractor._approximate_cvx_eda_features(gsr)
        return self.gsr_feature_extractor.feature_norm(gsr_targets)

    def forward(self, x_BT: Tensor, gsr: Tensor = None):
        if x_BT.size(1) != self.INPUT_LENGTH:
            raise ValueError(f'Input tensor had unexpected shape: {x_BT.size()}')

        x = torch.unsqueeze(x_BT, dim=1)

        attention_weights = None
        if self.use_local_attention:
            x, attention_weights = self.local_attention(x)

        x = self.window_encoder(x)

        if self.use_inception:
            x = self.inception_blocks(x)
            x = self.channel_adapter(x)

        x = self.dense(x)

        # GSR Auxiliary Prediction (Multi-task Learning)
        # We only predict this during training to calculate loss.
        # We NEVER augment the representation x with GSR features directly.
        gsr_predictions = None
        gsr_targets = None
        if self.use_gsr and gsr is not None:
            # Predict GSR features from PPG
            gsr_predictions = self.gsr_aux_head(x)  # (B, 6, 1200)

            # Calculate actual ground-truth GSR statistical features
            gsr_targets = self.extract_gsr_targets(gsr)

        x = self.dilated_convs(x)
        x = x.transpose(-1, -2)
        logits = self.classifier(x)

        if self.use_gsr and gsr is not None:
            return logits, attention_weights, gsr_predictions, gsr_targets
        return logits, attention_weights

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def build_model(variant='full', n_classes=4, **kwargs):
    configs = {
        'baseline':      dict(use_local_attention=False, use_inception=False, use_gsr=False),
        'attention':     dict(use_local_attention=True,  use_inception=False, use_gsr=False),
        'inception':     dict(use_local_attention=False, use_inception=True,  use_gsr=False),
        'full':          dict(use_local_attention=True,  use_inception=True,  use_gsr=False),
        'inception_gsr': dict(use_local_attention=False, use_inception=True,  use_gsr=True),
    }
    if variant not in configs:
        raise ValueError(f"Unknown variant '{variant}'. Choose from: {list(configs.keys())}")

    config = configs[variant]
    config.update(kwargs)
    return SleepPPGNetEnhanced(n_classes=n_classes, **config)
