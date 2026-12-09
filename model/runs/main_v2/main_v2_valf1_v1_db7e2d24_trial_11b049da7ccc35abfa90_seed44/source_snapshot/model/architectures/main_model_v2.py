"""Main model V2: independent 256-D patches, then CNN and Transformer fusion.

Each initial token uses exactly one non-overlapping 25-sample, 12-lead patch.
Patchwise LayerNorm preserves this independence in training and evaluation.
Positions are added once, before the CNN fusion block. Patch encoding, CNN
fusion and Transformer input all have width 256, allowing later architectural
ablations without adding a dimension-conversion layer. This module implements
the complete V2; the scope of a future fusion ablation is not selected here.

The W2 encoder and CLS+Max classifier follow the selected historical V10 model.
SE is global across patches; neither the full stem nor W2 attention implies a
strict two-raw-patch receptive field. Attention uses the existing dense mask.
Reused SE and positional helpers retain their attribution in
patch25_transformer_v10.py and REFERENCE_LICENSES.txt.
"""

import torch
from torch import nn

from model.architectures.patch25_transformer_v10 import (
    PATCH_COUNT,
    SE1D,
    SinusoidalPositionalEncoding,
    Window,
    attention_mask,
    normalize_window,
    require,
)


class MainModelV2(nn.Module):
    """12 x 2500 ECG -> 100 x 256 independent embeddings -> four logits."""

    def __init__(self, window_patches: Window = 2):
        super().__init__()
        self.window = normalize_window(window_patches)
        self.window_label = "global" if self.window == PATCH_COUNT else str(self.window)
        self.d_model = 256
        self.num_classes = 4
        self.patch_points = 25

        # k == stride and no padding: exactly 100 disjoint raw-signal patches.
        self.patch_conv = nn.Conv1d(12, 256, kernel_size=25, stride=25,
                                    padding=0, bias=False)
        self.patch_norm = nn.LayerNorm(256)
        self.patch_activation = nn.GELU()
        self.posenc = SinusoidalPositionalEncoding(256, max_len=PATCH_COUNT)
        self.cls = nn.Parameter(torch.zeros(1, 1, 256))
        layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=4, dim_feedforward=2048, dropout=0.30,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(128, 4),
        )
        self.register_buffer("attn_mask", attention_mask(self.window), persistent=False)
        nn.init.trunc_normal_(self.cls, std=0.02)

        # Conv2 aggregates neighboring patches without changing their width.
        self.cnn_fusion = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(256), nn.GELU(), SE1D(256, r=8),
        )

    @staticmethod
    def _check_patch_features(tokens: torch.Tensor):
        require(tokens.ndim == 3 and tokens.shape[1:] == (PATCH_COUNT, 256),
                "Expected patch features [B,100,256]")

    def encode_patches(self, x: torch.Tensor) -> torch.Tensor:
        """Return independent [B,100,256] embeddings before positional addition."""
        require(x.ndim == 3 and x.shape[1:] == (12, 2500),
                "Main model V2 requires X[B,12,2500], without padding or cropping")
        patches = self.patch_conv(x).transpose(1, 2)
        return self.patch_activation(self.patch_norm(patches))

    def position_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Add absolute positions 0..99 without mixing any ECG patch values."""
        self._check_patch_features(patches)
        return self.posenc(patches)

    def fuse_patches(self, positioned: torch.Tensor) -> torch.Tensor:
        """First fusion stage: neighboring Conv2 features, normalization and SE."""
        self._check_patch_features(positioned)
        return self.cnn_fusion(positioned.transpose(1, 2)).transpose(1, 2)

    def encode_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Transformer fusion of already-positioned features; no second PE."""
        self._check_patch_features(patch_tokens)
        tokens = torch.cat(
            [self.cls.expand(patch_tokens.size(0), -1, -1), patch_tokens], dim=1,
        )
        return self.transformer_encoder(tokens, mask=self.attn_mask, is_causal=False)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.position_patches(self.encode_patches(x))
        return self.encode_tokens(self.fuse_patches(patches))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)
        pooled = torch.cat([tokens[:, 0], tokens[:, 1:].amax(dim=1)], dim=1)
        return self.head(pooled)


def build_model(window_patches: Window = 2) -> MainModelV2:
    return MainModelV2(window_patches=window_patches)
