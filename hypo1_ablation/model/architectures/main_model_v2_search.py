"""Configurable FFN/dropout for the frozen MainModelV2 computation.

The original module is already part of locked trial source fingerprints. Its
constructor is repeated here, in the same module/initialization order, so the
default model consumes exactly the same RNG draws without changing that source.
Calling the base constructor and replacing layers would consume extra draws and
change subsequent initial weights. All patch, fusion, attention and readout
methods remain inherited from MainModelV2.
"""

import torch
from torch import nn

from model.architectures.main_model_v2 import MainModelV2
from model.architectures.patch25_transformer_v10 import (
    PATCH_COUNT,
    SE1D,
    SinusoidalPositionalEncoding,
    Window,
    attention_mask,
    normalize_window,
    require,
)


class MainModelV2Search(MainModelV2):
    """MainModelV2 with one dropout probability and a configurable FFN width."""

    def __init__(self, window_patches: Window = 2, dropout: float = 0.30,
                 feedforward: int = 2048):
        require(isinstance(dropout, (int, float)) and not isinstance(dropout, bool)
                and 0 <= dropout < 1, "dropout must be a number in [0, 1)")
        require(isinstance(feedforward, int) and not isinstance(feedforward, bool)
                and feedforward > 0, "feedforward must be a positive integer")
        nn.Module.__init__(self)
        self.window = normalize_window(window_patches)
        self.window_label = "global" if self.window == PATCH_COUNT else str(self.window)
        self.d_model = 256
        self.num_classes = 4
        self.patch_points = 25

        self.patch_conv = nn.Conv1d(12, 256, kernel_size=25, stride=25,
                                    padding=0, bias=False)
        self.patch_norm = nn.LayerNorm(256)
        self.patch_activation = nn.GELU()
        self.posenc = SinusoidalPositionalEncoding(256, max_len=PATCH_COUNT)
        self.cls = nn.Parameter(torch.zeros(1, 1, 256))
        layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=4, dim_feedforward=feedforward, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, 4),
        )
        self.register_buffer("attn_mask", attention_mask(self.window), persistent=False)
        nn.init.trunc_normal_(self.cls, std=0.02)

        # This block must remain after CLS initialization, as in the base model.
        self.cnn_fusion = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(256), nn.GELU(), SE1D(256, r=8),
        )


def build_model(window_patches: Window = 2, dropout: float = 0.30,
                feedforward: int = 2048) -> MainModelV2Search:
    return MainModelV2Search(window_patches=window_patches, dropout=dropout,
                             feedforward=feedforward)
