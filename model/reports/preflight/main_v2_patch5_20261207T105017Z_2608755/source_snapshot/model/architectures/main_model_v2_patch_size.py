"""Patch-size control for MainModelV2Search, without changing frozen sources.

The 25-point setting preserves the reference constructor's initialization order
and computation. The 5-point setting encodes the same 2500-point ECG into 500
independent tokens. Only the first convolution's kernel/stride, token count,
positional-buffer length, and attention-mask extent depend on patch size.

Conv2 still spans seven tokens; the default fixed attention window still spans
two tokens in both encoder layers. Their durations in raw time therefore shrink
with patch size. SE remains global, CLS reads all tokens, and patch queries
cannot read CLS. This is the existing dense masked attention implementation.
"""

import torch
from torch import nn

from model.architectures.main_model_v2_search import MainModelV2Search
from model.architectures.patch25_transformer_v10 import (
    SE1D,
    SinusoidalPositionalEncoding,
    Window,
    normalize_window,
    require,
)


def _window_for_count(window: Window, patch_count: int) -> int:
    """Keep existing window choices, resolving 'global' for this token count."""
    if isinstance(window, str) and window.strip().lower() == "global":
        return patch_count
    width = normalize_window(window)
    require(patch_count % width == 0, "window_patches must divide the patch count")
    return width


def _attention_mask(patch_count: int, window: int) -> torch.Tensor:
    """Fixed windows with global CLS readout and no CLS-to-patch broadcast."""
    groups = torch.arange(patch_count) // window
    mask = torch.zeros(patch_count + 1, patch_count + 1, dtype=torch.bool)
    mask[1:, 0] = True
    mask[1:, 1:] = groups[:, None] != groups[None, :]
    return mask


class MainModelV2PatchSize(MainModelV2Search):
    """Independent 5- or 25-point embeddings, followed by unchanged V2 fusion."""

    def __init__(self, patch_points: int = 5, window_patches: Window = 2,
                 dropout: float = 0.30, feedforward: int = 2048):
        require(isinstance(patch_points, int) and not isinstance(patch_points, bool)
                and patch_points in (5, 25), "patch_points must be 5 or 25")
        require(isinstance(dropout, (int, float)) and not isinstance(dropout, bool)
                and 0 <= dropout < 1, "dropout must be a number in [0, 1)")
        require(isinstance(feedforward, int) and not isinstance(feedforward, bool)
                and feedforward > 0, "feedforward must be a positive integer")
        patch_count = 2500 // patch_points
        window = _window_for_count(window_patches, patch_count)
        nn.Module.__init__(self)
        self.patch_points = patch_points
        self.patch_count = patch_count
        self.window = window
        self.window_label = "global" if window == patch_count else str(window)
        self.d_model = 256
        self.num_classes = 4

        # Match MainModelV2Search's module/RNG order for exact 25-point parity.
        self.patch_conv = nn.Conv1d(12, 256, kernel_size=patch_points,
                                    stride=patch_points, padding=0, bias=False)
        self.patch_norm = nn.LayerNorm(256)
        self.patch_activation = nn.GELU()
        self.posenc = SinusoidalPositionalEncoding(256, max_len=patch_count)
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
        self.register_buffer("attn_mask", _attention_mask(patch_count, window),
                             persistent=False)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.cnn_fusion = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(256), nn.GELU(), SE1D(256, r=8),
        )

    def _check_patch_features(self, tokens: torch.Tensor):
        """Override the base's fixed 100-token guard for all inherited methods."""
        require(tokens.ndim == 3 and tokens.shape[1:] == (self.patch_count, 256),
                f"Expected patch features [B,{self.patch_count},256]")


def build_model(patch_points: int = 5, window_patches: Window = 2,
                dropout: float = 0.30, feedforward: int = 2048) -> MainModelV2PatchSize:
    return MainModelV2PatchSize(patch_points=patch_points, window_patches=window_patches,
                                dropout=dropout, feedforward=feedforward)
