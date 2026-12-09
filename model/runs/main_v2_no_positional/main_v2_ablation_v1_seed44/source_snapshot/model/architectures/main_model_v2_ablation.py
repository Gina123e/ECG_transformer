"""Controlled, single-module ablations of the selected main model V2.

The complete search model is initialized first. Removing a module afterwards
preserves every retained parameter's initialization and the post-construction
RNG state for a fixed seed, without modifying the frozen complete-model source.

``no_positional`` removes the sinusoidal table and its learned scale. It does
not remove positional structure implicit in CNN padding or W2 grouping.
``no_cnn_fusion`` removes Conv2, BatchNorm, GELU and SE together; the independent
patch encoder remains. ``no_transformer_fusion`` removes both complete encoder
layers, including attention, FFN, normalization and their residual paths.

For the last ablation, the existing CLS parameter and 512-dimensional CLS+Max
classifier remain. CLS is then a learned, sample-independent constant; all
sample-dependent ECG features entering the classifier come from patch max
pooling. No substitute attention, pooling branch or projection is introduced.
"""

import torch
from torch import nn

from model.architectures.main_model_v2_search import MainModelV2Search
from model.architectures.patch25_transformer_v10 import Window, require


ABLATIONS = ("none", "no_positional", "no_cnn_fusion", "no_transformer_fusion")


class MainModelV2Ablation(MainModelV2Search):
    """One independent ablation; patch and classifier interfaces stay fixed."""

    def __init__(self, window_patches: Window = 2, dropout: float = 0.30,
                 feedforward: int = 2048, ablation: str = "none"):
        require(isinstance(ablation, str) and ablation in ABLATIONS,
                "ablation must be one of " + ", ".join(ABLATIONS))
        super().__init__(window_patches=window_patches, dropout=dropout,
                         feedforward=feedforward)
        self.ablation = ablation
        # Identity consumes no RNG and unregisters the replaced parameters.
        if ablation == "no_positional":
            self.posenc = nn.Identity()
        elif ablation == "no_cnn_fusion":
            self.cnn_fusion = nn.Identity()
        elif ablation == "no_transformer_fusion":
            self.transformer_encoder = nn.Identity()

    def encode_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        if self.ablation != "no_transformer_fusion":
            return super().encode_tokens(patch_tokens)
        self._check_patch_features(patch_tokens)
        # No encoder call: the retained CLS cannot acquire sample information.
        return torch.cat(
            [self.cls.expand(patch_tokens.size(0), -1, -1), patch_tokens], dim=1,
        )


def build_model(window_patches: Window = 2, dropout: float = 0.30,
                feedforward: int = 2048,
                ablation: str = "none") -> MainModelV2Ablation:
    return MainModelV2Ablation(window_patches=window_patches, dropout=dropout,
                              feedforward=feedforward, ablation=ablation)
