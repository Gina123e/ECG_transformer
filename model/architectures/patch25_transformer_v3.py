"""Patch25 V3: V1 with positional encoding removed; CLS plus mean pooling.

Independent V1 ablation; no imports from V1, V2 or the baseline project.
SE1D is adapted from Nicholas Kanos/PTBXL-Dataset-Thesiswork,
commit ee7a3998d145ef1dea868a408517bb30ec6638d5,
src/models/torch_models/transformer.py. Source SHA256:
c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9.
See README.md for architecture, attribution and experimental protocol.
"""
import torch
import torch.nn as nn


def require(condition, message):
    if not condition:
        raise ValueError(message)


class SE1D(nn.Module):
    """Squeeze-Excite for 1D feature maps: sample-specific gating of learned feature channels."""
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // r),
            nn.GELU(),
            nn.Linear(ch // r, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):           # x: (B, C, T)
        b, c, _ = x.shape
        w = self.pool(x).view(b, c) # (B, C)
        w = self.fc(w).view(b, c, 1)
        return x * w


class Patch25TransformerV3(torch.nn.Module):
    """100 disjoint 25-sample patches, two convolutional stages, then attention.

    SE retains global channel conditioning; non-overlap describes the raw patch
    windows, not independent tokens after SE/BatchNorm/Transformer processing.
    """

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.d_model = 128
        self.num_classes = 4
        self.patch = nn.Sequential(
            nn.Conv1d(12, 64, kernel_size=25, stride=25, padding=0, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            SE1D(128, r=8),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, 128))
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=2048, dropout=0.30,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(128, 4),
        )
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        require(x.ndim == 3 and x.shape[1:] == (12, 2500),
                "Patch25 V3 requires X[B,12,2500], with no padding or truncation")
        tokens = self.patch(x).transpose(1, 2)  # [B,100,128]
        require(tokens.shape[1:] == (100, 128), "Expected exactly 100 patch tokens of width 128")
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)
        tokens = self.transformer_encoder(tokens)  # [B,101,128]
        return self.head(torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1))


def architecture():
    return {"variant": "patch25_v3_no_pe", "d_model": 128, "heads": 4, "layers": 2,
            "feedforward": 2048, "feedforward_expansion": 16,
            "convolutions": [{"in_channels": 12, "out_channels": 64, "kernel": 25,
                              "stride": 25, "padding": 0, "bias": False},
                             {"in_channels": 64, "out_channels": 128, "kernel": 1,
                              "stride": 1, "padding": 0, "bias": False}],
            "patch": 25, "stride": 25, "patches": 100, "raw_patch_overlap": False,
            "patch_duration_ms": 50, "padding_or_truncation": None,
            "stem_normalization_activation": "BatchNorm1d then GELU after each convolution",
            "dropout": 0.3, "use_se": True, "se_reduction": 8,
            "se_scope": "per-sample channel weights from global mean across 100 patches",
            "positional_encoding": "none",
            "ablation_parent": "Patch25 V1: CLS plus mean pooling",
            "ablation_parent_model_sha256": "f44b9bfb01430bae49d285616c54040cc57b0b72e77942a5d84e94d48eee1540",
            "ablation_change": "remove sinusoidal table and its learnable scale; no position addition to CLS or patches",
            "parameter_count_delta_from_v1": -1,
            "initialization_control": "removed PE construction consumes no RNG; remaining random initialization order is unchanged",
            "temporal_information_scope": "no explicit inter-patch positions; within-patch sample order remains in the convolution",
            "cls": "learned parameter, truncated normal std=0.02",
            "pooling": "CLS plus mean", "tokens_including_cls": 101,
            "encoder_initialization": "independent cloned layers with identical initial values",
            "embedding_type": "user-requested nonlinear two-convolution + SE extension"}


def build_model():
    return Patch25TransformerV3()
