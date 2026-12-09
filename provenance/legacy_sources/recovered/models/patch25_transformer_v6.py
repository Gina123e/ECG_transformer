"""V6 Patch25 ECG Transformer with local fusion of neighboring patches.

Direct V1 architecture extension: only the second convolution changes from
kernel1/padding0 to kernel7/padding3. Initial raw patches remain disjoint;
the second convolution gives neighboring token features overlapping support.
SE1D and sinusoidal positions are adapted from
Nicholas Kanos/PTBXL-Dataset-Thesiswork,
commit ee7a3998d145ef1dea868a408517bb30ec6638d5,
src/models/torch_models/transformer.py. Source SHA256:
c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9.
See README.md for architecture, attribution and experimental protocol.
"""
import math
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


class SinusoidalPositionalEncoding(nn.Module):
    """
    Standard sinusoidal positions with a learnable global scale (often helps).
    """
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):  # x: (B, L, d)
        L = x.size(1)
        return x + self.scale * self.pe[:, :L, :]


class Patch25TransformerV6(torch.nn.Module):
    """100 initial disjoint patches, seven-patch local fusion, then attention.

    The second convolution mixes j-3 through j+3 at each interior position.
    Its local convolutional receptive field is 175 samples (350 ms), with
    overlapping support between adjacent tokens. This excludes the global
    dependencies introduced by SE, training-mode BatchNorm and self-attention.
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
            nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            SE1D(128, r=8),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, 128))
        self.posenc = SinusoidalPositionalEncoding(128, max_len=101)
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
                "Patch25 V6 requires X[B,12,2500], with no input padding or truncation")
        tokens = self.patch(x).transpose(1, 2)  # [B,100,128]
        require(tokens.shape[1:] == (100, 128), "Expected exactly 100 patch tokens of width 128")
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)
        tokens = self.transformer_encoder(self.posenc(tokens))  # [B,101,128]
        return self.head(torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1))


def architecture():
    return {"variant": "patch25_v6", "d_model": 128, "heads": 4, "layers": 2,
            "feedforward": 2048, "feedforward_expansion": 16,
            "convolutions": [{"in_channels": 12, "out_channels": 64, "kernel": 25,
                              "stride": 25, "padding": 0, "bias": False},
                             {"in_channels": 64, "out_channels": 128, "kernel": 7,
                              "stride": 1, "padding": 3, "bias": False}],
            "patch": 25, "stride": 25, "patches": 100, "raw_patch_overlap": False,
            "patch_duration_ms": 50, "padding_or_truncation": None,
            "local_patch_fusion": "learned second-convolution mixing of j-3 through j+3",
            "local_fusion_patch_count": 7, "fused_token_local_support_overlap": True,
            "local_convolution_receptive_field_samples": 175,
            "local_convolution_receptive_field_ms": 350,
            "adjacent_local_support_overlap_samples": 150,
            "adjacent_local_support_overlap_ms": 300,
            "local_receptive_field_scope": "interior positions; excludes SE, training BatchNorm and attention global dependencies",
            "fusion_boundary": "three zero-padded patch positions on each side; fewer real neighbors at edges",
            "stem_normalization_activation": "BatchNorm1d then GELU after each convolution",
            "dropout": 0.3, "use_se": True, "se_reduction": 8,
            "se_scope": "per-sample channel weights from global mean across 100 patches",
            "positional_encoding": "sinusoidal plus learnable global scale",
            "cls": "learned parameter, truncated normal std=0.02",
            "pooling": "CLS plus mean", "tokens_including_cls": 101,
            "encoder_initialization": "independent cloned layers with identical initial values",
            "embedding_type": "V1 nonlinear two-convolution + SE extension with second-convolution local patch fusion"}


def build_model():
    return Patch25TransformerV6()
