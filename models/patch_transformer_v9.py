"""V9 ECG Transformer: 30-, 40- or 50-sample stride and four encoder layers.

Based directly on frozen V8: conv1 uses kernel=2*P+1, stride=P, padding=P
for the authorized P=30, P=40 or P=50; conv2 remains kernel7/stride1/padding3.
The four-layer encoder, BN/GELU, SE, positional encoding, CLS-plus-max
readout and 256-wide head input retain V8's architecture. Max pooling
produces feature activations, not channel gates.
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


def validate_patch_points(patch_points):
    require(isinstance(patch_points, int) and patch_points in (30, 40, 50),
            "V9 patch_points must be exactly 30, 40 or 50")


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


class PatchTransformerV9(torch.nn.Module):
    """Overlapping conv windows, seven-position fusion, four layers, CLS+max.

    P=30/40/50 produces 84/63/50 patch tokens, respectively. Conv1 windows
    are centered at P*j and have 2*P+1 samples. The two-convolution interior
    local receptive field is 8*P+1 samples: 241/321/401 samples (482/642/802 ms).
    This excludes global SE, training BatchNorm and attention dependencies.
    Conv padding handles the P=30/40 remainder without separately padding
    or truncating input; P=50 divides the input length exactly.
    Max pooling excludes CLS, which retains its separate readout branch.
    """

    def __init__(self, patch_points: int):
        super().__init__()
        validate_patch_points(patch_points)
        nn = torch.nn
        self.patch_points = patch_points
        self.num_patches = (2500 - 1) // patch_points + 1
        self.d_model = 128
        self.num_classes = 4
        self.patch = nn.Sequential(
            nn.Conv1d(12, 64, kernel_size=2 * patch_points + 1,
                      stride=patch_points, padding=patch_points, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            SE1D(128, r=8),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, 128))
        self.posenc = SinusoidalPositionalEncoding(128, max_len=self.num_patches + 1)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=2048, dropout=0.30,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=4)
        self.head = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(128, 4),
        )
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        require(x.ndim == 3 and x.shape[1:] == (12, 2500),
                "V9 requires X[B,12,2500], with no separate input padding or truncation")
        tokens = self.patch(x).transpose(1, 2)  # [B,num_patches,128]
        require(tokens.shape[1:] == (self.num_patches, 128),
                "Unexpected V9 patch token count or embedding width")
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)
        tokens = self.transformer_encoder(self.posenc(tokens))
        return self.head(torch.cat([tokens[:, 0], tokens[:, 1:].amax(dim=1)], dim=1))


def architecture(patch_points: int):
    validate_patch_points(patch_points)
    p = patch_points
    kernel = 2 * p + 1
    patches = (2500 - 1) // p + 1
    receptive_field = 8 * p + 1
    last_center = (patches - 1) * p
    return {"variant": "patch%d_v9" % p, "d_model": 128, "heads": 4, "layers": 4,
            "feedforward": 2048, "feedforward_expansion": 16,
            "convolutions": [{"in_channels": 12, "out_channels": 64, "kernel": kernel,
                              "stride": p, "padding": p, "bias": False},
                             {"in_channels": 64, "out_channels": 128, "kernel": 7,
                              "stride": 1, "padding": 3, "bias": False}],
            "patch_points": p, "nominal_patch_duration_ms": 2 * p,
            "patch": kernel, "stride": p, "patches": patches, "raw_patch_overlap": True,
            "patch_duration_ms": 2 * kernel, "patch_stride_ms": 2 * p,
            "patch_points_semantics": "nominal stride in raw samples; actual conv1 window is 2*P+1 samples",
            "input_samples": 2500, "input_padding_or_truncation": None,
            "input_length_remainder_mod_stride": 2500 % p,
            "remainder_handling": "ordinary Conv1d padding=P and floor output-length rule; no separate input padding or truncation",
            "first_convolution_receptive_field_samples": kernel,
            "first_convolution_receptive_field_ms": 2 * kernel,
            "first_convolution_adjacent_overlap_samples": p + 1,
            "first_convolution_adjacent_overlap_ms": 2 * (p + 1),
            "first_convolution_centers_samples": "%d*j, j=0..%d" % (p, patches - 1),
            "first_convolution_last_center_sample": last_center,
            "first_window_real_samples": p + 1,
            "last_window_right_padding_used_samples": last_center + p - 2499,
            "local_patch_fusion": "overlapping first-convolution windows; second convolution mixes j-3 through j+3",
            "local_fusion_patch_count": 7, "fused_token_local_support_overlap": True,
            "local_convolution_receptive_field_samples": receptive_field,
            "local_convolution_receptive_field_ms": 2 * receptive_field,
            "adjacent_local_support_overlap_samples": receptive_field - p,
            "adjacent_local_support_overlap_ms": 2 * (receptive_field - p),
            "local_receptive_field_scope": "interior positions; excludes SE, training BatchNorm and attention global dependencies",
            "fusion_boundary": "conv1 pads P raw samples each side; conv2 pads three feature positions each side; fewer real samples/neighbors at edges",
            "stem_normalization_activation": "BatchNorm1d then GELU after each convolution",
            "dropout": 0.3, "use_se": True, "se_reduction": 8,
            "se_scope": "per-sample channel weights from global mean across %d patch tokens" % patches,
            "positional_encoding": "sinusoidal plus learnable global scale",
            "positional_encoding_max_len": patches + 1,
            "cls": "learned parameter, truncated normal std=0.02; retained separate readout branch",
            "pooling": "CLS plus max over %d post-Transformer patch tokens; CLS excluded from max" % patches,
            "pooling_max_semantics": "per-feature-channel maximum activation; not a channel gate or normalized weight",
            "post_encoder_channel_gate": False, "head_input_width": 256,
            "tokens_including_cls": patches + 1,
            "encoder_initialization": "independent cloned layers with identical initial values",
            "embedding_type": "V8 extension with P=30/40/50 overlapping conv1 geometry; four encoder layers retained"}


def build_model(patch_points: int):
    return PatchTransformerV9(patch_points)
