"""Patch25 V2: pool patch features using the last layer's CLS attention.

Independent model definition; it does not import or modify V1 or the baseline.
The convolutional stem, SE, positions, encoder parameterization and classifier
match Patch25 V1. The final mean-pooling branch is replaced by a normalized,
head-averaged CLS-to-patch attention pool. SE1D and sinusoidal positions derive
from Nicholas Kanos/PTBXL-Dataset-Thesiswork, commit
ee7a3998d145ef1dea868a408517bb30ec6638d5,
src/models/torch_models/transformer.py, SHA256
c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9.

Exported patch weights are the exact soft pooling coefficients used for that
forward pass. They are not anomaly probabilities or causal feature attribution.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def require(condition, message):
    if not condition:
        raise ValueError(message)


class SE1D(nn.Module):
    """Per-sample gates for learned feature channels, shared across patches."""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // r),
            nn.GELU(),
            nn.Linear(ch // r, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1)
        return x * w


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positions with a learned global scale, as in V1."""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x + self.scale * self.pe[:, :x.size(1), :]


class CLSAttentionEncoderLayer(nn.TransformerEncoderLayer):
    """Pre-LN encoder exposing the actual pre-dropout CLS attention row.

All learned parameters and their initialization come from the standard encoder
layer. Explicit attention avoids fused paths that do not expose probabilities.
The softmax is computed once; its probabilities feed both value aggregation
(with ordinary attention dropout) and the V2 pooling branch (without dropout).
"""

    def _attention_with_cls(self, x):
        batch, length, width = x.shape
        heads = self.self_attn.num_heads
        head_width = width // heads
        qkv = F.linear(x, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = (
            part.reshape(batch, length, heads, head_width).transpose(1, 2)
            for part in qkv.chunk(3, dim=-1)
        )
        # Explicit FP32 arithmetic keeps the exported softmax coefficients and
        # small patch masses stable under the outer CUDA BF16 autocast context.
        with torch.autocast(device_type=x.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1))
            scores = scores * (head_width ** -0.5)
            probabilities = torch.softmax(scores, dim=-1)
            cls_attention = probabilities[:, :, 0, :]  # [B,heads,101]
            dropped = F.dropout(
                probabilities, p=self.self_attn.dropout, training=self.training
            )
            attended = torch.matmul(dropped, v.float())
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        attended = F.linear(
            attended, self.self_attn.out_proj.weight, self.self_attn.out_proj.bias
        )
        return attended, cls_attention

    def forward(self, src, src_mask=None, src_key_padding_mask=None,
                is_causal=False, return_attention=False):
        require(self.norm_first and self.self_attn.batch_first,
                "V2 requires pre-LN, batch-first encoder layers")
        require(src_mask is None and src_key_padding_mask is None and not is_causal,
                "V2 uses fixed-length, unmasked, bidirectional ECG sequences")
        attended, cls_attention = self._attention_with_cls(self.norm1(src))
        x = src + self.dropout1(attended)
        normalized = self.norm2(x)
        feedforward = self.linear2(
            self.dropout(self.activation(self.linear1(normalized)))
        )
        x = x + self.dropout2(feedforward)
        if return_attention:
            return x, cls_attention
        return x


class Patch25TransformerV2(nn.Module):
    """Disjoint raw patches, with internal CLS attention controlling pooling.

Non-overlap describes the original 25-point windows. SE, BatchNorm and encoder
attention share information across positions before the final weighted pool.
"""

    def __init__(self):
        super().__init__()
        self.d_model = 128
        self.num_classes = 4
        # Keep the parameter-creation order identical to V1.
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
        self.posenc = SinusoidalPositionalEncoding(128, max_len=101)
        layer = CLSAttentionEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=2048, dropout=0.30,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(128, 4),
        )
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x, return_attention=False):
        require(x.ndim == 3 and x.shape[1:] == (12, 2500),
                "Patch25 V2 requires X[B,12,2500], with no padding or truncation")
        tokens = self.patch(x).transpose(1, 2)
        require(tokens.shape[1:] == (100, 128),
                "Expected exactly 100 patch tokens of width 128")
        tokens = torch.cat([self.cls.expand(x.size(0), -1, -1), tokens], dim=1)
        tokens = self.posenc(tokens)
        # Call layers directly so TransformerEncoder cannot bypass our explicit
        # attention implementation using a fused encoder fast path.
        for layer in self.transformer_encoder.layers[:-1]:
            tokens = layer(tokens)
        tokens, cls_attention = self.transformer_encoder.layers[-1](
            tokens, return_attention=True
        )
        if self.transformer_encoder.norm is not None:
            tokens = self.transformer_encoder.norm(tokens)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            patch_scores = cls_attention.float().mean(dim=1)[:, 1:]
            patch_mass = patch_scores.sum(dim=1, keepdim=True)
            normalized = patch_scores / patch_mass.clamp_min(
                torch.finfo(patch_scores.dtype).tiny
            )
            # A zero or subnormal total patch mass cannot be normalized
            # reliably. A uniform fallback keeps the pool normalized.
            patch_weights = torch.where(
                patch_mass >= torch.finfo(patch_scores.dtype).tiny, normalized,
                torch.full_like(normalized, 1.0 / normalized.shape[1]),
            )
            pooled = (patch_weights.unsqueeze(-1) * tokens[:, 1:].float()).sum(dim=1)
        logits = self.head(torch.cat([tokens[:, 0], pooled], dim=1))
        if return_attention:
            return logits, {
                "patch_weights": patch_weights,       # [B,100], exact pool weights
                "cls_attention": cls_attention,       # [B,4,101], before dropout
            }
        return logits


def architecture():
    return {
        "variant": "patch25_v2", "d_model": 128, "heads": 4, "layers": 2,
        "feedforward": 2048, "feedforward_expansion": 16,
        "convolutions": [
            {"in_channels": 12, "out_channels": 64, "kernel": 25,
             "stride": 25, "padding": 0, "bias": False},
            {"in_channels": 64, "out_channels": 128, "kernel": 1,
             "stride": 1, "padding": 0, "bias": False},
        ],
        "patch": 25, "stride": 25, "patches": 100, "raw_patch_overlap": False,
        "patch_duration_ms": 50, "padding_or_truncation": None,
        "stem_normalization_activation": "BatchNorm1d then GELU after each convolution",
        "dropout": 0.3, "use_se": True, "se_reduction": 8,
        "se_scope": "per-sample channel weights from global mean across 100 patches",
        "positional_encoding": "sinusoidal plus learnable global scale",
        "cls": "learned parameter, truncated normal std=0.02",
        "pooling": "CLS plus last-layer CLS-attention-weighted patch mean",
        "tokens_including_cls": 101,
        "attention_pool_source": "last encoder layer, CLS query to patch keys",
        "attention_pool_reduction": "mean four heads, remove CLS key, renormalize over 100 patches",
        "attention_pool_features": "final encoder outputs for the 100 patch tokens",
        "attention_pool_dropout": "pre-dropout probabilities; attention value path retains dropout",
        "attention_pool_gradient": "fully differentiable; weights are not detached",
        "attention_pool_zero_mass_fallback": "uniform weights if total patch mass is zero or subnormal",
        "attention_exports": {"patch_weights": "B x 100", "cls_attention": "B x 4 x 101"},
        "attention_interpretation": "soft pooling coefficients, not anomaly probabilities or causal attribution",
        "attention_arithmetic": "explicit FP32 QK scores, softmax, value accumulation and pooling; projections follow outer autocast",
        "numerical_difference_from_v1": "explicit attention replaces fused SDPA; same parameter shapes but not bitwise-identical kernels or dropout draws",
        "encoder_initialization": "independent cloned layers with identical initial values",
        "parameter_initialization": "same parameter creation order and shapes as V1; no new learned parameters",
        "embedding_type": "user-requested nonlinear two-convolution + SE extension",
    }


def build_model():
    return Patch25TransformerV2()
