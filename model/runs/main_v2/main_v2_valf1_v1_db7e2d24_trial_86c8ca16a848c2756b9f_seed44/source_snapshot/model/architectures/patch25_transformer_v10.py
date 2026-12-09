"""V7-derived D256 ECG Transformer with controlled local attention windows.

The CNN still produces 100 patches. Independent W1/W2/W5/W10/global models
share the same architecture and differ only in patch-to-patch attention masks.
CLS can read the entire sequence; patch queries cannot read CLS, preventing
CLS from broadcasting global context back into patches in encoder layer two.
This CLS rule also applies to the new D256 global control. It differs from
the original D128 V7's bidirectional CLS connectivity.

Derived from patch25_transformer_v7.py, SHA256:
89261f524df0dfc73795793e112e34de2d4d0fba7b7a9896777a95dbb411e97a.
SE1D and sinusoidal positions are adapted from
Nicholas Kanos/PTBXL-Dataset-Thesiswork,
commit ee7a3998d145ef1dea868a408517bb30ec6638d5,
src/models/torch_models/transformer.py, source SHA256:
c440ab57d8dc905232d72a12c7021f83194871dbec75a0b25e82a9c3c1ce58c9.
See README.md for attribution and the experiment protocol.
"""

import math
from contextlib import nullcontext
from typing import Union

import torch
import torch.nn as nn


Window = Union[int, str]
PATCH_COUNT = 100
EXPECTED_PARAMETERS = 2_868_773
SUPPORTED_WINDOWS = (1, 2, 5, 10, PATCH_COUNT)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_window(window: Window) -> int:
    """Return the patch count per fixed window; 'global' means all 100."""
    if isinstance(window, str):
        value = window.strip().lower()
        if value == "global":
            return PATCH_COUNT
        require(value in {"1", "2", "5", "10", "100"},
                "window must be 1, 2, 5, 10, 100, or 'global'")
        window = int(value)
    require(isinstance(window, int) and not isinstance(window, bool)
            and window in SUPPORTED_WINDOWS,
            "window must be 1, 2, 5, 10, 100, or 'global'")
    return window


def attention_mask(window: Window, *, device=None) -> torch.Tensor:
    """101 x 101 bool mask: True blocks a query-to-key connection.

    Index 0 is CLS. Patch j has sequence index j+1 and group floor(j/W).
    The same fixed, non-overlapping groups are used in both encoder layers.
    This is dense masked attention, not a sparse-compute implementation.
    """
    width = normalize_window(window)
    groups = torch.arange(PATCH_COUNT, device=device) // width
    mask = torch.zeros(PATCH_COUNT + 1, PATCH_COUNT + 1,
                       dtype=torch.bool, device=device)
    mask[1:, 0] = True
    mask[1:, 1:] = groups[:, None] != groups[None, :]
    return mask


class SE1D(nn.Module):
    """Sample-specific feature-channel gates derived from all patch positions."""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // r), nn.GELU(),
            nn.Linear(ch // r, ch), nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.shape
        return x * self.fc(self.pool(x).view(b, c)).view(b, c, 1)


class SinusoidalPositionalEncoding(nn.Module):
    """V7's fixed sinusoidal positions with one learnable global scale."""

    def __init__(self, d_model: int, max_len: int = 101):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x + self.scale * self.pe[:, :x.size(1), :]


class Patch25TransformerV10(nn.Module):
    """D256 V7 stem and two masked encoders, followed by CLS + patch-max."""

    def __init__(self, window: Window = "global"):
        super().__init__()
        self.window = normalize_window(window)
        self.window_label = "global" if self.window == PATCH_COUNT else str(self.window)
        self.d_model = 256
        self.num_classes = 4
        self.patch = nn.Sequential(
            nn.Conv1d(12, 64, kernel_size=51, stride=25, padding=25, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 256, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(256), nn.GELU(), SE1D(256, r=8),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, 256))
        self.posenc = SinusoidalPositionalEncoding(256, max_len=101)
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
        # Deterministic configuration, not a learned tensor. Record window in
        # checkpoint metadata; excluding it from state_dict permits same-weight
        # cross-window checks without overwriting the receiving model's mask.
        self.register_buffer("attn_mask", attention_mask(self.window), persistent=False)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def encode_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Encode pre-position CNN features [B,100,256], returning [B,101,256].

        This entry point isolates encoder connectivity from the CNN, global SE
        gates, and training-mode BatchNorm for meaningful locality checks.
        """
        require(patch_tokens.ndim == 3 and patch_tokens.shape[1:] == (100, 256),
                "encode_tokens requires patch features [B,100,256]")
        tokens = torch.cat(
            [self.cls.expand(patch_tokens.size(0), -1, -1), patch_tokens], dim=1,
        )
        return self.transformer_encoder(
            self.posenc(tokens), mask=self.attn_mask, is_causal=False,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return encoded CLS and patch features [B,101,256]."""
        require(x.ndim == 3 and x.shape[1:] == (12, 2500),
                "Patch25 V10 requires X[B,12,2500], without input padding or truncation")
        return self.encode_tokens(self.patch(x).transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)
        pooled = torch.cat([tokens[:, 0], tokens[:, 1:].amax(dim=1)], dim=1)
        return self.head(pooled)


def build_model(window: Window = "global") -> Patch25TransformerV10:
    return Patch25TransformerV10(window=window)


def architecture(window: Window = "global") -> dict:
    width = normalize_window(window)
    label = "global" if width == PATCH_COUNT else str(width)
    return {
        "variant": "patch25_v10_" + ("global" if width == PATCH_COUNT else "w" + label),
        "base_variant": "patch25_v7", "d_model": 256, "heads": 4,
        "head_dimension": 64, "layers": 2, "feedforward": 2048,
        "feedforward_expansion": 8, "dropout": 0.3,
        "convolutions": [
            {"in_channels": 12, "out_channels": 64, "kernel": 51,
             "stride": 25, "padding": 25, "bias": False},
            {"in_channels": 64, "out_channels": 256, "kernel": 7,
             "stride": 1, "padding": 3, "bias": False},
        ],
        "patch": 51, "stride": 25, "patches": 100,
        "tokens_including_cls": 101, "raw_patch_overlap": True,
        "patch_duration_ms": 102, "patch_stride_ms": 50,
        "padding_or_truncation": None,
        "first_convolution_centers_samples": "25*j, j=0..99",
        "local_convolution_receptive_field_samples": 201,
        "local_convolution_receptive_field_ms": 402,
        "adjacent_local_support_overlap_samples": 176,
        "local_receptive_field_scope": "interior positions; excludes global SE and training BatchNorm dependencies",
        "fusion_boundary": "conv1 pads 25 raw samples each side; conv2 pads three feature positions each side",
        "stem_normalization_activation": "BatchNorm1d then GELU after each convolution",
        "use_se": True, "se_reduction": 8,
        "se_scope": "per-sample channel weights from global mean across 100 patches",
        "positional_encoding": "sinusoidal plus learnable global scale",
        "window": label, "window_patches": width,
        "window_count": PATCH_COUNT // width,
        "attention_grouping": "fixed non-overlapping patch groups floor(j/window); identical boundaries in both layers",
        "attention_implementation": "dense 101x101 bool mask; no sparse-compute speedup claimed",
        "attention_mask_convention": "True blocks query-to-key attention",
        "patch_padding": 0, "shifted_windows": False,
        "cls": "learned parameter, truncated normal std=0.02; one-way global readout",
        "cls_connectivity": "CLS queries all keys including CLS; patch queries cannot read CLS",
        "global_control_definition": "all 100 patches attend all patches; same one-way CLS rule as local variants",
        "difference_from_original_v7_cls": "original V7 lets patch queries read CLS; V10 forbids this to prevent second-layer global broadcast",
        "pooling": "CLS plus max over 100 post-Transformer patch tokens; CLS excluded from max",
        "head_input_width": 512, "head_hidden_width": 128,
        "parameter_count_expected": EXPECTED_PARAMETERS,
        "encoder_initialization": "independent cloned layers with identical initial values, as in V7",
        "mask_checkpoint_policy": "nonpersistent deterministic buffer reconstructed from frozen window configuration",
        "window1_interpretation": "patch attention is self-only; CNN and global SE still mix information before attention",
    }


def self_check(device: Union[str, torch.device] = "cpu", *, seed: int = 13579) -> dict:
    """Check synthetic-input contracts and attention locality; reads no dataset.

    Caller chooses the authorized CPU/GPU allocation and saves this report.
    RNG state is restored on return. This function never runs on import.
    """
    device = torch.device(device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [torch.cuda.current_device() if device.index is None else device.index]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        reference = build_model("global").to(device).eval()
        shared_state = reference.state_dict()
        x = torch.randn(2, 12, 2500, device=device)
        patch_tokens = torch.randn(2, 100, 256, device=device)
        changed_tokens = patch_tokens.clone()
        changed_tokens[:, -1] += torch.linspace(-2.0, 2.0, 256, device=device)
        targets = torch.tensor([0, 3], device=device)
        reports = []

        with torch.no_grad():
            cls_and_patches = torch.cat([reference.cls.expand(2, -1, -1), patch_tokens], dim=1)
            explicit_global_mask = torch.zeros(101, 101, dtype=torch.bool, device=device)
            explicit_global_mask[1:, 0] = True
            global_expected = reference.transformer_encoder(
                reference.posenc(cls_and_patches), mask=explicit_global_mask, is_causal=False,
            )

        for width in SUPPORTED_WINDOWS:
            model = build_model(width).to(device).eval()
            model.load_state_dict(shared_state, strict=True)
            count = sum(p.numel() for p in model.parameters())
            require(count == EXPECTED_PARAMETERS, f"Unexpected parameter count: {count}")
            mask = model.attn_mask
            require(tuple(mask.shape) == (101, 101) and mask.dtype == torch.bool,
                    "Attention mask must be 101x101 bool")
            require(not bool(mask[0].any()) and bool(mask[1:, 0].all()),
                    "CLS must read all keys; patch queries must not read CLS")
            require(bool((~mask[1:]).sum(dim=1).eq(width).all()),
                    "Every patch must see exactly W patch keys")
            require(not bool(torch.diagonal(mask).any()), "Every token must see its own key")
            indices = torch.arange(100, device=device)
            expected_groups = indices[:, None] // width != indices[None, :] // width
            require(torch.equal(mask[1:, 1:], expected_groups), "Incorrect patch-to-window mapping")

            with torch.no_grad():
                patches = model.patch(x).transpose(1, 2)
                require(tuple(patches.shape) == (2, 100, 256), "CNN patch shape mismatch")
                features = model.forward_features(x)
                logits = model(x)
                require(tuple(features.shape) == (2, 101, 256), "Encoder feature shape mismatch")
                require(tuple(logits.shape) == (2, 4) and bool(torch.isfinite(logits).all()),
                        "Logits must be finite [B,4]")
                expected_logits = model.head(torch.cat(
                    [features[:, 0], features[:, 1:].amax(dim=1)], dim=1,
                ))
                require(torch.allclose(logits, expected_logits, atol=1e-6, rtol=1e-6),
                        "Forward must use CLS plus max excluding CLS")
                encoded = model.encode_tokens(patch_tokens)
                changed = model.encode_tokens(changed_tokens)
                cls_change = float((encoded[:, 0] - changed[:, 0]).abs().max())
                require(cls_change > 1e-7, "CLS must respond to the distant changed patch")
                isolation_error = None
                global_error = None
                if width < 100:
                    isolation_error = float((encoded[:, 1:1 + width]
                                             - changed[:, 1:1 + width]).abs().max())
                    require(isolation_error < 1e-5,
                            f"Cross-window/CLS leakage into patch outputs: {isolation_error}")
                else:
                    global_error = float((encoded - global_expected).abs().max())
                    require(torch.allclose(encoded, global_expected, atol=1e-6, rtol=1e-6),
                            "W100 must equal explicitly masked one-way-CLS global attention")

            model.train()
            model.zero_grad(set_to_none=True)
            precision_context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                                 if device.type == "cuda" else nullcontext())
            with precision_context:
                loss = nn.functional.cross_entropy(model(x), targets)
            loss.backward()
            require(bool(torch.isfinite(loss)), "Synthetic loss must be finite")
            for name, parameter in model.named_parameters():
                require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),
                        f"Missing or nonfinite gradient: {name}")
            important_gradients = {
                "conv1": model.patch[0].weight.grad,
                "cls": model.cls.grad,
                "encoder_attention": model.transformer_encoder.layers[0].self_attn.in_proj_weight.grad,
            }
            gradient_norms = {name: float(grad.norm()) for name, grad in important_gradients.items()}
            require(all(norm > 0 for norm in gradient_norms.values()),
                    "CNN, CLS, and encoder attention must receive nonzero gradients")
            reports.append({
                "window": model.window_label, "parameters": count,
                "patch_shape": list(patches.shape), "feature_shape": list(features.shape),
                "logit_shape": list(logits.shape), "mask_contract_passed": True,
                "pooling_contract_passed": True, "cross_window_max_abs_error": isolation_error,
                "global_control_max_abs_error": global_error,
                "cls_max_abs_change": cls_change, "finite_backward_passed": True,
                "backward_mode": "train",
                "backward_precision": "bfloat16_autocast" if device.type == "cuda" else "float32",
                "gradient_norms": gradient_norms,
            })

        return {"passed": True, "device": str(device), "seed": seed,
                "torch_version": torch.__version__, "reads_dataset": False,
                "global_equivalence_scope": "same one-way CLS connectivity, not original bidirectional V7",
                "locality_scope": "encoder input; CNN/SE/BatchNorm excluded from isolation test",
                "locality_mode": "eval_float32",
                "variants": reports}
