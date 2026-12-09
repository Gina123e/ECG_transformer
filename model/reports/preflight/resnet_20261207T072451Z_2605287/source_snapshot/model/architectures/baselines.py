# Native PyTorch adaptation of helme/ecg_ptbxl_benchmarking.
# Upstream authors: Nils Strodthoff, Patrick Wagner, Tobias Schaeffter,
# Wojciech Samek and the repository contributors.
# Upstream commit: cdbf4e66d7e57d9b6a2657b6024716212b8d0afa
# License: GNU General Public License version 3; retain the upstream LICENSE
# when distributing this adapted source (the upstream project is not MIT).
# https://github.com/helme/ecg_ptbxl_benchmarking/blob/
# cdbf4e66d7e57d9b6a2657b6024716212b8d0afa/LICENSE
# Adapted 2026-12-04: remove fastai dependency; fix the output task to four
# single-label classes; accept the project's complete 5 s, 500 Hz ECG input.
"""Reference ResNet Wang and BiLSTM for the existing four-class ECG task.

Both models accept [batch, 12, 2500] and return four unnormalized logits.
Use cross-entropy for training and softmax for evaluation outside this module.
The reference feature widths, pooling order, classifier layers and weight
initialization are retained. No preprocessing, cropping or training is run here.

BiLSTM intentionally preserves the upstream terminal-pooling behavior: all
512 output channels at the final time step are selected. The upstream slice
that appears to select the first-time backward channels is empty because its
split index equals the complete channel count. This port records that behavior
instead of silently replacing it with forward-last/backward-first pooling.
"""

from typing import Any, Dict

import torch
from torch import nn
from torch.nn import functional as F


REFERENCE_COMMIT = "cdbf4e66d7e57d9b6a2657b6024716212b8d0afa"
REFERENCE_URL = "https://github.com/helme/ecg_ptbxl_benchmarking"
CLASS_NAMES = ("Normal", "CD", "STTC", "HYP")
MODEL_NAMES = ("resnet1d_wang", "bilstm")


def _reference_weight_init(module: nn.Module) -> None:
    """Match basic_conv1d.weight_init applied by fastai_model.fit.

    In particular, this does not reinitialize LSTM parameters or set a special
    forget-gate bias. They keep nn.LSTM's constructor initialization.
    """
    if isinstance(module, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, nn.BatchNorm1d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def _classifier(n_features: int) -> nn.Sequential:
    """Reference head with lin_ftrs_head=[128] and ps_head=0.5.

    fastai v1 bn_drop_lin places BN before dropout and Linear, and keeps the
    Linear bias enabled. The two dropout probabilities are 0.25 and 0.5.
    """
    return nn.Sequential(
        nn.BatchNorm1d(n_features),
        nn.Dropout(0.25),
        nn.Linear(n_features, 128, bias=True),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(128),
        nn.Dropout(0.5),
        nn.Linear(128, len(CLASS_NAMES), bias=True),
    )


class _ResidualBlock(nn.Module):
    """One upstream BasicBlock1d with kernels [5, 3], width 128."""

    def __init__(self, stride: int, downsample: nn.Module = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(128, 128, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(128, 128, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(128)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class ResNet1dWang(nn.Module):
    """The reference resnet1d_wang, with a four-logit output head."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 128, 7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        blocks = []
        for stride in (1, 2, 2):
            # Upstream _make_layer creates the shortcut before the main block.
            downsample = None
            if stride != 1:
                downsample = nn.Sequential(
                    nn.Conv1d(128, 128, 1, stride=stride, bias=False),
                    nn.BatchNorm1d(128),
                )
            blocks.append(_ResidualBlock(stride, downsample))
        self.blocks = nn.Sequential(*blocks)
        self.head = _classifier(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.blocks(self.stem(x))
        # Match AdaptiveConcatPool1d: max first, then average.
        pooled = torch.cat(
            (F.adaptive_max_pool1d(features, 1),
             F.adaptive_avg_pool1d(features, 1)),
            dim=1,
        ).flatten(1)
        return self.head(pooled)


class BiLSTM(nn.Module):
    """The reference two-layer bidirectional LSTM, including its pooling."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=12,
            hidden_size=256,
            num_layers=2,
            bias=True,
            batch_first=False,
            dropout=0.0,
            bidirectional=True,
        )
        self.head = _classifier(1536)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the upstream time-major LSTM interface: [T, B, 12].
        sequence, _ = self.lstm(x.transpose(1, 2).transpose(0, 1))
        features = sequence.transpose(0, 1).transpose(1, 2)  # [B, 512, T]
        average = F.adaptive_avg_pool1d(features, 1).squeeze(-1)
        maximum = F.adaptive_max_pool1d(features, 1).squeeze(-1)
        # Upstream channels == features.size(1), so its second slice is empty.
        # This is deliberately NOT forward-last plus backward-first states.
        terminal = features[:, :, -1]
        return self.head(torch.cat((average, maximum, terminal), dim=1))


def build_model(name: str) -> nn.Module:
    """Build and initialize one model; caller supplies the random seed."""
    if name == "resnet1d_wang":
        model = ResNet1dWang()
    elif name == "bilstm":
        model = BiLSTM()
    else:
        raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}")
    model.apply(_reference_weight_init)
    return model


def architecture(name: str) -> Dict[str, Any]:
    """Return serializable architecture/provenance without creating a model.

    reference_training is provenance, not an instruction to the trainer. The
    experiment's actual optimizer, schedule, split and stopping configuration
    must be saved separately by its training main.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}")
    config: Dict[str, Any] = {
        "name": name,
        "reference_repository": REFERENCE_URL,
        "reference_commit": REFERENCE_COMMIT,
        "reference_license": "GPL-3.0",
        "reference_sources": [
            "code/models/resnet1d.py" if name == "resnet1d_wang"
            else "code/models/rnn1d.py",
            "code/models/basic_conv1d.py",
            "code/models/fastai_model.py",
            "code/configs/fastai_configs.py",
        ],
        "input_shape": [None, 12, 2500],
        "sampling_hz": 500,
        "duration_seconds": 5,
        "class_names": list(CLASS_NAMES),
        "output": "four unnormalized logits; CE loss; evaluation softmax/argmax",
        "batchnorm": {"eps": 1e-5, "momentum": 0.1, "affine": True},
        "classifier": {
            "dimensions": [256 if name == "resnet1d_wang" else 1536, 128, 4],
            "order": ["BatchNorm", "Dropout", "Linear", "ReLU",
                      "BatchNorm", "Dropout", "Linear"],
            "dropout": [0.25, 0.5],
            "linear_bias": True,
        },
        "initialization": {
            "conv_and_linear": "kaiming_normal_(a=0, mode=fan_in, nonlinearity=leaky_relu)",
            "conv_and_linear_bias": 0,
            "batchnorm_weight": 1,
            "batchnorm_bias": 0,
            "lstm": "PyTorch nn.LSTM defaults, untouched by reference weight_init",
        },
        "adaptations": [
            "Native PyTorch operators replace fastai helpers; no fastai dependency.",
            "Use the existing normalized 5 s/500 Hz four-class NPZ unchanged.",
            "Use the full 2500-point input, without the reference random 2.5 s crops.",
            "Use four-class CE/softmax instead of multilabel BCE/sigmoid.",
            "Validation Macro-F1 selects the checkpoint; no external-data tuning.",
        ],
        "reference_training": {
            "configuration": "fastai_resnet1d_wang" if name == "resnet1d_wang"
            else "fastai_lstm_bidir",
            "batch_size": 128,
            "epochs": 50,
            "maximum_learning_rate": 0.01 if name == "resnet1d_wang" else 0.001,
            "weight_decay": 0.01,
            "schedule": "fastai v1 fit_one_cycle",
            "rnn_gradient_clip_norm": None if name == "resnet1d_wang" else 0.25,
            "default_sampling_hz": 100,
            "crop_seconds": 2.5,
            "validation_crop_stride_fraction": 0.5,
            "record_prediction_aggregation": "maximum over crops",
            "loss": "binary_cross_entropy_with_logits",
            "note": "Reference defaults only; see training config for this experiment.",
        },
    }
    if name == "resnet1d_wang":
        config.update({
            "stem": {"in_channels": 12, "out_channels": 128, "kernel": 7,
                     "stride": 1, "padding": 3, "bias": False,
                     "batchnorm": True, "activation": "ReLU", "pool": None},
            "blocks_per_stage": [1, 1, 1],
            "stage_channels": [128, 128, 128],
            "stage_strides": [1, 2, 2],
            "block_kernels": [5, 3],
            "block_padding": [2, 1],
            "conv_bias": False,
            "downsample_shortcuts": "1x1 Conv1d with stride2 then BatchNorm in stages2/3",
            "pooling": "concatenate adaptive temporal max then average",
            "feature_length_for_input2500": 625,
        })
    else:
        config.update({
            "recurrent_cell": "LSTM",
            "input_size": 12,
            "hidden_size_per_direction": 256,
            "recurrent_layers": 2,
            "bidirectional": True,
            "recurrent_bias": True,
            "recurrent_dropout": 0.0,
            "batch_first": False,
            "pooling_order": ["temporal_average", "temporal_maximum",
                              "all_output_channels_at_last_time"],
            "pooling_features": [512, 512, 512],
            "terminal_pooling_reference_quirk": (
                "Upstream uses split=all512channels, making the backward-first slice empty; "
                "preserved as final-time all512channels, not corrected endpoint pooling."
            ),
        })
    return config
