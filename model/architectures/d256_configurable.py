"""Parameterization extracted from historical D256 search; same construction order."""
import torch
from model.architectures import patch25_transformer_v10 as model_definition
from model.architectures.patch25_transformer_v10 import require
DROPOUTS = (.1,.2,.3,.4)
FEEDFORWARDS = (512,1024,2048)

def build_model(window=2, dropout=.3, feedforward=2048):
    require(window == 2, "Search replay fixes W2")
    hyperparameters = {"dropout": dropout, "feedforward": feedforward}
    """Same V10 construction order, with only FFN and dropout configurable."""
    dropout, feedforward = hyperparameters["dropout"], hyperparameters["feedforward"]
    require(dropout in DROPOUTS and feedforward in FEEDFORWARDS, "Unplanned model configuration")

    class SearchTransformer(model_definition.Patch25TransformerV10):
        def __init__(self):
            torch.nn.Module.__init__(self)
            nn = torch.nn
            self.window = 2
            self.window_label = "2"
            self.d_model = 256
            self.num_classes = 4
            self.patch = nn.Sequential(
                nn.Conv1d(12, 64, kernel_size=51, stride=25, padding=25, bias=False),
                nn.BatchNorm1d(64), nn.GELU(),
                nn.Conv1d(64, 256, kernel_size=7, stride=1, padding=3, bias=False),
                nn.BatchNorm1d(256), nn.GELU(), model_definition.SE1D(256, r=8),
            )
            self.cls = nn.Parameter(torch.zeros(1, 1, 256))
            self.posenc = model_definition.SinusoidalPositionalEncoding(256, max_len=101)
            layer = nn.TransformerEncoderLayer(
                d_model=256, nhead=4, dim_feedforward=feedforward, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(128, 4))
            self.register_buffer("attn_mask", model_definition.attention_mask(2), persistent=False)
            nn.init.trunc_normal_(self.cls, std=0.02)
    return SearchTransformer()
