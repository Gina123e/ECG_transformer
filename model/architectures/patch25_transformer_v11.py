"""V11 architecture extracted unchanged from the frozen V11 trainer."""
import torch
from model.architectures import patch25_transformer_v7 as v7_definition
from model.architectures import patch25_transformer_v10 as mask_definition
from model.architectures.patch25_transformer_v10 import require

def build_model(window=2):
    """Keep V7's exact D128 layers; change only encoder connectivity to W2."""
    require(window == 2, "V11 fixes the attention window at 2")

    class Patch25TransformerV11(v7_definition.Patch25TransformerV7):
        def __init__(self):
            super().__init__()
            self.register_buffer("attn_mask", mask_definition.attention_mask(2), persistent=False)

        def encode_tokens(self, patch_tokens):
            require(patch_tokens.ndim == 3 and tuple(patch_tokens.shape[1:]) == (100, 128), "Expected 100 x 128 patch features")
            tokens = torch.cat([self.cls.expand(patch_tokens.size(0), -1, -1), patch_tokens], dim=1)
            return self.transformer_encoder(self.posenc(tokens), mask=self.attn_mask, is_causal=False)

        def forward_features(self, x):
            require(x.ndim == 3 and tuple(x.shape[1:]) == (12, 2500), "Expected ECG input B x 12 x 2500")
            return self.encode_tokens(self.patch(x).transpose(1, 2))

        def forward(self, x):
            tokens = self.forward_features(x)
            return self.head(torch.cat([tokens[:, 0], tokens[:, 1:].amax(dim=1)], dim=1))

    return Patch25TransformerV11()
