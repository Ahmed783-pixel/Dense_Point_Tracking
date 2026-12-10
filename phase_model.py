import torch
from torch import nn

from motion_tokens import MotionTokenizer


class PhaseClassifier(nn.Module):
    def __init__(self, num_phases):
        super().__init__()

        # One token per sampled track: 5 motion features → 32 values.
        self.tokenizer = MotionTokenizer()

        # A 504 × 1024 tracker grid sampled at stride 16 gives 32 × 64 points.
        self.row_embedding = nn.Embedding(32, 32)
        self.col_embedding = nn.Embedding(64, 32)

        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=128,
            activation = nn.ReLU(),
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.phase_head = nn.Linear(32, num_phases)

    def forward(self, features, valid):
        # features: [batch, 2048, 5]
        # valid:    [batch, 2048], True for a usable track
        valid = valid.bool()
        if not valid.any(dim=1).all():
            raise ValueError("Each clip needs at least one valid track.")

        tokens = self.tokenizer(features)                 # [batch, 2048, 32]
        positions = (
            self.row_embedding.weight[:, None, :]
            + self.col_embedding.weight[None, :, :]
        ).flatten(0, 1)                                   # [2048, 32]

        encoded = self.encoder(
            tokens + positions,
            src_key_padding_mask=~valid,
        )

        # Average only the valid point tokens to get one vector per clip.
        encoded = encoded.masked_fill(~valid.unsqueeze(-1), 0.0)
        clip_vector = encoded.sum(dim=1) / valid.sum(dim=1, keepdim=True)

        return self.phase_head(clip_vector)                # [batch, num_phases]