# models/timexer.py
import torch
import torch.nn as nn
from .layers import EnPatchMaskEmbedding, ExVariateEmbedding, TimeXerEncoderLayer


class TimeXer(nn.Module):
    def __init__(
        self,
        seq_len: int = 168,
        patch_len: int = 24,
        d_model: int = 64,
        d_ff: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.en_embed = EnPatchMaskEmbedding(seq_len, patch_len, d_model, dropout)
        self.ex_embed = ExVariateEmbedding(seq_len + 1, d_model, dropout)
        self.layers = nn.ModuleList(
            [TimeXerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        n_tokens = (seq_len // patch_len) + 1
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(dropout),
            nn.Linear(n_tokens * d_model, 1),
        )

    def forward(self, y_hist: torch.Tensor, obs_mask: torch.Tensor, exog_seq: torch.Tensor) -> torch.Tensor:
        en_tokens = self.en_embed(y_hist, obs_mask)
        ex_tokens = self.ex_embed(exog_seq)
        for layer in self.layers:
            en_tokens = layer(en_tokens, ex_tokens)
        return self.head(self.final_norm(en_tokens)).squeeze(-1)  # 输出 log1p(count)