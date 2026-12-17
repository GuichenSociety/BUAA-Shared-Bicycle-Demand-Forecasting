import torch
import torch.nn as nn


class EnPatchMaskEmbedding(nn.Module):
    """拼接 [y_hist_norm, obs_mask] 的内生 Patch 嵌入 + Global Token"""
    def __init__(self, seq_len: int = 168, patch_len: int = 24, d_model: int = 64, dropout: float = 0.25):
        super().__init__()
        assert seq_len % patch_len == 0, f"seq_len({seq_len}) 必须能被 patch_len({patch_len}) 整除"
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len

        self.value_proj = nn.Linear(patch_len * 2, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.global_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y_hist: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        B = y_hist.size(0)
        y_p = y_hist.view(B, self.n_patches, self.patch_len)
        m_p = obs_mask.view(B, self.n_patches, self.patch_len)
        p_in = torch.cat([y_p, m_p], dim=-1)  # [B, n_patches, 2 * patch_len]
        p_tok = self.value_proj(p_in) + self.pos_embed
        g_tok = self.global_token.expand(B, -1, -1)
        return self.dropout(torch.cat([p_tok, g_tok], dim=1))


class ExVariateEmbedding(nn.Module):
    """外生变量倒置嵌入：将每个外生变量的整条时间轨迹映射为一个 Token"""
    def __init__(self, exog_len: int, d_model: int, dropout: float = 0.15):
        super().__init__()
        self.proj = nn.Linear(exog_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, exog_seq: torch.Tensor) -> torch.Tensor:
        # exog_seq: [B, seq_len + 1, n_exog] -> transpose -> [B, n_exog, seq_len + 1]
        x = exog_seq.transpose(1, 2)
        return self.dropout(self.proj(x))  # [B, n_exog, d_model]


class TimeXerEncoderLayer(nn.Module):
    """TimeXer 编码层：内生 Self-Attention + 外生->内生 Global Token Cross-Attention + FFN"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_ex = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, en_tokens: torch.Tensor, ex_tokens: torch.Tensor) -> torch.Tensor:
        # 1. 内生 Patch 与 Global Token 的自注意力（捕捉时序周期）
        h = self.norm1(en_tokens)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        en_tokens = en_tokens + self.dropout(attn_out)

        # 2. 交叉注意力：Global Token 作为 Query，聚合所有外生变量信息
        g_token = en_tokens[:, -1:, :]
        g_norm = self.norm2(g_token)
        ex_norm = self.norm_ex(ex_tokens)
        cross_out, _ = self.cross_attn(g_norm, ex_norm, ex_norm, need_weights=False)
        g_updated = g_token + self.dropout(cross_out)
        en_tokens = torch.cat([en_tokens[:, :-1, :], g_updated], dim=1)

        # 3. Feed-Forward Network
        en_tokens = en_tokens + self.ffn(self.norm3(en_tokens))
        return en_tokens