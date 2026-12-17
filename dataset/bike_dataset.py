import numpy as np
import torch
from torch.utils.data import Dataset


class BikeTimeXerDataset(Dataset):
    """
    基于等间隔 1 小时网格构造训练样本，并在训练期随机丢弃一部分已知历史观测
    （hist_mask_drop）以增强泛化、对齐测试期 ~20% 缺失率。
    """
    def __init__(
        self,
        y_log_raw: np.ndarray,
        y_hist_norm: np.ndarray,
        obs_mask: np.ndarray,
        exog: np.ndarray,
        train_indices: np.ndarray,
        seq_len: int = 168,
        hist_mask_drop: float = 0.20,
        is_train: bool = True,
    ):
        self.y_log_raw = y_log_raw.astype(np.float32)
        self.y_hist_norm = y_hist_norm.astype(np.float32)
        self.obs_mask = obs_mask.astype(np.float32)
        self.exog = exog.astype(np.float32)
        self.seq_len = seq_len
        self.hist_mask_drop = hist_mask_drop
        self.is_train = is_train
        # 仅取历史窗口完整的训练时刻
        self.valid_indices = train_indices[train_indices >= seq_len]

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, i):
        t = self.valid_indices[i]
        y_hist = self.y_hist_norm[t - self.seq_len : t].copy()
        mask = self.obs_mask[t - self.seq_len : t].copy()

        # 训练期随机遮盖，迫使模型同时利用外生变量与剩余观测 Patch
        if self.is_train and self.hist_mask_drop > 0:
            drop = (np.random.rand(self.seq_len) < self.hist_mask_drop).astype(np.float32)
            keep = 1.0 - drop
            y_hist = y_hist * keep
            mask = mask * keep

        exog_seq = self.exog[t - self.seq_len : t + 1]
        y_target = self.y_log_raw[t]
        return (
            torch.from_numpy(y_hist),
            torch.from_numpy(mask),
            torch.from_numpy(exog_seq),
            torch.tensor(y_target, dtype=torch.float32),
        )