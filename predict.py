import os
import argparse
import yaml
import joblib
import numpy as np
import pandas as pd
import torch

from utils.seed import seed_everything, get_logger
from utils.metrics import recursive_rollout
from dataset.features import build_exog_features
from models.timexer import TimeXer


def main(cfg_path: str, out_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["seed"])
    save_dir = cfg["train"]["save_dir"]
    logger = get_logger(save_dir, "predict.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 读取数据
    data_dir = cfg["data"]["data_dir"]
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    sample_sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))

    train_df["is_test"] = 0
    test_df["is_test"] = 1
    test_df["count"] = np.nan

    # 2. 合并并按时间严格排序（自动兼容连续测试集与穿插测试集）
    full_df = pd.concat([train_df, test_df], ignore_index=True)
    full_df = full_df.sort_values(["date", "hour"]).reset_index(drop=True)
    full_feat = build_exog_features(full_df)

    # 3. 加载训练阶段保存的标准化器
    preprocessor = joblib.load(os.path.join(save_dir, "exog_preprocessor.pkl"))
    exog_all = preprocessor.transform(full_feat)

    # 构造递推缓冲区：训练集填入真实 log1p(count)，测试集为 NaN
    y_log_buffer = np.where(
        full_df["is_test"].values == 0,
        np.log1p(full_df["count"].fillna(0.0).values),
        np.nan,
    ).astype(np.float32)
    test_indices = np.where(full_df["is_test"].values == 1)[0]

    # 4. 加载最优 TimeXer 模型
    model = TimeXer(
        seq_len=cfg["data"]["seq_len"],
        patch_len=cfg["data"]["patch_len"],
        d_model=cfg["model"]["d_model"],
        d_ff=cfg["model"]["d_ff"],
        n_heads=cfg["model"]["n_heads"],
        e_layers=cfg["model"]["e_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(os.path.join(save_dir, "timexer_best.pt"), map_location=device))

    # 5. 执行无泄露递推预测
    logger.info(f"Running recursive inference on {len(test_indices)} test samples...")
    test_preds = recursive_rollout(
        model=model,
        exog_all=exog_all,
        y_log_buffer=y_log_buffer,
        target_indices=test_indices,
        seq_len=cfg["data"]["seq_len"],
        device=device,
    )

    # 6. 按 sample_submission.csv 的 id 顺序对齐并校验
    pred_map = pd.DataFrame({
        "id": full_df.loc[test_indices, "id"].values,
        "count": np.round(test_preds, 3),
    })
    sub = sample_sub[["id"]].merge(pred_map, on="id", how="left")

    assert len(sub) == len(sample_sub), "提交行数与 sample_submission 不一致！"
    assert sub["count"].notna().all(), "存在空值 NaN！"
    assert np.isfinite(sub["count"].values).all(), "存在无穷大 Inf！"
    assert (sub["count"].values >= 0).all(), "存在负数预测值！"

    sub.to_csv(out_path, index=False, encoding="utf-8")
    logger.info(f"Saved validated submission to {out_path} | mean={sub['count'].mean():.2f}, max={sub['count'].max():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/timexer_bike.yaml")
    parser.add_argument("--out", type=str, default="submission.csv")
    args = parser.parse_args()
    main(args.config, args.out)