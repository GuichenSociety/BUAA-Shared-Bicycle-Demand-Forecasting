import os
import argparse
import yaml
import joblib
import numpy as np
import pandas as pd
import torch

from utils.seed import seed_everything, get_logger
from utils.metrics import recursive_rollout_masked
from dataset.features import build_hourly_grid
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

    # 2. 检查训练产物并加载预处理器，按真实时间戳重建 1 小时等间隔网格
    prep_path = os.path.join(save_dir, "bike_preprocessor.pkl")
    ckpt_path = os.path.join(save_dir, "timexer_best.pt")
    assert os.path.exists(prep_path), f"找不到预处理器文件：{prep_path}，请先运行最新版 train.py"
    assert os.path.exists(ckpt_path), f"找不到模型权重文件：{ckpt_path}，请先运行最新版 train.py"

    preprocessor = joblib.load(prep_path)
    grid_proc, exog_grid, _, y_hist_norm, obs_mask, test_indices = build_hourly_grid(
        known_df=train_df,
        query_df=test_df,
        preprocessor=preprocessor,
    )

    # 3. 加载最优 TimeXer 权重
    model = TimeXer(
        seq_len=cfg["data"]["seq_len"],
        patch_len=cfg["data"]["patch_len"],
        d_model=cfg["model"]["d_model"],
        d_ff=cfg["model"]["d_ff"],
        n_heads=cfg["model"]["n_heads"],
        e_layers=cfg["model"]["e_layers"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    # 若 PyTorch 版本较老报 weights_only 参数错误，去掉 weights_only=True 即可
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # 4. 带掩码的无泄露递推推理
    logger.info(f"Running masked recursive inference on {len(test_indices)} test samples...")
    test_preds = recursive_rollout_masked(
        model=model,
        exog_grid=exog_grid,
        y_hist_norm_buf=y_hist_norm,
        obs_mask_buf=obs_mask,
        target_indices=test_indices,
        seq_len=cfg["data"]["seq_len"],
        y_mean=preprocessor.y_mean,
        y_std=preprocessor.y_std,
        device=device,
    )

    # 5. 将 float 型 id 还原为 sample_submission 原始整数类型，并严格对齐顺序
    test_ids = grid_proc.loc[test_indices, "id"].astype(sample_sub["id"].dtype).values
    pred_map = pd.DataFrame({
        "id": test_ids,
        "count": np.round(test_preds, 3),
    })
    assert pred_map["id"].nunique() == len(sample_sub), "测试集预测 ID 存在重复或缺失！"
    sub = sample_sub[["id"]].merge(pred_map, on="id", how="left")

    assert len(sub) == len(sample_sub), "提交行数与 sample_submission 不一致！"
    assert sub["count"].notna().all(), "存在空值 NaN！"
    assert np.isfinite(sub["count"].values).all(), "存在无穷大 Inf！"
    assert (sub["count"].values >= 0).all(), "存在负数预测值！"

    sub.to_csv(out_path, index=False, encoding="utf-8")
    vals = sub["count"].values
    logger.info(
        f"Saved validated submission to {out_path} | rows={len(sub)}, "
        f"min={vals.min():.2f}, median={np.median(vals):.2f}, mean={vals.mean():.2f}, "
        f"p95={np.percentile(vals, 95):.2f}, max={vals.max():.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/timexer_bike.yaml")
    parser.add_argument("--out", type=str, default="submission.csv")
    args = parser.parse_args()
    main(args.config, args.out)
