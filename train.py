import os
import argparse
import yaml
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb

from utils.seed import seed_everything, get_logger
from utils.metrics import calc_rmsle, scenario_error_analysis, recursive_rollout_masked
from utils.visualize import save_training_curves
from dataset.features import BikePreprocessor, build_hourly_grid
from dataset.bike_dataset import BikeTimeXerDataset
from models.timexer import TimeXer


def main(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg["seed"])
    save_dir = cfg["train"]["save_dir"]
    logger = get_logger(save_dir, "train.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device} | Config: {cfg_path}")

    wb_cfg = cfg.get("wandb", {})
    use_wandb = wb_cfg.get("enabled", True) and wb_cfg.get("mode", "online") != "disabled"
    run = None
    if use_wandb:
        run_name = wb_cfg.get("run_name") or (
            f"timexer_L{cfg['model']['e_layers']}_d{cfg['model']['d_model']}"
            f"_seq{cfg['data']['seq_len']}_p{cfg['data']['patch_len']}_s{cfg['seed']}"
        )
        run = wandb.init(
            project=wb_cfg.get("project", "timexer-bike-demand"),
            entity=wb_cfg.get("entity") or None,
            name=run_name,
            mode=wb_cfg.get("mode", "online"),
            tags=wb_cfg.get("tags", []),
            config=cfg,
        )
        wandb.define_metric("epoch")
        for m in ("train/*", "val/*", "lr", "grad_norm"):
            wandb.define_metric(m, step_metric="epoch")

    try:
        # 1. 读取并按时间戳严格排序
        train_path = os.path.join(cfg["data"]["data_dir"], "train.csv")
        df = pd.read_csv(train_path)
        df["dt"] = pd.to_datetime(df["date"], format="mixed") + pd.to_timedelta(df["hour"], unit="h")
        df = df.sort_values("dt").reset_index(drop=True)

        # 2. 严格时序切分：前 85% 训练，后 15% 验证
        split_idx = int(len(df) * (1.0 - cfg["data"]["val_ratio"]))
        tr_df = df.iloc[:split_idx].reset_index(drop=True)
        va_df = df.iloc[split_idx:].reset_index(drop=True)
        logger.info(f"Train samples: {len(tr_df)} ({tr_df['dt'].min()} -> {tr_df['dt'].max()})")
        logger.info(f"Val samples  : {len(va_df)} ({va_df['dt'].min()} -> {va_df['dt'].max()})")

        # 3. 仅在训练折拟合传感器修复与标准化器并保存
        preprocessor = BikePreprocessor(repair_sensors=cfg["data"].get("repair_sensors", True))
        preprocessor.fit(tr_df)
        prep_path = os.path.join(save_dir, "bike_preprocessor.pkl")
        joblib.dump(preprocessor, prep_path)

        # 4. 重建 1 小时等间隔网格（验证期 count 置空，避免目标泄露）
        grid_proc, exog_grid, y_log_raw, y_hist_norm, obs_mask, val_indices = build_hourly_grid(
            known_df=tr_df,
            query_df=va_df,
            preprocessor=preprocessor,
        )
        train_indices = np.where(obs_mask == 1.0)[0]

        val_ids = grid_proc.loc[val_indices, "id"].astype(va_df["id"].dtype).values
        va_aligned = va_df.set_index("id").loc[val_ids].reset_index()
        y_va_raw = va_aligned["count"].values.astype(np.float64)

        # 5. DataLoader 与紧凑版 TimeXer
        seq_len = cfg["data"]["seq_len"]
        train_ds = BikeTimeXerDataset(
            y_log_raw=y_log_raw,
            y_hist_norm=y_hist_norm,
            obs_mask=obs_mask,
            exog=exog_grid,
            train_indices=train_indices,
            seq_len=seq_len,
            hist_mask_drop=cfg["data"].get("hist_mask_drop", 0.20),
            is_train=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg["train"]["batch_size"],
            shuffle=True,
            drop_last=False,
        )

        model = TimeXer(
            seq_len=seq_len,
            patch_len=cfg["data"]["patch_len"],
            d_model=cfg["model"]["d_model"],
            d_ff=cfg["model"]["d_ff"],
            n_heads=cfg["model"]["n_heads"],
            e_layers=cfg["model"]["e_layers"],
            dropout=cfg["model"]["dropout"],
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        logger.info(f"TimeXer params: {n_params:,} | batches/epoch: {len(train_loader)}")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
        criterion = nn.MSELoss()

        if run is not None:
            run.summary["n_params"] = n_params
            run.summary["train_samples"] = len(tr_df)
            run.summary["val_samples"] = len(va_df)
            # log="all" 同时记录各层权重与梯度直方图
            wandb.watch(
                model,
                criterion=criterion,
                log="all",
                log_freq=wb_cfg.get("watch_log_freq", 46),
                log_graph=False,
            )

        # 6. 训练与无泄露递推验证循环
        best_rmsle = float("inf")
        best_epoch = None
        patience_cnt = 0
        history = []
        best_ckpt = os.path.join(save_dir, "timexer_best.pt")

        for epoch in range(1, cfg["train"]["epochs"] + 1):
            model.train()
            tr_losses, grad_norms = [], []
            current_lr = optimizer.param_groups[0]["lr"]

            for y_hist, mask, exog_seq, y_target in train_loader:
                y_hist = y_hist.to(device)
                mask = mask.to(device)
                exog_seq = exog_seq.to(device)
                y_target = y_target.to(device)

                optimizer.zero_grad()
                pred_log = model(y_hist, mask, exog_seq)
                loss = criterion(pred_log, y_target)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
                grad_norms.append(float(gn))
                optimizer.step()
                tr_losses.append(loss.item())

            scheduler.step()
            train_rmsle = float(np.sqrt(np.mean(tr_losses)))
            mean_grad_norm = float(np.mean(grad_norms))

            val_preds = recursive_rollout_masked(
                model=model,
                exog_grid=exog_grid,
                y_hist_norm_buf=y_hist_norm,
                obs_mask_buf=obs_mask,
                target_indices=val_indices,
                seq_len=seq_len,
                y_mean=preprocessor.y_mean,
                y_std=preprocessor.y_std,
                device=device,
            )
            val_rmsle = calc_rmsle(y_va_raw, val_preds)

            if val_rmsle < best_rmsle:
                best_rmsle = val_rmsle
                best_epoch = epoch
                patience_cnt = 0
                torch.save(model.state_dict(), best_ckpt)
                np.save(os.path.join(save_dir, "val_preds_best.npy"), val_preds)
            else:
                patience_cnt += 1

            history.append({
                "epoch": epoch,
                "train_rmsle": train_rmsle,
                "val_rmsle": val_rmsle,
                "lr": current_lr,
                "grad_norm": mean_grad_norm,
            })
            curve_path = save_training_curves(history, save_dir, best_epoch=best_epoch)

            if run is not None:
                wandb.log({
                    "epoch": epoch,
                    "train/rmsle": train_rmsle,
                    "val/rmsle": val_rmsle,
                    "val/best_rmsle": best_rmsle,
                    "lr": current_lr,
                    "grad_norm": mean_grad_norm,
                })

            logger.info(
                f"Epoch {epoch:03d}/{cfg['train']['epochs']:03d} | "
                f"Train RMSLE: {train_rmsle:.5f} | Val Recursive RMSLE: {val_rmsle:.5f} | "
                f"LR: {current_lr:.6f} | GradNorm: {mean_grad_norm:.3f}"
            )

            if patience_cnt >= cfg["train"]["patience"]:
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

        # 7. 最优权重分场景误差分析与可视化上报
        logger.info(f"Training finished. Best Val Recursive RMSLE: {best_rmsle:.5f} (epoch {best_epoch})")
        best_val_preds = np.load(os.path.join(save_dir, "val_preds_best.npy"))
        scenario_results = scenario_error_analysis(va_aligned, y_va_raw, best_val_preds, logger=logger)

        if run is not None:
            run.summary["best_val_rmsle"] = best_rmsle
            run.summary["best_epoch"] = best_epoch

            table_rows = []
            for name, info in scenario_results.items():
                if info["rmsle"] is not None:
                    label = "整体 (Overall)" if name == "overall" else name
                    table_rows.append([label, info["count"], round(info["rmsle"], 5)])
                    if name != "overall":
                        run.summary[f"scenario/{name}"] = round(info["rmsle"], 5)

            sc_table = wandb.Table(columns=["scenario", "count", "rmsle"], data=table_rows)
            show_n = min(168, len(y_va_raw))
            wandb.log({
                "epoch": len(history),
                "val/scenario_table": sc_table,
                "val/scenario_bar": wandb.plot.bar(sc_table, "scenario", "rmsle", title="Scenario RMSLE"),
                "val/pred_vs_true_7d": wandb.plot.line_series(
                    xs=list(range(show_n)),
                    ys=[y_va_raw[:show_n].tolist(), best_val_preds[:show_n].tolist()],
                    keys=["True count", "Pred count"],
                    title="Validation First 7 Days: True vs Pred Count",
                    xname="Val Record Index",
                ),
                "val/training_curves": wandb.Image(curve_path),
            })

            if wb_cfg.get("log_model", False):
                artifact = wandb.Artifact(name=f"{run.name}-best", type="model")
                artifact.add_file(best_ckpt)
                artifact.add_file(prep_path)
                run.log_artifact(artifact)
    finally:
        if run is not None:
            wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/timexer_bike.yaml")
    args = parser.parse_args()
    main(args.config)