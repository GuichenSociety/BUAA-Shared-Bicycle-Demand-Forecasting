import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_training_curves(history: list, save_dir: str, best_epoch: int = None):
    """保存每轮训练日志 CSV 及 3 合 1 训练曲线图"""
    os.makedirs(save_dir, exist_ok=True)
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(save_dir, "history.csv"), index=False, encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)

    # 1. Train vs Val RMSLE（排查过拟合/欠拟合）
    ax = axes[0]
    ax.plot(hist_df["epoch"], hist_df["train_rmsle"], marker="o", markersize=3, label="Train RMSLE")
    ax.plot(hist_df["epoch"], hist_df["val_rmsle"], marker="s", markersize=3, label="Val Recursive RMSLE")
    if best_epoch is not None:
        best_row = hist_df.loc[hist_df["epoch"] == best_epoch].iloc[0]
        ax.axvline(best_epoch, color="#EF4444", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.scatter(
            [best_epoch], [best_row["val_rmsle"]], color="#EF4444", zorder=5,
            label=f"Best Ep {best_epoch} ({best_row['val_rmsle']:.4f})",
        )
    ax.set_title("RMSLE Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSLE")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # 2. 学习率衰减曲线
    ax = axes[1]
    ax.plot(hist_df["epoch"], hist_df["lr"], color="#10B981", linewidth=2)
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.grid(alpha=0.25)

    # 3. 裁剪前梯度范数（观察训练是否稳定/爆炸）
    ax = axes[2]
    ax.plot(hist_df["epoch"], hist_df["grad_norm"], color="#F59E0B", linewidth=1.8)
    ax.set_title("Mean Grad Norm (Pre-Clip)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("L2 Norm")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path