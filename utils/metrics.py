import numpy as np
import torch


def calc_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """计算均方对数误差平方根 (RMSLE)"""
    y_pred = np.clip(y_pred, 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def scenario_error_analysis(df, y_true: np.ndarray, y_pred: np.ndarray, logger=None):
    """分场景误差分析：工作日高峰、周末、节假日、恶劣天气"""
    overall = calc_rmsle(y_true, y_pred)
    lines = [f"========== 分场景 RMSLE 误差分析 ==========", f"整体验证集 RMSLE : {overall:.5f}"]

    masks = {
        "工作日早晚高峰 (7-9, 17-19点)": (df["workingday"] == 1) & (df["hour"].isin([7, 8, 9, 17, 18, 19])),
        "周末/非工作日": (df["workingday"] == 0),
        "节假日样本": (df["holiday"] == 1),
        "恶劣天气 (weather>=3)": (df["weather"] >= 3),
    }

    for name, m in masks.items():
        m_arr = m.values if hasattr(m, "values") else m
        if m_arr.sum() > 0:
            score = calc_rmsle(y_true[m_arr], y_pred[m_arr])
            lines.append(f"  - {name:<26s} (n={m_arr.sum():4d}) : RMSLE = {score:.5f}")
        else:
            lines.append(f"  - {name:<26s} (n=   0) : 无样本")

    msg = "\n".join(lines)
    if logger:
        logger.info("\n" + msg)
    else:
        print(msg)
    return overall


@torch.no_grad()
def recursive_rollout_masked(
    model: torch.nn.Module,
    exog_grid: np.ndarray,
    y_hist_norm_buf: np.ndarray,
    obs_mask_buf: np.ndarray,
    target_indices: np.ndarray,
    seq_len: int,
    y_mean: float,
    y_std: float,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    y_buf = y_hist_norm_buf.copy()
    m_buf = obs_mask_buf.copy()
    preds_log = []

    for idx in target_indices:
        if idx < seq_len:
            pad = seq_len - idx
            yh = np.concatenate([np.zeros(pad, dtype=np.float32), y_buf[:idx]])
            mk = np.concatenate([np.zeros(pad, dtype=np.float32), m_buf[:idx]])
            ex_pad = np.repeat(exog_grid[0:1], pad, axis=0)
            ex = np.concatenate([ex_pad, exog_grid[: idx + 1]], axis=0)
        else:
            yh = y_buf[idx - seq_len : idx]
            mk = m_buf[idx - seq_len : idx]
            ex = exog_grid[idx - seq_len : idx + 1]

        yh_t = torch.tensor(yh, dtype=torch.float32, device=device).unsqueeze(0)
        mk_t = torch.tensor(mk, dtype=torch.float32, device=device).unsqueeze(0)
        ex_t = torch.tensor(ex, dtype=torch.float32, device=device).unsqueeze(0)

        pred_log = max(0.0, float(model(yh_t, mk_t, ex_t).item()))
        # 预测值归一化后写回缓冲区，并标记为可用（供后续步递推使用）
        y_buf[idx] = (pred_log - y_mean) / y_std
        m_buf[idx] = 1.0
        preds_log.append(pred_log)

    return np.clip(np.expm1(np.array(preds_log, dtype=np.float64)), 0.0, None)


def compute_scenario_metrics(df, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算整体及各业务场景的样本数与 RMSLE，返回结构化字典"""
    masks = {
        "工作日早晚高峰 (7-9, 17-19点)": (df["workingday"] == 1) & (df["hour"].isin([7, 8, 9, 17, 18, 19])),
        "周末/非工作日": (df["workingday"] == 0),
        "节假日样本": (df["holiday"] == 1),
        "恶劣天气 (weather>=3)": (df["weather"] >= 3),
    }
    results = {"overall": {"count": int(len(y_true)), "rmsle": calc_rmsle(y_true, y_pred)}}
    for name, m in masks.items():
        m_arr = m.values if hasattr(m, "values") else m
        cnt = int(m_arr.sum())
        score = calc_rmsle(y_true[m_arr], y_pred[m_arr]) if cnt > 0 else None
        results[name] = {"count": cnt, "rmsle": score}
    return results


def scenario_error_analysis(df, y_true: np.ndarray, y_pred: np.ndarray, logger=None) -> dict:
    results = compute_scenario_metrics(df, y_true, y_pred)
    overall = results["overall"]["rmsle"]
    lines = ["========== 分场景 RMSLE 误差分析 ==========", f"整体验证集 RMSLE : {overall:.5f}"]

    for name, info in results.items():
        if name == "overall":
            continue
        if info["count"] > 0:
            lines.append(f"  - {name:<26s} (n={info['count']:4d}) : RMSLE = {info['rmsle']:.5f}")
        else:
            lines.append(f"  - {name:<26s} (n=   0) : 无样本")

    msg = "\n".join(lines)
    if logger:
        logger.info("\n" + msg)
    else:
        print(msg)
    return results