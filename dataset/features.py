import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

EXOG_COLS = [
    "season", "holiday", "workingday", "weather_clean",
    "temperature", "feeling_temperature_clean", "humidity_clean", "windspeed",
    "is_windspeed_zero", "is_sensor_repaired",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "month_sin", "month_cos", "is_rush_hour", "temp_diff", "temp_humidity",
    "year_norm",
]


class BikePreprocessor:
    """
    严格在训练折拟合的特征预处理与传感器异常修复流水线：
    1. 兼容 YYYY/M/D 与 YYYY-MM-DD 两种日期格式
    2. weather==4（仅3条训练/0条测试）合并到 weather=3
    3. 湿度==0（2011/3/10）按训练折同天气中位数修复
    4. |temp - feeling_temperature| > 0.25（2012/8/17）用训练折 Ridge 回归修复（实测 R²≈0.986）
    5. 保留 windspeed==0 并添加指示特征 is_windspeed_zero
    """
    def __init__(self, repair_sensors: bool = True, atemp_anomaly_thresh: float = 0.25):
        self.repair_sensors = repair_sensors
        self.atemp_anomaly_thresh = atemp_anomaly_thresh
        self.scaler = StandardScaler()
        self.atemp_reg = Ridge(alpha=1.0)
        self.hum_medians = {}
        self.global_hum_median = 0.63
        self.min_year = None
        self.y_mean = 0.0
        self.y_std = 1.0

    def _add_calendar_and_base(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "dt" not in df.columns:
            df["dt"] = pd.to_datetime(df["date"], format="mixed") + pd.to_timedelta(df["hour"], unit="h")
        df["year"] = df["dt"].dt.year
        df["month"] = df["dt"].dt.month

        if self.min_year is None:
            self.min_year = int(df["year"].min())
        df["year_norm"] = (df["year"] - self.min_year).astype(np.float32)

        # 周期性正余弦编码
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7.0)
        df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7.0)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

        # 双峰（工作日早晚高峰）/ 单峰（周末午后）业务特征
        df["is_rush_hour"] = (
            ((df["workingday"] == 1) & (df["hour"].isin([7, 8, 9, 17, 18, 19])))
            | ((df["workingday"] == 0) & (df["hour"].isin([11, 12, 13, 14, 15, 16])))
        ).astype(np.float32)

        df["weather_clean"] = df["weather"].clip(upper=3).astype(np.float32)
        df["is_windspeed_zero"] = (df["windspeed"] == 0.0).astype(np.float32)
        df["humidity_clean"] = df["humidity"].astype(np.float32)
        df["feeling_temperature_clean"] = df["feeling_temperature"].astype(np.float32)
        df["is_sensor_repaired"] = 0.0
        return df

    def _apply_repairs_and_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if self.repair_sensors:
            # 1) 修复 humidity <= 0
            hum_bad = df["humidity_clean"] <= 0.0
            if hum_bad.any():
                df.loc[hum_bad, "humidity_clean"] = df.loc[hum_bad, "weather_clean"].map(
                    lambda w: self.hum_medians.get(w, self.global_hum_median)
                ).astype(np.float32)
                df.loc[hum_bad, "is_sensor_repaired"] = 1.0

            # 2) 修复体感温度卡死异常（如 2012/8/17）
            atemp_bad = (df["temperature"] - df["feeling_temperature_clean"]).abs() > self.atemp_anomaly_thresh
            if atemp_bad.any():
                preds = self.atemp_reg.predict(
                    df.loc[atemp_bad, ["temperature", "humidity_clean", "windspeed"]].values
                )
                df.loc[atemp_bad, "feeling_temperature_clean"] = np.clip(preds, 0.0, 1.0).astype(np.float32)
                df.loc[atemp_bad, "is_sensor_repaired"] = 1.0

        df["temp_diff"] = df["temperature"] - df["feeling_temperature_clean"]
        df["temp_humidity"] = df["temperature"] * df["humidity_clean"]
        return df

    def fit(self, tr_df: pd.DataFrame):
        df = self._add_calendar_and_base(tr_df)
        if self.repair_sensors:
            valid_hum = df[df["humidity"] > 0]
            self.global_hum_median = float(valid_hum["humidity"].median())
            self.hum_medians = valid_hum.groupby("weather_clean")["humidity"].median().to_dict()

            atemp_ok = (df["temperature"] - df["feeling_temperature"]).abs() <= self.atemp_anomaly_thresh
            self.atemp_reg.fit(
                df.loc[atemp_ok, ["temperature", "humidity_clean", "windspeed"]].values,
                df.loc[atemp_ok, "feeling_temperature"].values,
            )

        df_proc = self._apply_repairs_and_interactions(df)
        self.scaler.fit(df_proc[EXOG_COLS].values.astype(np.float32))

        if "count" in tr_df.columns:
            y_log = np.log1p(tr_df["count"].values.astype(np.float32))
            self.y_mean = float(y_log.mean())
            self.y_std = float(y_log.std() + 1e-6)
        return self

    def transform(self, df: pd.DataFrame):
        df_proc = self._apply_repairs_and_interactions(self._add_calendar_and_base(df))
        X = self.scaler.transform(df_proc[EXOG_COLS].values.astype(np.float32))
        return X, df_proc

    def fit_transform(self, tr_df: pd.DataFrame):
        self.fit(tr_df)
        return self.transform(tr_df)

    def norm_y_log(self, y_log: np.ndarray) -> np.ndarray:
        """仅用于将历史输入 y_hist 标准化至零均值，便于缺失位填 0 表示中性"""
        return ((y_log - self.y_mean) / self.y_std).astype(np.float32)


def build_hourly_grid(
    known_df: pd.DataFrame,
    query_df: pd.DataFrame,
    preprocessor: BikePreprocessor,
):
    """
    重建 1 小时等间隔时间轴，消除 20% 交错缺口与 165 个自然缺失小时的索引错位。
    - known_df: 训练期已知样本（含真实 count），obs_mask=1
    - query_df: 验证期或测试期样本（count 置为空，绝不使用真值），obs_mask=0
    返回: grid_proc, X_grid, y_log_raw, y_hist_norm, obs_mask, query_grid_indices
    """
    k_df = known_df.copy()
    k_df["row_role"] = 1  # 1=已知训练
    q_df = query_df.copy()
    q_df["row_role"] = 2  # 2=待预测验证/测试
    q_df["count"] = np.nan

    both = pd.concat([k_df, q_df], ignore_index=True)
    both["dt"] = pd.to_datetime(both["date"], format="mixed") + pd.to_timedelta(both["hour"], unit="h")
    both = both.sort_values("dt").reset_index(drop=True)

    full_idx = pd.date_range(both["dt"].min(), both["dt"].max(), freq="h")
    grid = pd.DataFrame({"dt": full_idx}).merge(both, on="dt", how="left")

    # 跨平台填充自然缺失小时的基础日历字段（README: 0=周日 .. 6=周六）
    is_gap = grid["row_role"].isna()
    grid["row_role"] = grid["row_role"].fillna(0).astype(int)  # 0=自然缺失小时
    grid["hour"] = grid["dt"].dt.hour
    grid["weekday"] = (grid["dt"].dt.dayofweek + 1) % 7
    grid["date"] = (
        grid["dt"].dt.year.astype(str) + "/"
        + grid["dt"].dt.month.astype(str) + "/"
        + grid["dt"].dt.day.astype(str)
    )

    # 仅对自然缺失小时的外生变量做前向/后向填充（绝不填充 count）
    exog_raw_cols = ["season", "holiday", "weather", "temperature", "feeling_temperature", "humidity", "windspeed"]
    grid[exog_raw_cols] = grid[exog_raw_cols].ffill().bfill()
    if is_gap.any():
        grid.loc[is_gap, "workingday"] = (
            (grid.loc[is_gap, "holiday"] == 0) & (~grid.loc[is_gap, "weekday"].isin([0, 6]))
        ).astype(float)

    X_grid, grid_proc = preprocessor.transform(grid)

    obs_mask = (grid["row_role"].values == 1).astype(np.float32)
    y_log_raw = np.where(obs_mask == 1.0, np.log1p(grid["count"].fillna(0.0).values), 0.0).astype(np.float32)
    y_hist_norm = np.where(obs_mask == 1.0, preprocessor.norm_y_log(y_log_raw), 0.0).astype(np.float32)
    query_grid_indices = np.where(grid["row_role"].values == 2)[0]
    return grid_proc, X_grid, y_log_raw, y_hist_norm, obs_mask, query_grid_indices