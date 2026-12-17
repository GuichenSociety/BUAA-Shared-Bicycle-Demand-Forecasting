# BUAA-Shared-Bicycle-Demand-Forecasting

2026 北京航空航天大学《机器学习》课程**团队作业 3：共享单车需求预测**项目仓库。

本项目采用 **TimeXer**（NeurIPS 2024，针对带外生变量时间序列预测的 Transformer 变种）作为核心时序模型，结合**等间隔 1 小时网格重建**、**观测掩码通道（`obs_mask`）**、**传感器异常修复**与**严格无未来泄露的递推推理**，预测未来时段的共享单车总租车量（`count`），以最小化 Kaggle 评测指标 **RMSLE**。

---

## 📁 项目结构

```text
BUAA-Shared-Bicycle-Demand-Forecasting/
├── configs/
│   └── timexer_bike.yaml       # 超参数、数据路径、防过拟合配置与 W&B 设置
├── dataset/
│   ├── __init__.py
│   ├── features.py             # 防泄露特征工程、传感器异常修复、1小时等间隔网格重建
│   └── bike_dataset.py         # 带随机历史掩码的滑动窗口 Dataset
├── models/
│   ├── __init__.py
│   ├── layers.py               # 内生 Patch+Mask 嵌入、外生倒置嵌入、TimeXer 双流注意力层
│   └── timexer.py              # TimeXer 主模型封装
├── utils/
│   ├── __init__.py
│   ├── seed.py                 # 全局随机种子固定与运行日志记录
│   ├── metrics.py              # RMSLE、分场景误差分析、无泄露递推推理引擎
│   └── visualize.py            # 本地训练曲线图与历史 CSV 自动保存
├── checkpoints/                # (本地生成) 最优权重、预处理器、日志与曲线图
├── bike_course/                # (需自行下载解压) 课程数据集目录
├── train.py                    # 主训练脚本（含无泄露递推验证与分场景分析）
├── predict.py                  # 测试集递推推理与 Kaggle submission.csv 生成校验
├── requirements.txt            # Python 依赖环境
└── README.md
```

---

## 📊 数据集说明与准备

本项目使用课程提供的 `bike_course` 数据集（包含 `train.csv` 13,903 条、`test.csv` 3,476 条、`sample_submission.csv` 3,476 条）。

1. 从课程指定的北航云盘链接下载 `bike_course` 压缩包。
2. 将解压后的 `bike_course/` 文件夹放置在项目根目录下，确保路径为 `bike_course/train.csv`、`bike_course/test.csv`。
3. 评测指标为均方对数误差平方根（**RMSLE**）：

$$\text{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( \ln(\hat{y}_i + 1) - \ln(y_i + 1) \right)^2}$$

> **数据预处理亮点**：
> - **重建 1 小时等间隔网格**：解决 `train.csv` 与 `test.csv` 按月约 80/20 交错切分以及 165 个自然缺失小时导致的窗口错位问题，并通过 `obs_mask` 区分真实观测与缺失位。
> - **训练折传感器异常修复**：修复 `2011/3/10` 湿度为 0 的异常与 `2012/8/17` 体感温度卡死（`0.2424`）的异常；保留 `windspeed == 0` 并新增指示特征 `is_windspeed_zero`。
> - **防未来泄露**：所有标准化器、回归修复器仅在训练折拟合；验证与测试阶段均采用无真实目标泄露的递推推理。

---

## 🚀 环境安装

建议使用 Python 3.9+ 环境（推荐启用 GPU 加速）：

```bash
git clone https://github.com/GuichenSociety/BUAA-Shared-Bicycle-Demand-Forecasting.git
cd BUAA-Shared-Bicycle-Demand-Forecasting
pip install -r requirements.txt
```

---

## ⚙️ 快速开始

### 1. 模型训练与验证

默认采用针对 ~1.2 万条训练样本量适配的**紧凑版 TimeXer** 配置（`seq_len=168`, `patch_len=24`, `d_model=64`, `e_layers=2`, `n_heads=4`, 参数量约 **11.6 万**），并启用 `dropout=0.25`、`weight_decay=5e-3` 与随机历史掩码 `hist_mask_drop=0.20` 防止过拟合。

* **默认运行（自动记录日志与本地曲线图）**：
  ```bash
  python train.py --config configs/timexer_bike.yaml
  ```
* **无外网 / 智算平台离线模式（跳过 W&B 登录）**：
  ```bash
  WANDB_MODE=offline python train.py --config configs/timexer_bike.yaml
  ```

训练完成后，结果自动保存在 `checkpoints/` 目录下：
- `timexer_best.pt`：验证集 RMSLE 最优的模型权重
- `bike_preprocessor.pkl`：训练折拟合的预处理器与标准化器
- `train.log`：完整训练日志与分场景误差报告（早晚高峰 / 周末 / 节假日 / 恶劣天气）
- `training_curves.png` & `history.csv`：RMSLE、学习率与梯度范数曲线

### 2. 测试集推理与生成 Kaggle 提交文件

```bash
python predict.py --config configs/timexer_bike.yaml --out submission.csv
```

脚本会自动按 `sample_submission.csv` 的 `id` 顺序对齐并校验（无空值、无无穷大、无负数、行数一致），最终输出符合 Kaggle 提交要求的 `submission.csv`。

---

## 📈 实验与对比计划

- [x] **TimeXer（核心时序模型）**：内生 Patch 自注意力 + Global Token 对外生气象/日历交叉注意力
- [ ] **消融实验**：传感器修复前后对比、不同网络深度（1 层 / 2 层 / 3 层）防过拟合对比、纯外生特征 vs 历史掩码对比
- [ ] **多类模型对比**：与树模型基线（LightGBM）及表格注意力模型（FT-Transformer）进行对比与加权融合
- [ ] **分场景误差分析**：对比工作日早晚高峰、周末、节假日与恶劣天气（`weather >= 3`）下的 RMSLE 表现

---

## 👥 团队分工

| 成员 | 学号 | 主要负责内容 |
| :--- | :--- | :--- |
| 成员 A | 待填写 | 数据体检、特征工程、传感器异常修复、文档整理 |
| 成员 B | 待填写 | TimeXer 架构实现、超参数调优、W&B 实验跟踪 |
| 成员 C | 待填写 | 基线模型对比（LightGBM/FT-Transformer）、消融实验、答辩 PPT |

---

## 📚 参考论文

- **TimeXer**: Wang, Y., et al. *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*. NeurIPS 2024.
- **iTransformer**: Liu, Y., et al. *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*. ICLR 2024.
- **FT-Transformer**: Gorishniy, Y., et al. *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021.
