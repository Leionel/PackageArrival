# 2026 SHEIN AI 创新挑战赛 · B 赛道 F4「包裹何时到？」工程方案

## 1. 赛题核心与工程原则
- **评估目标**：最小化预测交付均值偏差 $ME = |\overline{T} - \overline{y}|$，同时约束全部 8 家物流服务商分商准时率 $r_g \ge 90\%$ 且严重超时占比 $s_g \le 3\%$（$y - T > 24\text{h}$），严格版总分 $A = ME + 5\sum_g \max(0, 90 - 100 r_g) + 5\sum_g \max(0, 100 s_g - 3)$。
- **零泄漏与右截尾可识别性**：
  1. 严格禁用训练集第 24~66 列 43 个环节未来时间戳作单包裹直输入；所有历史分组统计严格满足事件完成时间 `< issue_time` 且 `< cutoff`。
  2. 用 `p_obs >= 0.96` 选择成熟度较高的样本，并在每票决策时点之前拟合空间路由画像。各环节按自己的可见时钟进入历史统计。
  3. 在 `val_clean` 拟合，冻结参数后到 `val_main` 验分。通过双约束后，再用 `val_main` 样本外预测重拟合生产校准器。

## 2. 目录结构
- [configs/default.yaml](configs/default.yaml) / [configs/extension.yaml](configs/extension.yaml)：路径、切分日期、计罚参数与四族模型统一配置（考试周 `12-16~21` 延展仅改 YAML 即可一键重跑）。
- [src/sync_checkpoint.py](src/sync_checkpoint.py)：双层存储（Colab 高速 NVMe 盘 + 私有 Google Drive 增量断点恢复 `--init / --pull / --push`）。
- [src/schema_guard.py](src/schema_guard.py) / [src/preprocess.py](src/preprocess.py)：全表流式 Schema 体检与确定性类别词表编码。
- [src/split_and_ipcw.py](src/split_and_ipcw.py)：双 9 天防截尾验证窗（`val_clean`、`val_main`）与服务商级经验 CDF 成熟度权重。
- [src/stage_agg.py](src/stage_agg.py) / [src/features.py](src/features.py)：43 列四阶段倒挂清洗流式聚合与 202 维因果特征工程。
- [src/spatial_oof.py](src/spatial_oof.py) 按时间向前滚动的空间路由与阶段画像。
- [src/train_opt_suite.py](src/train_opt_suite.py)：全量成熟池四异构族（XGBoost Hist Multi-Quantile、LightGBM、CatBoost、PyTorch PLR-ResNet4Head）四头保序模型训练与跨窗融合。
- [src/calibrate.py](src/calibrate.py)：分服务商二项标准误安全裕度 + V8 异方差线性尾部包络校准 + 1,000 次分层 Bootstrap 压测。
- [src/predict_and_check.py](src/predict_and_check.py)：全量成熟池多种子重训 + 锁定 OOF 校准 + 7 项提交硬审计。
- [tests/test_no_leakage.py](tests/test_no_leakage.py)：未来时间戳篡改零响应、禁用列零混入与冷启动全 `<UNK>` 回归测试。
- [scripts/run_all.sh](scripts/run_all.sh)：一键全流程复现与纯 CPU 冒烟验证脚本（GPU/CPU 自动探测无缝适配）。

## 3. 快速复现指令
```bash
# 1. 全量端到端正式复现（自动探测 GPU CUDA 或多核 CPU）
bash scripts/run_all.sh --config configs/default.yaml

# 2. 纯 CPU 冒烟复现（原始数据取样、防泄漏回归及两次独立训练）
CUDA_VISIBLE_DEVICES="" bash scripts/run_all.sh --config configs/default.yaml --smoke

# 3. V5-4 跨代 8 家族全量重训 + 8+1 硬审计（生产口径）
python scripts/run_v5_s4_prod.py --config configs/default.yaml   # 另见 configs/exp_v5_prod.yaml

# 4. 防泄漏与校准边界回归单测
python -m unittest discover -s tests -p "test_*.py"

# 5. 12-16~21 考试周延展数据一键重跑
bash scripts/run_all.sh --config configs/extension.yaml
```

## 4. 当前口径：V5-4（跨代 8 家族锁定生产）

V5-4 = `v5_stage_aux` 四段因果先验（装车/干线/转运/派送，10 维）+ V4/V5 跨代 8 家族融合 + `v4_2d` 分桶校准；在 526.7 万行全量成熟池（`cutoff = 2026-09-21`）重训，并叠加同窗经验安全线与冷启动护盾。

| 指标 | V4-2d 锁定 | **V5-4** |
| --- | ---: | ---: |
| OOT 严格总分 `A`（`val_clean→val_main`，904,093 条真值） | 83.8107 | **81.1326**（`ME=72.3788`, `pen_on=0`, `pen_sev=8.7538`） |
| 前置删失窗 `B_ec_to_main` / `B_early_to_clean` | — | 164.7213 / 345.8591 |
| 生产校准期（8 家服务商） | 8/8 零违约 | **8/8 零违约**（`r_g∈[94.52%,98.11%]`，`s_g∈[1.10%,2.70%]`） |
| 测试集提交均值 / P90 / P97（小时） | 255.13 / 338.51 / 486.97 | **249.89 / 329.02 / 448.69** |

- 预测文件 `submissions/pred_f4.csv` 为 911,415 行，经 `8+1` 硬审计；因其属于运行产物，**不随代码仓库发布**。
- 复现入口：`scripts/run_v5_s4_prod.py`（配置 `configs/default.yaml`、`configs/exp_v5_prod.yaml`）；晋升与回归：`scripts/promote_v5_to_prod.py --promote --run-tests`；评分固定调用 `tools/score.py`。
- 更多细节：[方案文档](report/F4_方案文档初稿.md)、[V5 计划](report/f4_v5_plan_20261206.md)、[红队审计](report/f4_red_team_audit_20261203.md)、真实实验台账 [experiments_log.csv](artifacts/experiments_log.csv)。

## 5. 历史版本（审计前后对照）

| 阶段版本 | 验证方式 | 严格总分 `A` | 关键结论 |
| --- | --- | ---: | --- |
| `V0_hier_p90` | `val_main` | 378.48 | 五级分层静态基线 |
| `V9_lagrange_causal` | OOT | 97.90 | 红队修复因果单族起跑线 |
| `V4-2d` | OOT | 83.81 | 五族 + PCHIP-GPD 尾拼接 + SLSQP |
| **`V5-3b / V5-4`** | OOT | **81.13** | 跨代 8 家族 + 四段因果先验 |

## 6. 数据与发布说明
本仓库仅含代码、配置、测试、文档与实验台账，**不含**原始比赛 CSV、Parquet 中间产物、模型权重/缓存、预测文件与任何凭据。请自行将官方数据放入 `./data/`（见 `configs/default.yaml`）后复现。
