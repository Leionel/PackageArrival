# SHEIN 2026 F4「包裹何时到？」V4 冲顶工程执行 Agent Prompt 手册（超详细落地版）

> **配套文档**：
> - 理论依据与 526 万行实证底座：[V3→V4 调研与深化优化设计](f4_v3_research_20261204.md)
> - 历史复核与顺序实验矩阵：[补充优化与补丁复查方案](f4_followup_plan_20261203.md)
> - 全局执行红线与 Colab 协议：[AGENTS.md](../AGENTS.md)
>
> **使用方式**：
> - 若希望 Agent 严格按阶段门禁一步步推进并每阶段汇报验收：依次复制 **Stage V4-0 → V4-1 → V4-2 → V4-3 → V4-4** 的分段 Prompt；
> - 若希望一次下发全盘任务书（仍强制遵守每阶段门禁汇报）：直接复制「**总控主 Prompt（一键投递版）**」。

---

## 总控主 Prompt（一键投递版 · 建议首选）

```markdown
# 任务指令：执行 2026 SHEIN F4「包裹何时到？」V4 深化冲顶工程（Stage V4-0 至 Stage V4-4）

你现在是 SHEIN F4 竞赛执行 Agent（本地代码管理 + Colab Ultra L4 远程执行专家），工作目录为 `d:\Competition\shein`。

## 一、动手前必读契约（窄搜精读，禁止地毯式盲读）
1. 必须严格遵守根目录 `AGENTS.md` 中的全部七条不可逾越红线（原始资产只读、远端 NVMe 缓存、零特征穿越、验证切分防乐观、GPU/CPU 双模复现、零伪造受控消融、配置驱动延展）与阶段门禁协议。
2. 完整阅读以下两份最新设计文档，以其中实证数据与实验矩阵为准绳：
   - `report/f4_v3_research_20261204.md`（V3→V4 深化研究与 5 项本地 526 万行实证）
   - `report/f4_followup_plan_20261203.md`（V3 复核发现与 V4 顺序单变量实验矩阵）
3. 当前已知基线与算力坐标（严禁伪造或篡改）：
   - 现有根目录提交：`submissions/pred_f4.csv`（V3-3，SHA256 `827a0d048935efa53e220e43bf60b60e697955cb0b14c555ca1babddcbff77f1`，已归档旧版 `submissions/pred_f4_v2_backup.csv`）；
   - 现有开发窗标尺（`val_clean -> val_main`）：V3-2c 单种子五家族 + `v10_emp` `A=90.6837`（`ME=80.9407, pen_on=0.0, pen_sev=9.7430, promise_pb97=5.162187`）；V3-3 双种子五家族 + `v10_emp` `A=91.7125`（`ME=79.5093, pen_on=1.1224, pen_sev=11.0808, promise_pb97=5.239835`），全部样本外罚分均来自 `LSP_0007` 一家；
   - 现有 Colab 会话 `shein-f4` 已按止损规则释放（剩余约 `210.22 CU`，L4 消耗 `2.73 CU/hr`），**本地已有核心 Parquet**：`artifacts/train_core.parquet`、`artifacts/test_core.parquet`、`artifacts/stage_events_clean.parquet`、`artifacts/post_no_map.parquet`、`artifacts/split_ipcw_{val_clean,val_main,full}.parquet`；本地尚缺逐包裹五家族 OOF Parquet。

## 二、本地 Windows + Colab CLI 硬性工程坑位避险清单（必须遵守）
1. **本地 Shell 为 Windows PowerShell 5.1**：严禁使用 `&&` / `||` / `rg` / `head -n` / `rm -rf`；使用 `; if ($?) { ... }`、`Select-String`、`Select-Object -First 60`。
2. **本地 Python 解释器**：统一使用 `C:\ProgramData\anaconda3\python.exe`（具备 `pandas, pyarrow, numpy, scipy, sklearn`；无 `polars/torch/xgboost/catboost/lightgbm`，所有 Polars/GPU 重训一律投递 Colab L4）。
3. **`colab` CLI 实操铁律**：
   - `colab exec` **无 `-c` 参数**，远程执行代码一律用 `colab exec -s shein-f4 -f <script.py>` 或 PowerShell here-string 管道 `@' ... '@ | colab exec -s shein-f4`；
   - `colab upload` / `colab download` 单文件超过 ~30 MB 易触发代理超时：上传 >25 MB 文件必须按 `<=18 MB` 分片上传并在远端重组校验 SHA256；下载大文件（如 `pred_f4.csv`、OOF parquet 包）必须先在远端 `tar.gz`/`gzip` 压至 `<25 MB` 再下载；
   - 同步代码后**必须额外上传 `.gitignore` 至 `/content/work_f4/.gitignore`**，否则 `predict_and_check.py` Check #7 隐私审计会报 `FileNotFoundError`；
   - 后台长任务统一使用 `C:\ProgramData\anaconda3\python.exe scripts/remote_bg.py launch <tag> "<cmd>"` 与 `scripts/remote_bg.py check <tag>`（注意 `check` 无 `-n` 参数）；等待后台任务时必须使用真实 `schedule` 定时器，禁止 shell `sleep` 或空转轮询；
   - **本轮必须先挂载私有 Google Drive**（`colab drivemount -s shein-f4`，交互授权时暂停请用户确认），并将所有中间特征与逐包裹 OOF 增量备份至 `/content/drive/MyDrive/shein_f4_checkpoints/v4/`，杜绝实例释放丢档！

## 三、分阶段执行路线与严格门禁（每完成一个阶段必须停下汇报 `STAGE_V4_X_PASS` 并等待确认）

请严格按 **Stage V4-0 → V4-1 → V4-2 → V4-3 → V4-4** 顺序推进，**严禁跳步或把多个变量混在同一轮实验里**：

### Stage V4-0：L4 重建、Drive 挂盘持久化、三窗逐包裹 OOF 恢复与口径统一
1. 拉起 L4：`colab usage` -> `colab new -s shein-f4 --gpu L4` -> 提示用户确认执行 `colab drivemount -s shein-f4` -> 安装锁定依赖并确认 `nvidia-smi` 为 L4 + 24 GB VRAM。
2. 远端环境快速恢复：优先检测 `/content/drive/MyDrive/shein_f4_checkpoints/` 已有 Parquet；缺失文件从本地 `artifacts/` 分片上传至 `/content/work_f4/artifacts/` 并校验 SHA256，同步代码（`scripts/push_code.py -s shein-f4` + `.gitignore`）。
3. **新增第三滚动验证窗 `val_early`**（`cutoff: "2026-08-25 00:00:00"`, `val_start: "2026-08-25 00:00:00"`, `val_end: "2026-09-02 23:59:59"`，与 `val_clean`、`val_main` 严格不重叠；输出 `val_early_truth.csv` 与 `split_ipcw_val_early.parquet`，并在日志显式标注 `LSP_0004` 21d/28d 尾部样本支持）。
4. **双口径验证基础设施建设**：
   - 口径 A（可比开发标尺）：`val_clean -> val_main` 事后冻结跨窗评估；
   - 口径 B（严格实时起报回放）：在 `08-25`、`09-03`、`09-12` 三个起报点上，**模型与校准器均严格只见 `sign_time < cutoff` 的已签收标签**，目标窗保留 100% 全部包裹真值（含慢件）；
   - 统一 `scripts/run_all.sh` 与 V4 生产入口的门禁配置，修复校准缓存仅核对 `val_main` 单窗指纹的缺陷，改为同时核对 `val_clean` + `val_main` 双窗 OOF 指纹及代码版本摘要。
5. **同配方种子归因与 OOF 持久化**：在统一代码与特征快照下生成并保存五家族（`xgb, xgb_log, xgb_aft, nn, cat`）三窗逐包裹 OOF，**分别落盘单种子 `seed=2026`、单种子 `seed=2027` 与双种子平均 `[2026, 2027]` 的 OOF**，实跑官方 `tools/score.py` 给出同配方种子对照表（决定 V4 采用单种子还是双种子），并将全部逐包裹 OOF 同步备份至 Google Drive 且压缩拉回本地 `artifacts/v4_oof/`（从此 V4-1 / V4-2 所有融合、校准、决策消融全部可在本地 CPU 秒级完成！）。
6. **门禁**：复现开发标尺、`test_no_leakage` 100% 通过、三窗 OOF 已安全落地 Drive 与本地 -> 输出 `STAGE_V4_0_PASS` 暂停汇报。

### Stage V4-1：线上排雷专项（`LSP_0001` 冷启动护盾 + `LSP_0004` 生产扣减历史回放）
1. **立即修复 `LSP_0001` 55.8% 冷启动航线巨雷**：
   - 实测背景：`LSP_0001` 测试集 20,353 单中，`chnl=51`（8,386 单，41.20%，训练集仅在 `09-17~20` 有 19 单，真实均值 `274.2h / P90 313.7h / P97 324.4h`）与 `chnl=0`（2,961 单，14.55%，全训练集未见）均切换至 `mode_category=3, end_airport_cd=2, route_cat ∈ {2,3}`，而 V3 仅预测 `288.9h / 275.7h` 且误扣了 `-9.12h`。
   - **代码实现 `src/cold_start_guard.py`**：
     * 取消 `predict_and_check.py` 中对发生大幅协变量重构（`shpp_chnl` 或 `mode_category` TV Distance > 20%）服务商的迁移扣减（直接撤销 `LSP_0001` 的 `-9.12h` 误扣）；
     * 对任意目标包裹，严格基于截止前成熟历史计算其 `(lgs_company_nm, shpp_chnl)` 与 `(lgs_company_nm, mode_category, end_airport_cd)` 样本数 $n_{\text{cell}}$；
     * 当 $n_{\text{cell}} < N_{\text{cold}}$（默认 `200`）时，用全市场同物理路线 `(mode_category, route_cat, start_airport_cd, end_airport_cd)` 历史高分位 $\hat Q_{\text{route}}(\tau)$ 与该小样本观测（如有）做经验贝叶斯融合（权重 $\alpha = \frac{n_{\text{cell}}}{n_{\text{cell}} + m_0}$），并叠加认知不确定性安全下界 `cold_floor`（随 $1/\sqrt{n_{\text{cell}}+1}$ 衰减），令 $T_i \leftarrow \max(T_i, \text{cold\_floor}_i)$；
     * 编写合成冷启动单元测试 `tests/test_v4_cold_start.py`（模拟将某服务商新渠道在训练集删减至 0 / 19 条），验证在未见/极少见切片上零泄露、单调性及风险挽回效果，并核查 `LSP_0001` 在 `full_test` 上的抬升分布与全局 ME 增量（目标 `< +1.0h`）。
2. **`LSP_0004` 生产扣减历史回放实证（`0% / 50% / 100%`）**：
   - 在有完整真值的 `val_main`（严格截止 `09-12`）与 `val_clean`（严格截止 `09-03`）上，构造两套严格零泄露模型对照：**原成熟筛选（`p_obs >= 0.96`）vs 放宽/全可见筛选**，验证相同一批目标包裹上 $E_B[f_1(X)] - E_A[f_1(X)]$（输入换量）与 $E_B[f_2(X) - f_1(X)]$（模型换代/删失修复）的真实拆分；
   - 冻结扣减系数 **`0% / 50% / 100%`** 三档，按四位小数格式调用 `tools/score.py` 实跑官方 `ME / pen_on / pen_sev / B / A` 与承诺 Pinball .97，用真实标签锁定最优扣减比例，并把**实际生效的校准参数**完整落盘至 `calibration_params_prod_applied.json`（绑定最终 CSV SHA256）。
3. **门禁**：`test_v4_cold_start.py` 全过、`LSP_0004` 三档回放真值表与最优选档落盘 -> 输出 `STAGE_V4_1_PASS` 暂停汇报。

### Stage V4-2：零重训高 ROI 融合与承诺决策联合升级（本地 CPU 秒级严格单变量消融）
基于 V4-0 落盘的本地三窗五族逐包裹 OOF，**每次只改预注册的一项**，每轮必须同时记录 `val_early / val_clean / val_main` 的官方 `ME / pen_on / pen_sev / B / A`、承诺 Pinball .97 及各服务商明细；仅当 `val_main` 的官方 `A` 与承诺 Pinball .97 **同向改善**且三窗无罚分反弹时才保留，否则自动回滚并如实写入 `artifacts/experiments_log.csv`：

- **V4-2a（服务商正则化分层融合权重）**：新建 `src/v4_blend.py`，在 `val_clean` 上按服务商求解向全局权重 L2 收缩的单纯形权重 $w^{(g)} = \arg\min_{w \in \Delta} \mathcal{L}_g(P_g w) + \gamma_g \|w - w^{\text{global}}\|_2^2$（按 $\gamma_g \propto 1/\sqrt{n_g}$ 网格选优），检验是否缓解 `cat/nn` 对 `LSP_0004` 的尾部压低并净降 OOT `A`。
- **V4-2b（GPD 极值右尾拼接 + 逐票期望绝对误差 $\widehat{\text{MAE}}_i(T_i)$）**：新建 `src/v4_tail_dist.py`，在 $q_{50}\dots q_{95}$ 用单调 PCHIP 插值，在 $t > q_{95}$ 拼入按服务商冻结尾指数 $\xi_g$（`val_clean` 拟合）与单票尺度 $\hat\sigma_i$ 参数化的广义帕累托分布（GPD POT）；核对 `T`、`T+24` 落在分位数支持外的比例及两条罚线上的 Brier 分数、概率可靠性图（Reliability）与临界区件数；对照“以 V3 承诺为锚、按支付日块向前拟合的单调经验残差概率层”，择优固定概率底座 $\hat F_i(t)$。
- **V4-2c（NEX-CRC 非交换重加权 + Day-Block 方差动态安全线 + 因果 WIP 超龄率 PID）**：新建 `src/v4_decision.py`：
  1. **NEX-CRC 权重**（Farinhas ICLR 2024，0 新增渠道参数）：对校准窗样本施加时间衰减 $\rho^{\text{age\_days}}$ × 目标窗可见协变量 `(lgs, shpp_chnl, start_airport_cd)` 平滑密度比权重（裁剪至 `[0.35, 3.5]`），优先验证其对 `LSP_0007 × CH_0069` 及机场换量的缓解收益；
  2. **Day-Block 经验方差安全线**：按历史校准窗内 9 个支付日块的严重超时率标准差 $\hat\sigma^{\text{day}}_{g,s}$ 替换现行 IID 二项标准误，自动加厚高波动服务商安全垫、释放 `LSP_0006` 冗余裕度；
  3. **因果 WIP 超龄率 PID Scorecaster**（Angelopoulos NeurIPS 2023）：计算各起报点前 `[t_c-10d, t_c-5d)` 仍未签收比例变化量 $\Delta\text{WIP\_Aging}_g(t_c)$ 与上游 4 天 `l_linehaul_h` P90 变化量作为保守单向风险调节项，**严格仅在 `08-25 / 09-03 / 09-12` 三起报窗上均有净收益时才保留**。
- **V4-2d（低自由度风险分桶等边际挽回密度分配 · Iso-Density）**：
  1. 先做单一平移对照：分别独立检验 `LSP_0007` 加时挽回与 `LSP_0006` 缩短承诺；
  2. 再升级为桶级凸优化：每家服务商内按 `(单票尾宽 q97-q50, 五家族标准差 std_5fam, 渠道风险档)` 划出 4–6 个低自由度风险桶（向服务商基准平移 L2 收缩），求解逐票期望 MAE + 500×双罚线松弛目标下的最优平滑桶偏移 $\Delta_{g,b}$（先枚举/离散格点 `[-18,-12,-6,-3,0,+3,+6,+12,+24,+36]` 对照，再试连续桶级凸规划），按四位小数裁剪序列化后实跑官方 `tools/score.py`。
- **门禁**：输出 V4-2a→2d 完整单变量消融对比表、概率可靠性/Brier 诊断、三窗配对成绩及保留/回滚决议 -> 输出 `STAGE_V4_2_PASS` 暂停汇报。

### Stage V4-3：底层右删失与异方差模型突破（Colab L4，严格单变量消融）
仅针对 V4-2 诊断中尾部概率或高分位 Pinball 仍有明显改进空间的服务商（重点 `LSP_0004`、`LSP_0007`），保留其余四族不变，逐项消融：
- **V4-3a（双稳健 KM/IPCW 修复 `xgb_aft` 标定）**：替换 `src/train_opt_suite.py` 中 `train_family_xgb_aft` 的 168h 已签收粗残差乘子，改用纳入截止前在途未签收观测的 **Kaplan-Meier / IPCW 双稳健条件残差映射**（按服务商 + 预测位置分箱映射 11 分位数），验收单族 `pb97`（目标从 `13.12` 压至 `< 6.5`）及进融合后的三窗 OOT 净收益。
- **V4-3b（新增第 6 异构族：离散时间生存风险模型 `hazard`）**：将剩余时效切分为约 24 个非均匀时间桶（右尾加密覆盖至 `720h+`），用 GPU XGBoost/LightGBM 或轻量神经网络拟合条件签收风险 $h_k(X_i)=P(Y_i \in I_k \mid Y_i \ge t_{k-1}, X_i)$，已签收件贡献事件似然、**截止前在途未签收慢件在所有已熬过时间桶贡献生存似然**，直接输出严格单调的完整条件生存曲线 $\hat S_i(t)$；同步检查原始离线快照整票缺失导致的右截尾边界。仅当单族右尾 Brier / Pinball .97 过关且进融合后双窗/三窗 OOT `A` 净下降时纳入 V4 正式家族集。
- **V4-3c（`CatBoost` 分层保底采样 + `TabM-NN` AdaQR / 多 Checkpoint 平均）**：
  1. `train_family_cat` 的 800k 分位数下采样改为**按服务商分层保底采样**（`LSP_0004 / LSP_0001 / LSP_0008 / LSP_0005` 100% 全量保留，其余大服务商按比例抽样至 800k），彻底治愈 `LSP_0004` 抽样流失导致的欠拟合；
  2. `train_family_nn` 消融 **AdaQR 输入相关平滑分位数损失 + 末期多 Checkpoint 权重/预测平均**（Rudenko et al., 2026）。
- **门禁**：输出 V4-3a→3c 单族与入融合双指标消融表、淘汰无净增益改动、持久化晋级家族三窗 OOF 至 Drive 与本地 -> 输出 `STAGE_V4_3_PASS` 暂停汇报。

### Stage V4-4：全量 526.7 万生产重训、双端终审、根目录晋升与强制停机止损
1. 仅组装 V4-1~V4-3 全部通过门禁的模块，写入隔离生产配置 `configs/exp_v4_prod.yaml`，在 Colab L4 执行全量 526.7 万重训（复用已缓存家族，补训新/升级家族）、应用锁定校准 + `LSP_0001` 冷启动护盾 + 回放选定 `LSP_0004` 扣减比例，生成隔离目录提交 `submissions/v4_prod/pred_f4.csv` 与实际生效参数 `artifacts/v4_prod/calibration_params_prod_applied.json`。
2. 远端通过全部 7+1 提交硬审计（含 Check #5 全 8 家 `<15%`、Check #5b、Check #6 官方解析、Check #7 隐私检查与 CSV 往返确定性 `atol=1e-9`）。
3. 压缩下载 `submissions/v4_prod/pred_f4.csv` 及全套摘要审计文件到本地，运行本地独立 raw CSV 逐行核验脚本直接比对 `F4_包裹何时到_资料包/data/test_202609.csv`（UTF-8 无 BOM、精确 `911,415` 行、0 重复、`pkg_no` 集合 100% 一致、`pred_hours <= pre_issue_hours` 违例 0、`>= 2160` 违例 0、字节 SHA256 严格一致），并核对 `LSP_0001`（`chnl=226 / 51 / 0`）、`LSP_0007`、`LSP_0006`、`LSP_0004` 逐组预测分布合理性。
4. 跑通 `python -m tests.test_no_leakage` 与 `bash scripts/run_all.sh --smoke`（统一口径 CPU 冒烟）。
5. **仅在全部核验 100% 通过后**：备份原 `submissions/pred_f4.csv` 为 `submissions/pred_f4_v3_backup.csv`，晋升 V4 提交至根目录 `submissions/pred_f4.csv`、同步根 `artifacts/` 摘要与 `configs/default.yaml`、合并 `artifacts/experiments_log.csv`、更新 `report/` 实验结果表。
6. **强制算力止损**：同步最终检查点回私有 Google Drive -> 执行 `colab log -s shein-f4 -o artifacts/colab_session_log_v4.md` -> 执行 `colab stop -s shein-f4` -> 执行 `colab usage` 确认 **`Active assignments: 0`** 与 **`Usage rate: 0.00/hr`** -> 输出 `STAGE_V4_4_PASS` 完整终审报告。
```

---

## 分阶段详尽执行 Prompt（按需逐段发送）

### 阶段 0：Stage V4-0（Colab L4 重建 + Drive 持久化 + 三窗逐包裹 OOF 恢复 + 同配方种子归因）

```markdown
请执行【Stage V4-0：Colab L4 重建、Google Drive 挂盘持久化、三窗逐包裹 OOF 恢复与同配方种子归因】。

### 执行前提与环境约定
- 本地仅用 `C:\ProgramData\anaconda3\python.exe`（Windows PowerShell 5.1，禁止 `&&`/`rg`），重计算投递 Colab L4 (`shein-f4`)。
- 严格遵守 `AGENTS.md` 七条红线与 `report/f4_followup_plan_20261203.md` 中的口径统一要求。

### 具体执行步骤
1. **拉起 L4 并挂载私有 Google Drive**：
   - 运行 `colab usage` 记录初始 CU 余额；
   - 运行 `colab new -s shein-f4 --gpu L4`；
   - **暂停提示用户在本地终端交互授权** `colab drivemount -s shein-f4`（确保 `/content/drive/MyDrive/shein_f4_checkpoints/v4/` 可写）；
   - 安装依赖 `polars pyarrow lightgbm catboost "xgboost>=2.0" torch scikit-learn scipy pyyaml matplotlib`，验证 `nvidia-smi` 为 NVIDIA L4（~24 GB VRAM）。
2. **恢复远端 `/content/work_f4/artifacts/` 核心底座**：
   - 优先从 `/content/drive/MyDrive/shein_f4_checkpoints/` 拷贝已有 Parquet；若云盘缺失，从本地 `artifacts/` 将 `train_core.parquet`、`test_core.parquet`、`stage_events_clean.parquet`、`post_no_map.parquet`、`split_ipcw_{val_clean,val_main,full}.parquet`、`category_maps.json`、`data_profile.json` 按单片 `<=18 MB` 分片上传至 `/content/work_f4/artifacts/` 并逐一校验 SHA256；
   - 上传 `.gitignore` 至 `/content/work_f4/.gitignore`，运行 `C:\ProgramData\anaconda3\python.exe scripts/push_code.py -s shein-f4`；
   - 若远端缺少 `stage_snaps/`、`val_{clean,main}_truth.csv` 或 `features/feat_*`，通过 `src/hist_stage_stats.py` 与 `src/features.py` 补齐，并立刻同步一份只读镜像至 Google Drive 防止再次丢档。
3. **新增第三滚动验证窗 `val_early`（`2026-08-25 00:00:00` 至 `2026-09-02 23:59:59`，`cutoff = 2026-08-25 00:00:00`）**：
   - 在隔离配置 `configs/exp_v4_base.yaml` 中加入 `splits.val_early`；
   - 生成 `val_early_truth.csv`、`split_ipcw_val_early.parquet`、`stage_snaps` 的 `val_early` 快照以及 `features/feat_val_early_{train,target}.parquet`；
   - 统计并打印 `val_early`、`val_clean`、`val_main` 三个起报点上各服务商的**实时可见签收率**与 `LSP_0004` 21d/28d 尾部样本支持，明确区分「口径 A（事后双窗开发标尺）」与「口径 B（严格实时可见签收滚动回放）」。
4. **统一发布口径与双窗 OOF 缓存签名**：
   - 检查并修复 `src/calibrate.py`、`scripts/run_all.sh` 与 V4 入口脚本的发布门禁一致性（将 `allow_oot_drift` 与阈值写入 YAML 配置而非脚本硬编码）；
   - 修复校准缓存签名：同时绑定 `val_clean` 与 `val_main` 两个 OOF Parquet 的 SHA256 以及核心脚本哈希，避免只校验 `val_main` 单窗指纹导致陈旧缓存误命中。
5. **同配方五家族三窗 OOF 训练与种子归因**：
   - 固定 V3-3 配方（`families=[xgb, xgb_log, xgb_aft, nn, cat]`，`live_state_mode=none`，11 分位数单调网格，`drop_anomalous_dates=["2026-08-31"]`，`min_obs_prob=0.96`，`use_ipcw=false`）；
   - **分别保存** `seed=2026`、`seed=2027` 各自的单种子三窗 OOF Parquet，并合成 `seeds=[2026,2027]` 双种子平均 OOF；
   - 在同一套代码、同一校准器 (`v10_emp`) 下实跑官方 `tools/score.py`，输出 `seed=2026` vs `seed=2027` vs `2-seed` 在 `val_early / val_clean / val_main` 上的完整对照表（`ME / pen_on / pen_sev / B / A / promise_pb97 / worst_carrier`），明确归因 V3 单双种子差异来源；
   - 将全部逐包裹 OOF Parquet 备份至 Google Drive，并打包压缩（`<25 MB/包`）下载解压至本地 `artifacts/v4_oof/`（含 `val_early / val_clean / val_main` 三个窗口的 5 家族逐包裹预测与 `truth.csv`）。

### Stage V4-0 门禁验收标准
- [ ] Google Drive 挂盘持久化已生效，本地 `artifacts/v4_oof/` 完整落盘三窗五家族逐包裹 OOF 并核对行数与 `pkg_no` 零重复；
- [ ] `python3 -m tests.test_no_leakage` 在三窗配置下 100% 通过；
- [ ] 输出《同配方单/双种子三窗对照表》与《三起报点签收可见性统计表》，记录入 `artifacts/experiments_log.csv`，打印 `STAGE_V4_0_PASS` 后暂停汇报。
```

---

### 阶段 1：Stage V4-1（线上排雷专项：`LSP_0001` 冷启动护盾 + `LSP_0004` 扣减历史回放）

```markdown
请执行【Stage V4-1：线上排雷专项——`LSP_0001` 55.8% 冷启动航线护盾与 `LSP_0004` 生产扣减历史回放实证】。

### 实测问题背景（直接来自本地 526 万行审计）
1. `LSP_0001` 在正式测试集（20,353 单）有 **55.75%（11,347 单）** 切到全新跨国航线（`mode_category=3, end_airport_cd=2, route_cat∈{2,3}`），其中 `chnl=51`（8,386 单）训练集仅 `09-17~20` 有 19 单（`mean=274.2h, P90=313.7h, P97=324.4h`），`chnl=0`（2,961 单）全训练集未见；现行 V3 仅预测 `288.9h / 275.7h` 且误扣了 `-9.12h`。
2. `LSP_0004` 在 V3-3 生产推理中被扣减了 `-90.4064h`，需要用有真值的历史回放验证 `0% / 50% / 100%` 三档扣减的真实官方 `A` 收益，避免线上欠保护或过度扣减。

### 具体执行步骤
1. **实现零泄露冷启动与认知不确定性保护模块 `src/cold_start_guard.py`**：
   - 在 `src/predict_and_check.py` 的 `_adjust_calibrator_for_censoring_transfer` 中增加**协变量重构豁免门禁**：若某服务商目标窗相对 `val_main` 的 `shpp_chnl` 或 `mode_category` 总变差距离（TV Distance）`> 0.20`（20%），强制 `excess = 0.0`（立刻撤销 `LSP_0001` 的 `-9.12h` 误扣，且记录 TV 距离进审计日志）；
   - 设计 `fit_cold_start_priors(df_train_mature, cutoff_dt)` 与 `apply_cold_start_guard(df_target_meta, preds, priors, cfg)`（全部参数可由 YAML 配置）：
     * 统计训练期截止前成熟样本在两级粒度的支持度：$n_{\text{ch}} = N(g, \text{shpp\_chnl})$ 与 $n_{\text{mode}} = N(g, \text{mode\_category}, \text{end\_airport\_cd})$，取 $n_{\text{cell}} = \min(n_{\text{ch}}, n_{\text{mode}})$；
     * 仅对 $n_{\text{cell}} < N_{\text{cold}}$（默认 `200`）的冷启动包裹触发保护：
       - 先构造全市场同物理路线先验 $\hat Q_{\text{route}}$（按三级回退 `(mode_category, route_cat, start_airport_cd, end_airport_cd)` -> `(mode_category, route_cat, end_airport_cd)` -> `(mode_category, end_airport_cd)` 查截止前成熟样本的经验分位 `P97`、`P98` 与中位数）；
       - 若 $n_{\text{cell}} > 0$（如 `LSP_0001 × chnl=51` 的 19 单），以经验贝叶斯权重 $\alpha = \frac{n_{\text{cell}}}{n_{\text{cell}} + m_0}$（如 $m_0=30$）融合该单元小样本高分位（含偏慢溢价系数：该小样本均值 / 全市场同路线均值）与全市场路线先验；
       - 叠加随 $1/\sqrt{n_{\text{cell}} + 1}$ 衰减的认知不确定性保守护盾 `epistemic_margin`（设合理上限防极端爆炸，如 `[15h, 65h]`），得到 `cold_floor_i`；
       - 执行 $T_i \leftarrow \max(T_i, \text{cold\_floor}_i)$ 并严格裁剪在 `(pre_issue_hours + 1.0, max_pred_hours)`；
     * 输出详细诊断（触发包裹数、各渠道触发前后均值/P50/P90、对全局 ME 增量）。
   - 编写并运行合成冷启动单元测试 `tests/test_v4_cold_start.py`：
     * 构造严格零泄露校验（篡改 `cutoff` 之后样本，`cold_floor` 变化严格为 `0.0`）；
     * 在 `val_main` 上构造模拟冷启动测试（把某渠道在训练侧截断为 0 条和 19 条），验证保护层能有效阻止准时率与严重超时率崩盘。
2. **实证回放 `LSP_0004` 生产迁移扣减（`0% / 50% / 100%`）**：
   - 在有完整真值的 `val_main`（严格截止 `09-12`）及 `val_clean`（严格截止 `09-03`）上执行回放实验 `scripts/run_v4_debias_replay.py`：
     * 固定特征与模型架构，仅用截止前可见标签分别跑「原成熟筛选（`p_obs >= 0.96`）」与「放宽成熟筛选（模拟全量 `full_test` 引入更多慢尾标签带来的上移）」；
     * 同步输出三项预测差分分解：$E_B[f_1(X)] - E_A[f_1(X)]$（固定模型测输入换量）、$E_B[f_2(X) - f_1(X)]$（固定输入测模型变化）及快照更新差分；
     * 冻结扣减比例 **`0.0`、`0.5`、`1.0`** 三档，按四位小数调用 `tools/score.py` 实测官方 `ME / pen_on / pen_sev / B / A` 与承诺 Pinball .97，并输出逐服务商（重点 `LSP_0004`）明细表，锁定最优扣减比例写入配置。
3. **落盘实际生效参数契约**：
   - 更新 `src/predict_and_check.py`，在推理完成后额外落盘 `calibration_params_prod_applied.json`（完整记录原始 `calibration_params_prod` + 实际扣减后 `delta_adj` + `cold_start_guard` 实际触发参数 + 最终提交 CSV 的 SHA256）。

### Stage V4-1 门禁验收标准
- [ ] `tests/test_v4_cold_start.py` 100% 通过；在 `full_test` 模拟评估上 `LSP_0001` 新业务（`chnl=51 / 0`）承诺已从 `288.9h / 275.7h` 稳健抬升至合理安全区，且全局 ME 成本 `< +1.0h`；
- [ ] 输出《`LSP_0004` 0%/50%/100% 扣减历史真值回放对比表》并锁定最优扣减比例，写入 `artifacts/experiments_log.csv`；
- [ ] 打印 `STAGE_V4_1_PASS` 后暂停汇报。
```

---

### 阶段 2：Stage V4-2（零重训高 ROI 融合与承诺决策联合升级 · 全程本地 CPU 秒级消融）

```markdown
请执行【Stage V4-2：零重训高 ROI 融合与承诺决策联合升级（基于本地 `artifacts/v4_oof/` 的严格单变量受控消融）】。

### 核心执行纪律
- **全程无需占用 Colab GPU**（纯本地 `C:\ProgramData\anaconda3\python.exe` 基于 `artifacts/v4_oof/` 秒级执行）；
- **严格单变量递进**：每一子步（V4-2a → 2b → 2c → 2d）只改变预注册的一个组件；所有参数一律在历史窗拟合冻结后零修改迁移至目标窗；
- **双口径同步验分**：每轮同时输出 ① 开发对照口径（`val_clean -> val_main`）与 ② 严格实时滚动口径（`val_early`、`val_clean`、`val_main` 三个起报点），全部经子进程原样调用 `python tools/score.py`（预测先裁剪物理边界并向上保留四位小数）；
- **双指标晋级门禁**：仅当 `val_main` 官方 `A` 与承诺 `Pinball .97` **同时改善**且三窗无罚分反弹时保留进入下一步，否则立即回滚并完整记入 `artifacts/experiments_log.csv`。

### 逐子步实施方案

#### V4-2a：服务商正则化分层融合权重（`src/v4_blend.py`）
1. 在 `val_clean` 上先求全局各头单纯形融合权重 $w^{\text{global}}_h$（基线对照）；
2. 对每家服务商 $g$ 与各预测头 $h \in \{\text{pred\_mean}, \text{pred\_q50}\dots\text{pred\_q994}\}$，求解 L2 正则化收缩权重：
   $$w^{(g)}_h = \arg\min_{w \in \Delta^{K-1}} \mathcal{L}_{g,h}(P_{g,h} w) + \gamma \frac{\bar n}{n_g} \|w - w^{\text{global}}_h\|_2^2$$
   在 `val_clean` 上按时间子块交叉验证选择单一全局正则强度 $\gamma \in \{0.05, 0.2, 0.5, 1.5, 5.0\}$（不按服务商单独调 $\gamma$ 防过拟合），施加单调网格约束后迁移至 `val_main`；
3. 重点核查：`LSP_0004`、`LSP_0007`、`LSP_0006` 的原始 `pb90/pb97/pb98` 及 `v10_emp` 下的官方 `A` 与承诺 `Pinball .97` 变化。

#### V4-2b：GPD 极值右尾拼接与概率层校验（`src/v4_tail_dist.py`）
1. **概率底座 A（PCHIP + GPD POT 拼接）**：
   - 在 `val_clean` 上按服务商估计超 `P95` 尾部的 GPD 形状参数 $\xi_g$（裁剪在 `[0.0, 0.45]` 防极值发散并向全局 $\xi_{\text{global}}$ 做温和收缩）；
   - 对每条包裹 $i$，在 $q_{50}\dots q_{95}$ 区间用单调 PCHIP 插值；在 $t > \hat q_{95, i}$ 用单票尺度 $\hat\sigma_i = \max\big(2.0, \frac{\xi_g(\hat q_{98,i}-\hat q_{95,i})}{(0.05/0.02)^{\xi_g}-1}\big)$ 拼接 GPD 生存函数 $1-\hat F_i(t)$；
   - 实现闭式/高精度数值积分计算**逐票期望绝对误差** $\widehat{\text{MAE}}_i(T_i) = T_i - \hat\mu_i + 2\int_{T_i}^{\infty}(1-\hat F_i(y))\,dy$。
2. **概率底座 B（锚定经验残差单调概率层对照）**：
   - 以 V3 承诺 $T_{0i}$ 为锚，针对候选动作格点 $\delta \in \{-18,-12,-6,-3,0,+3,+6,+12,+24,+36\}$，按支付日块向前拟合 `P(Y <= T0 + δ)` 与 `P(Y <= T0 + δ + 24)` 的保序概率（Isotonic / 单调逻辑回归）。
3. **概率质量硬诊断**：统计 `T`、`T+24` 落在 `[q50, q994]` 外的比例，并按服务商对比纯 PCHIP、PCHIP+GPD、锚定经验概率层在 `T` 和 `T+24` 两条罚线上的 **Brier Score、ECE 可靠性偏差、临界区间件数**，择优锁定概率层 $\hat F_i(t)$。

#### V4-2c：NEX-CRC 非交换重加权 + Day-Block 方差安全线 + 因果 WIP 超龄率 PID（`src/v4_decision.py`）
按三个独立子开关依次消融，严禁打包混测：
1. **开关 1 · NEX-CRC 非交换重加权（Farinhas ICLR 2024）**：
   - 在校准窗评估各服务商预期准时率与严重超时率时，赋权 $\tilde w_i \propto \rho^{\text{age\_days}(i)} \cdot \text{clip}\big(\frac{\hat P_{\text{target}}(c_i, a_i \mid g_i) + \epsilon}{\hat P_{\text{cal}}(c_i, a_i \mid g_i) + \epsilon}, 0.35, 3.5\big)$（$\rho \in \{1.0, 0.95, 0.90\}$，协变量组合 `(shpp_chnl)` 与 `(shpp_chnl, start_airport_cd)` 单独对照，**0 新增渠道自由参数**）；
   - 核对 `LSP_0007`（含 `CH_0069` 诊断组）在 `val_main` 上的严重超时率与罚分改善。
2. **开关 2 · Day-Block 支付日块经验方差安全线**：
   - 在校准窗内按 `pay_date` 计算各服务商的日间准时率/严重超时率标准差 $\hat\sigma^{\text{day}}_{g,r}, \hat\sigma^{\text{day}}_{g,s}$，替换现行 `calibrate.py` 中的 IID 二项标准误，设置自适应安全线 $s_g^* = \text{clip}(0.03 - k_s \hat\sigma^{\text{day}}_{g,s} / \sqrt{D_{\text{eff}}},\ s_{\min}, s_{\max})$；
   - 重点验证 `LSP_0006`（占 50.3%、日间稳健）释放冗余裕度降低 ME 与 `LSP_0007/0008` 加厚护盾的净收益。
3. **开关 3 · 严格因果 WIP 超龄率 PID Scorecaster（Angelopoulos NeurIPS 2023）**：
   - 仅用截止前数据计算各服务商 `[t_c-10d, t_c-5d)` 仍未签收比例变化量 $\Delta\text{WIP\_Aging}_g(t_c)$ 与前 4 天 `l_linehaul_h` P90 变化量；
   - 仅作为保守单向安全线收紧项（当 $\Delta\text{WIP\_Aging}_g > 0$ 时收紧 $s_g^*$），**仅在 `val_early / val_clean / val_main` 三窗回放均有净收益时才保留**。

#### V4-2d：低自由度风险分桶等边际挽回密度分配（Iso-Density Bucket Allocation）
1. **单服务商基准对照**：先在固定概率层下单独验证「仅对 `LSP_0007` 平移加时」与「仅对 `LSP_0006` 平移减时」的真实边际收益；
2. **分桶等边际分配（4–6 个低自由度风险桶）**：
   - 在每家服务商内，按 `(单票相对尾宽 (q97-q50)/q50, 五家族预测标准差 std_5fam, 渠道风险档)` 基于校准窗分位数划出 `B ∈ {4, 6}` 个严格冻结边界的风险桶（小服务商 `n < 10,000` 自动退化为 `B=1` 防过拟合）；
   - 求解精确凸优化：
     $$\min_{\{\Delta_{g,b}\}} \ \frac{1}{N}\sum_{i=1}^N \widehat{\text{MAE}}_i(T_{0i}+\Delta_{g,b(i)}) + 500\sum_g \left[(r_g^* - \hat r_g^{\text{IW}})_+ + (\hat s_g^{\text{IW}} - s_g^*)_+\right] + \eta\sum_{g,b}(\Delta_{g,b} - \bar\Delta_g)^2$$
   - 对比「离散 10 档格点」与「连续桶级 SLSQP/LP 求解」，验证：高尾宽/高分歧桶自动多加时、轻尾低危桶（尤其 `LSP_0006`）自动减时，输出逐服务商与 `CH_0069` 诊断组明细。

### Stage V4-2 门禁验收标准
- [ ] 完成 V4-2a → V4-2d 全套单变量消融，所有实验自动记入 `artifacts/experiments_log.csv` 并输出汇总表 `artifacts/v4_s2_ablation_summary.json`；
- [ ] 晋级组合满足 `val_main` 官方 `A` 与承诺 `Pinball .97` 同时严格优于 V4-0 基线（目标 `A <= 88.5`），且 `val_early` 滚动压力窗无惩罚恶化；
- [ ] 输出完整保留/回滚决议，打印 `STAGE_V4_2_PASS` 后暂停汇报。
```

---

### 阶段 3：Stage V4-3（底层右删失与异方差模型突破 · Colab L4）

```markdown
请执行【Stage V4-3：底层右删失模型与异方差采样升级（Colab L4 单变量消融）】。

### 触发条件与消融原则
- 在 Stage V4-2 锁定的最优融合与决策层之上，保持其余家族不变，逐项消融以下 3 个底层模型升级，并复跑双指标门禁（原始尾分位 Pinball .97 + 两条罚线 Brier + 融入 V4-2 决策层后的三窗官方 `A` 与承诺 `Pinball .97`）。无净增益的升级自动回滚。

### 具体执行步骤

#### V4-3a：双稳健 KM/IPCW 修复 `xgb_aft` 标定（`src/train_opt_suite.py`）
1. 定位 `train_family_xgb_aft` 中现有的 168h 已签收留出残差乘子标定（当前单族 `pb97=13.12`，且 168h 阈值仍筛掉 `LSP_0004` 10.05% 未签收慢件）；
2. 保留 AFT 主体训练不变，将后处理乘子标定升级为**双稳健右删失残差分布估计**：
   - 对留出验证集中的所有样本（包含截止前已流入尚未签收的右删失样本 `log_res >= log(elapsed) - log(loc)`），按 `(lgs_company_nm, loc_bin)` 分组拟合 **Kaplan-Meier 生存曲线**（样本不足回退至服务商级），直接从 KM 生存函数反解 11 个分位数对应的残差乘子，并对超最大观测删失时间尾部接入服务商 GPD 尾外推；
   - 核对零泄露单测（篡改 `sign_time >= cutoff` 样本输出零差异）；
3. 重训三窗 `xgb_aft` OOF，核验单族 `pb97` 是否从 `13.12` 压降至 `< 6.5`，以及接入 V4-2 融合+决策层后的官方 `A` 净收益。

#### V4-3b：新增第 6 异构族 `hazard`——离散时间生存风险模型（`src/train_hazard.py` + 注册进 `TRAINERS`）
1. **时间分箱设计**：将剩余时效 `y_rem_hours` 切分为 `K = 24` 个非均匀左开右闭区间（前段 24h 粒度，中段 12–24h，右尾加密覆盖 `240h, 264h, 288h, 312h, 336h, 384h, 432h, 480h, 540h, 600h, 720h+`）；
2. **严格零泄露的右删失展开与样本构建**：
   - 已签收包裹（`sign_time < cutoff`）：落在签收桶 $k^*$ 记 `y=1`，在 $1\dots k^*-1$ 桶记 `y=0`；
   - **截止前在途未签收包裹（`issue_time < cutoff <= sign_time`）**：记已观测时长 $c_i = \text{cutoff} - \text{issue\_time}$，在所有满足 $t_k \le c_i$ 的已熬过时间桶记 `y=0`（贡献纯生存似然，严禁为 $t_k > c_i$ 构造标签！）；
   - 同步输出各服务商在抽样边界下的右截尾检查表，确认可识别性；
3. **轻量 GPU 训练与单调生存输出**：
   - 使用 GPU XGBoost/LightGBM（`binary:logistic`，共享特征 + 桶编号与桶时长特征）或轻量化多输出 PyTorch MLP（24 个条件风险 logits + BCE 掩码损失，单次前向直接输出整条风险曲线，L4 上仅需 ~3 分钟！优先推荐 **多输出掩码 BCE TabM/MLP**，无需展开 24 倍行数、显存极省且速度极快！）；
   - 推理时通过累积乘积 $\hat S_i(t_k) = \prod_{j=1}^k (1 - \hat h_{i,j})$ 直接输出**严格单调的生存曲线**，并反解 11 分位数网格供融合层使用，同时保留原始 $\hat S_i(t_k)$ 供 V4-2 决策层做概率底座 C 对照；
4. 验收 `LSP_0004`、`LSP_0007` 的尾分位 Pinball、两条罚线 Brier 与合入融合后的三窗 OOT `A` 净增益。

#### V4-3c：`CatBoost` 分层保底采样 + `TabM-NN` 异方差改进
1. **`CatBoost` 分层保底采样**（修改 `train_family_cat` 的 800k 下采样逻辑）：
   - 改为按 `lgs_company_nm` 分层采样：先 100% 全量保留所有小体量/重尾服务商（`n_g <= 120,000`，确保 `LSP_0004 / LSP_0001 / LSP_0008 / LSP_0005` 零流失！），剩余配额再按比例从 `LSP_0006 / LSP_0002 / LSP_0007 / LSP_0003` 中分层补足至 `800,000`；
   - 验收 `LSP_0004` 在 `val_main` 上的原始 `q90 / q97` 是否显著消除欠拟合（对比原 `262.0 / 294.1`）以及入融合后 OOT `A` 增益。
2. **`TabM-NN` AdaQR / 多 Checkpoint 平均**（Rudenko et al., 2026）：
   - 在 `train_family_nn` 中消融输入相关平滑自适应分位数损失（或对验证集分区域/最后 4 个最优 epoch checkpoint 做预测平均），验证是否改善 `LSP_0004` 重尾（原 `s_g=17.91%`）与全局 OOT `A`。

### Stage V4-3 门禁验收标准
- [ ] 完成 V4-3a / 3b / 3c 逐项单变量消融，所有实验指标完整登记至 `artifacts/experiments_log.csv`；
- [ ] 所有晋级升级均需同步持久化三窗 OOF 至 Google Drive 与本地 `artifacts/v4_oof/`，淘汰无增益项；
- [ ] 输出《V4 最终锁定家族集、融合层与决策层完整配方》，打印 `STAGE_V4_3_PASS` 后暂停汇报。
```

---

### 阶段 4：Stage V4-4（全量 526.7 万生产重训、双端终审、根目录晋升与强制停机止损）

```markdown
请执行【Stage V4-4：V4 全量 526.7 万生产固化、7+1 + 原始 CSV 双端终审、根目录晋升与强制停机止损】。

### 具体执行步骤
1. **锁定隔离生产配置与入口**：
   - 仅组装在 Stage V4-0~V4-3 中全部通过双指标门禁的模块，写入 `configs/exp_v4_prod.yaml`（隔离输出目录 `artifacts/v4_prod`、`submissions/v4_prod`）与远程总入口 `scripts/run_v4_prod_remote.py`；
   - 本地 `py_compile` 全部改动文件并同步至 Colab `shein-f4`（确保 `/content/work_f4/.gitignore` 最新）。
2. **Colab L4 全量 526.7 万重训与推理**：
   - 后台启动 `scripts/remote_bg.py launch v4_prod "python3 -u scripts/run_v4_prod_remote.py"`，使用 `schedule` 定时器监控直至 `rc=0`；
   - 按 `V4-0` 种子归因结论执行锁定种子全量重训（利用 `--skip-existing-fams` 跳过未变动家族的已有缓存，仅重训新增/升级家族）；
   - 按顺序施加：锁定融合层 → 锁定 V4 决策与校准层（基于 `val_main` 重拟合，校验 8 家服务商同窗 0/0 违约）→ V4-1b 实证锁定的 `LSP_0004` 扣减比例（`LSP_0001` 豁免扣减）→ V4-1a `LSP_0001` 冷启动认知不确定性护盾 → 物理裁剪 `(pre_issue_hours + 1.0, 2160.0)` 与向上保留四位小数序列化；
   - 持久化 `artifacts/v4_prod/calibration_params_prod_applied.json`（绑定最终 CSV SHA256）并跑通全部 7+1 提交硬审计（含 Check #5 全 8 家 `<15%`、Check #5b、Check #6 官方 `score.py` 兼容、Check #7 隐私审计、CSV 往返确定性 `atol=1e-9`）。
3. **拉回产物并执行本地独立 raw CSV 终审**：
   - 在远端打包摘要、日志与参数文件为 `v4_prod_summaries.tar.gz`，并将 `pred_f4.csv` 压缩为 `pred_f4.csv.gz` 下载至本地 `artifacts/v4_prod/` 与 `submissions/v4_prod/` 后解压清理；
   - 在本地使用 `C:\ProgramData\anaconda3\python.exe` 运行独立只读验证脚本直接比对 `F4_包裹何时到_资料包/data/test_202609.csv`：
     * 字节 SHA256 与 `artifacts/v4_prod/submission_audit.json["sha256"]` 与 `calibration_params_prod_applied.json["submission_sha256"]` 三方 100% 一致；
     * UTF-8 无 BOM、表头严格为 `pkg_no,pred_hours`、精确 `911,415` 行、0 重复、`pkg_no` 集合与原始测试 CSV 100% 一致；
     * 全部 `pred_hours` 有限、`pred_hours <= pre_issue_hours` 违例数为 `0`、`pred_hours >= 2160.0` 违例数为 `0`；
     * 打印 **`LSP_0001`（拆分 `chnl=226 / 51 / 0`）、`LSP_0007`、`LSP_0006`、`LSP_0004`、`LSP_0008`** 的 V4 vs V3 vs V2 预测分布对比表，确认排雷与提分效果符合预期。
4. **防泄露测试与统一口径 CPU 冒烟复核**：
   - 运行 `python -m tests.test_no_leakage` 与 `tests/test_v4_cold_start.py` 全过；
   - 运行 `bash scripts/run_all.sh --smoke` 确认评委纯 CPU 离线复现链路与统一发布口径零报错。
5. **根目录晋升与文档归档**（仅在步骤 2–4 100% 通过后执行）：
   - 备份现行 `submissions/pred_f4.csv` 至 `submissions/pred_f4_v3_backup.csv`；
   - 晋升 `submissions/v4_prod/pred_f4.csv` 至根目录 `submissions/pred_f4.csv` 并再次校验 SHA256；
   - 同步根 `artifacts/` 审计/参数/摘要文件、合并去重 `artifacts/experiments_log.csv`、同步 `configs/default.yaml`、并把最终 V4 成绩表更新至 `report/f4_followup_plan_20261203.md`。
6. **强制云盘备份与算力止损（严禁遗漏！）**：
   - 同步最终 `artifacts/v4_prod/` 与 `submissions/v4_prod/` 至私有 Google Drive；
   - 导出可审计会话日志：`colab log -s shein-f4 -o artifacts/colab_session_log_v4.md`；
   - 立即停机止损：`colab stop -s shein-f4`；
   - 运行 `colab usage` 核验 **`Active assignments: 0`**、**`Usage rate: 0.00/hr`** 与剩余 CU 余额；
   - 打印 `STAGE_V4_4_PASS` 完整终审总结报告。
```
