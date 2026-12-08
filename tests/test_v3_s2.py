"""Stage V3-2 单元测试与防泄漏断言（tests/test_v3_s2.py）。

覆盖四项核心校验：
  1. test_live_state_future_tampering_zero_impact: 对 sign_time >= cutoff_dt 的篡改对 live_state.py 6 列特征影响 == 0.0，且全 <UNK>(0) 有限；
  2. test_aft_bounds_future_tampering_zero_impact: 对 sign_time >= cutoff_dt 的篡改对 build_aft_bounds() 边界影响 == 0.0；
  3. test_plr_tabm_v3_shapes_and_monotonicity: PLRResNetV3 (TabM k=8, 12 heads) 前向/反向/保序零交叉校验；
  4. test_v10_emp_calibrator: V10_emp 与 V10_emp_ch 在合成重尾与多渠道数据集上的可行性及不劣于 V9 校验。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.calibrate import apply_calibrator, fit_calibrator
from src.live_state import LIVE_STATE_CORE6_COLS, compute_live_state_from_frames, extract_stationary_stage_ratios
from src.train_opt_suite import (
    PLRResNetV3,
    QUANTILE_GRID_V3,
    _nn_loss_v3,
    build_aft_bounds,
    enforce_monotonic_grid,
)


def _make_synthetic_core(n: int = 40_000, seed: int = 2026) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 8, 1, 0, 0, 0)
    pay_sec = rng.integers(0, 48 * 86400, size=n)
    pay_ts = [base_dt + timedelta(seconds=int(s)) for s in pay_sec]
    issue_ts = [p + timedelta(hours=float(rng.uniform(1.0, 24.0))) for p in pay_ts]
    dur_h = rng.lognormal(mean=4.9, sigma=0.55, size=n)
    sign_ts = [
        (iss + timedelta(hours=float(d))) if i % 20 != 0 else None
        for i, (iss, d) in enumerate(zip(issue_ts, dur_h))
    ]
    return pl.DataFrame(
        {
            "pkg_no": [f"P{i:07d}" for i in range(n)],
            "pay_time": pay_ts,
            "issue_time": issue_ts,
            "sign_time": sign_ts,
            "lgs_company_nm": rng.integers(1, 9, size=n, dtype=np.int32),
            "shpp_chnl": rng.integers(1, 15, size=n, dtype=np.int32),
            "y_total_hours": dur_h.astype(np.float32),
            "y_rem_hours": dur_h.astype(np.float32),
        }
    ).with_columns(
        pl.col("pay_time").cast(pl.Datetime("ms")),
        pl.col("issue_time").cast(pl.Datetime("ms")),
        pl.col("sign_time").cast(pl.Datetime("ms")),
    )


def test_live_state_future_tampering_zero_impact() -> None:
    print("[V3-S2 TEST 1] live_state.py 未来数据篡改零影响 + 全<UNK>压力断言...")
    core_pq = Path("artifacts/train_core.parquet")
    if core_pq.exists():
        cols = ["pkg_no", "pay_time", "issue_time", "sign_time", "lgs_company_nm", "shpp_chnl", "y_total_hours", "y_rem_hours"]
        core = pl.scan_parquet(core_pq).select(cols).collect()
        df_tr = core.sample(n=min(100_000, core.height), seed=2026)
        cutoff_dt = datetime(2026, 9, 3, 0, 0, 0)
        split_end_dt = datetime(2026, 9, 11, 23, 59, 59)
    else:
        df_tr = _make_synthetic_core(40_000, seed=2026)
        cutoff_dt = datetime(2026, 9, 3, 0, 0, 0)
        split_end_dt = datetime(2026, 9, 11, 23, 59, 59)

    df_targets = df_tr.filter(pl.col("pay_time") <= split_end_dt).select(["pkg_no", "issue_time", "lgs_company_nm", "shpp_chnl"])
    # 额外加入 256 条全 <UNK>(0) 边界目标行
    unk_targets = df_targets.head(256).with_columns(
        pl.Series("pkg_no", [f"UNK_{i:04d}" for i in range(256)]),
        pl.lit(0, dtype=pl.Int32).alias("lgs_company_nm"),
        pl.lit(0, dtype=pl.Int32).alias("shpp_chnl"),
    )
    all_tg = pl.concat([df_targets, unk_targets], how="vertical")

    # 篡改1：将 sign_time >= cutoff_dt 设为 2099-01-01 且污染标签
    df_tamp_far = df_tr.with_columns(
        pl.when(pl.col("sign_time") >= cutoff_dt)
        .then(pl.lit(datetime(2099, 1, 1, 0, 0, 0)).cast(pl.Datetime("ms")))
        .otherwise(pl.col("sign_time"))
        .alias("sign_time"),
        pl.when(pl.col("sign_time") >= cutoff_dt)
        .then(99999.0)
        .otherwise(pl.col("y_total_hours"))
        .cast(pl.Float32)
        .alias("y_total_hours"),
        pl.when(pl.col("sign_time") >= cutoff_dt)
        .then(99999.0)
        .otherwise(pl.col("y_rem_hours"))
        .cast(pl.Float32)
        .alias("y_rem_hours"),
    )
    # 篡改2：将 sign_time >= cutoff_dt 设为 null
    df_tamp_null = df_tr.with_columns(
        pl.when(pl.col("sign_time") >= cutoff_dt)
        .then(None)
        .otherwise(pl.col("sign_time"))
        .cast(pl.Datetime("ms"))
        .alias("sign_time")
    )

    out_orig, cols = compute_live_state_from_frames(df_tr, all_tg, cutoff_dt, split_end_dt)
    out_far, _ = compute_live_state_from_frames(df_tamp_far, all_tg, cutoff_dt, split_end_dt)
    out_null, _ = compute_live_state_from_frames(df_tamp_null, all_tg, cutoff_dt, split_end_dt)

    assert cols == LIVE_STATE_CORE6_COLS
    for c in cols:
        a0 = out_orig[c].to_numpy()
        a1 = out_far[c].to_numpy()
        a2 = out_null[c].to_numpy()
        assert np.all(np.isfinite(a0)), f"{c} 含非有限值（含全 <UNK> 行）"
        d1 = float(np.max(np.abs(a0 - a1)))
        d2 = float(np.max(np.abs(a0 - a2)))
        assert d1 == 0.0, f"{c} 对 sign_time>=cutoff 极端延后篡改泄漏: max_diff={d1}"
        assert d2 == 0.0, f"{c} 对 sign_time>=cutoff 置空篡改泄漏: max_diff={d2}"

    # 校验 extract_stationary_stage_ratios 在空/缺列下也不崩溃且有限
    st_df, st_cols = extract_stationary_stage_ratios(all_tg.select("pkg_no"))
    assert len(st_cols) == 12
    for c in st_cols:
        assert np.all(np.isfinite(st_df[c].to_numpy())), f"{c} 缺列回退含非有限值"
    print(f"[V3-S2 TEST 1 PASSED] {len(cols)} 个 live_state 核心列 + {len(st_cols)} 个阶段比率列 100% 零泄漏与有限。")


def test_aft_bounds_future_tampering_zero_impact() -> None:
    print("[V3-S2 TEST 2] build_aft_bounds() 未来数据篡改零影响断言...")
    cutoff_dt = datetime(2026, 9, 3, 0, 0, 0)
    df_pre = _make_synthetic_core(20_000, seed=7).filter(
        (pl.col("pay_time") < cutoff_dt) & (pl.col("issue_time") < cutoff_dt)
    )
    df_pre_tamp = df_pre.with_columns(
        pl.when(pl.col("sign_time").is_not_null() & (pl.col("sign_time") >= cutoff_dt))
        .then(pl.lit(datetime(2099, 1, 1)).cast(pl.Datetime("ms")))
        .otherwise(pl.col("sign_time"))
        .alias("sign_time"),
        pl.when(pl.col("sign_time").is_null() | (pl.col("sign_time") >= cutoff_dt))
        .then(99999.0)
        .otherwise(pl.col("y_rem_hours"))
        .cast(pl.Float32)
        .alias("y_rem_hours"),
    )

    lo1, hi1, obs1, el1 = build_aft_bounds(df_pre, cutoff_dt)
    lo2, hi2, obs2, el2 = build_aft_bounds(df_pre_tamp, cutoff_dt)

    assert np.array_equal(obs1, obs2), "is_obs 因未来篡改改变"
    assert float(np.max(np.abs(lo1 - lo2))) == 0.0, "y_lower 存在未来泄漏"
    assert np.array_equal(np.isinf(hi1), np.isinf(hi2)), "右截尾 inf 掩码不一致"
    fin = np.isfinite(hi1)
    if np.any(fin):
        assert float(np.max(np.abs(hi1[fin] - hi2[fin]))) == 0.0, "已签收 y_upper 存在未来泄漏"
    assert np.all(lo1 <= hi1) and np.all(lo1 >= 0.5)
    assert float(np.max(np.abs(el1 - el2))) == 0.0
    print(f"[V3-S2 TEST 2 PASSED] {len(lo1):,} 条 AFT 边界（含 {int((~obs1).sum()):,} 条右截尾）逐元素 max_diff == 0.0。")


def test_plr_tabm_v3_shapes_and_monotonicity() -> None:
    print("[V3-S2 TEST 3] PLRResNetV3 (TabM k=8, 12 heads) 形状、梯度与绝对保序断言...")
    torch.manual_seed(2026)
    B = 64
    model = PLRResNetV3(n_num=24, cat_cards=[10, 20, 8], n_quantiles=11, k_ens=8, hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    xn = torch.randn(B, 24)
    xc = torch.stack([
        torch.randint(0, 10, (B,)),
        torch.randint(0, 20, (B,)),
        torch.randint(0, 8, (B,)),
    ], dim=1)
    y = torch.randn(B) * 20.0 + 10.0
    w = torch.rand(B) + 0.5

    for _ in range(2):
        opt.zero_grad()
        out = model(xn, xc)
        assert out.shape == (B, 8, 12), f"意外输出维度: {out.shape}"
        loss = _nn_loss_v3(out, y, w, taus=QUANTILE_GRID_V3, asym_penalty=0.0)
        assert torch.isfinite(loss), "loss 非有限"
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.all(torch.isfinite(p.grad)), f"参数 {name} 梯度非有限"
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(xn, xc).mean(dim=1).numpy().astype(np.float64) + 120.0
    pre = np.full(B, 10.0, dtype=np.float64)
    mu, q_mat, cross = enforce_monotonic_grid(pre + pred[:, 0], pre[:, None] + pred[:, 1:], QUANTILE_GRID_V3, pre + 1.0)
    assert cross == 0.0, f"PLRResNetV3 保序头意外发生分位数交叉: cross={cross}"
    assert np.all(np.diff(q_mat, axis=1) >= 0.0) and np.all(mu >= pre + 1.0)
    print("[V3-S2 TEST 3 PASSED] PLRResNetV3 (64, 8, 12) 梯度有限且保序交叉率 == 0.00%。")


def test_v10_emp_calibrator() -> None:
    print("[V3-S2 TEST 4] V10_emp / V10_emp_ch 经验重尾校准器可行性与保护门禁校验...")
    rng = np.random.default_rng(123)
    n = 12_000
    lgs = np.where(np.arange(n) < 7000, "LSP_A", "LSP_B")
    chnl = np.where((np.arange(n) % 4) == 0, "CH_HEAVY", "CH_STD")
    pre = rng.uniform(5.0, 20.0, size=n)

    # 模拟树模型预测与右尾：真实尾部对大 d97 呈现亚线性凹幂特征 + CH_HEAVY 偏慢
    mu = pre + rng.uniform(80.0, 150.0, size=n)
    spread = rng.uniform(30.0, 80.0, size=n)
    q90 = mu + spread
    d97_raw = rng.exponential(scale=85.0, size=n)
    q95 = q90 + 0.55 * d97_raw
    q97 = q90 + d97_raw
    q98 = q97 + rng.uniform(15.0, 50.0, size=n)

    # 构造带真实凹幂尾部的数据（极高 d97_raw 并不会按线性比例爆炸，而是按 ~d97^0.75 + 噪声）
    noise = rng.normal(0.0, 25.0, size=n)
    ch_bias = np.where(chnl == "CH_HEAVY", 18.0, -4.0)
    y = q90 + 0.9 * np.power(np.maximum(d97_raw, 1.0), 0.72) + ch_bias + noise
    y = np.maximum(y, pre + 2.0)

    df = pl.DataFrame(
        {
            "pkg_no": [f"T{i:06d}" for i in range(n)],
            "lgs_company_nm": lgs,
            "shpp_chnl": chnl,
            "pre_issue_hours": pre,
            "pred_mean": mu,
            "pred_q90": q90,
            "pred_q95": q95,
            "pred_q97": q97,
            "pred_q98": q98,
            "y_total_hours": y,
        }
    )
    metric_cfg = {"ontime_target": 0.90, "severe_hours": 24.0, "severe_limit": 0.03}
    cal_cfg = {
        "z_score": 1.64,
        "min_ontime_margin": 0.012,
        "min_severe_margin": 0.008,
        "min_rem_hours": 1.0,
        "min_carrier_samples_for_envelope": 2000,
        "max_target_ontime": 0.945,
        "min_target_severe": 0.012,
        "max_pred_hours": 2160.0,
    }
    test_counts = {"LSP_A": 7000, "LSP_B": 5000}

    p_v9 = fit_calibrator(df, test_counts, metric_cfg, cal_cfg, method="v9")
    p_v10 = fit_calibrator(df, test_counts, metric_cfg, cal_cfg, method="v10_emp")
    p_v10c = fit_calibrator(df, test_counts, metric_cfg, cal_cfg, method="v10_emp_ch")

    T_v9 = apply_calibrator(df, p_v9)
    T_v10 = apply_calibrator(df, p_v10)
    T_v10c = apply_calibrator(df, p_v10c)

    assert np.all(np.isfinite(T_v10)) and np.all(np.isfinite(T_v10c))
    assert T_v10.mean() <= T_v9.mean() + 1e-6, f"V10_emp 均值意外高于 V9: {T_v10.mean():.4f} vs {T_v9.mean():.4f}"
    assert T_v10c.mean() <= T_v9.mean() + 1e-6, f"V10_emp_ch 均值意外高于 V9: {T_v10c.mean():.4f} vs {T_v9.mean():.4f}"

    for g in ("LSP_A", "LSP_B"):
        mk = lgs == g
        tgt = p_v10["carriers"][g]["target"]
        assert float(np.mean(y[mk] <= T_v10[mk])) >= tgt["r_star"] - 1e-4
        assert float(np.mean((y[mk] - T_v10[mk]) > 24.0)) <= tgt["s_star"] + 1e-4
    print(
        f"[V3-S2 TEST 4 PASSED] mean(V9)={T_v9.mean():.2f}h | mean(V10_emp)={T_v10.mean():.2f}h | "
        f"mean(V10_emp_ch)={T_v10c.mean():.2f}h"
    )


def main() -> None:
    test_live_state_future_tampering_zero_impact()
    test_aft_bounds_future_tampering_zero_impact()
    test_plr_tabm_v3_shapes_and_monotonicity()
    test_v10_emp_calibrator()
    print("ALL_V3_S2_TESTS_PASSED")


if __name__ == "__main__":
    main()
