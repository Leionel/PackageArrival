"""V3 单元测试：验证 V10_KKT 最优对偶密度引擎、序列化确定性、<UNK> 槽位与回退边界。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

from src.calibrate import (
    V10_QUANTILE_SPECS,
    apply_calibrator,
    fit_calibrator,
    serialize_promises,
)


def _make_synthetic_lognormal_frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    pre = rng.uniform(0.5, 4.0, size=n)
    half = n // 2
    # 异质性双分布组：50% 窄尾 (sigma=0.20) + 50% 弥散厚尾 (sigma=0.60)
    mu_true = np.concatenate([np.full(half, 4.85), np.full(n - half, 4.75)])
    sig_true = np.concatenate([np.full(half, 0.20), np.full(n - half, 0.60)])
    # 给预测分位添加温和估计噪声以模拟真实模型预测
    mu_hat = mu_true + rng.normal(0.0, 0.03, size=n)
    sig_hat = sig_true * rng.uniform(0.95, 1.05, size=n)

    y_rem = np.exp(mu_true + sig_true * rng.normal(size=n))
    y_total = pre + np.maximum(y_rem, 1.0)
    pred_mean = pre + np.exp(mu_hat + 0.5 * sig_hat ** 2)

    data: dict[str, object] = {
        "pkg_no": [f"P_{seed}_{i}" for i in range(n)],
        "lgs_company_nm": ["LSP_TEST"] * n,
        "pre_issue_hours": pre,
        "y_total_hours": y_total,
        "pred_mean": pred_mean,
    }
    for col, tau in V10_QUANTILE_SPECS:
        z = float(norm.ppf(tau))
        data[col] = pre + np.maximum(np.exp(mu_hat + sig_hat * z), 1.0)
    return pl.DataFrame(data)


def test_v10_kkt_beats_v9_on_heteroscedastic_tail() -> None:
    df_fit = _make_synthetic_lognormal_frame(12_000, seed=101)
    df_eval = _make_synthetic_lognormal_frame(12_000, seed=202)
    metric_cfg = {
        "ontime_target": 0.90,
        "severe_hours": 24.0,
        "severe_limit": 0.03,
        "penalty_weight_per_pct": 5.0,
    }
    cal_cfg = {
        "z_score": 2.5,
        "min_carrier_samples_for_envelope": 2000,
        "max_target_ontime": 0.945,
        "min_target_severe": 0.012,
        "min_ontime_margin": 0.012,
        "min_severe_margin": 0.008,
        "min_rem_hours": 1.0,
        "max_pred_hours": 2160.0,
    }
    test_counts = {"LSP_TEST": 12_000}

    cal_v9 = fit_calibrator(df_fit, test_counts, metric_cfg, cal_cfg, method="v9")
    cal_v10 = fit_calibrator(df_fit, test_counts, metric_cfg, cal_cfg, method="v10_kkt")
    assert cal_v10["carriers"]["LSP_TEST"]["mode"] == "v10_kkt"

    # JSON 往返反序列化确定性检验
    cal_v10_rt = json.loads(json.dumps(cal_v10))
    t_v10_a = serialize_promises(apply_calibrator(df_eval, cal_v10), 2160.0)
    t_v10_b = serialize_promises(apply_calibrator(df_eval, cal_v10_rt), 2160.0)
    assert float(np.max(np.abs(t_v10_a - t_v10_b))) == 0.0

    t_v9 = serialize_promises(apply_calibrator(df_eval, cal_v9), 2160.0)
    y_eval = df_eval["y_total_hours"].to_numpy()
    pre_eval = df_eval["pre_issue_hours"].to_numpy()

    assert np.all(t_v10_a >= pre_eval + 1.0 - 1e-6)
    assert np.all(t_v10_a < 2160.0)

    r_v10 = float(np.mean(y_eval <= t_v10_a))
    s_v10 = float(np.mean((y_eval - t_v10_a) > 24.0))
    me_v9 = float(np.mean(t_v9 - y_eval))
    me_v10 = float(np.mean(t_v10_a - y_eval))

    print(
        f"[SYNTHETIC HELD-OUT] V9 ME={me_v9:.2f}h | V10_KKT ME={me_v10:.2f}h "
        f"(gain={me_v9 - me_v10:+.2f}h, r={r_v10:.4f}, s={s_v10:.4f})"
    )
    assert r_v10 >= 0.90, f"V10_KKT 准时率未达标: {r_v10:.4f}"
    assert s_v10 <= 0.03, f"V10_KKT 严重超时率越线: {s_v10:.4f}"
    assert me_v10 <= me_v9, f"两模态下 V10_KKT 不应劣于 V9: {me_v9 - me_v10:.2f}h"


def test_v10_kkt_large_gain_on_mixed_tail_regimes() -> None:
    """连续异方差+极端厚尾冲击场景（模拟真实服务商多模态分散度差异），验证 KKT 非线性弃尾显著优于线性 V9。"""
    def _make_continuous_hetero(n: int, seed: int) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        pre = rng.uniform(0.5, 4.0, size=n)
        # 连续异方差：80% 窄尾 (sigma ~ U(0.14, 0.30)) + 20% 极弥散长尾 (sigma ~ U(0.65, 0.90))
        is_heavy = rng.random(n) < 0.20
        sig_true = np.where(is_heavy, rng.uniform(0.65, 0.90, size=n), rng.uniform(0.14, 0.30, size=n))
        mu_true = np.where(is_heavy, 4.90, 4.75)
        y_rem = np.exp(mu_true + sig_true * rng.normal(size=n))
        y_total = pre + np.maximum(y_rem, 1.0)

        data: dict[str, object] = {
            "pkg_no": [f"M_{seed}_{i}" for i in range(n)],
            "lgs_company_nm": ["LSP_HETERO"] * n,
            "pre_issue_hours": pre,
            "y_total_hours": y_total,
            "pred_mean": pre + np.exp(mu_true + 0.5 * sig_true ** 2),
        }
        for col, tau in V10_QUANTILE_SPECS:
            z = float(norm.ppf(tau))
            data[col] = pre + np.maximum(np.exp(mu_true + sig_true * z), 1.0)
        return pl.DataFrame(data)

    df_fit = _make_continuous_hetero(12_000, seed=401)
    df_eval = _make_continuous_hetero(12_000, seed=502)
    mc = {"ontime_target": 0.90, "severe_hours": 24.0, "severe_limit": 0.03, "penalty_weight_per_pct": 5.0}
    cc = {
        "z_score": 2.5, "min_carrier_samples_for_envelope": 2000,
        "max_target_ontime": 0.945, "min_target_severe": 0.012,
        "min_ontime_margin": 0.012, "min_severe_margin": 0.008,
        "min_rem_hours": 1.0, "max_pred_hours": 2160.0,
    }
    cal9 = fit_calibrator(df_fit, {"LSP_HETERO": 12_000}, mc, cc, method="v9")
    cal10 = fit_calibrator(df_fit, {"LSP_HETERO": 12_000}, mc, cc, method="v10_kkt")
    assert cal10["carriers"]["LSP_HETERO"]["mode"] == "v10_kkt"
    t9 = serialize_promises(apply_calibrator(df_eval, cal9), 2160.0)
    t10 = serialize_promises(apply_calibrator(df_eval, cal10), 2160.0)
    y_ev = df_eval["y_total_hours"].to_numpy()
    me9, me10 = float(np.mean(t9 - y_ev)), float(np.mean(t10 - y_ev))
    r10, s10 = float(np.mean(y_ev <= t10)), float(np.mean((y_ev - t10) > 24.0))
    print(f"[CONTINUOUS HETERO HELD-OUT] V9 ME={me9:.2f}h | V10_KKT ME={me10:.2f}h (gain={me9 - me10:+.2f}h, r={r10:.4f}, s={s10:.4f})")
    assert r10 >= 0.90 and s10 <= 0.03
    assert me10 < me9 - 0.5, f"连续异方差下 V10_KKT 应持续优于 V9 >=0.5h，实际 {me9 - me10:.2f}h"


def test_v10_kkt_fallback_without_dense_grid() -> None:
    df_fit = _make_synthetic_lognormal_frame(3_000, seed=303).select([
        "pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours",
        "pred_mean", "pred_q90", "pred_q97",
    ])
    metric_cfg = {"ontime_target": 0.90, "severe_hours": 24.0, "severe_limit": 0.03, "penalty_weight_per_pct": 5.0}
    cal_cfg = {
        "z_score": 2.5, "min_carrier_samples_for_envelope": 500,
        "max_target_ontime": 0.945, "min_target_severe": 0.012,
        "min_ontime_margin": 0.015, "min_severe_margin": 0.010,
        "min_rem_hours": 1.0, "max_pred_hours": 2160.0,
    }
    cal = fit_calibrator(df_fit, {"LSP_TEST": 3_000}, metric_cfg, cal_cfg, method="v10_kkt")
    assert cal["carriers"]["LSP_TEST"]["mode"] in ("v9_lagrange", "v6_shift")
    pred = serialize_promises(apply_calibrator(df_fit, cal), 2160.0)
    assert pred.shape == (3_000,) and np.all(np.isfinite(pred))


def test_category_maps_unk_slot_zero() -> None:
    cm_path = Path("artifacts/category_maps.json")
    if not cm_path.is_file():
        print("[SKIP] artifacts/category_maps.json 不存在，跳过词表校验")
        return
    maps = json.loads(cm_path.read_text(encoding="utf-8")).get("maps", {})
    for col, mp in maps.items():
        zero_keys = [k for k, v in mp.items() if int(v) == 0]
        assert zero_keys == ["<UNK>"], f"{col} 的 ID 0 未专属于 <UNK>: {zero_keys}"
    print(f"[CATEGORY CHECK] {len(maps)} 个基础类别表 0 槽位均严格专属于 <UNK>")


def main() -> None:
    test_category_maps_unk_slot_zero()
    test_v10_kkt_fallback_without_dense_grid()
    test_v10_kkt_beats_v9_on_heteroscedastic_tail()
    test_v10_kkt_large_gain_on_mixed_tail_regimes()
    print("ALL_V10_KKT_UNIT_TESTS_PASSED")


if __name__ == "__main__":
    main()
