"""Phase 2 强制防泄漏单元测试（tests/test_no_leakage.py）。

三项不可逾越硬断言：
  1. 未来数据篡改零影响断言：
     - 将切分点 t_c 之后（sign_time >= t_c 的标签 y_total_hours / y_rem_hours，以及任何 event_end_time >= t_c
       的阶段时间戳与耗时）全部篡改为极端随机值，重跑四阶段快照与特征构建，断言训练+验证特征矩阵逐元素
       最大绝对误差 == 0.0 且空值位置 100% 一致；
  2. 禁用特征红线断言：
     - 确认入模特征清单中绝对不含任何第 24~67 列原始时间戳/标签、`pkg_no`、原始 `shpp_post_no` 及自动剔除常数列；
  3. 全 `<UNK>` 编码压力测试：
     - 将一批验证样本的全部类别列置为 `0 (<UNK>)`，重跑特征关联与五级回退，断言无任何崩溃且输出维度完整有限。
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from src.calibrate import _fit_v6_group, _fit_v7_group, apply_calibrator, serialize_promises
from src.features import FORBIDDEN_FEATURE_NAMES, build_features_for_split
from src.spatial_oof import SPATIAL_STAGE_VALUES, attach_forward_spatial_profiles, compute_causal_pkg_features
from src.stage_agg import STAGE_VISIBLE_COLS, build_all_stage_snapshots_for_cutoff, build_rolling_daily_snapshot
from src.sync_checkpoint import load_config, resolve_runtime_paths


def _assert_df_exact_equal(df1: pl.DataFrame, df2: pl.DataFrame, feature_cols: list[str]) -> None:
    assert df1.height == df2.height, f"行数不一致: {df1.height} vs {df2.height}"
    for col in feature_cols:
        s1 = df1[col].to_numpy()
        s2 = df2[col].to_numpy()
        if np.issubdtype(s1.dtype, np.floating):
            nan1 = np.isnan(s1)
            nan2 = np.isnan(s2)
            assert np.array_equal(nan1, nan2), f"特征 {col} 缺失位置因未来篡改发生变化！"
            valid = ~nan1
            if valid.any():
                max_diff = float(np.max(np.abs(s1[valid] - s2[valid])))
                assert max_diff == 0.0, f"特征 {col} 存在未来泄漏！最大绝对误差 = {max_diff}"
        else:
            assert np.array_equal(s1, s2), f"离散特征 {col} 因未来篡改发生变化！"


def test_1_future_tampering_zero_impact(config: str = "configs/default.yaml") -> None:
    print("[TEST 1] 运行未来数据篡改零影响断言...")
    cfg = load_config(config)
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]

    cat_meta = json.loads((artifacts_dir / "category_maps.json").read_text(encoding="utf-8"))
    base_cat_cols = cat_meta["cat_cols"]
    base_card = cat_meta["cardinality"]

    # 抽样取固定子集（覆盖 08-01~09-11 共 25 万行）进行高速全流程端到端重跑对比
    core = pl.read_parquet(artifacts_dir / "train_core.parquet")
    df_tr_full = core.sample(n=min(250_000, core.height), seed=2026)
    pkg_set = df_tr_full.select("pkg_no")
    df_stage_full = pl.read_parquet(artifacts_dir / "stage_events_clean.parquet").join(
        pkg_set, on="pkg_no", how="inner"
    )

    split = cfg["splits"]["val_clean"]
    cutoff_dt, v_start, v_end = (datetime.fromisoformat(split[key]) for key in ("cutoff", "val_start", "val_end"))

    df_val = df_tr_full.filter((pl.col("pay_time") >= v_start) & (pl.col("pay_time") <= v_end))
    inflow_cols = ["stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "issue_time", "weight", "pay_time"]
    df_inflow = df_tr_full.filter(pl.col("pay_time") <= v_end).select(inflow_cols)

    # 构造未来被恶意篡改的副本：
    # - 任何 sign_time >= cutoff_dt 的标签与尾程耗时全部改成极端垃圾值 99999.0
    # - 任何阶段完成时刻 >= cutoff_dt 的阶段耗时全部改成极端垃圾值 88888.0
    # - 验证集窗口内的所有标签与阶段数据也全被污染
    df_tr_tampered = df_tr_full.with_columns(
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
    df_stage_tampered = df_stage_full.with_columns(
        pl.when(pl.col("goods_send_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("w_send_h")).cast(pl.Float32).alias("w_send_h"),
        pl.when(pl.col("goods_send_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("w_pack_h")).cast(pl.Float32).alias("w_pack_h"),
        pl.when(pl.col("takeoff_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("l_linehaul_h")).cast(pl.Float32).alias("l_linehaul_h"),
        pl.when(pl.col("takeoff_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("l_delay_h")).cast(pl.Float32).alias("l_delay_h"),
        pl.when(pl.col("customs_clear_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("c_clear_h")).cast(pl.Float32).alias("c_clear_h"),
        pl.when(pl.col("customs_clear_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("c_release_h")).cast(pl.Float32).alias("c_release_h"),
        pl.when(pl.col("sign_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("m_delivery_h")).cast(pl.Float32).alias("m_delivery_h"),
        pl.when(pl.col("sign_time") >= cutoff_dt).then(88888.0).otherwise(pl.col("m_outsend_h")).cast(pl.Float32).alias("m_outsend_h"),
    )

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        snap_orig_paths = build_all_stage_snapshots_for_cutoff(df_stage_full, cutoff_dt, tmp_path / "orig", "t1")
        snap_tamp_paths = build_all_stage_snapshots_for_cutoff(df_stage_tampered, cutoff_dt, tmp_path / "tamp", "t1")
        snap_orig = {k: pl.read_parquet(v) for k, v in snap_orig_paths.items()}
        snap_tamp = {k: pl.read_parquet(v) for k, v in snap_tamp_paths.items()}

        tr1, val1, man1 = build_features_for_split(
            "test_orig", df_tr_full, df_val, df_inflow, df_stage_full, snap_orig, None, cutoff_dt, base_cat_cols, base_card
        )
        tr2, val2, _ = build_features_for_split(
            "test_tamp", df_tr_tampered, df_val, df_inflow, df_stage_tampered, snap_tamp, None, cutoff_dt, base_cat_cols, base_card
        )

    feat_cols = man1["num_cols"] + man1["cat_cols"]
    _assert_df_exact_equal(tr1, tr2, feat_cols)
    _assert_df_exact_equal(val1, val2, feat_cols)
    print(f"[TEST 1 PASSED] 未来篡改零影响断言通过！校验 {len(feat_cols)} 个特征，逐元素最大误差 == 0.0")


def test_2_forbidden_columns_redline(config: str = "configs/default.yaml") -> None:
    print("[TEST 2] 运行禁用特征红线断言...")
    cfg = load_config(config)
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]

    man = json.loads((artifacts_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    data_prof = json.loads((artifacts_dir / "data_profile.json").read_text(encoding="utf-8"))
    const_cols = set(data_prof.get("auto_dropped_constant_cols", []))

    used = set(man["num_cols"]) | set(man["cat_cols"])
    leaked_forbidden = (used & FORBIDDEN_FEATURE_NAMES) - {"pre_issue_hours"}
    leaked_const = used & const_cols
    assert not leaked_forbidden, f"存在禁用红线特征: {leaked_forbidden}"
    assert not leaked_const, f"存在未剔除的单取值常数列: {leaked_const}"
    print(f"[TEST 2 PASSED] 禁用红线断言通过！共 {len(used)} 个入模特征，0 违规列、0 常数列")


def test_3_all_unk_stress_test(config: str = "configs/default.yaml") -> None:
    print("[TEST 3] 运行全 <UNK>(0) 编码压力测试...")
    cfg = load_config(config)
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]

    cat_meta = json.loads((artifacts_dir / "category_maps.json").read_text(encoding="utf-8"))
    base_cat_cols = cat_meta["cat_cols"]
    base_card = cat_meta["cardinality"]
    stage_man = json.loads((artifacts_dir / "hist_stage_stats_manifest.json").read_text(encoding="utf-8"))
    stage_snaps = {k: pl.read_parquet(v) for k, v in stage_man["val_main"].items()}

    core = pl.read_parquet(artifacts_dir / "train_core.parquet")
    df_tr = core.sample(n=min(50_000, core.height), seed=2026)
    df_stage = pl.read_parquet(artifacts_dir / "stage_events_clean.parquet").join(
        df_tr.select("pkg_no"), on="pkg_no", how="inner"
    )
    # 构造 512 行所有类别与邮编全部为 0 (<UNK>) 的极端压力测试批次
    df_unk = pl.read_parquet(artifacts_dir / "test_core.parquet").head(512).with_columns(
        [pl.lit(0, dtype=pl.Int32).alias(c) for c in base_cat_cols]
        + [pl.lit(0, dtype=pl.Int32).alias("shpp_post_no")]
    )
    inflow_cols = ["stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "issue_time", "weight", "pay_time"]
    df_inflow = pl.concat([df_tr.select(inflow_cols), df_unk.select(inflow_cols)], how="vertical")
    cutoff_dt = datetime.fromisoformat(cfg["splits"]["val_main"]["cutoff"])

    _, df_unk_feat, man = build_features_for_split(
        "test_unk", df_tr, df_unk, df_inflow, df_stage, stage_snaps, None, cutoff_dt, base_cat_cols, base_card
    )
    assert df_unk_feat.height == df_unk.height, f"UNK 批次输出行数异常: {df_unk_feat.height}"
    for c in man["cat_cols"]:
        assert int(df_unk_feat[c].null_count()) == 0, f"UNK 压力测试下类别列 {c} 出现 Null"
        assert int(df_unk_feat[c].max()) == 0, f"全 UNK 输入下类别列 {c} 应全部映射为 0"
    # 确保确定性特征无 NaN/inf
    for c in ["pre_issue_hours", "log1p_pre_issue_hours", "weight", "log1p_weight", "issue_hour"]:
        arr = df_unk_feat[c].to_numpy()
        assert np.isfinite(arr).all(), f"全 UNK 批次确定性特征 {c} 出现非有限值"
    print(f"[TEST 3 PASSED] 全 <UNK> 编码覆盖 {df_unk_feat.height} 条样本")


def test_4_split_completeness_and_causal_bounds(config: str = "configs/default.yaml") -> None:
    print("[TEST 4] 运行时间切分边界与 full_test 全量慢件保留断言...")
    cfg = load_config(config)
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]

    cat_meta = json.loads((artifacts_dir / "category_maps.json").read_text(encoding="utf-8"))
    base_cat_cols = cat_meta["cat_cols"]
    base_card = cat_meta["cardinality"]
    stage_man = json.loads((artifacts_dir / "hist_stage_stats_manifest.json").read_text(encoding="utf-8"))
    stage_snaps = {k: pl.read_parquet(v) for k, v in stage_man["val_main"].items()}

    core = pl.read_parquet(artifacts_dir / "train_core.parquet")
    previous_end = None
    for name in ("val_early", "val_clean", "val_main"):
        if "val_early" not in cfg["splits"]:
            break
        spec = cfg["splits"][name]
        start = datetime.fromisoformat(spec["val_start"])
        end = datetime.fromisoformat(spec["val_end"])
        cutoff = datetime.fromisoformat(spec["cutoff"])
        assert cutoff <= start <= end and (previous_end is None or previous_end < start)
        previous_end = end
        expected = core.filter(pl.col("pay_time").is_between(start, end)).select("pkg_no")
        truth = pl.read_csv(artifacts_dir / f"{name}_truth.csv", schema_overrides={"pkg_no": pl.Utf8})
        assert truth.height == expected.height and truth["pkg_no"].n_unique() == truth.height
        assert truth.select("pkg_no").join(expected, on="pkg_no", how="anti").is_empty()
        train = pl.read_parquet(artifacts_dir / f"split_ipcw_{name}.parquet", columns=["pkg_no"])
        eligible = core.filter((pl.col("pay_time") < cutoff) & (pl.col("sign_time") < cutoff)).select("pkg_no")
        assert train.height == eligible.height and train["pkg_no"].n_unique() == train.height
        assert train.join(eligible, on="pkg_no", how="anti").is_empty()
    df_tr_sub = core.sample(n=min(80_000, core.height), seed=7)
    cutoff_val = datetime.fromisoformat(cfg["splits"]["val_main"]["cutoff"])
    cutoff_full = datetime.fromisoformat(cfg["splits"]["full_train_cutoff"])

    n_expected_val = int(df_tr_sub.filter((pl.col("pay_time") < cutoff_val) & (pl.col("sign_time") < cutoff_val)).height)
    n_expected_full = int(df_tr_sub.filter(pl.col("pay_time") < cutoff_full).height)

    df_stage = pl.read_parquet(artifacts_dir / "stage_events_clean.parquet").join(
        df_tr_sub.select("pkg_no"), on="pkg_no", how="inner"
    )
    inflow_cols = ["stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "issue_time", "weight", "pay_time"]
    df_inflow = df_tr_sub.select(inflow_cols)
    df_tg = df_tr_sub.filter(pl.col("pay_time") >= cutoff_val).head(200)

    tr_val, _, _ = build_features_for_split(
        "val_main_chk", df_tr_sub, df_tg, df_inflow, df_stage, stage_snaps,
        None, cutoff_val, base_cat_cols, base_card, is_full_test=False,
    )
    assert tr_val.height == n_expected_val, f"val_main 必须严格过滤 sign_time < cutoff: {tr_val.height} != {n_expected_val}"

    tr_full, _, _ = build_features_for_split(
        "full_test_chk", df_tr_sub, df_tg, df_inflow, df_stage, stage_snaps,
        None, cutoff_full, base_cat_cols, base_card, is_full_test=True,
    )
    assert tr_full.height == n_expected_full, (
        f"full_test 不得误删 sign_time >= 09-21 的慢件: {tr_full.height} != {n_expected_full}"
    )
    assert n_expected_full > int(df_tr_sub.filter(pl.col("sign_time") < cutoff_full).height), (
        "测试抽样未包含 sign_time >= 09-21 的慢件"
    )
    print(f"[TEST 4 PASSED] val 严守 sign_time<cutoff ({n_expected_val}), full_test 完整保留慢件 ({n_expected_full})")


def test_5_causal_pkg_features_zero_future_leakage(config: str = "configs/default.yaml") -> None:
    print("[TEST 5] 运行因果多包裹特征未来篡改零影响断言...")
    cfg = load_config(config)
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    cat_maps = json.loads((artifacts_dir / "category_maps.json").read_text(encoding="utf-8")).get("maps", {})
    ms_id = int(cat_maps.get("start_airport_cd", {}).get("MISSING", 1))
    me_id = int(cat_maps.get("end_airport_cd", {}).get("MISSING", 8))
    cf_id = int(cat_maps.get("combine_flag", {}).get("CF_0001", 1))

    core_cols = [
        "pkg_no", "shpp_post_no", "pay_time", "issue_time", "weight",
        "stk_cate_tp_nm", "start_airport_cd", "end_airport_cd", "combine_flag",
    ]
    core = pl.read_parquet(artifacts_dir / "train_core.parquet", columns=core_cols)
    df_pool = core.sample(n=min(120_000, core.height), seed=99)
    t_cut = datetime.fromisoformat(cfg["splits"]["val_main"]["cutoff"])
    target_pkgs = df_pool.filter(pl.col("issue_time") < t_cut).select("pkg_no").head(10_000)

    # 篡改所有 issue_time >= t_cut 的未来包裹（改成极重与同邮编）
    df_tamp = df_pool.with_columns([
        pl.when(pl.col("issue_time") >= t_cut).then(pl.lit(999999, dtype=pl.Int32)).otherwise(pl.col("shpp_post_no")).alias("shpp_post_no"),
        pl.when(pl.col("issue_time") >= t_cut).then(9999.0).otherwise(pl.col("weight")).cast(pl.Float32).alias("weight"),
    ])
    c1, cols = compute_causal_pkg_features(df_pool, target_pkgs, ms_id, me_id, cf_id)
    c2, _ = compute_causal_pkg_features(df_tamp, target_pkgs, ms_id, me_id, cf_id)
    _assert_df_exact_equal(c1, c2, cols)
    print(f"[TEST 5 PASSED] 因果多包裹特征零未来篡改影响 ({len(cols)} 列, max_diff == 0.0)")


def test_forward_profiles_reject_own_and_future_outcomes() -> None:
    old = datetime(2026, 8, 30)
    issue = datetime(2026, 9, 1)
    cutoff = datetime(2026, 9, 3)
    out_time = datetime(2026, 9, 2)
    keys = [
        "lgs_company_nm", "stk_cate_tp_nm", "mode_category", "operation_type", "shpp_chnl",
        "shpp_prvn_nm", "shpp_city_nm", "shpp_post_no", "start_airport_cd", "end_airport_cd",
    ]
    history = pl.DataFrame({
        "pkg_no": ["known", "same_second", "later", "after_cutoff"],
        "pre_issue_hours": [1.0] * 4,
        "issue_time": [old] * 4,
        "sign_time": [old, issue, out_time, cutoff],
        "y_rem_hours": [50.0, 50.0, 50.0, 50.0],
        **{key: [1] * 4 for key in keys},
        **{col: [1.0] * 4 for col in SPATIAL_STAGE_VALUES},
        **{col: [old, issue, out_time, cutoff] for col in set(STAGE_VISIBLE_COLS.values())},
    }).with_columns(pl.lit(out_time).alias(STAGE_VISIBLE_COLS["w_send_h"]))
    targets = history.head(2).select("pkg_no", "pre_issue_hours", *keys).with_columns(
        pl.Series("issue_time", [issue, datetime(2026, 9, 4)]),
        pl.Series("pkg_no", ["same_second", "after_cutoff"]),
    )
    changed = history.with_columns(
        pl.when(pl.col("sign_time") >= issue).then(600.0).otherwise(pl.col("y_rem_hours")).alias("y_rem_hours"),
        pl.lit(5_000.0).alias("w_send_h"),
    )
    before, cols = attach_forward_spatial_profiles(targets.head(1), history, cutoff, "1d")
    after, _ = attach_forward_spatial_profiles(targets.head(1), changed, cutoff, "1d")
    _assert_df_exact_equal(before, after, cols)
    assert before["sp_lc_mean"][0] == 50.0
    frozen, _ = attach_forward_spatial_profiles(targets.tail(1), history, cutoff, "1d")
    at_cutoff = history.with_columns(
        pl.when(pl.col("sign_time") >= cutoff).then(999.0).otherwise(pl.col("y_rem_hours")).alias("y_rem_hours"),
    )
    frozen_changed, _ = attach_forward_spatial_profiles(targets.tail(1), at_cutoff, cutoff, "1d")
    _assert_df_exact_equal(frozen, frozen_changed, cols)


def test_stage_value_uses_own_visibility_and_strict_boundary() -> None:
    old, bound, later = (datetime(2026, 9, d) for d in (1, 2, 3))
    events = pl.DataFrame({"ship_time": [old] * 3, "known_at": [old, bound, later], "g": [1] * 3, "hours": [4.0, 100.0, 200.0]})
    snapshot = build_rolling_daily_snapshot(
        events, "ship_time", ["g"], [("hours", ["mean"])], bound, [None], "test", 1, {"hours": "known_at"},
    )
    assert snapshot["test_hours_exp_mean"].to_list() == [4.0]


def test_same_second_inflow_excludes_other_packages() -> None:
    timestamp = datetime(2026, 9, 3, 12)
    pool = pl.DataFrame({
        "pkg_no": ["a", "b"], "shpp_post_no": [1, 1], "stk_cate_tp_nm": [1, 1],
        "issue_time": [timestamp, timestamp], "pay_time": [timestamp, timestamp], "weight": [2.0, 100.0],
        "start_airport_cd": [1, 1], "end_airport_cd": [1, 1], "combine_flag": [1, 1],
    })
    features, _ = compute_causal_pkg_features(pool, pool.head(1).select("pkg_no"), 0, 0, 1)
    assert np.isclose(features["same_post_24h_weight_log1p"][0], np.log1p(2.0))
    assert np.isclose(features["same_pay_post_seen_cnt_log1p"][0], np.log1p(1.0))


def test_calibration_counts_and_envelope_survive_json_roundtrip() -> None:
    y = np.full(40, 100.0)
    y[-4:] = 230.0
    q90 = np.full_like(y, 100.0)
    q97 = np.where(y > 100.0, 230.0, 100.0)
    mu = np.full_like(y, 80.0)
    pre = np.zeros_like(y)
    shift = _fit_v6_group(y, q90, pre, 0.90, 0.03, 24.0, 1.0)
    envelope = _fit_v7_group(y, mu, q90, q97, pre, 0.90, 0.03, 24.0, 1.0, len(y), 1)
    assert envelope["mode"] == "v7_envelope"
    assert envelope["fit_T_mean"] < shift["fit_T_mean"]
    params = json.loads(json.dumps({"carriers": {"g": envelope}, "global_fallback": shift, "severe_hours": 24, "min_rem_hours": 1}))
    data = pl.DataFrame({"pred_mean": mu, "pred_q90": q90, "pred_q97": q97, "pre_issue_hours": pre, "lgs_company_nm": ["g"] * len(y)})
    promise = apply_calibrator(data, params)
    assert int((y <= promise).sum()) >= 36
    assert int((y - promise > 24).sum()) <= 1
    serialized = serialize_promises(promise, 2160.0)
    assert int((y <= serialized).sum()) >= 36
    assert int((y - serialized > 24).sum()) <= 1
    assert np.array_equal(serialize_promises(np.array([10.00001, 100.5, 2_160.1]), 2160.0), [10.0001, 100.5, 2159.9999])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--regression-only", action="store_true")
    args = parser.parse_args()
    test_forward_profiles_reject_own_and_future_outcomes()
    test_stage_value_uses_own_visibility_and_strict_boundary()
    test_same_second_inflow_excludes_other_packages()
    test_calibration_counts_and_envelope_survive_json_roundtrip()
    if not args.regression_only:
        test_1_future_tampering_zero_impact(args.config)
        test_2_forbidden_columns_redline(args.config)
        test_3_all_unk_stress_test(args.config)
        test_4_split_completeness_and_causal_bounds(args.config)
        test_5_causal_pkg_features_zero_future_leakage(args.config)
        print("\nALL_NO_LEAKAGE_TESTS_PASSED")
    else:
        print("\nLEAKAGE_AND_CALIBRATION_REGRESSIONS_PASSED")


if __name__ == "__main__":
    main()
