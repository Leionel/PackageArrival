"""Phase 2 / T06: 树模型与深度网络共享的零泄漏特征矩阵构建。

严格遵守红线 3（零特征穿越）与红线 4（验证防乐观）：
  - 严禁混入第 24~67 列原始字段、pkg_no、原始 shpp_post_no、自动剔除的单取值常数列；
  - 所有全链路历史统计严格基于 sign_time < min(visible_at, cutoff)；
  - 所有四阶段历史统计严格基于 event_end_time < min(visible_at, cutoff)；
  - 实时流入特征严格基于 issue_time 之前已关闭的整小时桶（visible_at = bucket + 1h <= issue_time）；
  - WIP 在途积压在 T_known = min(issue_hour, cutoff) 上对齐，杜绝验证/测试集后期线性漂移爆炸。
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.stage_agg import build_all_stage_snapshots_for_cutoff, build_rolling_daily_snapshot
from src.sync_checkpoint import load_config, resolve_runtime_paths

LABOR_DAY_DT = datetime(2026, 9, 7, 0, 0, 0)

# 禁止入模的任何原始/目标/后验字段红线集合
FORBIDDEN_FEATURE_NAMES = {
    "pkg_no",
    "pay_time",
    "issue_time",
    "sign_time",
    "y_total_hours",
    "y_rem_hours",
    "lgs_company_nm_str",
    "shpp_post_no",
    "post_raw_hash",
    "is_mature",
    "ipcw_weight",
    "H_hours",
    "p_obs",
    "occupy_time",
    "pack_time",
    "preshpp_time",
    "closebox_time",
    "start_time",
    "task_finish_time",
    "sending_time",
    "goods_send_time",
    "combine_pkg_send_time",
    "fillcarshpp_time",
    "fillcarcmplt_time",
    "plantakeoff_time",
    "takeoff_time",
    "arrived_unload_place_time",
    "tran_arrival_time",
    "customs_clear_time",
    "outbound_transfer_time",
    "fully_released_time",
    "arrive_time",
    "noa",
    "arriving_gha",
    "stocked",
    "out_of_stock",
    "waiting_for_pick_up",
    "arriving_lm_hub",
    "fm_arrive_time",
    "fm_collect_time",
    "accept_time",
    "outsend_time",
    "shpp_time",
    "merchant_shpp_time",
    "subfillcar_time",
    "mainreceive_time",
    "subpack_time",
    "subclosebox_time",
    "subarrive_time",
    "status_7_time",
    "status_8_time",
    "wait_for_collect_time",
    "collectsign_time",
    "outsendcollectsign_time",
    "sub_transport_time_parsed",
}

CROSS_SPECS: list[tuple[str, str, str]] = [
    ("x_lgs_chnl", "lgs_company_nm", "shpp_chnl"),
    ("x_stk_sair", "stk_cate_tp_nm", "start_airport_cd"),
    ("x_eair_prvn", "end_airport_cd", "shpp_prvn_nm"),
    ("x_lgs_prvn", "lgs_company_nm", "shpp_prvn_nm"),
]


def _add_deterministic_features(df: pl.DataFrame, cutoff_dt: datetime) -> pl.DataFrame:
    """模块 A & B: 确定性前置/日历/物理属性特征（零未来依赖）。"""
    return df.with_columns(
        pl.col("pre_issue_hours").log1p().cast(pl.Float32).alias("log1p_pre_issue_hours"),
        pl.col("issue_time").dt.hour().cast(pl.Float32).alias("issue_hour"),
        pl.col("issue_time").dt.weekday().cast(pl.Float32).alias("issue_dow"),
        (pl.col("issue_time").dt.weekday() >= 6).cast(pl.Float32).alias("issue_is_weekend"),
        pl.col("pay_time").dt.hour().cast(pl.Float32).alias("pay_hour"),
        pl.col("pay_time").dt.weekday().cast(pl.Float32).alias("pay_dow"),
        (
            (pl.col("issue_time") - pl.lit(LABOR_DAY_DT).cast(pl.Datetime("ms"))).dt.total_seconds() / 86400.0
        )
        .cast(pl.Float32)
        .alias("days_from_labor_day"),
        ((pl.col("issue_time").dt.day() - 1) // 10).cast(pl.Float32).alias("issue_dekad"),
        (
            (pl.col("issue_time") - pl.lit(cutoff_dt).cast(pl.Datetime("ms"))).dt.total_seconds() / 86400.0
        )
        .clip(lower_bound=0.0)
        .cast(pl.Float32)
        .alias("lag_days_from_snapshot"),
        pl.col("pkg_goods_cnt").cast(pl.Float32).alias("pkg_goods_cnt_f"),
        pl.col("pkg_goods_cnt").cast(pl.Float32).log1p().cast(pl.Float32).alias("log1p_goods_cnt"),
        pl.col("weight").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log1p_weight"),
        (pl.col("weight").clip(lower_bound=0.0) / pl.col("pkg_goods_cnt").cast(pl.Float32).clip(lower_bound=1.0))
        .cast(pl.Float32)
        .alias("weight_per_item"),
        pl.col("is_send_country_null").cast(pl.Float32).alias("is_send_country_null_f"),
    )


def _add_cross_categories(
    df_train: pl.DataFrame,
    df_target: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, int]]:
    """模块 C: 基于训练集构建确定性二阶交互类别编码（0 = <UNK>）。"""
    cross_cards: dict[str, int] = {}
    for cname, c1, c2 in CROSS_SPECS:
        key_expr = (pl.col(c1).cast(pl.Int64) * 1_000_000 + pl.col(c2).cast(pl.Int64)).alias("_ckey")
        tr_keys = (
            df_train.select(key_expr)
            .unique()
            .sort("_ckey")
            .with_row_index(name=cname, offset=1)
            .with_columns(pl.col(cname).cast(pl.Int32))
        )
        cross_cards[cname] = int(tr_keys.height) + 1

        df_train = (
            df_train.with_columns(key_expr)
            .join(tr_keys, on="_ckey", how="left")
            .with_columns(pl.col(cname).fill_null(0).cast(pl.Int32))
            .drop("_ckey")
        )
        df_target = (
            df_target.with_columns(key_expr)
            .join(tr_keys, on="_ckey", how="left")
            .with_columns(pl.col(cname).fill_null(0).cast(pl.Int32))
            .drop("_ckey")
        )
    return df_train, df_target, cross_cards


def _build_hourly_inflow_features(
    df_all_inflow: pl.DataFrame,
    group_col: str,
    prefix: str,
) -> pl.DataFrame:
    """模块 D1: 零 sign_time 依赖的实时小时级滚动流入特征（严格 visible_at = bucket + 1h）。"""
    hourly = (
        df_all_inflow.select(
            pl.col(group_col),
            pl.col("issue_time").dt.truncate("1h").alias("_hr"),
            pl.col("weight").clip(lower_bound=0.0).cast(pl.Float64).alias("_w"),
        )
        .group_by([group_col, "_hr"])
        .agg(
            pl.len().cast(pl.Float64).alias("_cnt"),
            pl.col("_w").sum().alias("_wsum"),
        )
    )
    min_hr: datetime = hourly["_hr"].min()  # type: ignore[assignment]
    max_hr: datetime = hourly["_hr"].max()  # type: ignore[assignment]

    # 生成完整连续小时网格，确保无订单小时也准确计为 0 并保持固定步长 rolling
    grid_hrs = pl.datetime_range(min_hr, max_hr, interval="1h", time_unit="ms", eager=True)
    grps = hourly.select(pl.col(group_col).unique().sort())
    grid = grps.join(pl.DataFrame({"_hr": grid_hrs}), how="cross")

    full = (
        grid.join(hourly, on=[group_col, "_hr"], how="left")
        .with_columns(
            pl.col("_cnt").fill_null(0.0),
            pl.col("_wsum").fill_null(0.0),
        )
        .sort([group_col, "_hr"])
        .with_columns(
            pl.col("_cnt").rolling_sum(window_size=6, min_samples=1).over(group_col).alias(f"{prefix}_in_6h"),
            pl.col("_cnt").rolling_sum(window_size=24, min_samples=1).over(group_col).alias(f"{prefix}_in_24h"),
            pl.col("_cnt").rolling_sum(window_size=72, min_samples=1).over(group_col).alias(f"{prefix}_in_72h"),
            pl.col("_cnt").rolling_sum(window_size=168, min_samples=1).over(group_col).alias(f"{prefix}_in_7d"),
            pl.col("_wsum").rolling_sum(window_size=24, min_samples=1).over(group_col).alias(f"{prefix}_w_24h"),
        )
        .with_columns(
            (
                pl.col(f"{prefix}_in_24h")
                / (pl.col(f"{prefix}_in_7d") / 7.0 + 1.0)
            )
            .cast(pl.Float32)
            .alias(f"{prefix}_surge_24h_vs_7d"),
            pl.col(f"{prefix}_in_6h").log1p().cast(pl.Float32).alias(f"{prefix}_log_in_6h"),
            pl.col(f"{prefix}_in_24h").log1p().cast(pl.Float32).alias(f"{prefix}_log_in_24h"),
            pl.col(f"{prefix}_in_72h").log1p().cast(pl.Float32).alias(f"{prefix}_log_in_72h"),
            pl.col(f"{prefix}_in_7d").log1p().cast(pl.Float32).alias(f"{prefix}_log_in_7d"),
            pl.col(f"{prefix}_w_24h").log1p().cast(pl.Float32).alias(f"{prefix}_log_w_24h"),
            # 严格向后平移 1 小时：小时桶 [H, H+1h) 的流入仅在 >= H+1h 时可见！
            (pl.col("_hr") + pl.duration(hours=1)).cast(pl.Datetime("ms")).alias("visible_at"),
        )
        .select(
            group_col,
            "visible_at",
            f"{prefix}_log_in_6h",
            f"{prefix}_log_in_24h",
            f"{prefix}_log_in_72h",
            f"{prefix}_log_in_7d",
            f"{prefix}_log_w_24h",
            f"{prefix}_surge_24h_vs_7d",
        )
        .sort([group_col, "visible_at"])
    )
    return full


def _build_wip_backlog_table(
    df_all_inflow: pl.DataFrame,
    df_completed: pl.DataFrame,
    group_col: str,
    completed_time_col: str,
    cutoff_dt: datetime,
    out_col: str,
) -> pl.DataFrame:
    """模块 D2: 截至已知边界 T_known <= cutoff_dt 的真实在途积压 WIP = 累计流入 - 累计已完成。

    对 issue_time >= cutoff_dt 的验证/测试样本，asof 关联自动锁定在 cutoff_dt 的最新真实积压水位，
    既完全零泄漏又避免测试窗后期因不扣减签收导致线性假膨胀。
    """
    inflow_hr = (
        df_all_inflow.filter(pl.col("issue_time") < cutoff_dt)
        .select(pl.col(group_col), pl.col("issue_time").dt.truncate("1h").alias("_hr"))
        .group_by([group_col, "_hr"])
        .agg(pl.len().cast(pl.Float64).alias("_in"))
    )
    comp_hr = (
        df_completed.filter(
            pl.col(completed_time_col).is_not_null() & (pl.col(completed_time_col) < cutoff_dt)
        )
        .select(pl.col(group_col), pl.col(completed_time_col).dt.truncate("1h").alias("_hr"))
        .group_by([group_col, "_hr"])
        .agg(pl.len().cast(pl.Float64).alias("_out"))
    )
    min_hr: datetime = inflow_hr["_hr"].min()  # type: ignore[assignment]
    max_hr: datetime = (cutoff_dt - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    grid_hrs = pl.datetime_range(min_hr, max_hr, interval="1h", time_unit="ms", eager=True)
    grps = inflow_hr.select(pl.col(group_col).unique().sort())
    grid = grps.join(pl.DataFrame({"_hr": grid_hrs}), how="cross")

    wip = (
        grid.join(inflow_hr, on=[group_col, "_hr"], how="left")
        .join(comp_hr, on=[group_col, "_hr"], how="left")
        .with_columns(
            pl.col("_in").fill_null(0.0),
            pl.col("_out").fill_null(0.0),
        )
        .sort([group_col, "_hr"])
        .with_columns(
            (pl.col("_in").cum_sum().over(group_col) - pl.col("_out").cum_sum().over(group_col))
            .clip(lower_bound=0.0)
            .log1p()
            .cast(pl.Float32)
            .alias(out_col),
            (pl.col("_hr") + pl.duration(hours=1)).cast(pl.Datetime("ms")).alias("visible_at"),
        )
        .select([group_col, "visible_at", out_col])
        .sort([group_col, "visible_at"])
    )
    return wip


def _build_full_chain_snapshots(
    df_train_core: pl.DataFrame,
    cutoff_dt: datetime,
) -> dict[str, pl.DataFrame]:
    """模块 E: 五级层次全链路 y_rem_hours 严格因果滚动分位数快照（sign_time < visible_at <= cutoff）。"""
    # 仅保留 sign_time < cutoff_dt 的严格可见历史标签
    df_hist = df_train_core.filter(pl.col("sign_time") < cutoff_dt).select(
        "sign_time",
        "y_rem_hours",
        "lgs_company_nm",
        "shpp_chnl",
        "stk_cate_tp_nm",
        "shpp_prvn_nm",
    )

    snaps: dict[str, pl.DataFrame] = {}
    # L4: 服务商级（7d / 14d / expanding 完整分位 + 均值 + 标准差 + 变异系数）
    snaps["lgs"] = build_rolling_daily_snapshot(
        df_events=df_hist,
        event_end_col="sign_time",
        group_cols=["lgs_company_nm"],
        value_cols=[("y_rem_hours", ["mean", "std", "p50", "p90", "p95", "p97"])],
        cutoff_dt=cutoff_dt,
        windows_days=[7, 14, None],
        prefix="fc_lgs",
        min_cnt=20,
    )
    # L3: 服务商 × 州（7d / 14d / expanding）
    snaps["lgs_prvn"] = build_rolling_daily_snapshot(
        df_events=df_hist,
        event_end_col="sign_time",
        group_cols=["lgs_company_nm", "shpp_prvn_nm"],
        value_cols=[("y_rem_hours", ["mean", "p50", "p90", "p97"])],
        cutoff_dt=cutoff_dt,
        windows_days=[7, 14, None],
        prefix="fc_lp",
        min_cnt=25,
    )
    # L2: 服务商 × 渠道（7d / 14d / expanding）
    snaps["lgs_chnl"] = build_rolling_daily_snapshot(
        df_events=df_hist,
        event_end_col="sign_time",
        group_cols=["lgs_company_nm", "shpp_chnl"],
        value_cols=[("y_rem_hours", ["mean", "std", "p50", "p90", "p97"])],
        cutoff_dt=cutoff_dt,
        windows_days=[7, 14, None],
        prefix="fc_lc",
        min_cnt=25,
    )
    # L1: 服务商 × 渠道 × 仓 × 州（expanding + 14d 精细路由基准）
    snaps["l1_route"] = build_rolling_daily_snapshot(
        df_events=df_hist,
        event_end_col="sign_time",
        group_cols=["lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "shpp_prvn_nm"],
        value_cols=[("y_rem_hours", ["mean", "p50", "p90", "p97"])],
        cutoff_dt=cutoff_dt,
        windows_days=[14, None],
        prefix="fc_l1",
        min_cnt=30,
    )
    return snaps


def _build_postcode_prior(
    df_train_core: pl.DataFrame,
    cutoff_dt: datetime,
    min_cnt: int = 30,
) -> pl.DataFrame:
    """模块 B2: 超高基数邮编历史完结频次与大样本贝叶斯平滑残差（严格 sign_time < cutoff）。"""
    df_hist = df_train_core.filter(pl.col("sign_time") < cutoff_dt).select(
        "shpp_post_no", "shpp_city_nm", "y_rem_hours"
    )
    city_mean = df_hist.group_by("shpp_city_nm").agg(pl.col("y_rem_hours").mean().alias("_city_mean"))
    df_hist = df_hist.join(city_mean, on="shpp_city_nm", how="left")
    post_stats = (
        df_hist.group_by("shpp_post_no")
        .agg(
            pl.len().cast(pl.Float32).alias("_pcnt"),
            (pl.col("y_rem_hours") - pl.col("_city_mean")).mean().cast(pl.Float32).alias("_raw_resid"),
        )
        .with_columns(
            pl.col("_pcnt").log1p().cast(pl.Float32).alias("post_log_hist_cnt"),
            pl.when(pl.col("_pcnt") >= float(min_cnt))
            .then(pl.col("_raw_resid") * pl.col("_pcnt") / (pl.col("_pcnt") + float(min_cnt)))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("post_smooth_city_resid"),
        )
        .select(["shpp_post_no", "post_log_hist_cnt", "post_smooth_city_resid"])
    )
    return post_stats


def _asof_join(df: pl.DataFrame, snap: pl.DataFrame, by_cols: list[str]) -> pl.DataFrame:
    """按 issue_time 严格向后关联 visible_at <= issue_time 的历史快照（键投影索引版，零宽表重排拷贝）。"""
    if snap.height == 0:
        return df
    row_col = "__tmp_asof_idx"
    key_cols = list(dict.fromkeys([*by_cols, "issue_time"]))
    keys_sorted = (
        df.select(key_cols)
        .with_row_index(row_col)
        .sort([*by_cols, "issue_time"], maintain_order=True)
    )
    snap_sorted = snap.sort([*by_cols, "visible_at"], maintain_order=True)
    matched = keys_sorted.join_asof(
        snap_sorted,
        left_on="issue_time",
        right_on="visible_at",
        by=by_cols,
        strategy="backward",
    )
    drop_cols = [c for c in [*key_cols, "visible_at"] if c in matched.columns]
    matched = matched.drop(drop_cols).sort(row_col).drop(row_col)
    return df.with_columns([matched[c] for c in matched.columns])


def _postprocess_hierarchical_and_derived(df: pl.DataFrame) -> pl.DataFrame:
    """基于多级全链路与四阶段快照，构造五级回退组合特征、右尾厚度与漂移斜率。"""
    # 若某些快照列因极稀疏缺失，安全保证列存在
    def _col_or_null(name: str) -> pl.Expr:
        return pl.col(name) if name in df.columns else pl.lit(None, dtype=pl.Float32)

    df = df.with_columns(
        # 五级平滑回退主基准（优先 L1 -> L2(lgs×chnl) -> L3(lgs×prvn) -> L4(lgs)）
        pl.coalesce(
            [
                _col_or_null("fc_l1_y_rem_hours_exp_p90"),
                _col_or_null("fc_lc_y_rem_hours_exp_p90"),
                _col_or_null("fc_lp_y_rem_hours_exp_p90"),
                _col_or_null("fc_lgs_y_rem_hours_exp_p90"),
            ]
        ).alias("hier_rem_p90_exp"),
        pl.coalesce(
            [
                _col_or_null("fc_l1_y_rem_hours_exp_p97"),
                _col_or_null("fc_lc_y_rem_hours_exp_p97"),
                _col_or_null("fc_lp_y_rem_hours_exp_p97"),
                _col_or_null("fc_lgs_y_rem_hours_exp_p97"),
            ]
        ).alias("hier_rem_p97_exp"),
        pl.coalesce(
            [
                _col_or_null("fc_l1_y_rem_hours_exp_mean"),
                _col_or_null("fc_lc_y_rem_hours_exp_mean"),
                _col_or_null("fc_lp_y_rem_hours_exp_mean"),
                _col_or_null("fc_lgs_y_rem_hours_exp_mean"),
            ]
        ).alias("hier_rem_mean_exp"),
        pl.coalesce(
            [
                _col_or_null("fc_lc_y_rem_hours_7d_p90"),
                _col_or_null("fc_lp_y_rem_hours_7d_p90"),
                _col_or_null("fc_lgs_y_rem_hours_7d_p90"),
            ]
        ).alias("hier_rem_p90_7d"),
        pl.coalesce(
            [
                _col_or_null("fc_lc_y_rem_hours_7d_p97"),
                _col_or_null("fc_lp_y_rem_hours_7d_p97"),
                _col_or_null("fc_lgs_y_rem_hours_7d_p97"),
            ]
        ).alias("hier_rem_p97_7d"),
    )

    df = df.with_columns(
        # 右尾厚度 (P97 - P90) 与短期趋势漂移 (7d - exp)
        (pl.col("hier_rem_p97_exp") - pl.col("hier_rem_p90_exp")).cast(pl.Float32).alias("hier_tail_thick_exp"),
        (pl.col("hier_rem_p97_7d") - pl.col("hier_rem_p90_7d")).cast(pl.Float32).alias("hier_tail_thick_7d"),
        (pl.col("hier_rem_p90_7d") - pl.col("hier_rem_p90_exp")).cast(pl.Float32).alias("hier_p90_drift_7d"),
        (
            _col_or_null("fc_lgs_y_rem_hours_exp_std")
            / (_col_or_null("fc_lgs_y_rem_hours_exp_mean") + 1e-3)
        )
        .cast(pl.Float32)
        .alias("fc_lgs_cv_exp"),
        # 仓内 3d vs 14d 极短延迟爆仓趋势比
        (
            _col_or_null("sw_wh_w_send_h_3d_p90") - _col_or_null("sw_wh_w_send_h_14d_p90")
        )
        .cast(pl.Float32)
        .alias("sw_wh_p90_drift_3d_vs_14d"),
        # 四阶段历史 P90 串联加总（物理拆解估算）
        (
            _col_or_null("sw_wh_w_send_h_3d_p90").fill_null(0.0)
            + _col_or_null("sl_air_l_linehaul_h_7d_p90").fill_null(0.0)
            + _col_or_null("sc_air_c_clear_h_7d_p90").fill_null(0.0)
            + pl.coalesce(
                [_col_or_null("sm_lp_m_delivery_h_7d_p90"), _col_or_null("sm_lgs_m_delivery_h_7d_p90")]
            ).fill_null(0.0)
        )
        .cast(pl.Float32)
        .alias("stage4_sum_p90_proxy"),
    )
    return df


def build_features_for_split(
    split_name: str,
    df_train_core: pl.DataFrame,
    df_target_core: pl.DataFrame,
    df_all_inflow: pl.DataFrame,
    df_stage_events: pl.DataFrame,
    stage_snaps: dict[str, pl.DataFrame],
    ipcw_df: pl.DataFrame | None,
    cutoff_dt: datetime,
    base_cat_cols: list[str],
    base_card: dict[str, int],
    is_full_test: bool = False,
    tr_out_pq: Path | None = None,
    te_out_pq: Path | None = None,
    chunk_count: int = 8,
    min_chunk_rows: int = 1_000_000,
    source_box: dict[str, Any] | None = None,
) -> tuple[pl.DataFrame | None, pl.DataFrame | None, dict[str, Any]]:
    """构建单个切分（val_clean / val_main / full_test）的训练与目标特征表。"""
    t0 = time.time()
    print(f"\n[FEATURES {split_name}] 开始构建特征矩阵 (cutoff={cutoff_dt}, is_full_test={is_full_test})...")

    # 1. 严格切分训练池：
    #    - 本地时间切分验证 (val_clean / val_main): 严格仅保留 pay_time < cutoff 且 sign_time < cutoff（零未来标签穿越）
    #    - 正式全量训练 (full_test): test 始于 09-21 之后，官方明确测试预测可使用全部训练数据，绝不删去 sign_time >= 09-21 的 71 万慢件！
    if is_full_test:
        df_tr = df_train_core.filter(pl.col("pay_time") < cutoff_dt)
    else:
        df_tr = df_train_core.filter(
            (pl.col("pay_time") < cutoff_dt) & (pl.col("sign_time") < cutoff_dt)
        )
    df_te = df_target_core

    # 2. 合并 IPCW 权重与成熟度标记
    if ipcw_df is not None:
        df_tr = df_tr.join(
            ipcw_df.select(["pkg_no", "is_mature", "ipcw_weight", "p_obs"]),
            on="pkg_no",
            how="left",
        ).with_columns(
            pl.col("is_mature").fill_null(1).cast(pl.UInt8),
            pl.col("ipcw_weight").fill_null(1.0).cast(pl.Float32),
            pl.col("p_obs").fill_null(1.0).cast(pl.Float32),
        )
    else:
        df_tr = df_tr.with_columns(
            pl.lit(1, dtype=pl.UInt8).alias("is_mature"),
            pl.lit(1.0, dtype=pl.Float32).alias("ipcw_weight"),
            pl.lit(1.0, dtype=pl.Float32).alias("p_obs"),
        )
    del ipcw_df

    # 3. 模块 A & B: 确定性前置/日历/物理属性
    df_tr = _add_deterministic_features(df_tr, cutoff_dt)
    df_te = _add_deterministic_features(df_te, cutoff_dt)

    # 4. 模块 C: 二阶路由交互编码
    df_tr, df_te, cross_cards = _add_cross_categories(df_tr, df_te)

    # 5. 模块 B2: 邮编历史频次与大样本平滑残差（严格仅用 sign_time < cutoff；训练集内按日或留一会太重，
    #    为严格避免训练集内同日穿越，对训练侧也使用截至各自 visible_at 或仅按全局历史？
    #    注意：邮编 289 万唯一值绝大多数只出现 1~2 次，cnt >= 30 的仅少数高频集运点；
    #    为 100% 杜绝训练侧未来信息穿越，对 df_tr 我们按“只用更早日期完成的事件”或对验证/测试使用 cutoff 之前表，
    #    这里采用统一严格策略：将 post_prior 仅基于 sign_time < cutoff 的历史前半段还是直接采用严格日级？
    #    按严格因果：邮编残差仅在 sign_time < issue_time 的条件下汇总！鉴于 cnt>=30 的高频邮编只有几千个，
    #    我们先筛出 sign_time < cutoff 且总数 >= 30 的高频邮编（仅几千个！），对它们做严格的日级 expanding 快照，
    #    100% 保证训练侧每个包裹也严格满足 sign_time_hist < issue_time_cur！
    post_tr_hist = df_train_core.filter(pl.col("sign_time") < cutoff_dt).select(
        "shpp_post_no", "shpp_city_nm", "sign_time", "y_rem_hours"
    )
    # 城市级历史均值（截至 cutoff，按日 expanding）
    hot_posts = (
        post_tr_hist.group_by("shpp_post_no")
        .agg(pl.len().alias("_n"))
        .filter(pl.col("_n") >= 30)
        .select("shpp_post_no")
    )
    if hot_posts.height > 0:
        hot_events = post_tr_hist.join(hot_posts, on="shpp_post_no", how="inner")
        post_snap = build_rolling_daily_snapshot(
            df_events=hot_events,
            event_end_col="sign_time",
            group_cols=["shpp_post_no"],
            value_cols=[("y_rem_hours", ["mean"])],
            cutoff_dt=cutoff_dt,
            windows_days=[None],
            prefix="post",
            min_cnt=30,
        ).with_columns(
            pl.col("post_exp_cnt").cast(pl.Float32).log1p().alias("post_log_hist_cnt"),
        )
        del hot_events
    else:
        post_snap = pl.DataFrame()
    del post_tr_hist, hot_posts

    # 6. 模块 D: 零 sign_time 依赖实时小时级流入量（同仓、同渠道、同服务商）+ 截至 cutoff 的真实 WIP 积压
    inflow_stk = _build_hourly_inflow_features(df_all_inflow, "stk_cate_tp_nm", "wh")
    inflow_lgs = _build_hourly_inflow_features(df_all_inflow, "lgs_company_nm", "lgs")
    inflow_chnl = _build_hourly_inflow_features(df_all_inflow, "shpp_chnl", "ch")

    wip_wh = _build_wip_backlog_table(
        df_all_inflow=df_all_inflow,
        df_completed=df_stage_events,
        group_col="stk_cate_tp_nm",
        completed_time_col="w_send_h_known_at",
        cutoff_dt=cutoff_dt,
        out_col="wip_wh_log_backlog",
    )
    wip_lgs = _build_wip_backlog_table(
        df_all_inflow=df_all_inflow,
        df_completed=df_train_core,
        group_col="lgs_company_nm",
        completed_time_col="sign_time",
        cutoff_dt=cutoff_dt,
        out_col="wip_lgs_log_backlog",
    )

    # 7. 模块 E: 全链路五级层次滚动分位数快照
    fc_snaps = _build_full_chain_snapshots(df_train_core, cutoff_dt)

    # 所有源表快照构建完毕：立即释放源表与调用方引用，后续阶段峰值控制在 3~4 GiB 以内
    del df_train_core, df_target_core, df_all_inflow, df_stage_events
    if source_box is not None:
        source_box.clear()
    gc.collect()

    # 统一执行严格向后 asof 关联的函数（保持原始顺序，零宽表整表重排）
    def _attach_all_snaps(df_part: pl.DataFrame) -> pl.DataFrame:
        # 实时流入与 WIP
        df_part = _asof_join(df_part, inflow_stk, ["stk_cate_tp_nm"])
        df_part = _asof_join(df_part, inflow_lgs, ["lgs_company_nm"])
        df_part = _asof_join(df_part, inflow_chnl, ["shpp_chnl"])
        df_part = _asof_join(df_part, wip_wh, ["stk_cate_tp_nm"])
        df_part = _asof_join(df_part, wip_lgs, ["lgs_company_nm"])

        # 高频邮编严格因果快照
        if post_snap.height > 0:
            df_part = _asof_join(df_part, post_snap, ["shpp_post_no"])
            df_part = df_part.with_columns(
                pl.col("post_log_hist_cnt").fill_null(0.0).cast(pl.Float32),
                pl.col("post_y_rem_hours_exp_mean").cast(pl.Float32),
            )
            if "post_exp_cnt" in df_part.columns:
                df_part = df_part.drop("post_exp_cnt")
        else:
            df_part = df_part.with_columns(
                pl.lit(0.0, dtype=pl.Float32).alias("post_log_hist_cnt"),
                pl.lit(None, dtype=pl.Float32).alias("post_y_rem_hours_exp_mean"),
            )

        # 全链路五级快照
        df_part = _asof_join(df_part, fc_snaps["lgs"], ["lgs_company_nm"])
        df_part = _asof_join(df_part, fc_snaps["lgs_prvn"], ["lgs_company_nm", "shpp_prvn_nm"])
        df_part = _asof_join(df_part, fc_snaps["lgs_chnl"], ["lgs_company_nm", "shpp_chnl"])
        df_part = _asof_join(
            df_part,
            fc_snaps["l1_route"],
            ["lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "shpp_prvn_nm"],
        )

        # 43 列拆解四阶段快照
        df_part = _asof_join(df_part, stage_snaps["stage_w_wh"], ["stk_cate_tp_nm"])
        df_part = _asof_join(df_part, stage_snaps["stage_w_chnl"], ["lgs_company_nm", "shpp_chnl"])
        df_part = _asof_join(df_part, stage_snaps["stage_l_air"], ["start_airport_cd"])
        df_part = _asof_join(df_part, stage_snaps["stage_c_air"], ["end_airport_cd"])
        df_part = _asof_join(df_part, stage_snaps["stage_m_lgs_prvn"], ["lgs_company_nm", "shpp_prvn_nm"])
        df_part = _asof_join(df_part, stage_snaps["stage_m_lgs"], ["lgs_company_nm"])

        # 衍生五级回退基准、右尾厚度、漂移斜率与高频邮编平滑残差
        df_part = _postprocess_hierarchical_and_derived(df_part)
        df_part = df_part.with_columns(
            pl.when(pl.col("post_y_rem_hours_exp_mean").is_not_null())
            .then(pl.col("post_y_rem_hours_exp_mean") - pl.col("hier_rem_mean_exp"))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("post_smooth_resid_vs_hier")
        ).drop("post_y_rem_hours_exp_mean")

        return df_part

    # 1) 先处理规模较小的目标集 df_te（<= 91.1万行），用 1 行样本精确确定 num_cols 与列序
    sample_tr_cols = _attach_all_snaps(df_tr.head(1)).columns
    df_te = _attach_all_snaps(df_te)

    # 整理特征清单并强制红线审查
    cat_cols = list(base_cat_cols) + [c[0] for c in CROSS_SPECS]
    meta_cols_tr = [
        "pkg_no",
        "lgs_company_nm_str",
        "pre_issue_hours",
        "y_total_hours",
        "y_rem_hours",
        "is_mature",
        "ipcw_weight",
        "p_obs",
    ]
    meta_cols_te = ["pkg_no", "lgs_company_nm_str", "pre_issue_hours"]
    if "y_total_hours" in df_te.columns:
        meta_cols_te += ["y_total_hours", "y_rem_hours"]

    exclude_all = FORBIDDEN_FEATURE_NAMES | set(cat_cols) | set(meta_cols_tr) | {"pkg_goods_cnt", "is_send_country_null", "shpp_country_nm", "pay_mthd"}
    num_cols = [c for c in sample_tr_cols if c not in exclude_all and c in df_te.columns]
    # 把 pre_issue_hours 作为显式可用数值特征加入 num_cols（决策时完全已知！）
    if "pre_issue_hours" not in num_cols:
        num_cols = ["pre_issue_hours"] + num_cols

    # 强制红线断言：任何禁用列绝不出现在入模特征中
    all_feat_cols = num_cols + cat_cols
    # pre_issue_hours 是决策时已知确定特征，其余禁用名绝不允许混入
    bad = (set(all_feat_cols) & FORBIDDEN_FEATURE_NAMES) - {"pre_issue_hours"}
    assert not bad, f"严重红线违规：入模特征包含禁用列 {bad}"

    # 强制数值列 Float32、类别列 Int32，保证树模型与 PyTorch 共享零转换开销
    cast_exprs = [pl.col(c).cast(pl.Float32) for c in num_cols] + [pl.col(c).cast(pl.Int32) for c in cat_cols]
    keep_tr = list(dict.fromkeys(meta_cols_tr + all_feat_cols))
    keep_te = list(dict.fromkeys(meta_cols_te + all_feat_cols))

    df_te = df_te.select(keep_te).with_columns(cast_exprs)
    n_te_rows = int(df_te.height)
    te_shape = df_te.shape
    if te_out_pq is not None:
        te_out_pq.parent.mkdir(parents=True, exist_ok=True)
        df_te.write_parquet(te_out_pq, compression="zstd", compression_level=3)
        del df_te
        gc.collect()
        df_te_ret: pl.DataFrame | None = None
    else:
        df_te_ret = df_te

    # 2) 处理训练集 df_tr：提供 tr_out_pq 且超过阈值时，分 8 块流式写盘再 sink_parquet 合并（零宽表内存累积）
    n_tr_rows = int(df_tr.height)
    tr_shape = (n_tr_rows, len(keep_tr))
    if tr_out_pq is not None and n_tr_rows > int(min_chunk_rows):
        n_chunks = max(1, int(chunk_count))
        step = (n_tr_rows + n_chunks - 1) // n_chunks
        chunk_tmp_dir = tr_out_pq.parent / f".tmp_{tr_out_pq.stem}_chunks"
        shutil.rmtree(chunk_tmp_dir, ignore_errors=True)
        chunk_tmp_dir.mkdir(parents=True, exist_ok=True)
        chunk_paths: list[Path] = []
        try:
            for k, start in enumerate(range(0, n_tr_rows, step)):
                chunk_df = _attach_all_snaps(df_tr.slice(start, step)).select(keep_tr).with_columns(cast_exprs)
                part_pq = chunk_tmp_dir / f"part_{k:03d}.parquet"
                chunk_df.write_parquet(part_pq, compression="zstd", compression_level=3)
                chunk_paths.append(part_pq)
                del chunk_df
                gc.collect()
            del df_tr, inflow_stk, inflow_lgs, inflow_chnl, wip_wh, wip_lgs, post_snap, fc_snaps, stage_snaps
            gc.collect()
            tr_out_pq.parent.mkdir(parents=True, exist_ok=True)
            pl.scan_parquet(chunk_paths).sink_parquet(tr_out_pq, compression="zstd", compression_level=3)
        finally:
            shutil.rmtree(chunk_tmp_dir, ignore_errors=True)
        df_tr_ret: pl.DataFrame | None = None
    elif tr_out_pq is not None:
        df_tr = _attach_all_snaps(df_tr).select(keep_tr).with_columns(cast_exprs)
        del inflow_stk, inflow_lgs, inflow_chnl, wip_wh, wip_lgs, post_snap, fc_snaps, stage_snaps
        tr_out_pq.parent.mkdir(parents=True, exist_ok=True)
        df_tr.write_parquet(tr_out_pq, compression="zstd", compression_level=3)
        del df_tr
        gc.collect()
        df_tr_ret = None
    else:
        if n_tr_rows > int(min_chunk_rows):
            n_chunks = max(1, int(chunk_count))
            step = (n_tr_rows + n_chunks - 1) // n_chunks
            tr_parts: list[pl.DataFrame] = []
            for start in range(0, n_tr_rows, step):
                tr_parts.append(_attach_all_snaps(df_tr.slice(start, step)).select(keep_tr).with_columns(cast_exprs))
            del df_tr, inflow_stk, inflow_lgs, inflow_chnl, wip_wh, wip_lgs, post_snap, fc_snaps
            gc.collect()
            df_tr_ret = pl.concat(tr_parts, how="vertical")
            del tr_parts
            gc.collect()
        else:
            df_tr_ret = _attach_all_snaps(df_tr).select(keep_tr).with_columns(cast_exprs)
            del inflow_stk, inflow_lgs, inflow_chnl, wip_wh, wip_lgs, post_snap, fc_snaps

    # 按消融阶梯对特征做精确分组，供 Phase 3 V1→V4 直接调用
    group_base_num = [
        c
        for c in num_cols
        if c
        in {
            "pre_issue_hours",
            "log1p_pre_issue_hours",
            "issue_hour",
            "issue_dow",
            "issue_is_weekend",
            "pay_hour",
            "pay_dow",
            "days_from_labor_day",
            "issue_dekad",
            "pkg_goods_cnt_f",
            "log1p_goods_cnt",
            "weight",
            "log1p_weight",
            "weight_per_item",
            "is_send_country_null_f",
        }
    ]
    group_wip_num = [
        c
        for c in num_cols
        if c.startswith(("wh_", "lgs_", "ch_", "wip_", "post_")) or c == "lag_days_from_snapshot"
    ]
    group_hist_full_num = [c for c in num_cols if c.startswith(("fc_", "hier_"))]
    group_stage4_num = [c for c in num_cols if c.startswith(("sw_", "sl_", "sc_", "sm_", "stage4_"))]

    cardinality = {c: int(base_card[c]) for c in base_cat_cols}
    cardinality.update(cross_cards)

    manifest = {
        "split": split_name,
        "cutoff": str(cutoff_dt),
        "train_rows": n_tr_rows,
        "target_rows": n_te_rows,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "base_cat_cols": base_cat_cols,
        "cross_cat_cols": [c[0] for c in CROSS_SPECS],
        "cardinality": cardinality,
        "feature_groups": {
            "base_num": group_base_num,
            "wip_num": group_wip_num,
            "hist_full_num": group_hist_full_num,
            "stage4_num": group_stage4_num,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"[FEATURES {split_name} OK] train={tr_shape}, target={te_shape} | "
        f"num={len(num_cols)} (base={len(group_base_num)}, wip={len(group_wip_num)}, "
        f"full_hist={len(group_hist_full_num)}, stage4={len(group_stage4_num)}), "
        f"cat={len(cat_cols)} | 耗时 {manifest['elapsed_sec']}s"
    )
    return df_tr_ret, df_te_ret, manifest


def run_features(cfg: dict[str, Any], target_splits: list[str] | None = None) -> dict[str, Any]:
    t0 = time.time()
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    splits_cfg = cfg["splits"]

    df_train_core = pl.read_parquet(artifacts_dir / "train_core.parquet")
    df_test_core = pl.read_parquet(artifacts_dir / "test_core.parquet")
    df_stage_events = pl.read_parquet(
        artifacts_dir / "stage_events_clean.parquet",
        columns=["stk_cate_tp_nm", "w_send_h_known_at"],
    )
    cat_meta = json.loads((artifacts_dir / "category_maps.json").read_text(encoding="utf-8"))
    base_cat_cols = cat_meta["cat_cols"]
    base_card = cat_meta["cardinality"]
    stage_manifest = json.loads((artifacts_dir / "hist_stage_stats_manifest.json").read_text(encoding="utf-8"))

    # 准备只含决策时流入信息的紧凑表（绝不把未来切分之后的流入泄露给更早切分）
    inflow_cols = ["stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "issue_time", "weight", "pay_time"]
    inflow_train_all = df_train_core.select(inflow_cols)
    inflow_test_all = df_test_core.select(inflow_cols)

    feat_dir = artifacts_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = artifacts_dir / "feature_manifest.json"
    all_manifests: dict[str, Any] = {}
    if target_splits is not None and manifest_path.is_file():
        old_man = json.loads(manifest_path.read_text(encoding="utf-8"))
        all_manifests = dict(old_man.get("splits", {}))

    split_specs = [
        (
            "val_clean",
            datetime.strptime(splits_cfg["val_clean"]["cutoff"], "%Y-%m-%d %H:%M:%S"),
            datetime.strptime(splits_cfg["val_clean"]["val_start"], "%Y-%m-%d %H:%M:%S"),
            datetime.strptime(splits_cfg["val_clean"]["val_end"], "%Y-%m-%d %H:%M:%S"),
            artifacts_dir / "split_ipcw_val_clean.parquet",
            False,
            False,
        ),
        (
            "val_main",
            datetime.strptime(splits_cfg["val_main"]["cutoff"], "%Y-%m-%d %H:%M:%S"),
            datetime.strptime(splits_cfg["val_main"]["val_start"], "%Y-%m-%d %H:%M:%S"),
            datetime.strptime(splits_cfg["val_main"]["val_end"], "%Y-%m-%d %H:%M:%S"),
            artifacts_dir / "split_ipcw_val_main.parquet",
            False,
            False,
        ),
        (
            "full_test",
            datetime.strptime(splits_cfg["full_train_cutoff"], "%Y-%m-%d %H:%M:%S"),
            None,
            None,
            artifacts_dir / "split_ipcw_full.parquet",
            True,
            True,
        ),
    ]

    if "val_early" in splits_cfg:
        early = splits_cfg["val_early"]
        split_specs.insert(0, (
            "val_early",
            datetime.fromisoformat(early["cutoff"]),
            datetime.fromisoformat(early["val_start"]),
            datetime.fromisoformat(early["val_end"]),
            artifacts_dir / "split_ipcw_val_early.parquet",
            False,
            False,
        ))
    want_set = set(target_splits) if target_splits is not None else {spec[0] for spec in split_specs}
    # Optional G1 uncensored isomorphic splits (only built when explicitly requested in target_splits)
    for base_sp in ("val_early", "val_clean", "val_main"):
        unc_sp = f"{base_sp}_uncens"
        if unc_sp in want_set and base_sp in splits_cfg:
            sc_u = splits_cfg[base_sp]
            split_specs.append((
                unc_sp,
                datetime.strptime(sc_u["cutoff"], "%Y-%m-%d %H:%M:%S"),
                datetime.strptime(sc_u["val_start"], "%Y-%m-%d %H:%M:%S"),
                datetime.strptime(sc_u["val_end"], "%Y-%m-%d %H:%M:%S"),
                None,
                False,
                True,
            ))
    single_split_mode = len(want_set) == 1
    for split_name, cutoff_dt, v_start, v_end, ipcw_path, is_prod_test, is_uncens_labels in split_specs:
        if split_name not in want_set:
            continue
        base_split = split_name[:-7] if split_name.endswith("_uncens") else split_name
        stage_snaps = {k: pl.read_parquet(v) for k, v in stage_manifest[base_split].items()}
        ipcw_df = pl.read_parquet(ipcw_path) if (ipcw_path is not None and ipcw_path.is_file()) else None

        if is_prod_test:
            df_target = df_test_core
            df_inflow = pl.concat([inflow_train_all, inflow_test_all], how="vertical")
        else:
            df_target = df_train_core.filter(
                (pl.col("pay_time") >= v_start) & (pl.col("pay_time") <= v_end)
            )
            df_inflow = inflow_train_all.filter(pl.col("pay_time") <= v_end)

        tr_pq = feat_dir / f"feat_{split_name}_train.parquet"
        te_pq = feat_dir / f"feat_{split_name}_target.parquet"
        source_box: dict[str, Any] | None = None
        if single_split_mode:
            del df_test_core, inflow_train_all, inflow_test_all
            source_box = {
                "df_train_core": df_train_core,
                "df_target": df_target,
                "df_inflow": df_inflow,
                "df_stage_events": df_stage_events,
                "stage_snaps": stage_snaps,
                "ipcw_df": ipcw_df,
            }
            del df_train_core, df_target, df_inflow, df_stage_events, stage_snaps, ipcw_df
            gc.collect()
            _, _, man = build_features_for_split(
                split_name=split_name,
                df_train_core=source_box["df_train_core"],
                df_target_core=source_box["df_target"],
                df_all_inflow=source_box["df_inflow"],
                df_stage_events=source_box["df_stage_events"],
                stage_snaps=source_box["stage_snaps"],
                ipcw_df=source_box["ipcw_df"],
                cutoff_dt=cutoff_dt,
                base_cat_cols=base_cat_cols,
                base_card=base_card,
                is_full_test=is_uncens_labels,
                tr_out_pq=tr_pq,
                te_out_pq=te_pq,
                chunk_count=8,
                min_chunk_rows=1_000_000,
                source_box=source_box,
            )
            del source_box
            gc.collect()
        else:
            _, _, man = build_features_for_split(
                split_name=split_name,
                df_train_core=df_train_core,
                df_target_core=df_target,
                df_all_inflow=df_inflow,
                df_stage_events=df_stage_events,
                stage_snaps=stage_snaps,
                ipcw_df=ipcw_df,
                cutoff_dt=cutoff_dt,
                base_cat_cols=base_cat_cols,
                base_card=base_card,
                is_full_test=is_uncens_labels,
                tr_out_pq=tr_pq,
                te_out_pq=te_pq,
                chunk_count=8,
                min_chunk_rows=1_000_000,
                source_box=None,
            )
            del stage_snaps, df_inflow, df_target, ipcw_df
            gc.collect()

        man["train_parquet"] = str(tr_pq)
        man["target_parquet"] = str(te_pq)
        all_manifests[split_name] = man
        if single_split_mode:
            break

    # 输出统一 feature_manifest.json（以 val_main 或首个可用 split 为基准结构，各 split 列完全一致）
    ref_key = "val_main" if "val_main" in all_manifests else next(iter(all_manifests))
    ref = all_manifests[ref_key]
    for sp, m_sp in all_manifests.items():
        assert m_sp["num_cols"] == ref["num_cols"], f"{sp} num_cols 不一致"
        assert m_sp["cat_cols"] == ref["cat_cols"], f"{sp} cat_cols 不一致"

    out_manifest = {
        "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        "elapsed_sec": round(time.time() - t0, 2),
        "num_cols": ref["num_cols"],
        "cat_cols": ref["cat_cols"],
        "base_cat_cols": ref["base_cat_cols"],
        "cross_cat_cols": ref["cross_cat_cols"],
        "cardinality": {
            c: max(all_manifests[sp]["cardinality"][c] for sp in all_manifests)
            for c in ref["cat_cols"]
        },
        "feature_groups": ref["feature_groups"],
        "splits": all_manifests,
    }
    manifest_path.write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[FEATURES ALL OK] feature_manifest.json 已写入 {manifest_path} (总耗时 {out_manifest['elapsed_sec']}s)")
    return out_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: 构建零泄漏共享特征矩阵")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--splits", default=None, help="要构建的切分列表，默认构建配置中的全部切分")
    args = ap.parse_args()
    cfg = load_config(args.config)
    target_splits = [x.strip() for x in args.splits.split(",") if x.strip()] if args.splits else None
    run_features(cfg, target_splits=target_splits)


if __name__ == "__main__":
    main()
