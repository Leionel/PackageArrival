"""V3-2 严格因果实时在途与流量漂移特征构造器（Zero Blind-Spot Live-State Probes）。

严格遵守红线 3（零未来特征穿越）与防日期指纹原则：
  1. Part A（实时在途逾期率，4 列）：仅在决策前或切分点前时刻 D <= cutoff_dt 计算已发运未签收比例；
     所有对比均以 sign_time >= D 或 null 判定，绝对不读取 cutoff_dt 之后签收的具体时刻，对 sign_time >= cutoff_dt 篡改 100% 不变；
  2. Part B（渠道份额与服务商放量漂移，2 列）：仅基于 issue_time 的完整历史日桶（visible_at = day + 1d），零 sign_time 依赖；
  3. Part C（四阶段平稳无量纲拥堵比率，12 列）：直接由已过泄漏审计的 feat_{split}_{side}.parquet 提取并量化裁剪，屏蔽绝对时间趋势，仅保留当前相对于历史基线的无量纲拥堵倍率。
"""

from __future__ import annotations

import gc
import hashlib
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

LIVE_STATE_VERSION = "live_state_v1"

LIVE_STATE_CORE6_COLS: list[str] = [
    "ls_lgs_overdue_4_9d",
    "ls_lc_overdue_4_9d",
    "ls_lgs_overdue_ratio_4_9d",
    "ls_lgs_overdue_ratio_7_14d",
    "ls_lc_share_3d_vs_21d",
    "ls_lgs_vol_3d_vs_21d",
]

LIVE_STATE_STAGE12_COLS: list[str] = [
    "ls_wh_send_p90_ratio",
    "ls_wh_send_p50_ratio",
    "ls_ch_send_p90_ratio",
    "ls_air_lh_p90_ratio",
    "ls_air_delay_p90_diff",
    "ls_clr_p90_ratio",
    "ls_lgs_deliv_p90_ratio",
    "ls_lgs_deliv_p97_ratio",
    "ls_lp_deliv_p90_ratio",
    "ls_wh_surge",
    "ls_lgs_surge",
    "ls_ch_surge",
]

LIVE_STATE_STAGE_SRC_COLS: list[str] = [
    "sw_wh_w_send_h_3d_p90",
    "sw_wh_w_send_h_14d_p90",
    "sw_wh_w_send_h_3d_p50",
    "sw_wh_w_send_h_14d_p50",
    "sw_ch_w_send_h_3d_p90",
    "sw_ch_w_send_h_7d_p90",
    "sl_air_l_linehaul_h_7d_p90",
    "sl_air_l_linehaul_h_14d_p90",
    "sl_air_l_delay_h_7d_p90",
    "sl_air_l_delay_h_14d_p90",
    "sc_air_c_clear_h_7d_p90",
    "sc_air_c_clear_h_14d_p90",
    "sm_lgs_m_delivery_h_7d_p90",
    "sm_lgs_m_delivery_h_exp_p90",
    "sm_lgs_m_delivery_h_7d_p97",
    "sm_lgs_m_delivery_h_exp_p97",
    "sm_lp_m_delivery_h_7d_p90",
    "sm_lp_m_delivery_h_exp_p90",
    "wh_surge_24h_vs_7d",
    "lgs_surge_24h_vs_7d",
    "ch_surge_24h_vs_7d",
]


def _quantize_expr(expr: pl.Expr, step: float) -> pl.Expr:
    return ((expr / step).round(0) * step).cast(pl.Float32)


def _compute_overdue_snapshots(
    df_hist_pool: pl.DataFrame,
    cutoff_dt: datetime,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """仅基于 (pay_time < cutoff_dt) & (issue_time < cutoff_dt) 计算每日严格因果在途逾期快照。"""
    pool = df_hist_pool.filter(
        (pl.col("pay_time") < cutoff_dt) & (pl.col("issue_time") < cutoff_dt)
    ).select(["issue_time", "sign_time", "lgs_company_nm", "shpp_chnl"])

    if pool.is_empty():
        empty_lgs = pl.DataFrame(
            schema={
                "lgs_company_nm": pl.Int32,
                "visible_at": pl.Datetime("ms"),
                "ls_lgs_overdue_4_9d": pl.Float32,
                "ls_lgs_overdue_ratio_4_9d": pl.Float32,
                "ls_lgs_overdue_ratio_7_14d": pl.Float32,
            }
        )
        empty_lc = pl.DataFrame(
            schema={
                "lgs_company_nm": pl.Int32,
                "shpp_chnl": pl.Int32,
                "visible_at": pl.Datetime("ms"),
                "ls_lc_overdue_4_9d": pl.Float32,
            }
        )
        return empty_lgs, empty_lc

    min_issue: datetime = pool["issue_time"].min()  # type: ignore[assignment]
    start_day = (min_issue + timedelta(days=5)).replace(hour=0, minute=0, second=0, microsecond=0)
    end_day = cutoff_dt.replace(hour=0, minute=0, second=0, microsecond=0)

    snap_points: list[datetime] = []
    cur = start_day
    while cur <= end_day and cur <= cutoff_dt:
        snap_points.append(cur)
        cur += timedelta(days=1)
    if (not snap_points) or snap_points[-1] < cutoff_dt:
        snap_points.append(cutoff_dt)

    # 预提取全局（按 lgs 与 lc）避免循环内反复扫描无关远古数据，并在严格 D <= cutoff_dt 上计算
    lgs_rows: list[pl.DataFrame] = []
    lc_rows: list[pl.DataFrame] = []

    for d_vis in snap_points:
        w4_hi = d_vis - timedelta(days=4)
        w4_lo = d_vis - timedelta(days=9)
        w7_hi = d_vis - timedelta(days=7)
        w7_lo = d_vis - timedelta(days=14)

        sub = pool.filter((pl.col("issue_time") >= w7_lo) & (pl.col("issue_time") < w4_hi))
        if sub.is_empty():
            continue

        c1 = sub.filter((pl.col("issue_time") >= w4_lo) & (pl.col("issue_time") < w4_hi)).with_columns(
            (pl.col("sign_time").is_null() | (pl.col("sign_time") >= d_vis)).cast(pl.Float64).alias("_u1")
        )
        c2 = sub.filter((pl.col("issue_time") >= w7_lo) & (pl.col("issue_time") < w7_hi)).with_columns(
            (pl.col("sign_time").is_null() | (pl.col("sign_time") >= d_vis)).cast(pl.Float64).alias("_u2")
        )

        g_ov1 = float(c1["_u1"].mean()) if c1.height > 0 else 0.35
        g_ov2 = float(c2["_u2"].mean()) if c2.height > 0 else 0.15

        lgs_1 = (
            c1.group_by("lgs_company_nm")
            .agg([pl.col("_u1").sum().alias("_u1_sum"), pl.len().cast(pl.Float64).alias("_n1")])
        )
        lgs_2 = (
            c2.group_by("lgs_company_nm")
            .agg([pl.col("_u2").sum().alias("_u2_sum"), pl.len().cast(pl.Float64).alias("_n2")])
        )
        lgs_d = (
            lgs_1.join(lgs_2, on="lgs_company_nm", how="full", coalesce=True)
            .with_columns(
                pl.col("_u1_sum").fill_null(0.0),
                pl.col("_n1").fill_null(0.0),
                pl.col("_u2_sum").fill_null(0.0),
                pl.col("_n2").fill_null(0.0),
            )
            .with_columns(
                ((pl.col("_u1_sum") + 200.0 * g_ov1) / (pl.col("_n1") + 200.0)).alias("_lgs_ov1"),
                ((pl.col("_u2_sum") + 200.0 * g_ov2) / (pl.col("_n2") + 200.0)).alias("_lgs_ov2"),
                pl.lit(g_ov1).alias("_g_ov1"),
                pl.lit(g_ov2).alias("_g_ov2"),
                pl.lit(d_vis).cast(pl.Datetime("ms")).alias("visible_at"),
            )
        )
        lgs_rows.append(lgs_d)

        if c1.height > 0:
            lc_d = (
                c1.group_by(["lgs_company_nm", "shpp_chnl"])
                .agg([pl.col("_u1").sum().alias("_u1_sum"), pl.len().cast(pl.Float64).alias("_n1")])
                .join(lgs_d.select(["lgs_company_nm", "_lgs_ov1"]), on="lgs_company_nm", how="left")
                .with_columns(
                    (
                        (pl.col("_u1_sum") + 100.0 * pl.col("_lgs_ov1").fill_null(g_ov1))
                        / (pl.col("_n1") + 100.0)
                    )
                    .clip(0.0, 1.0)
                    .alias("_lc_ov1"),
                    pl.lit(d_vis).cast(pl.Datetime("ms")).alias("visible_at"),
                )
                .select(
                    "lgs_company_nm",
                    "shpp_chnl",
                    "visible_at",
                    _quantize_expr(pl.col("_lc_ov1"), 0.02).alias("ls_lc_overdue_4_9d"),
                )
            )
            lc_rows.append(lc_d)

    if not lgs_rows:
        return _compute_overdue_snapshots(pool.head(0), cutoff_dt)

    lgs_all = (
        pl.concat(lgs_rows, how="vertical")
        .sort(["lgs_company_nm", "visible_at"])
        .with_columns(
            pl.col("_u1_sum").cum_sum().over("lgs_company_nm").alias("_cum_u1"),
            pl.col("_n1").cum_sum().over("lgs_company_nm").alias("_cum_n1"),
            pl.col("_u2_sum").cum_sum().over("lgs_company_nm").alias("_cum_u2"),
            pl.col("_n2").cum_sum().over("lgs_company_nm").alias("_cum_n2"),
            pl.col("_g_ov1").cum_sum().over("lgs_company_nm").alias("_cum_g1"),
            pl.col("_g_ov2").cum_sum().over("lgs_company_nm").alias("_cum_g2"),
            pl.lit(1.0).cum_sum().over("lgs_company_nm").alias("_cum_k"),
        )
        .with_columns(
            (
                (pl.col("_cum_u1") + 200.0 * (pl.col("_cum_g1") / pl.col("_cum_k")))
                / (pl.col("_cum_n1") + 200.0)
            ).alias("_exp_ov1"),
            (
                (pl.col("_cum_u2") + 200.0 * (pl.col("_cum_g2") / pl.col("_cum_k")))
                / (pl.col("_cum_n2") + 200.0)
            ).alias("_exp_ov2"),
        )
        .select(
            "lgs_company_nm",
            "visible_at",
            _quantize_expr(pl.col("_lgs_ov1").clip(0.0, 1.0), 0.02).alias("ls_lgs_overdue_4_9d"),
            _quantize_expr((pl.col("_lgs_ov1") / (pl.col("_exp_ov1") + 0.02)).clip(0.4, 2.5), 0.05).alias(
                "ls_lgs_overdue_ratio_4_9d"
            ),
            _quantize_expr((pl.col("_lgs_ov2") / (pl.col("_exp_ov2") + 0.02)).clip(0.4, 2.5), 0.05).alias(
                "ls_lgs_overdue_ratio_7_14d"
            ),
        )
        .sort(["lgs_company_nm", "visible_at"])
    )
    lc_all = pl.concat(lc_rows, how="vertical").sort(["lgs_company_nm", "shpp_chnl", "visible_at"])
    return lgs_all, lc_all


def _compute_share_and_volume_snapshots(
    df_inflow_pool: pl.DataFrame,
) -> pl.DataFrame:
    """仅基于 issue_time（零 sign_time 依赖）计算完整过去日桶的渠道份额转移与服务商放量比率。"""
    base = df_inflow_pool.select(
        pl.col("lgs_company_nm"),
        pl.col("shpp_chnl"),
        pl.col("issue_time").dt.truncate("1d").alias("_day"),
    )
    if base.is_empty():
        return pl.DataFrame(
            schema={
                "lgs_company_nm": pl.Int32,
                "shpp_chnl": pl.Int32,
                "visible_at": pl.Datetime("ms"),
                "ls_lc_share_3d_vs_21d": pl.Float32,
                "ls_lgs_vol_3d_vs_21d": pl.Float32,
            }
        )

    min_day: datetime = base["_day"].min()  # type: ignore[assignment]
    max_day: datetime = base["_day"].max()  # type: ignore[assignment]
    days_df = pl.DataFrame({"_day": pl.datetime_range(min_day, max_day, interval="1d", time_unit="ms", eager=True)})

    lgs_daily = base.group_by(["lgs_company_nm", "_day"]).agg(pl.len().cast(pl.Float64).alias("_lgs_cnt"))
    lgs_pairs = lgs_daily.select("lgs_company_nm").unique()
    lgs_grid = (
        lgs_pairs.join(days_df, how="cross")
        .join(lgs_daily, on=["lgs_company_nm", "_day"], how="left")
        .with_columns(pl.col("_lgs_cnt").fill_null(0.0))
        .sort(["lgs_company_nm", "_day"])
        .with_columns(
            pl.col("_lgs_cnt").rolling_sum(window_size=3, min_samples=1).over("lgs_company_nm").alias("_lgs_3d"),
            pl.col("_lgs_cnt").rolling_sum(window_size=21, min_samples=1).over("lgs_company_nm").alias("_lgs_21d"),
        )
    )

    lc_daily = base.group_by(["lgs_company_nm", "shpp_chnl", "_day"]).agg(pl.len().cast(pl.Float64).alias("_ch_cnt"))
    lc_pairs = lc_daily.select(["lgs_company_nm", "shpp_chnl"]).unique()
    lc_grid = (
        lc_pairs.join(days_df, how="cross")
        .join(lc_daily, on=["lgs_company_nm", "shpp_chnl", "_day"], how="left")
        .with_columns(pl.col("_ch_cnt").fill_null(0.0))
        .sort(["lgs_company_nm", "shpp_chnl", "_day"])
        .with_columns(
            pl.col("_ch_cnt").rolling_sum(window_size=3, min_samples=1).over(["lgs_company_nm", "shpp_chnl"]).alias("_ch_3d"),
            pl.col("_ch_cnt").rolling_sum(window_size=21, min_samples=1).over(["lgs_company_nm", "shpp_chnl"]).alias("_ch_21d"),
        )
    )

    joined = (
        lc_grid.join(lgs_grid.select(["lgs_company_nm", "_day", "_lgs_3d", "_lgs_21d"]), on=["lgs_company_nm", "_day"], how="left")
        .with_columns(
            ((pl.col("_ch_3d") + 1.0) / (pl.col("_lgs_3d") + 10.0)).alias("_sh_3d"),
            ((pl.col("_ch_21d") + 1.0) / (pl.col("_lgs_21d") + 10.0)).alias("_sh_21d"),
            # 严格向后平移 1 天：完整日桶 _day 仅在 _day + 1d 00:00:00 后可见
            (pl.col("_day") + pl.duration(days=1)).cast(pl.Datetime("ms")).alias("visible_at"),
        )
        .select(
            "lgs_company_nm",
            "shpp_chnl",
            "visible_at",
            _quantize_expr((pl.col("_sh_3d") / (pl.col("_sh_21d") + 0.005)).clip(0.3, 3.5), 0.05).alias(
                "ls_lc_share_3d_vs_21d"
            ),
            _quantize_expr(((pl.col("_lgs_3d") / 3.0) / (pl.col("_lgs_21d") / 21.0 + 1.0)).clip(0.3, 3.5), 0.05).alias(
                "ls_lgs_vol_3d_vs_21d"
            ),
        )
        .sort(["lgs_company_nm", "shpp_chnl", "visible_at"])
    )
    return joined


def compute_live_state_from_frames(
    df_tr_core: pl.DataFrame,
    df_targets: pl.DataFrame,
    cutoff_dt: datetime,
    split_end_dt: datetime | None,
    df_te_core: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """内存纯函数：为给定目标包裹（含 pkg_no, issue_time, lgs_company_nm, shpp_chnl）附加 6 个因果实时指标。"""
    lgs_ov, lc_ov = _compute_overdue_snapshots(df_tr_core, cutoff_dt=cutoff_dt)

    inflow_cols = ["issue_time", "lgs_company_nm", "shpp_chnl"]
    if df_te_core is not None:
        inflow_pool = pl.concat(
            [df_tr_core.select(inflow_cols), df_te_core.select(inflow_cols)],
            how="vertical",
        )
    else:
        tr_f = df_tr_core.filter(pl.col("pay_time") <= split_end_dt) if split_end_dt is not None else df_tr_core
        inflow_pool = tr_f.select(inflow_cols)

    sh_vol = _compute_share_and_volume_snapshots(inflow_pool)

    # 关键防穿越：逾期状态时间戳上限截断在 cutoff_dt，防止目标侧误匹配到 cutoff_dt 之后（虽然快照本身 <= cutoff_dt）
    work = (
        df_targets.select(["pkg_no", "issue_time", "lgs_company_nm", "shpp_chnl"])
        .with_columns(
            pl.min_horizontal(
                pl.col("issue_time").cast(pl.Datetime("ms")),
                pl.lit(cutoff_dt).cast(pl.Datetime("ms")),
            ).alias("_eff_ts"),
            pl.col("issue_time").cast(pl.Datetime("ms")).alias("_inflow_ts"),
        )
        .sort(["lgs_company_nm", "_eff_ts"])
    )
    if not lgs_ov.is_empty():
        work = work.join_asof(
            lgs_ov,
            left_on="_eff_ts",
            right_on="visible_at",
            by="lgs_company_nm",
            strategy="backward",
        )
        if "visible_at" in work.columns:
            work = work.drop("visible_at")
    work = work.sort(["lgs_company_nm", "shpp_chnl", "_eff_ts"])
    if not lc_ov.is_empty():
        work = work.join_asof(
            lc_ov,
            left_on="_eff_ts",
            right_on="visible_at",
            by=["lgs_company_nm", "shpp_chnl"],
            strategy="backward",
        )
        if "visible_at" in work.columns:
            work = work.drop("visible_at")
    work = work.sort(["lgs_company_nm", "shpp_chnl", "_inflow_ts"])
    if not sh_vol.is_empty():
        work = work.join_asof(
            sh_vol,
            left_on="_inflow_ts",
            right_on="visible_at",
            by=["lgs_company_nm", "shpp_chnl"],
            strategy="backward",
        )
        if "visible_at" in work.columns:
            work = work.drop("visible_at")

    defaults = {
        "ls_lgs_overdue_4_9d": 0.35,
        "ls_lc_overdue_4_9d": 0.35,
        "ls_lgs_overdue_ratio_4_9d": 1.0,
        "ls_lgs_overdue_ratio_7_14d": 1.0,
        "ls_lc_share_3d_vs_21d": 1.0,
        "ls_lgs_vol_3d_vs_21d": 1.0,
    }
    exprs: list[pl.Expr] = [pl.col("pkg_no")]
    for c in LIVE_STATE_CORE6_COLS:
        if c in work.columns:
            exprs.append(pl.col(c).fill_null(defaults[c]).cast(pl.Float32).alias(c))
        else:
            exprs.append(pl.lit(defaults[c], dtype=pl.Float32).alias(c))
    out = work.select(exprs)
    return out, list(LIVE_STATE_CORE6_COLS)


def extract_stationary_stage_ratios(df_feat: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Part C：从已验证零泄漏的 feat_{split}_{side}.parquet 提取 12 个无量纲四阶段拥堵倍率（缺列安全回退）。"""
    def _num(name: str) -> pl.Expr:
        return pl.col(name).cast(pl.Float32) if name in df_feat.columns else pl.lit(None, dtype=pl.Float32)

    out = df_feat.select(
        [
            pl.col("pkg_no"),
            _quantize_expr((_num("sw_wh_w_send_h_3d_p90") / (_num("sw_wh_w_send_h_14d_p90") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_wh_send_p90_ratio"),
            _quantize_expr((_num("sw_wh_w_send_h_3d_p50") / (_num("sw_wh_w_send_h_14d_p50") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_wh_send_p50_ratio"),
            _quantize_expr((_num("sw_ch_w_send_h_3d_p90") / (_num("sw_ch_w_send_h_7d_p90") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_ch_send_p90_ratio"),
            _quantize_expr((_num("sl_air_l_linehaul_h_7d_p90") / (_num("sl_air_l_linehaul_h_14d_p90") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_air_lh_p90_ratio"),
            _quantize_expr((_num("sl_air_l_delay_h_7d_p90") - _num("sl_air_l_delay_h_14d_p90")).fill_null(0.0).clip(-24.0, 48.0), 1.0).alias("ls_air_delay_p90_diff"),
            _quantize_expr((_num("sc_air_c_clear_h_7d_p90") / (_num("sc_air_c_clear_h_14d_p90") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_clr_p90_ratio"),
            _quantize_expr((_num("sm_lgs_m_delivery_h_7d_p90") / (_num("sm_lgs_m_delivery_h_exp_p90") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_lgs_deliv_p90_ratio"),
            _quantize_expr((_num("sm_lgs_m_delivery_h_7d_p97") / (_num("sm_lgs_m_delivery_h_exp_p97") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_lgs_deliv_p97_ratio"),
            _quantize_expr((_num("sm_lp_m_delivery_h_7d_p90") / (_num("sm_lp_m_delivery_h_exp_p90") + 1.0)).fill_null(1.0).clip(0.4, 2.5), 0.05).alias("ls_lp_deliv_p90_ratio"),
            _quantize_expr(_num("wh_surge_24h_vs_7d").fill_null(1.0).clip(0.2, 3.0), 0.05).alias("ls_wh_surge"),
            _quantize_expr(_num("lgs_surge_24h_vs_7d").fill_null(1.0).clip(0.2, 3.0), 0.05).alias("ls_lgs_surge"),
            _quantize_expr(_num("ch_surge_24h_vs_7d").fill_null(1.0).clip(0.2, 3.0), 0.05).alias("ls_ch_surge"),
        ]
    )
    return out, list(LIVE_STATE_STAGE12_COLS)


def build_or_load_live_state_features(
    split_name: str,
    artifacts_dir: Path,
    cutoff_dt: datetime,
    split_end_dt: datetime | None,
    df_tr_keys: pl.DataFrame,
    df_tg_keys: pl.DataFrame,
    force: bool = False,
    cache_subdir: str = "live_state_v1",
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """构造或缓存 Part A+B (core6) 因果实时状态特征（严格按 df_tr_keys / df_tg_keys 的 pkg_no 顺序对齐）。"""
    cutoff_tag = cutoff_dt.strftime("%Y%m%d%H%M%S")
    end_tag = split_end_dt.strftime("%Y%m%d%H%M%S") if split_end_dt else "test"
    req_files = [artifacts_dir / "train_core.parquet"]
    if split_name == "full_test":
        req_files.append(artifacts_dir / "test_core.parquet")
    f_sig = hashlib.sha256(
        repr([(p.stat().st_size, p.stat().st_mtime_ns) for p in req_files] + [len(df_tr_keys), len(df_tg_keys)]).encode()
    ).hexdigest()[:12]
    cache_tag = f"{LIVE_STATE_VERSION}_{split_name}_{f_sig}_{cutoff_tag}_{end_tag}"

    cache_dir = artifacts_dir / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_cache = cache_dir / f"ls_{split_name}_{cache_tag}_train.parquet"
    tg_cache = cache_dir / f"ls_{split_name}_{cache_tag}_target.parquet"

    if (not force) and tr_cache.exists() and tg_cache.exists():
        df_tr = pl.read_parquet(tr_cache)
        df_tg = pl.read_parquet(tg_cache)
        if df_tr.height == df_tr_keys.height and df_tg.height == df_tg_keys.height:
            print(f"[LIVE_STATE CACHE HIT] {split_name} ({cache_tag}): cols={len(LIVE_STATE_CORE6_COLS)}", flush=True)
            return df_tr, df_tg, list(LIVE_STATE_CORE6_COLS)

    t0 = time.time()
    core_cols = ["pkg_no", "pay_time", "issue_time", "sign_time", "lgs_company_nm", "shpp_chnl"]
    df_tr_core = pl.scan_parquet(artifacts_dir / "train_core.parquet").select(core_cols).collect()
    df_te_core = (
        pl.scan_parquet(artifacts_dir / "test_core.parquet")
        .select(["pkg_no", "pay_time", "issue_time", "lgs_company_nm", "shpp_chnl"])
        .collect()
        if split_name == "full_test"
        else None
    )

    tr_meta = df_tr_keys.select("pkg_no").join(
        df_tr_core.select(["pkg_no", "issue_time", "lgs_company_nm", "shpp_chnl"]),
        on="pkg_no",
        how="left",
        maintain_order="left",
    )
    tg_src = df_te_core if split_name == "full_test" else df_tr_core
    tg_meta = df_tg_keys.select("pkg_no").join(
        tg_src.select(["pkg_no", "issue_time", "lgs_company_nm", "shpp_chnl"]),
        on="pkg_no",
        how="left",
        maintain_order="left",
    )
    all_targets = pl.concat([tr_meta, tg_meta], how="vertical").unique(subset=["pkg_no"])

    ls_all, ls_cols = compute_live_state_from_frames(
        df_tr_core=df_tr_core,
        df_targets=all_targets,
        cutoff_dt=cutoff_dt,
        split_end_dt=split_end_dt,
        df_te_core=df_te_core,
    )
    del df_tr_core, df_te_core, tr_meta, tg_meta, all_targets
    gc.collect()

    df_ls_tr = df_tr_keys.select("pkg_no").join(ls_all, on="pkg_no", how="left", maintain_order="left")
    df_ls_tg = df_tg_keys.select("pkg_no").join(ls_all, on="pkg_no", how="left", maintain_order="left")
    del ls_all

    for name, d in [("train", df_ls_tr), ("target", df_ls_tg)]:
        for c in ls_cols:
            if not bool(d[c].is_finite().fill_null(False).all()):
                raise ValueError(f"live_state {split_name}/{name} 列 {c} 含非有限值或空值")

    df_ls_tr.write_parquet(tr_cache, compression="zstd")
    df_ls_tg.write_parquet(tg_cache, compression="zstd")
    print(
        f"[LIVE_STATE OK] {split_name} ({cache_tag}): train={len(df_ls_tr):,}, target={len(df_ls_tg):,}, "
        f"cols={len(ls_cols)}, elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return df_ls_tr, df_ls_tg, ls_cols
