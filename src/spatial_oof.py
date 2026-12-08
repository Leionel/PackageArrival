"""连续优化模块 A (V2)：零日期指纹 · 物理路由嵌套父先验 · 43 列路径拓扑 · 因果多包裹空间 OOF 构造器。

严格遵守红线 3（零特征穿越）与防日期指纹定理：
  1. 每行画像只用其决策时点和当前切分之前已经签收的历史包裹；
  2. 在固定周期刷新空间路由与阶段画像，模型输入不含快照日期；
  3. 监督训练成熟度筛选只决定训练哪些行，不参与历史事件可见性的计算；
  4. 层级结构升级（V2）：
     - 物理路由父先验 sp_lwm (lgs × stk_cate_tp_nm × mode_category × operation_type) -> 解决 LSP_0001 双模态与未见渠道回退错配；
     - sp_lc / sp_lwc / sp_lair 在已知路由统计缺失或未见渠道（如 CH_0051）时，优先回退至 sp_lwm 而非粗粒度 pr_lgs；
     - 地理三层嵌套平滑：pr_lgs -> sp_lp (省) -> sp_lct (市) -> sp_lpo (邮编，严格按省市隔离并向城市收缩)；
     - 新增 43 列路径拓扑率 (rate_has_flight / rate_has_customs) 与环节 P95 (w95 / m95 / stage_p95_sum)；
     - 多包裹流入统计只纳入严格早于当前包裹的流入，再加回当前包裹自身。
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.stage_agg import STAGE_VISIBLE_COLS

CAUSAL_PROFILE_VERSION = "forward_v1"
SPATIAL_STAGE_VALUES = (
    "w_send_h", "l_linehaul_h", "c_clear_h", "m_delivery_h", "is_merchant_pkg", "is_sub_combine_pkg",
)
SPATIAL_STAGE_VALUES_V5 = SPATIAL_STAGE_VALUES + (
    "w_fillcar_h", "l_flight_h", "c_port_hold_h", "m_hub_h", "m_outsend_h",
)


# 供训练与全量重训共用的 13 个零时钟基础数值特征
CLEAN_BASE_NUM_COLS = [
    "pre_issue_hours",
    "weight",
    "log1p_pre_issue_hours",
    "issue_hour",
    "issue_dow",
    "issue_is_weekend",
    "pay_hour",
    "pay_dow",
    "pkg_goods_cnt_f",
    "log1p_goods_cnt",
    "log1p_weight",
    "weight_per_item",
    "is_send_country_null_f",
]

ALL_CAT_COLS = [
    "shpp_prvn_nm",
    "shpp_city_nm",
    "stk_cate_tp_nm",
    "shpp_chnl",
    "lgs_company_nm",
    "combine_flag",
    "combine_type",
    "start_airport_cd",
    "end_airport_cd",
    "mode_category",
    "business_tp",
    "operation_type",
    "route_cat",
    "sale_area",
    "send_country_nm",
    "x_lgs_chnl",
    "x_stk_sair",
    "x_eair_prvn",
    "x_lgs_prvn",
]


def _quantize(expr: pl.Expr, step: float) -> pl.Expr:
    return ((expr / step).round(0) * step).cast(pl.Float32)


def _compute_carrier_priors(
    df_src: pl.DataFrame,
    feature_version: str = "v2",
) -> tuple[pl.DataFrame, dict[str, float]]:
    """计算服务商级先验（及全局回退均值）。"""
    g_mean = float(df_src["y_rem_hours"].mean() or 0.0)
    g_std = float(df_src["y_rem_hours"].std() or 50.0)
    g_p90 = float(df_src["y_rem_hours"].quantile(0.90) or 0.0)
    g_p975 = float(df_src["y_rem_hours"].quantile(0.975) or 0.0)
    g_pre50 = float(df_src["pre_issue_hours"].median() or 0.7)
    g_r3p = float(df_src["is_merchant_pkg"].mean() or 0.0)
    g_rsub = float(df_src["is_sub_combine_pkg"].mean() or 0.0)
    g_rflt = float(df_src["has_flight_obs"].mean() or 0.0)
    g_rcln = float(df_src["has_customs_obs"].mean() or 0.0)
    g_w90 = float(df_src["w_send_h"].drop_nulls().quantile(0.90) or 48.0)
    g_w95 = float(df_src["w_send_h"].drop_nulls().quantile(0.95) or 64.0)
    g_l90 = float(df_src["l_linehaul_h"].drop_nulls().quantile(0.90) or 72.0)
    g_c90 = float(df_src["c_clear_h"].drop_nulls().quantile(0.90) or 48.0)
    g_m90 = float(df_src["m_delivery_h"].drop_nulls().quantile(0.90) or 96.0)
    g_m95 = float(df_src["m_delivery_h"].drop_nulls().quantile(0.95) or 120.0)

    agg_exprs = [
        pl.col("y_rem_hours").mean().fill_null(g_mean).alias("_pr_mean"),
        pl.col("y_rem_hours").std().fill_null(g_std).alias("_pr_std"),
        pl.col("y_rem_hours").quantile(0.90).fill_null(g_p90).alias("_pr_p90"),
        pl.col("y_rem_hours").quantile(0.975).fill_null(g_p975).alias("_pr_p975"),
        pl.col("pre_issue_hours").median().fill_null(g_pre50).alias("_pr_pre_p50"),
        pl.col("is_merchant_pkg").mean().fill_null(g_r3p).alias("_pr_rate_3p"),
        pl.col("is_sub_combine_pkg").mean().fill_null(g_rsub).alias("_pr_rate_sub"),
        pl.col("has_flight_obs").mean().fill_null(g_rflt).alias("_pr_rate_flt"),
        pl.col("has_customs_obs").mean().fill_null(g_rcln).alias("_pr_rate_cln"),
        pl.col("w_send_h").quantile(0.90).fill_null(g_w90).alias("_pr_w90"),
        pl.col("w_send_h").quantile(0.95).fill_null(g_w95).alias("_pr_w95"),
        pl.col("l_linehaul_h").quantile(0.90).fill_null(g_l90).alias("_pr_l90"),
        pl.col("c_clear_h").quantile(0.90).fill_null(g_c90).alias("_pr_c90"),
        pl.col("m_delivery_h").quantile(0.90).fill_null(g_m90).alias("_pr_m90"),
        pl.col("m_delivery_h").quantile(0.95).fill_null(g_m95).alias("_pr_m95"),
    ]
    g_dict = {
        "_pr_mean": g_mean,
        "_pr_std": g_std,
        "_pr_p90": g_p90,
        "_pr_p975": g_p975,
        "_pr_pre_p50": g_pre50,
        "_pr_rate_3p": g_r3p,
        "_pr_rate_sub": g_rsub,
        "_pr_rate_flt": g_rflt,
        "_pr_rate_cln": g_rcln,
        "_pr_w90": g_w90,
        "_pr_w95": g_w95,
        "_pr_l90": g_l90,
        "_pr_c90": g_c90,
        "_pr_m90": g_m90,
        "_pr_m95": g_m95,
    }
    if feature_version == "v5":
        g_wt50 = float(df_src["weight"].drop_nulls().median() or 1.0) if "weight" in df_src.columns else 1.0
        g_wfc90 = float(df_src["w_fillcar_h"].drop_nulls().quantile(0.90) or 8.0) if "w_fillcar_h" in df_src.columns else 8.0
        g_lflt90 = float(df_src["l_flight_h"].drop_nulls().quantile(0.90) or 24.0) if "l_flight_h" in df_src.columns else 24.0
        g_cport90 = float(df_src["c_port_hold_h"].drop_nulls().quantile(0.90) or 24.0) if "c_port_hold_h" in df_src.columns else 24.0
        g_mhub90 = float(df_src["m_hub_h"].drop_nulls().quantile(0.90) or 36.0) if "m_hub_h" in df_src.columns else 36.0
        g_mlm90 = float(df_src["m_outsend_h"].drop_nulls().quantile(0.90) or 48.0) if "m_outsend_h" in df_src.columns else 48.0
        agg_exprs.extend([
            (pl.col("weight").median().fill_null(g_wt50) if "weight" in df_src.columns else pl.lit(g_wt50)).alias("_pr_weight_p50"),
            (pl.col("w_fillcar_h").quantile(0.90).fill_null(g_wfc90) if "w_fillcar_h" in df_src.columns else pl.lit(g_wfc90)).alias("_pr_wfc90"),
            (pl.col("l_flight_h").quantile(0.90).fill_null(g_lflt90) if "l_flight_h" in df_src.columns else pl.lit(g_lflt90)).alias("_pr_lflt90"),
            (pl.col("c_port_hold_h").quantile(0.90).fill_null(g_cport90) if "c_port_hold_h" in df_src.columns else pl.lit(g_cport90)).alias("_pr_cport90"),
            (pl.col("m_hub_h").quantile(0.90).fill_null(g_mhub90) if "m_hub_h" in df_src.columns else pl.lit(g_mhub90)).alias("_pr_mhub90"),
            (pl.col("m_outsend_h").quantile(0.90).fill_null(g_mlm90) if "m_outsend_h" in df_src.columns else pl.lit(g_mlm90)).alias("_pr_mlm90"),
        ])
        g_dict.update({
            "_pr_weight_p50": g_wt50,
            "_pr_wfc90": g_wfc90,
            "_pr_lflt90": g_lflt90,
            "_pr_cport90": g_cport90,
            "_pr_mhub90": g_mhub90,
            "_pr_mlm90": g_mlm90,
        })

    pr = df_src.group_by("lgs_company_nm").agg(agg_exprs)
    return pr, g_dict


def _compute_group_stats_table(
    df_src: pl.DataFrame,
    group_cols: list[str],
    prefix: str,
    prior_df: pl.DataFrame,
    prior_join_cols: list[str],
    smooth_m: float = 50.0,
    include_stage4: bool = False,
    include_pre_p50: bool = False,
    feature_version: str = "v2",
    include_weight_p50: bool = False,
) -> pl.DataFrame:
    """基于 df_src 计算单个空间层级的嵌套贝叶斯平滑统计表（严格支持 _pr_* 父先验收缩）。"""
    aggs: list[pl.Expr] = [
        pl.len().cast(pl.Float64).alias("_n"),
        pl.col("y_rem_hours").mean().alias("_mean"),
        pl.col("y_rem_hours").std().fill_null(0.0).alias("_std"),
        pl.col("y_rem_hours").quantile(0.90).alias("_p90"),
        pl.col("y_rem_hours").quantile(0.975).alias("_p975"),
    ]
    if include_pre_p50:
        aggs.append(pl.col("pre_issue_hours").median().alias("_pre_p50"))
    if include_weight_p50 and "weight" in df_src.columns:
        aggs.append(pl.col("weight").median().alias("_weight_p50"))
    if include_stage4:
        aggs.extend([
            pl.col("is_merchant_pkg").mean().fill_null(0.0).alias("_rate_3p"),
            pl.col("is_sub_combine_pkg").mean().fill_null(0.0).alias("_rate_sub"),
            pl.col("has_flight_obs").mean().fill_null(0.0).alias("_rate_flt"),
            pl.col("has_customs_obs").mean().fill_null(0.0).alias("_rate_cln"),
            pl.col("w_send_h").quantile(0.90).alias("_w90"),
            pl.col("w_send_h").quantile(0.95).alias("_w95"),
            pl.col("l_linehaul_h").quantile(0.90).alias("_l90"),
            pl.col("c_clear_h").quantile(0.90).alias("_c90"),
            pl.col("m_delivery_h").quantile(0.90).alias("_m90"),
            pl.col("m_delivery_h").quantile(0.95).alias("_m95"),
        ])
        if feature_version == "v5":
            for vcol, pcol in (
                ("w_fillcar_h", "_wfc90"),
                ("l_flight_h", "_lflt90"),
                ("c_port_hold_h", "_cport90"),
                ("m_hub_h", "_mhub90"),
                ("m_outsend_h", "_mlm90"),
            ):
                if vcol in df_src.columns:
                    aggs.append(pl.col(vcol).quantile(0.90).alias(pcol))

    grp = df_src.group_by(group_cols).agg(aggs)
    grp = grp.join(prior_df, on=prior_join_cols, how="left")

    w = pl.col("_n") / (pl.col("_n") + smooth_m)
    exprs: list[pl.Expr] = [
        _quantize(w * pl.col("_mean") + (1.0 - w) * pl.col("_pr_mean"), 0.25).alias(f"{prefix}_mean"),
        _quantize(w * pl.col("_std") + (1.0 - w) * pl.col("_pr_std"), 0.25).alias(f"{prefix}_std"),
        _quantize(w * pl.col("_p90") + (1.0 - w) * pl.col("_pr_p90"), 0.25).alias(f"{prefix}_p90"),
        _quantize(w * pl.col("_p975") + (1.0 - w) * pl.col("_pr_p975"), 0.25).alias(f"{prefix}_p975"),
    ]
    if include_pre_p50:
        exprs.append(
            _quantize(
                w * pl.col("_pre_p50").fill_null(pl.col("_pr_pre_p50")) + (1.0 - w) * pl.col("_pr_pre_p50"),
                0.05,
            ).alias(f"{prefix}_pre_p50")
        )
    if include_weight_p50:
        if "_weight_p50" in grp.columns:
            exprs.append(
                _quantize(
                    w * pl.col("_weight_p50").fill_null(pl.col("_pr_weight_p50")) + (1.0 - w) * pl.col("_pr_weight_p50"),
                    0.10,
                ).alias(f"{prefix}_weight_p50")
            )
        else:
            exprs.append(pl.col("_pr_weight_p50").cast(pl.Float32).alias(f"{prefix}_weight_p50"))
    if include_stage4:
        exprs.extend([
            _quantize(w * pl.col("_rate_3p") + (1.0 - w) * pl.col("_pr_rate_3p"), 0.005).alias(f"{prefix}_rate_3p"),
            _quantize(w * pl.col("_rate_sub") + (1.0 - w) * pl.col("_pr_rate_sub"), 0.005).alias(f"{prefix}_rate_sub"),
            _quantize(w * pl.col("_rate_flt") + (1.0 - w) * pl.col("_pr_rate_flt"), 0.005).alias(f"{prefix}_rate_flt"),
            _quantize(w * pl.col("_rate_cln") + (1.0 - w) * pl.col("_pr_rate_cln"), 0.005).alias(f"{prefix}_rate_cln"),
            _quantize(w * pl.col("_w90").fill_null(pl.col("_pr_w90")) + (1.0 - w) * pl.col("_pr_w90"), 0.25).alias(f"{prefix}_w90"),
            _quantize(w * pl.col("_w95").fill_null(pl.col("_pr_w95")) + (1.0 - w) * pl.col("_pr_w95"), 0.25).alias(f"{prefix}_w95"),
            _quantize(w * pl.col("_l90").fill_null(pl.col("_pr_l90")) + (1.0 - w) * pl.col("_pr_l90"), 0.25).alias(f"{prefix}_l90"),
            _quantize(w * pl.col("_c90").fill_null(pl.col("_pr_c90")) + (1.0 - w) * pl.col("_pr_c90"), 0.25).alias(f"{prefix}_c90"),
            _quantize(w * pl.col("_m90").fill_null(pl.col("_pr_m90")) + (1.0 - w) * pl.col("_pr_m90"), 0.25).alias(f"{prefix}_m90"),
            _quantize(w * pl.col("_m95").fill_null(pl.col("_pr_m95")) + (1.0 - w) * pl.col("_pr_m95"), 0.25).alias(f"{prefix}_m95"),
        ])
        if feature_version == "v5":
            for suf in ("wfc90", "lflt90", "cport90", "mhub90", "mlm90"):
                pcol = f"_{suf}"
                if pcol in grp.columns:
                    exprs.append(
                        _quantize(w * pl.col(pcol).fill_null(pl.col(f"_pr{pcol}")) + (1.0 - w) * pl.col(f"_pr{pcol}"), 0.25).alias(f"{prefix}_{suf}")
                    )
                else:
                    exprs.append(pl.col(f"_pr{pcol}").cast(pl.Float32).alias(f"{prefix}_{suf}"))

    out = grp.with_columns(exprs).with_columns([
        _quantize((pl.col(f"{prefix}_p975") - pl.col(f"{prefix}_p90")).clip(lower_bound=0.0), 0.25).alias(
            f"{prefix}_tail_gap"
        ),
    ])
    keep_cols = list(group_cols) + [f"{prefix}_mean", f"{prefix}_std", f"{prefix}_p90", f"{prefix}_p975", f"{prefix}_tail_gap"]
    if include_pre_p50:
        keep_cols.append(f"{prefix}_pre_p50")
    if include_weight_p50:
        keep_cols.append(f"{prefix}_weight_p50")
    if include_stage4:
        keep_cols.extend([
            f"{prefix}_rate_3p",
            f"{prefix}_rate_sub",
            f"{prefix}_rate_flt",
            f"{prefix}_rate_cln",
            f"{prefix}_w90",
            f"{prefix}_w95",
            f"{prefix}_l90",
            f"{prefix}_c90",
            f"{prefix}_m90",
            f"{prefix}_m95",
        ])
        if feature_version == "v5":
            keep_cols.extend([f"{prefix}_{s}" for s in ("wfc90", "lflt90", "cport90", "mhub90", "mlm90")])
    return out.select(keep_cols)


def _table_as_prior(tbl: pl.DataFrame, key_cols: list[str], prefix: str, has_stage4: bool = False) -> pl.DataFrame:
    """将子级平滑表转换为下层查表的 _pr_* 父先验格式。"""
    rename_map = {
        f"{prefix}_mean": "_pr_mean",
        f"{prefix}_std": "_pr_std",
        f"{prefix}_p90": "_pr_p90",
        f"{prefix}_p975": "_pr_p975",
    }
    if has_stage4:
        rename_map.update({
            f"{prefix}_rate_3p": "_pr_rate_3p",
            f"{prefix}_rate_sub": "_pr_rate_sub",
            f"{prefix}_rate_flt": "_pr_rate_flt",
            f"{prefix}_rate_cln": "_pr_rate_cln",
            f"{prefix}_w90": "_pr_w90",
            f"{prefix}_w95": "_pr_w95",
            f"{prefix}_l90": "_pr_l90",
            f"{prefix}_c90": "_pr_c90",
            f"{prefix}_m90": "_pr_m90",
            f"{prefix}_m95": "_pr_m95",
        })
        for suf in ("wfc90", "lflt90", "cport90", "mhub90", "mlm90"):
            if f"{prefix}_{suf}" in tbl.columns:
                rename_map[f"{prefix}_{suf}"] = f"_pr_{suf}"
    cols = key_cols + list(rename_map.keys())
    return tbl.select(cols).rename(rename_map)


def _attach_rec14_drift(
    out: pl.DataFrame,
    df_src_rec: pl.DataFrame | None,
    group_cols: list[str],
    prefix: str,
    smooth_m: float = 40.0,
) -> pl.DataFrame:
    """Compute shrunk recent-14d p90 and drift relative to full-history {prefix}_p90."""
    all_p90 = f"{prefix}_p90"
    rec_col = f"{prefix}_rec14_p90"
    diff_col = f"{prefix}_drift_p90"
    ratio_col = f"{prefix}_drift_ratio"
    if df_src_rec is not None and df_src_rec.height > 0 and all(c in df_src_rec.columns for c in group_cols):
        rec_tbl = (
            df_src_rec.group_by(group_cols)
            .agg([
                pl.len().cast(pl.Float64).alias("_n_rec"),
                pl.col("y_rem_hours").quantile(0.90).alias("_rec_p90"),
            ])
        )
        out = out.join(rec_tbl, on=group_cols, how="left")
        w_r = pl.col("_n_rec").fill_null(0.0) / (pl.col("_n_rec").fill_null(0.0) + smooth_m)
        out = out.with_columns(
            _quantize(
                w_r * pl.col("_rec_p90").fill_null(pl.col(all_p90)) + (1.0 - w_r) * pl.col(all_p90),
                0.25,
            )
            .cast(pl.Float32)
            .alias(rec_col)
        ).drop(["_n_rec", "_rec_p90"])
    else:
        out = out.with_columns(pl.col(all_p90).cast(pl.Float32).alias(rec_col))
    return out.with_columns([
        (pl.col(rec_col) - pl.col(all_p90)).cast(pl.Float32).alias(diff_col),
        (pl.col(rec_col) / (pl.col(all_p90) + 1.0)).clip(0.25, 4.0).cast(pl.Float32).alias(ratio_col),
    ])


def _attach_all_spatial_tables(
    df_dst: pl.DataFrame,
    df_src: pl.DataFrame,
    include_post_oof: bool = True,
    df_src_rec: pl.DataFrame | None = None,
    feature_version: str = "v2",
) -> tuple[pl.DataFrame, list[str]]:
    """用 df_src 拟合嵌套层次空间统计表并关联至 df_dst（V2 物理路由父先验 + 地理三层嵌套 + 43 列拓扑 + V5 交互漂移）。"""
    is_v5 = feature_version == "v5"
    pr_lgs, g_dict = _compute_carrier_priors(df_src, feature_version=feature_version)

    # 1. 物理路由基座层 sp_lwm: lgs × stk × mode_category × operation_type (全量可见、零未见编码!)
    lwm_cols = ["lgs_company_nm", "stk_cate_tp_nm", "mode_category", "operation_type"]
    tbl_lwm = _compute_group_stats_table(
        df_src=df_src,
        group_cols=lwm_cols,
        prefix="sp_lwm",
        prior_df=pr_lgs,
        prior_join_cols=["lgs_company_nm"],
        smooth_m=30.0,
        include_stage4=True,
        include_pre_p50=True,
        feature_version=feature_version,
    )
    lwm_prior_for_lwc = _table_as_prior(tbl_lwm, lwm_cols, "sp_lwm", has_stage4=True)

    # 2. 地理三层嵌套表：sp_lp (省) -> sp_lct (省+市) -> sp_lpo (省+市+邮编)
    tbl_lp = _compute_group_stats_table(
        df_src=df_src,
        group_cols=["lgs_company_nm", "shpp_prvn_nm"],
        prefix="sp_lp",
        prior_df=pr_lgs,
        prior_join_cols=["lgs_company_nm"],
        smooth_m=50.0,
        include_stage4=False,
    )
    lp_prior = _table_as_prior(tbl_lp, ["lgs_company_nm", "shpp_prvn_nm"], "sp_lp", has_stage4=False)

    tbl_lct = _compute_group_stats_table(
        df_src=df_src,
        group_cols=["lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm"],
        prefix="sp_lct",
        prior_df=lp_prior,
        prior_join_cols=["lgs_company_nm", "shpp_prvn_nm"],
        smooth_m=35.0,
        include_stage4=False,
    )
    lct_prior = _table_as_prior(tbl_lct, ["lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm"], "sp_lct", has_stage4=False)

    # 3. 渠道、路由、机场表
    tbl_lc = _compute_group_stats_table(
        df_src=df_src,
        group_cols=["lgs_company_nm", "shpp_chnl"],
        prefix="sp_lc",
        prior_df=pr_lgs,
        prior_join_cols=["lgs_company_nm"],
        smooth_m=50.0,
        include_stage4=True,
        feature_version=feature_version,
        include_weight_p50=is_v5,
    )
    tbl_lwc = _compute_group_stats_table(
        df_src=df_src,
        group_cols=lwm_cols + ["shpp_chnl"],
        prefix="sp_lwc",
        prior_df=lwm_prior_for_lwc,
        prior_join_cols=lwm_cols,
        smooth_m=45.0,
        include_stage4=True,
        feature_version=feature_version,
    )
    tbl_lair = _compute_group_stats_table(
        df_src=df_src,
        group_cols=["lgs_company_nm", "start_airport_cd", "end_airport_cd"],
        prefix="sp_lair",
        prior_df=pr_lgs,
        prior_join_cols=["lgs_company_nm"],
        smooth_m=50.0,
        include_stage4=False,
    )

    dst_need_cols = sorted({
        "pkg_no",
        "pre_issue_hours",
        "lgs_company_nm",
        "stk_cate_tp_nm",
        "mode_category",
        "operation_type",
        "shpp_chnl",
        "shpp_prvn_nm",
        "shpp_city_nm",
        "shpp_post_no",
        "start_airport_cd",
        "end_airport_cd",
    })
    if is_v5:
        for opt_c in ("business_tp", "route_cat", "weight", "pay_time", "issue_time"):
            if opt_c in df_dst.columns and opt_c not in dst_need_cols:
                dst_need_cols.append(opt_c)

    out = df_dst.select(dst_need_cols).join(pr_lgs, on="lgs_company_nm", how="left")
    out = out.with_columns([
        pl.col(k).fill_null(v).cast(pl.Float32).alias(k) for k, v in g_dict.items()
    ])

    def _fill_cols(
        df_cur: pl.DataFrame,
        prefix: str,
        inc_s4: bool,
        fb_prefix: str | None,
        inc_pre_p50: bool = False,
        inc_weight_p50: bool = False,
    ) -> pl.DataFrame:
        fb = (lambda suf: pl.col(f"{fb_prefix}_{suf}")) if fb_prefix is not None else (lambda suf: pl.col(f"_pr_{suf}"))
        exprs = [
            pl.col(f"{prefix}_{s}").fill_null(fb(s)).cast(pl.Float32).alias(f"{prefix}_{s}")
            for s in ("mean", "std", "p90", "p975")
        ]
        if inc_pre_p50:
            exprs.append(
                pl.col(f"{prefix}_pre_p50").fill_null(pl.col("_pr_pre_p50")).cast(pl.Float32).alias(f"{prefix}_pre_p50")
            )
        if inc_weight_p50:
            exprs.append(
                pl.col(f"{prefix}_weight_p50").fill_null(pl.col("_pr_weight_p50")).cast(pl.Float32).alias(f"{prefix}_weight_p50")
            )
        if inc_s4:
            s4_names = ["rate_3p", "rate_sub", "rate_flt", "rate_cln", "w90", "w95", "l90", "c90", "m90", "m95"]
            if is_v5:
                s4_names.extend(["wfc90", "lflt90", "cport90", "mhub90", "mlm90"])
            for s in s4_names:
                exprs.append(pl.col(f"{prefix}_{s}").fill_null(fb(s)).cast(pl.Float32).alias(f"{prefix}_{s}"))
        df_cur = df_cur.with_columns(exprs)
        df_cur = df_cur.with_columns([
            pl.col(f"{prefix}_tail_gap")
            .fill_null((pl.col(f"{prefix}_p975") - pl.col(f"{prefix}_p90")).clip(lower_bound=0.0))
            .cast(pl.Float32)
            .alias(f"{prefix}_tail_gap")
        ])
        return df_cur

    # 按严格父 -> 子顺序关联，保证未见编码精准回退至最近有效父级！
    out = out.join(tbl_lwm, on=lwm_cols, how="left")
    out = _fill_cols(out, "sp_lwm", inc_s4=True, fb_prefix=None, inc_pre_p50=True)

    # sp_lc & sp_lwc 未见渠道/组合时回退至 sp_lwm（精准拯救 CH_0051 跨境空运 2,961 单！）
    out = out.join(tbl_lc, on=["lgs_company_nm", "shpp_chnl"], how="left")
    out = _fill_cols(out, "sp_lc", inc_s4=True, fb_prefix="sp_lwm", inc_weight_p50=is_v5)

    out = out.join(tbl_lwc, on=lwm_cols + ["shpp_chnl"], how="left")
    out = _fill_cols(out, "sp_lwc", inc_s4=True, fb_prefix="sp_lwm")

    # 机场对回退至 sp_lwm
    out = out.join(tbl_lair, on=["lgs_company_nm", "start_airport_cd", "end_airport_cd"], how="left")
    out = _fill_cols(out, "sp_lair", inc_s4=False, fb_prefix="sp_lwm")

    # 地理三级关联：sp_lp -> sp_lct -> sp_lpo
    out = out.join(tbl_lp, on=["lgs_company_nm", "shpp_prvn_nm"], how="left")
    out = _fill_cols(out, "sp_lp", inc_s4=False, fb_prefix=None)

    out = out.join(tbl_lct, on=["lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm"], how="left")
    out = _fill_cols(out, "sp_lct", inc_s4=False, fb_prefix="sp_lp")

    new_cols: list[str] = []
    prefix_specs: list[tuple[str, bool, bool]] = [
        ("sp_lwm", True, True),
        ("sp_lc", True, False),
        ("sp_lwc", True, False),
        ("sp_lair", False, False),
        ("sp_lp", False, False),
        ("sp_lct", False, False),
    ]

    if include_post_oof:
        tbl_lpo = _compute_group_stats_table(
            df_src=df_src,
            group_cols=["lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm", "shpp_post_no"],
            prefix="sp_lpo",
            prior_df=lct_prior,
            prior_join_cols=["lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm"],
            smooth_m=40.0,
            include_stage4=False,
        )
        out = out.join(tbl_lpo, on=["lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm", "shpp_post_no"], how="left")
        out = _fill_cols(out, "sp_lpo", inc_s4=False, fb_prefix="sp_lct")
        prefix_specs.append(("sp_lpo", False, False))

    for pfx, inc_s4, inc_pre in prefix_specs:
        new_cols.extend([f"{pfx}_mean", f"{pfx}_std", f"{pfx}_p90", f"{pfx}_p975", f"{pfx}_tail_gap"])
        if inc_pre:
            new_cols.append(f"{pfx}_pre_p50")
        if is_v5 and pfx == "sp_lc":
            new_cols.append(f"{pfx}_weight_p50")
        if inc_s4:
            new_cols.extend([
                f"{pfx}_rate_3p",
                f"{pfx}_rate_sub",
                f"{pfx}_rate_flt",
                f"{pfx}_rate_cln",
                f"{pfx}_w90",
                f"{pfx}_w95",
                f"{pfx}_l90",
                f"{pfx}_c90",
                f"{pfx}_m90",
                f"{pfx}_m95",
            ])
            if is_v5:
                new_cols.extend([f"{pfx}_{s}" for s in ("wfc90", "lflt90", "cport90", "mhub90", "mlm90")])

    # 衍生强交互与环节合成特征（全部零日期指纹）
    derived_exprs: list[pl.Expr] = [
        (pl.col("sp_lct_p975") - pl.col("sp_lp_p975")).cast(pl.Float32).alias("sp_city_vs_prvn_p975"),
        (pl.col("sp_lwc_p975") - pl.col("sp_lc_p975")).cast(pl.Float32).alias("sp_wh_vs_chnl_p975"),
        (pl.col("sp_lc_p975") - pl.col("sp_lwm_p975")).cast(pl.Float32).alias("sp_chnl_vs_lwm_p975"),
        (pl.col("sp_lc_w90") + pl.col("sp_lc_l90") + pl.col("sp_lc_c90") + pl.col("sp_lc_m90"))
        .cast(pl.Float32)
        .alias("sp_lc_stage4_sum90"),
        (pl.col("sp_lc_w95") + pl.col("sp_lc_l90") + pl.col("sp_lc_c90") + pl.col("sp_lc_m95"))
        .cast(pl.Float32)
        .alias("sp_lc_stage_p95_sum"),
        (pl.col("sp_lwc_w90") + pl.col("sp_lwc_l90") + pl.col("sp_lwc_c90") + pl.col("sp_lwc_m90"))
        .cast(pl.Float32)
        .alias("sp_lwc_stage4_sum90"),
        (pl.col("sp_lwm_w95") + pl.col("sp_lwm_l90") + pl.col("sp_lwm_c90") + pl.col("sp_lwm_m95"))
        .cast(pl.Float32)
        .alias("sp_lwm_stage_p95_sum"),
        (pl.col("pre_issue_hours") / (pl.col("sp_lwm_pre_p50") + 0.5))
        .clip(0.0, 25.0)
        .cast(pl.Float32)
        .alias("pre_issue_ratio_lwm"),
    ]
    new_cols.extend([
        "sp_city_vs_prvn_p975",
        "sp_wh_vs_chnl_p975",
        "sp_chnl_vs_lwm_p975",
        "sp_lc_stage4_sum90",
        "sp_lc_stage_p95_sum",
        "sp_lwc_stage4_sum90",
        "sp_lwm_stage_p95_sum",
        "pre_issue_ratio_lwm",
    ])
    if include_post_oof:
        derived_exprs.append(
            (pl.col("sp_lpo_p975") - pl.col("sp_lct_p975")).cast(pl.Float32).alias("sp_post_vs_city_p975")
        )
        new_cols.append("sp_post_vs_city_p975")

    out = out.with_columns(derived_exprs)

    if is_v5:
        # V5-1b & V5-1c: targeted interactions, 5 new stage cols on sp_lstart, rec14 drift, 24h wave & anomaly ratios
        tbl_lstart = _compute_group_stats_table(
            df_src=df_src,
            group_cols=["lgs_company_nm", "start_airport_cd"],
            prefix="sp_lstart",
            prior_df=pr_lgs,
            prior_join_cols=["lgs_company_nm"],
            smooth_m=40.0,
            include_stage4=True,
            feature_version=feature_version,
        )
        out = out.join(tbl_lstart, on=["lgs_company_nm", "start_airport_cd"], how="left")
        out = _fill_cols(out, "sp_lstart", inc_s4=True, fb_prefix="sp_lwm")
        new_cols.extend([
            "sp_lstart_mean", "sp_lstart_std", "sp_lstart_p90", "sp_lstart_p975", "sp_lstart_tail_gap",
            "sp_lstart_rate_3p", "sp_lstart_rate_sub", "sp_lstart_rate_flt", "sp_lstart_rate_cln",
            "sp_lstart_w90", "sp_lstart_w95", "sp_lstart_l90", "sp_lstart_c90", "sp_lstart_m90", "sp_lstart_m95",
            "sp_lstart_wfc90", "sp_lstart_lflt90", "sp_lstart_cport90", "sp_lstart_mhub90", "sp_lstart_mlm90",
        ])

        lair_prior = _table_as_prior(tbl_lair, ["lgs_company_nm", "start_airport_cd", "end_airport_cd"], "sp_lair", has_stage4=False)
        tbl_lcair = _compute_group_stats_table(
            df_src=df_src,
            group_cols=["lgs_company_nm", "shpp_chnl", "start_airport_cd", "end_airport_cd"],
            prefix="sp_lcair",
            prior_df=lair_prior,
            prior_join_cols=["lgs_company_nm", "start_airport_cd", "end_airport_cd"],
            smooth_m=35.0,
            include_stage4=False,
        )
        out = out.join(tbl_lcair, on=["lgs_company_nm", "shpp_chnl", "start_airport_cd", "end_airport_cd"], how="left")
        out = _fill_cols(out, "sp_lcair", inc_s4=False, fb_prefix="sp_lair")
        new_cols.extend(["sp_lcair_mean", "sp_lcair_std", "sp_lcair_p90", "sp_lcair_p975", "sp_lcair_tail_gap"])

        if "business_tp" in df_src.columns and "business_tp" in out.columns:
            tbl_lbt = _compute_group_stats_table(
                df_src=df_src, group_cols=["lgs_company_nm", "business_tp"], prefix="sp_lbt",
                prior_df=pr_lgs, prior_join_cols=["lgs_company_nm"], smooth_m=40.0, include_stage4=False,
            )
            out = out.join(tbl_lbt, on=["lgs_company_nm", "business_tp"], how="left")
            out = _fill_cols(out, "sp_lbt", inc_s4=False, fb_prefix=None)
        else:
            out = out.with_columns([
                pl.col(f"_pr_{s}").cast(pl.Float32).alias(f"sp_lbt_{s}") for s in ("mean", "std", "p90", "p975")
            ] + [(pl.col("_pr_p975") - pl.col("_pr_p90")).clip(lower_bound=0.0).cast(pl.Float32).alias("sp_lbt_tail_gap")])
        new_cols.extend(["sp_lbt_mean", "sp_lbt_std", "sp_lbt_p90", "sp_lbt_p975", "sp_lbt_tail_gap"])

        if "route_cat" in df_src.columns and "route_cat" in out.columns:
            tbl_lrc = _compute_group_stats_table(
                df_src=df_src, group_cols=["lgs_company_nm", "route_cat"], prefix="sp_lrc",
                prior_df=pr_lgs, prior_join_cols=["lgs_company_nm"], smooth_m=40.0, include_stage4=False,
            )
            out = out.join(tbl_lrc, on=["lgs_company_nm", "route_cat"], how="left")
            out = _fill_cols(out, "sp_lrc", inc_s4=False, fb_prefix=None)
        else:
            out = out.with_columns([
                pl.col(f"_pr_{s}").cast(pl.Float32).alias(f"sp_lrc_{s}") for s in ("mean", "std", "p90", "p975")
            ] + [(pl.col("_pr_p975") - pl.col("_pr_p90")).clip(lower_bound=0.0).cast(pl.Float32).alias("sp_lrc_tail_gap")])
        new_cols.extend(["sp_lrc_mean", "sp_lrc_std", "sp_lrc_p90", "sp_lrc_p975", "sp_lrc_tail_gap"])

        # Recent-14d drift profiles on 4 key tables
        out = _attach_rec14_drift(out, df_src_rec, lwm_cols, "sp_lwm", smooth_m=40.0)
        out = _attach_rec14_drift(out, df_src_rec, ["lgs_company_nm", "shpp_chnl"], "sp_lc", smooth_m=40.0)
        out = _attach_rec14_drift(out, df_src_rec, ["lgs_company_nm", "start_airport_cd"], "sp_lstart", smooth_m=40.0)
        out = _attach_rec14_drift(out, df_src_rec, ["lgs_company_nm", "shpp_prvn_nm"], "sp_lp", smooth_m=40.0)
        for pfx in ("sp_lwm", "sp_lc", "sp_lstart", "sp_lp"):
            new_cols.extend([f"{pfx}_rec14_p90", f"{pfx}_drift_p90", f"{pfx}_drift_ratio"])

        # (lgs, prvn, issue_dow) offset vs (lgs, prvn)
        if "issue_time" in df_src.columns and "issue_time" in out.columns:
            src_dow = df_src.with_columns(pl.col("issue_time").dt.weekday().cast(pl.Int8).alias("_issue_dow"))
            tbl_lpdow = _compute_group_stats_table(
                df_src=src_dow, group_cols=["lgs_company_nm", "shpp_prvn_nm", "_issue_dow"], prefix="_sp_lpdow",
                prior_df=lp_prior, prior_join_cols=["lgs_company_nm", "shpp_prvn_nm"], smooth_m=30.0, include_stage4=False,
            ).select(["lgs_company_nm", "shpp_prvn_nm", "_issue_dow", "_sp_lpdow_p90"])
            out = (
                out.with_columns(pl.col("issue_time").dt.weekday().cast(pl.Int8).alias("_issue_dow"))
                .join(tbl_lpdow, on=["lgs_company_nm", "shpp_prvn_nm", "_issue_dow"], how="left")
                .with_columns(
                    (pl.col("_sp_lpdow_p90").fill_null(pl.col("sp_lp_p90")) - pl.col("sp_lp_p90"))
                    .cast(pl.Float32)
                    .alias("sp_lpdow_p90_diff")
                )
                .drop(["_issue_dow", "_sp_lpdow_p90"])
            )
        else:
            out = out.with_columns(pl.lit(0.0, dtype=pl.Float32).alias("sp_lpdow_p90_diff"))
        new_cols.append("sp_lpdow_p90_diff")

        # 24h rigid cutoff wave encoding + (lgs, stk, wave_bin) offset
        if "issue_time" in out.columns:
            ih = pl.col("issue_time").dt.hour().cast(pl.Float32)
            ph = (pl.col("pay_time").dt.hour().cast(pl.Float32) if "pay_time" in out.columns else ih)
            two_pi = float(2.0 * np.pi / 24.0)
            out = out.with_columns([
                (ih * two_pi).sin().cast(pl.Float32).alias("issue_hour_sin"),
                (ih * two_pi).cos().cast(pl.Float32).alias("issue_hour_cos"),
                (ph * two_pi).sin().cast(pl.Float32).alias("pay_hour_sin"),
                (ph * two_pi).cos().cast(pl.Float32).alias("pay_hour_cos"),
                (pl.col("issue_time").dt.hour() // 6).cast(pl.Int8).alias("issue_wave_bin"),
            ])
            if "issue_time" in df_src.columns:
                src_w = df_src.with_columns((pl.col("issue_time").dt.hour() // 6).cast(pl.Int8).alias("issue_wave_bin"))
                tbl_ls_base = _compute_group_stats_table(
                    df_src=src_w, group_cols=["lgs_company_nm", "stk_cate_tp_nm"], prefix="_ls_base",
                    prior_df=pr_lgs, prior_join_cols=["lgs_company_nm"], smooth_m=40.0,
                )
                ls_prior = _table_as_prior(tbl_ls_base, ["lgs_company_nm", "stk_cate_tp_nm"], "_ls_base", has_stage4=False)
                tbl_lsw = _compute_group_stats_table(
                    df_src=src_w, group_cols=["lgs_company_nm", "stk_cate_tp_nm", "issue_wave_bin"], prefix="_lsw",
                    prior_df=ls_prior, prior_join_cols=["lgs_company_nm", "stk_cate_tp_nm"], smooth_m=30.0,
                ).select(["lgs_company_nm", "stk_cate_tp_nm", "issue_wave_bin", "_lsw_mean", "_lsw_p90"])
                out = (
                    out.join(tbl_ls_base.select(["lgs_company_nm", "stk_cate_tp_nm", "_ls_base_mean", "_ls_base_p90"]), on=["lgs_company_nm", "stk_cate_tp_nm"], how="left")
                    .join(tbl_lsw, on=["lgs_company_nm", "stk_cate_tp_nm", "issue_wave_bin"], how="left")
                    .with_columns([
                        (pl.col("_lsw_mean").fill_null(pl.col("_ls_base_mean").fill_null(pl.col("_pr_mean"))) - pl.col("_ls_base_mean").fill_null(pl.col("_pr_mean")))
                        .cast(pl.Float32).alias("sp_lsw_wave_mean_diff"),
                        (pl.col("_lsw_p90").fill_null(pl.col("_ls_base_p90").fill_null(pl.col("_pr_p90"))) - pl.col("_ls_base_p90").fill_null(pl.col("_pr_p90")))
                        .cast(pl.Float32).alias("sp_lsw_wave_p90_diff"),
                    ])
                    .drop(["_ls_base_mean", "_ls_base_p90", "_lsw_mean", "_lsw_p90"])
                )
            else:
                out = out.with_columns([
                    pl.lit(0.0, dtype=pl.Float32).alias("sp_lsw_wave_mean_diff"),
                    pl.lit(0.0, dtype=pl.Float32).alias("sp_lsw_wave_p90_diff"),
                ])
            out = out.with_columns(pl.col("issue_wave_bin").cast(pl.Float32).alias("issue_wave_bin"))
        else:
            out = out.with_columns([
                pl.lit(0.0, dtype=pl.Float32).alias("issue_hour_sin"),
                pl.lit(1.0, dtype=pl.Float32).alias("issue_hour_cos"),
                pl.lit(0.0, dtype=pl.Float32).alias("pay_hour_sin"),
                pl.lit(1.0, dtype=pl.Float32).alias("pay_hour_cos"),
                pl.lit(0.0, dtype=pl.Float32).alias("issue_wave_bin"),
                pl.lit(0.0, dtype=pl.Float32).alias("sp_lsw_wave_mean_diff"),
                pl.lit(0.0, dtype=pl.Float32).alias("sp_lsw_wave_p90_diff"),
            ])
        new_cols.extend([
            "issue_hour_sin", "issue_hour_cos", "pay_hour_sin", "pay_hour_cos",
            "issue_wave_bin", "sp_lsw_wave_mean_diff", "sp_lsw_wave_p90_diff",
        ])

        # Stuck-in-warehouse & heavy-weight relative anomaly ratios
        wt_expr = (
            (pl.col("weight").clip(lower_bound=0.0) / (pl.col("sp_lc_weight_p50") + 1.0)).clip(0.0, 50.0)
            if "weight" in out.columns else pl.lit(1.0)
        )
        out = out.with_columns([
            (pl.col("pre_issue_hours") / (pl.col("sp_lwm_pre_p50") + 0.5)).clip(0.0, 50.0).cast(pl.Float32).alias("pre_issue_rel_ratio"),
            wt_expr.cast(pl.Float32).alias("weight_rel_ratio"),
        ])
        new_cols.extend(["pre_issue_rel_ratio", "weight_rel_ratio"])

    return out.select(["pkg_no"] + new_cols), new_cols


def compute_causal_pkg_features(
    df_pool: pl.DataFrame,
    target_pkgs: pl.DataFrame,
    missing_start_air_id: int,
    missing_end_air_id: int,
    combined_flag_id: int,
    include_repeat_v5: bool = False,
) -> tuple[pl.DataFrame, list[str]]:
    """计算多包裹特征，历史包裹必须严格早于当前流入时刻。

    df_pool 必须仅包含截至当前 split 上界（如 val_end）的数据，且绝对不读取任何 sign_time 或 43 列阶段时间！
    """
    t0 = time.time()
    use_hash = (
        "post_raw_hash" in df_pool.columns
        and bool((df_pool["post_raw_hash"].fill_null(0) != 0).any())
    )
    post_key = "post_raw_hash" if use_hash else "shpp_post_no"
    sel_cols = [
        "pkg_no",
        "shpp_post_no",
        "pay_time",
        "issue_time",
        "weight",
        "stk_cate_tp_nm",
        "start_airport_cd",
        "end_airport_cd",
        "combine_flag",
    ]
    if "post_raw_hash" in df_pool.columns:
        sel_cols.append("post_raw_hash")

    base = target_pkgs.select(["pkg_no"]).join(
        df_pool.select(sel_cols),
        on="pkg_no",
        how="left",
    )

    # 1) 显式物理空运拓扑 & 合包标志
    base = base.with_columns([
        (
            (~pl.col("start_airport_cd").is_in([0, missing_start_air_id]))
            & (~pl.col("end_airport_cd").is_in([0, missing_end_air_id]))
        )
        .fill_null(False)
        .cast(pl.Float32)
        .alias("has_air_route"),
        (pl.col("combine_flag") == combined_flag_id)
        .fill_null(False)
        .cast(pl.Float32)
        .alias("is_combined_pkg"),
    ])

    # 2) 仅对非空/有效且在 df_pool 中出现 >=2 次的邮编计算严格因果前缀/24h 多包裹特征
    valid_post_expr = (pl.col(post_key) != 0) if use_hash else (pl.col(post_key) > 0)
    hot_posts = (
        df_pool.filter(valid_post_expr)
        .group_by(post_key)
        .agg(pl.len().alias("_cnt"))
        .filter(pl.col("_cnt") >= 2)
        .select(post_key)
    )
    pool_hot = df_pool.join(hot_posts, on=post_key, how="inner")

    if len(pool_hot) > 0:
        # 同秒只加回当前包裹自身。
        pay_ts_agg = (
            pool_hot.group_by([post_key, "pay_time", "issue_time"])
            .agg(pl.len().cast(pl.Int32).alias("_k"))
            .sort([post_key, "pay_time", "issue_time"])
            .with_columns(
                (pl.col("_k").cum_sum().over([post_key, "pay_time"]) - pl.col("_k") + 1)
                .alias("_same_pay_seen_cnt")
            )
            .select([post_key, "pay_time", "issue_time", "_same_pay_seen_cnt"])
        )

        # 2b) 过去 24h 内同邮编入仓密度 & 总重 & 严格早于当前 issue_time 的历史复购累计次数
        ts_24h_src = (
            pool_hot.group_by([post_key, "issue_time"])
            .agg([
                pl.len().cast(pl.Int32).alias("_n_ts"),
                pl.col("weight").clip(lower_bound=0.0).cast(pl.Float64).sum().alias("_w_ts"),
            ])
            .sort([post_key, "issue_time"])
        )
        ts_prior = ts_24h_src.with_columns(
            (pl.col("_n_ts").cum_sum().over(post_key) - pl.col("_n_ts"))
            .clip(lower_bound=0)
            .cast(pl.Int32)
            .alias("_hist_prior_cnt")
        ).select([post_key, "issue_time", "_hist_prior_cnt"])

        ts_24h = (
            ts_24h_src.rolling(index_column="issue_time", period="24h", group_by=post_key, closed="left")
            .agg([
                pl.col("_n_ts").sum().alias("_c24"),
                pl.col("_w_ts").sum().alias("_w24"),
            ])
        )

        # 2c) 过去 24h 同邮编 + 同仓库入仓数，用来推导跨仓拆单包裹数 (_c24 - _c24_wh)
        ts_wh_24h_src = (
            pool_hot.group_by([post_key, "stk_cate_tp_nm", "issue_time"])
            .agg(pl.len().cast(pl.Int32).alias("_n_wh_ts"))
            .sort([post_key, "stk_cate_tp_nm", "issue_time"])
        )
        ts_wh_24h = (
            ts_wh_24h_src.rolling(
                index_column="issue_time", period="24h", group_by=[post_key, "stk_cate_tp_nm"], closed="left"
            )
            .agg(pl.col("_n_wh_ts").sum().alias("_c24_same_wh"))
        )

        base = (
            base.join(pay_ts_agg, on=[post_key, "pay_time", "issue_time"], how="left")
            .join(ts_24h, on=[post_key, "issue_time"], how="left")
            .join(ts_prior, on=[post_key, "issue_time"], how="left")
            .join(ts_wh_24h, on=[post_key, "stk_cate_tp_nm", "issue_time"], how="left")
            .with_columns(
                (pl.col("_c24").fill_null(0) + 1).alias("_c24"),
                (pl.col("_w24").fill_null(0.0) + pl.col("weight").clip(lower_bound=0.0)).alias("_w24"),
                (pl.col("_c24_same_wh").fill_null(0) + 1).alias("_c24_same_wh"),
                pl.col("_hist_prior_cnt").fill_null(0).alias("_hist_prior_cnt"),
            )
        )
    else:
        base = base.with_columns([
            pl.lit(1, dtype=pl.Int32).alias("_same_pay_seen_cnt"),
            pl.lit(1, dtype=pl.Int32).alias("_c24"),
            pl.col("weight").clip(lower_bound=0.0).cast(pl.Float64).alias("_w24"),
            pl.lit(1, dtype=pl.Int32).alias("_c24_same_wh"),
            pl.lit(0, dtype=pl.Int32).alias("_hist_prior_cnt"),
        ])

    # 对无效邮编或单次邮编安全填充自身默认值
    c_pay = pl.when(valid_post_expr).then(pl.col("_same_pay_seen_cnt").fill_null(1)).otherwise(1).clip(lower_bound=1)
    c_24 = pl.when(valid_post_expr).then(pl.col("_c24").fill_null(1)).otherwise(1).clip(lower_bound=1)
    w_24 = (
        pl.when(valid_post_expr)
        .then(pl.col("_w24").fill_null(pl.col("weight").clip(lower_bound=0.0)))
        .otherwise(pl.col("weight").clip(lower_bound=0.0))
        .clip(lower_bound=0.0)
    )
    c_24_same_wh = (
        pl.when(valid_post_expr).then(pl.col("_c24_same_wh").fill_null(1)).otherwise(1).clip(lower_bound=1)
    )
    c_24_diff_wh = (c_24 - c_24_same_wh).clip(lower_bound=0)
    c_hist_prior = pl.when(valid_post_expr).then(pl.col("_hist_prior_cnt").fill_null(0)).otherwise(0).clip(lower_bound=0)

    out_exprs = [
        c_pay.cast(pl.Float32).log1p().alias("same_pay_post_seen_cnt_log1p"),
        c_24.cast(pl.Float32).log1p().alias("same_post_24h_cnt_log1p"),
        w_24.cast(pl.Float32).log1p().alias("same_post_24h_weight_log1p"),
        c_24_diff_wh.cast(pl.Float32).log1p().alias("same_post_24h_diff_wh_cnt_log1p"),
    ]
    causal_cols = [
        "has_air_route",
        "is_combined_pkg",
        "same_pay_post_seen_cnt_log1p",
        "same_post_24h_cnt_log1p",
        "same_post_24h_weight_log1p",
        "same_post_24h_diff_wh_cnt_log1p",
    ]
    if include_repeat_v5:
        out_exprs.extend([
            c_hist_prior.cast(pl.Float32).log1p().alias("post_hist_prior_cnt_log1p"),
            (pl.col("weight").clip(lower_bound=0.0) / (w_24 + 1e-3)).clip(0.0, 1.0).cast(pl.Float32).alias("same_post_weight_share"),
        ])
        causal_cols.extend(["post_hist_prior_cnt_log1p", "same_post_weight_share"])

    out = base.with_columns(out_exprs).select(["pkg_no"] + causal_cols)
    out = target_pkgs.select("pkg_no").join(out, on="pkg_no", how="left").with_columns([
        pl.col(c).fill_null(0.0).cast(pl.Float32).alias(c) for c in causal_cols
    ])
    print(f"[CAUSAL PKG FEATS] rows={len(out):,}, cols={len(causal_cols)}, elapsed={time.time()-t0:.1f}s", flush=True)
    return out, causal_cols


def attach_forward_spatial_profiles(
    targets: pl.DataFrame,
    history: pl.DataFrame,
    cutoff_dt: datetime,
    snapshot_every: str,
    include_post_oof: bool = True,
    feature_version: str = "v2",
) -> tuple[pl.DataFrame, list[str]]:
    """按决策时点向前查历史，切分后的包裹统一使用切分前的画像。"""
    stage_vals = SPATIAL_STAGE_VALUES_V5 if feature_version == "v5" else SPATIAL_STAGE_VALUES
    batches = targets.with_columns(
        pl.when(pl.col("issue_time") >= cutoff_dt)
        .then(pl.lit(cutoff_dt))
        .otherwise(pl.col("issue_time").dt.truncate(snapshot_every))
        .alias("_history_before")
    )
    parts: list[pl.DataFrame] = []
    columns: list[str] = []
    for (before,), batch in batches.group_by("_history_before"):
        source = history.filter((pl.col("sign_time") < before) & (pl.col("issue_time") < before))
        source = source.with_columns([
            pl.when(pl.col(STAGE_VISIBLE_COLS[value]) < before).then(pl.col(value)).alias(value)
            for value in stage_vals
            if value in source.columns
        ]).with_columns(
            pl.col("l_linehaul_h").is_not_null().cast(pl.Float32).alias("has_flight_obs"),
            pl.col("c_clear_h").is_not_null().cast(pl.Float32).alias("has_customs_obs"),
        )
        source_rec = (
            source.filter(pl.col("sign_time") >= (before - timedelta(days=14)))
            if feature_version == "v5"
            else None
        )
        part, columns = _attach_all_spatial_tables(
            batch, source, include_post_oof=include_post_oof, df_src_rec=source_rec, feature_version=feature_version,
        )
        parts.append(part)
    return pl.concat(parts, how="vertical"), columns


def get_spatial_oof_cache_paths(
    split_name: str,
    artifacts_dir: Path,
    cutoff_dt: datetime,
    p_obs_min: float = 0.96,
    cache_subdir: str = "spatial_oof_v2",
    drop_anomalous_dates: list[str] | None = None,
    include_post_oof: bool = True,
    split_end_dt: datetime | None = None,
    snapshot_every: str = "1w",
    burnin_days: int = 0,
    feature_version: str = "v2",
) -> tuple[Path, Path, str]:
    """解析零日期指纹空间 OOF 缓存路径（不触发任何大表加载）。"""
    drop_list = sorted(set(str(x).strip() for x in (drop_anomalous_dates or []) if str(x).strip()))
    drop_tag = "nodrop" if not drop_list else ("drop_" + "_".join(d.replace("-", "") for d in drop_list))
    post_tag = "post1" if include_post_oof else "post0"
    burnin = max(0, int(burnin_days))
    burn_tag = f"_burn{burnin}" if burnin > 0 else ""
    ver_tag = f"_{feature_version}" if feature_version != "v2" else ""
    cutoff_tag = cutoff_dt.strftime("%Y%m%d%H%M%S")
    end_tag = split_end_dt.strftime("%Y%m%d%H%M%S") if split_end_dt else "test"
    files = [
        artifacts_dir / "train_core.parquet", artifacts_dir / "stage_events_clean.parquet",
        artifacts_dir / f"features/feat_{split_name}_train.parquet",
        artifacts_dir / f"features/feat_{split_name}_target.parquet",
    ]
    if split_name == "full_test":
        files.append(artifacts_dir / "test_core.parquet")
    stats = [path.stat() for path in files]
    data_tag = hashlib.sha256(repr([(f.st_size, f.st_mtime_ns) for f in stats]).encode()).hexdigest()[:12]
    cache_tag = f"{CAUSAL_PROFILE_VERSION}{ver_tag}_{data_tag}_{cutoff_tag}_{end_tag}_{snapshot_every}_{p_obs_min:g}_{drop_tag}_{post_tag}{burn_tag}"

    cache_dir = artifacts_dir / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_cache = cache_dir / f"sp_{split_name}_{cache_tag}_train.parquet"
    tg_cache = cache_dir / f"sp_{split_name}_{cache_tag}_target.parquet"
    return tr_cache, tg_cache, cache_tag


def build_or_load_spatial_oof(
    split_name: str,
    artifacts_dir: Path,
    cutoff_dt: datetime,
    p_obs_min: float = 0.96,
    force: bool = False,
    cache_subdir: str = "spatial_oof_v2",
    drop_anomalous_dates: list[str] | None = None,
    include_post_oof: bool = True,
    split_end_dt: datetime | None = None,
    snapshot_every: str = "1w",
    burnin_days: int = 0,
    load_train_df: bool = True,
    feature_version: str = "v2",
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """为指定切分 (val_clean / val_main / full_test) 构造或加载零日期指纹 V2/V5 空间 OOF 画像与因果多包裹特征。"""
    tr_cache, tg_cache, cache_tag = get_spatial_oof_cache_paths(
        split_name=split_name,
        artifacts_dir=artifacts_dir,
        cutoff_dt=cutoff_dt,
        p_obs_min=p_obs_min,
        cache_subdir=cache_subdir,
        drop_anomalous_dates=drop_anomalous_dates,
        include_post_oof=include_post_oof,
        split_end_dt=split_end_dt,
        snapshot_every=snapshot_every,
        burnin_days=burnin_days,
        feature_version=feature_version,
    )

    drop_list = sorted(set(str(x).strip() for x in (drop_anomalous_dates or []) if str(x).strip()))
    burnin = max(0, int(burnin_days))

    if (not force) and tr_cache.exists() and tg_cache.exists():
        df_tg = pl.read_parquet(tg_cache)
        cols = [c for c in df_tg.columns if c != "pkg_no"]
        df_tr = pl.read_parquet(tr_cache) if load_train_df else pl.read_parquet(tr_cache, columns=["pkg_no"])
        print(
            f"[SPATIAL {feature_version.upper()} CACHE HIT] {split_name} ({cache_tag}): train={len(df_tr):,}, target={len(df_tg):,}, n_feat={len(cols)}",
            flush=True,
        )
        return df_tr, df_tg, cols

    t0 = time.time()
    is_v5 = feature_version == "v5"
    feat_dir = artifacts_dir / "features"
    req_cols = [
        "pkg_no",
        "pre_issue_hours",
        "lgs_company_nm",
        "shpp_chnl",
        "stk_cate_tp_nm",
        "mode_category",
        "operation_type",
        "shpp_prvn_nm",
        "shpp_city_nm",
        "start_airport_cd",
        "end_airport_cd",
    ]
    if is_v5:
        req_cols.extend(["business_tp", "route_cat", "weight"])
    df_tr_base = (
        pl.scan_parquet(feat_dir / f"feat_{split_name}_train.parquet")
        .filter(pl.col("p_obs") >= p_obs_min)
        .select(req_cols + ["y_rem_hours"])
        .collect()
    )
    df_tg_base = (
        pl.scan_parquet(feat_dir / f"feat_{split_name}_target.parquet")
        .select(req_cols)
        .collect()
    )

    # 读取 train_core / test_core 基础元数据（邮编、时间、仓库/机场/合包 + V5 post_raw_hash）
    tr_schema_names = set(pl.scan_parquet(artifacts_dir / "train_core.parquet").collect_schema().names())
    core_cols = [
        "pkg_no",
        "shpp_post_no",
        "pay_time",
        "issue_time",
        "weight",
        "stk_cate_tp_nm",
        "start_airport_cd",
        "end_airport_cd",
        "combine_flag",
        "sign_time",
    ]
    if "post_raw_hash" in tr_schema_names:
        core_cols.append("post_raw_hash")
    tr_core = pl.scan_parquet(artifacts_dir / "train_core.parquet").select(core_cols).collect()
    df_tr_base = (
        df_tr_base.join(tr_core.select(["pkg_no", "shpp_post_no", "pay_time", "issue_time", "sign_time"]), on="pkg_no", how="left")
        .with_columns(pl.col("shpp_post_no").fill_null(0).cast(pl.Int32))
    )
    is_uncensored_split = (split_name == "full_test") or split_name.endswith("_uncens")
    train_allowed = (pl.col("pay_time") < cutoff_dt) & pl.col("sign_time").is_not_null()
    if not is_uncensored_split:
        train_allowed = train_allowed & (pl.col("sign_time") < cutoff_dt)
    if df_tr_base.filter(~train_allowed.fill_null(False)).height:
        raise ValueError(f"{split_name} 特征缓存包含不符合训练切分的样本")

    # 仅对训练侧剔除配置指定的异常日（绝不触碰验证集或测试集！）
    if drop_list:
        n_before = len(df_tr_base)
        df_tr_base = df_tr_base.filter(~pl.col("pay_time").dt.strftime("%Y-%m-%d").is_in(drop_list))
        print(
            f"[SPATIAL {feature_version.upper()}] {split_name}: 训练集剔除异常日 {drop_list}: {n_before:,} -> {len(df_tr_base):,}",
            flush=True,
        )
    # 仅对监督训练行剔除冷启动早期窗口（history 仍保留首日起全部历史包裹！）
    if burnin > 0:
        n_before = len(df_tr_base)
        data_start = tr_core.filter(pl.col("pay_time") < cutoff_dt)["issue_time"].min()
        if data_start is not None:
            burnin_dt = data_start + timedelta(days=burnin)
            df_tr_base = df_tr_base.filter(pl.col("issue_time") >= burnin_dt)
            print(
                f"[SPATIAL {feature_version.upper()}] {split_name}: 剔除前 {burnin} 天冷启动训练行 (>={burnin_dt}): {n_before:,} -> {len(df_tr_base):,}",
                flush=True,
            )
    if not is_v5:
        df_tr_base = df_tr_base.drop("pay_time")

    tg_join_cols = ["pkg_no", "shpp_post_no", "issue_time"] + (["pay_time"] if is_v5 else [])
    if split_name == "full_test":
        te_schema_names = set(pl.scan_parquet(artifacts_dir / "test_core.parquet").collect_schema().names())
        te_cols = [c for c in core_cols if c != "sign_time" and c in te_schema_names]
        te_core = pl.scan_parquet(artifacts_dir / "test_core.parquet").select(te_cols).collect()
        if "post_raw_hash" in core_cols and "post_raw_hash" not in te_core.columns:
            te_core = te_core.with_columns(pl.lit(0, dtype=pl.Int64).alias("post_raw_hash"))
        tg_post = te_core.select(tg_join_cols)
        df_pool = pl.concat([tr_core.drop("sign_time"), te_core.select([c for c in core_cols if c != "sign_time"])], how="vertical")
        del te_core
    else:
        tg_post = tr_core.select(tg_join_cols)
        if split_end_dt is not None:
            df_pool = tr_core.filter(pl.col("pay_time") <= pl.lit(split_end_dt))
        else:
            df_pool = tr_core

    df_tg_base = df_tg_base.join(tg_post, on="pkg_no", how="left").with_columns(
        pl.col("shpp_post_no").fill_null(0).cast(pl.Int32)
    )
    del tr_core, tg_post
    gc.collect()

    # 读取动态类别编码 ID（防未来延展编码偏移）
    cat_maps_raw = json.loads((artifacts_dir / "category_maps.json").read_text(encoding="utf-8"))
    cat_maps = cat_maps_raw.get("maps", cat_maps_raw)
    missing_start_id = int(cat_maps.get("start_airport_cd", {}).get("MISSING", 1))
    missing_end_id = int(cat_maps.get("end_airport_cd", {}).get("MISSING", 8))
    combined_flag_id = int(cat_maps.get("combine_flag", {}).get("CF_0001", 1))

    # 计算严格因果决策时多包裹特征（对训练侧和目标侧一起提取后拆分）
    all_target_pkgs = pl.concat([df_tr_base.select("pkg_no"), df_tg_base.select("pkg_no")], how="vertical").unique()
    df_causal, causal_cols = compute_causal_pkg_features(
        df_pool=df_pool,
        target_pkgs=all_target_pkgs,
        missing_start_air_id=missing_start_id,
        missing_end_air_id=missing_end_id,
        combined_flag_id=combined_flag_id,
        include_repeat_v5=is_v5,
    )
    del df_pool, all_target_pkgs
    gc.collect()

    stage_vals = SPATIAL_STAGE_VALUES_V5 if is_v5 else SPATIAL_STAGE_VALUES
    stage_cols = list(dict.fromkeys(STAGE_VISIBLE_COLS[value] for value in stage_vals))
    ev_schema_names = set(pl.scan_parquet(artifacts_dir / "stage_events_clean.parquet").collect_schema().names())
    stage_vals_avail = tuple(v for v in stage_vals if v in ev_schema_names)
    stage_cols_avail = list(dict.fromkeys(STAGE_VISIBLE_COLS[v] for v in stage_vals_avail if STAGE_VISIBLE_COLS[v] in ev_schema_names))
    history = (
        pl.scan_parquet(artifacts_dir / "train_core.parquet")
        .filter((pl.col("sign_time") < cutoff_dt) & (pl.col("pay_time") < cutoff_dt))
        .select(req_cols + ["shpp_post_no", "issue_time", "sign_time", "y_rem_hours"])
        .join(
            pl.scan_parquet(artifacts_dir / "stage_events_clean.parquet")
            .select(["pkg_no", *stage_vals_avail, *stage_cols_avail]),
            on="pkg_no", how="left",
        )
        .collect()
    )
    dst_fields = req_cols + ["shpp_post_no", "issue_time"] + (["pay_time"] if is_v5 else [])
    targets = pl.concat([df_tr_base.select(dst_fields), df_tg_base.select(dst_fields)], how="vertical")
    profiles, sp_cols = attach_forward_spatial_profiles(
        targets, history, cutoff_dt, snapshot_every, include_post_oof, feature_version=feature_version,
    )
    del history, targets
    gc.collect()
    profiles = profiles.join(df_causal, on="pkg_no", how="left", validate="1:1")
    df_sp_train = df_tr_base.select("pkg_no").join(profiles, on="pkg_no", how="left", maintain_order="left")
    df_sp_target = df_tg_base.select("pkg_no").join(profiles, on="pkg_no", how="left", maintain_order="left")
    del profiles, df_causal, df_tr_base, df_tg_base
    gc.collect()

    all_sp_cols = sp_cols + causal_cols

    # 确认每个包裹恰有一组有限的画像。
    for name, d in [("train", df_sp_train), ("target", df_sp_target)]:
        for c in all_sp_cols:
            if not bool(d[c].is_finite().fill_null(False).all()):
                raise ValueError(f"{split_name}/{name} 画像列 {c} 含空值或非有限值")

    df_sp_train.write_parquet(tr_cache, compression="zstd")
    df_sp_target.write_parquet(tg_cache, compression="zstd")
    print(
        f"[SPATIAL V2 OOF OK] {split_name} ({cache_tag}): train={len(df_sp_train):,}, target={len(df_sp_target):,}, "
        f"n_feat={len(all_sp_cols)} (sp={len(sp_cols)}, causal={len(causal_cols)}), elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return df_sp_train, df_sp_target, all_sp_cols
