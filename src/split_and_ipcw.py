"""Phase 1 / T03: 双 9 天锚点防截尾验证切分与成熟度 IPCW 逆截尾概率权重估计。

严格遵守红线 4（验证切分防乐观铁律）：
  - 训练侧严格限定 pay_time < t_c 且 sign_time < t_c；
  - 验证侧保留该 pay_time 9 天窗口内的 100% 全部包裹真值（含 sign_time >= t_c 慢件）。

产出:
  - artifacts/val_clean_truth.csv      (pkg_no,lgs_company_nm,y_total_hours)
  - artifacts/val_main_truth.csv       (pkg_no,lgs_company_nm,y_total_hours)
  - artifacts/split_ipcw_val_clean.parquet
  - artifacts/split_ipcw_val_main.parquet
  - artifacts/split_ipcw_full.parquet
  - artifacts/ipcw_summary.json
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.sync_checkpoint import load_config, resolve_runtime_paths


def _parse_ts(ts_str: str) -> datetime:
    return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")


def _fit_carrier_cdfs(
    df_mature: pl.DataFrame,
    group_col: str,
    target_col: str,
    min_carrier_n: int = 200,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """在早期完全成熟队列上拟合全局及分服务商经验 CDF（已排序数组）。"""
    global_sorted = np.sort(df_mature[target_col].to_numpy().astype(np.float64))
    carrier_cdfs: dict[str, np.ndarray] = {}
    for g_val, sub in df_mature.group_by(group_col):
        g_name = str(g_val[0]) if isinstance(g_val, tuple) else str(g_val)
        arr = np.sort(sub[target_col].to_numpy().astype(np.float64))
        if len(arr) >= min_carrier_n:
            carrier_cdfs[g_name] = arr
        else:
            carrier_cdfs[g_name] = global_sorted
    return global_sorted, carrier_cdfs


def _compute_ipcw_for_train_pool(
    df_train_pool: pl.DataFrame,
    cutoff_dt: datetime,
    pay_col: str,
    group_col: str,
    global_cdf: np.ndarray,
    carrier_cdfs: dict[str, np.ndarray],
    min_obs_prob: float,
    prob_clip_min: float,
    max_weight: float,
) -> pl.DataFrame:
    """对给定训练池计算可观测窗口 H_i、完结概率 p_obs_i、成熟度掩码及归一化 IPCW 权重。"""
    H_arr = (
        df_train_pool.select(
            ((pl.lit(cutoff_dt).cast(pl.Datetime("ms")) - pl.col(pay_col)).dt.total_seconds() / 3600.0)
            .clip(lower_bound=0.0)
            .alias("H_hours")
        )["H_hours"]
        .to_numpy()
        .astype(np.float64)
    )
    groups = df_train_pool[group_col].to_numpy()
    p_obs = np.empty(len(H_arr), dtype=np.float64)

    for g_name in np.unique(groups):
        mask = groups == g_name
        cdf_arr = carrier_cdfs.get(str(g_name), global_cdf)
        idx = np.searchsorted(cdf_arr, H_arr[mask], side="right")
        p_obs[mask] = idx / float(len(cdf_arr))

    is_mature = p_obs >= min_obs_prob
    w_raw = np.minimum(1.0 / np.maximum(p_obs, prob_clip_min), max_weight)
    # 成熟子集内做均值归一（保持有效学习率不变），非成熟样本权重记为 0（供消融实验灵活选择）
    if is_mature.sum() > 0:
        mature_mean = float(w_raw[is_mature].mean())
        w_norm = w_raw / mature_mean
    else:
        w_norm = np.ones_like(w_raw)

    assert np.isfinite(p_obs).all(), "p_obs 存在非有限值"
    assert np.isfinite(w_norm).all() and (w_norm > 0).all(), "ipcw_weight 存在 NaN/inf/<=0"

    return pl.DataFrame(
        {
            "pkg_no": df_train_pool["pkg_no"],
            "H_hours": H_arr.astype(np.float32),
            "p_obs": p_obs.astype(np.float32),
            "is_mature": is_mature.astype(np.uint8),
            "ipcw_weight": w_norm.astype(np.float32),
        }
    )


def run_split_and_ipcw(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    paths = resolve_runtime_paths(cfg)
    dc = cfg["data_contract"]
    splits_cfg = cfg["splits"]
    ipcw_cfg = cfg["ipcw"]
    artifacts_dir = paths["artifacts_dir"]

    train_pq = artifacts_dir / "train_core.parquet"
    if not train_pq.is_file():
        raise FileNotFoundError(f"请先运行 preprocess.py 生成 {train_pq}")

    pay_col = dc["pay_time_col"]
    sign_col = dc["sign_time_col"]
    target_col = dc["target_col"]
    group_str_col = "lgs_company_nm_str"

    df = pl.read_parquet(
        train_pq,
        columns=[dc["id_col"], group_str_col, pay_col, sign_col, target_col],
    )
    t_snap = df[sign_col].max()
    assert t_snap is not None, "sign_time 最大值为空"

    # 1. 在早期完全成熟队列（08-01 ~ 08-18）拟合服务商经验完成分布 CDF
    m_start = _parse_ts(splits_cfg["mature_cdf_start"])
    m_end = _parse_ts(splits_cfg["mature_cdf_end"])
    df_mature_base = df.filter((pl.col(pay_col) >= m_start) & (pl.col(pay_col) <= m_end))
    # 核验早期队列距离每个切分点都足够成熟；注意对于 val_clean (t_c=09-03)，
    # 必须严格使用 sign_time < t_c 拟合 CDF 还是仅用该切分点可见的成熟队列？
    # 严守零泄漏铁律：每个切分点拟合 CDF 时也严格过滤 sign_time < t_c！

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        "T_snap": str(t_snap),
        "mature_cdf_window": [splits_cfg["mature_cdf_start"], splits_cfg["mature_cdf_end"]],
        "ipcw_params": ipcw_cfg,
        "splits": {},
    }

    for split_name in ("val_early", "val_clean", "val_main"):
        if split_name not in splits_cfg:
            continue
        sc = splits_cfg[split_name]
        t_c = _parse_ts(sc["cutoff"])
        v_start = _parse_ts(sc["val_start"])
        v_end = _parse_ts(sc["val_end"])

        # 训练池：pay_time < t_c 且严格 sign_time < t_c
        df_tr_pool = df.filter((pl.col(pay_col) < t_c) & (pl.col(sign_col) < t_c))
        # 验证集：pay_time ∈ [v_start, v_end] 的 100% 全量包裹（绝对不过滤 sign_time！）
        df_val = df.filter((pl.col(pay_col) >= v_start) & (pl.col(pay_col) <= v_end))

        # 铁律硬断言
        leaked_cnt = int(df_tr_pool.filter(pl.col(sign_col) >= t_c).height)
        assert leaked_cnt == 0, f"[{split_name}] 严重违规：训练侧存在 {leaked_cnt} 条 sign_time >= t_c 样本！"
        val_slow_after_tc = int(df_val.filter(pl.col(sign_col) >= t_c).height)
        assert val_slow_after_tc > 0, f"[{split_name}] 验证集异常：未包含 sign_time >= t_c 的慢件！"

        # 导出标准真值表供 tools/score.py 直接调用
        truth_path = artifacts_dir / f"{split_name}_truth.csv"
        df_val.select(
            pl.col(dc["id_col"]).alias("pkg_no"),
            pl.col(group_str_col).alias("lgs_company_nm"),
            pl.col(target_col).alias("y_total_hours"),
        ).write_csv(truth_path)

        # 用截至 t_c 严格可见的早期队列拟合 CDF（零泄漏）
        df_cdf_src = df_mature_base.filter(pl.col(sign_col) < t_c)
        global_cdf, carrier_cdfs = _fit_carrier_cdfs(df_cdf_src, group_str_col, target_col)

        ipcw_df = _compute_ipcw_for_train_pool(
            df_tr_pool,
            cutoff_dt=t_c,
            pay_col=pay_col,
            group_col=group_str_col,
            global_cdf=global_cdf,
            carrier_cdfs=carrier_cdfs,
            min_obs_prob=float(ipcw_cfg["min_obs_prob"]),
            prob_clip_min=float(ipcw_cfg["prob_clip_min"]),
            max_weight=float(ipcw_cfg["max_weight"]),
        )
        out_pq = artifacts_dir / f"split_ipcw_{split_name}.parquet"
        ipcw_df.write_parquet(out_pq, compression="zstd", compression_level=3)

        mature_n = int(ipcw_df["is_mature"].sum())
        tr_all_pay = int(df.filter(pl.col(pay_col) < t_c).height)
        split_info = {
            "cutoff": sc["cutoff"],
            "val_window": [sc["val_start"], sc["val_end"]],
            "train_all_pay_before_tc": tr_all_pay,
            "train_observed_sign_lt_tc": int(df_tr_pool.height),
            "train_right_censored_dropped": tr_all_pay - int(df_tr_pool.height),
            "train_mature_kept": mature_n,
            "train_mature_ratio": round(mature_n / max(df_tr_pool.height, 1), 4),
            "train_leaked_sign_ge_tc": leaked_cnt,
            "ipcw_weight_mean_mature": round(float(ipcw_df.filter(pl.col("is_mature") == 1)["ipcw_weight"].mean()), 4),
            "ipcw_weight_max_mature": round(float(ipcw_df.filter(pl.col("is_mature") == 1)["ipcw_weight"].max()), 4),
            "val_total_rows": int(df_val.height),
            "val_sign_ge_tc_rows": val_slow_after_tc,
            "val_y_mean": round(float(df_val[target_col].mean()), 3),
            "val_y_p90": round(float(df_val[target_col].quantile(0.90)), 3),
            "val_y_p97": round(float(df_val[target_col].quantile(0.97)), 3),
            "truth_csv": str(truth_path),
        }
        summary["splits"][split_name] = split_info
        print(
            f"[SPLIT {split_name}] train_obs={df_tr_pool.height:,} (mature={mature_n:,}, "
            f"leaked={leaked_cnt}) | val_total={df_val.height:,} (sign>=tc: {val_slow_after_tc:,}) | "
            f"val_y_mean={split_info['val_y_mean']}h"
        )

    # 2. 全量训练池（对应测试集 09-21 ~ 09-29，截尾基准为快照时间 T_snap）
    global_cdf_full, carrier_cdfs_full = _fit_carrier_cdfs(df_mature_base, group_str_col, target_col)
    ipcw_full = _compute_ipcw_for_train_pool(
        df,
        cutoff_dt=t_snap,
        pay_col=pay_col,
        group_col=group_str_col,
        global_cdf=global_cdf_full,
        carrier_cdfs=carrier_cdfs_full,
        min_obs_prob=float(ipcw_cfg["min_obs_prob"]),
        prob_clip_min=float(ipcw_cfg["prob_clip_min"]),
        max_weight=float(ipcw_cfg["max_weight"]),
    )
    ipcw_full.write_parquet(artifacts_dir / "split_ipcw_full.parquet", compression="zstd", compression_level=3)
    summary["splits"]["full_train"] = {
        "snapshot_cutoff": str(t_snap),
        "train_total_rows": int(df.height),
        "train_mature_kept": int(ipcw_full["is_mature"].sum()),
        "train_mature_ratio": round(int(ipcw_full["is_mature"].sum()) / max(df.height, 1), 4),
        "ipcw_weight_mean_mature": round(float(ipcw_full.filter(pl.col("is_mature") == 1)["ipcw_weight"].mean()), 4),
        "ipcw_weight_max_mature": round(float(ipcw_full.filter(pl.col("is_mature") == 1)["ipcw_weight"].max()), 4),
    }

    # 3. 附带输出分服务商逐日分位数截尾趋势表（直接回应官方答疑纪要！）
    carrier_daily_df = (
        df.with_columns(pl.col(pay_col).dt.strftime("%Y-%m-%d").alias("pay_date"))
        .group_by([group_str_col, "pay_date"])
        .agg(
            pl.len().alias("n"),
            pl.col(target_col).mean().alias("y_mean"),
            pl.col(target_col).std().alias("y_std"),
            pl.col(target_col).quantile(0.90).alias("y_p90"),
            pl.col(target_col).quantile(0.97).alias("y_p97"),
            pl.col(target_col).max().alias("y_max"),
        )
        .sort([group_str_col, "pay_date"])
    )
    carrier_daily_df.write_csv(artifacts_dir / "carrier_daily_truncation.csv")

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (artifacts_dir / "ipcw_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[SPLIT & IPCW OK] 完成双切分 + 全量 IPCW + 服务商逐日截尾表，耗时 {summary['elapsed_sec']}s")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: 双 9 天锚点验证切分与 IPCW 权重估计")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_split_and_ipcw(cfg)


if __name__ == "__main__":
    main()
