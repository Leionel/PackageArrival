"""Phase 1 / T04: Stage 1 (V0) 五级层次化经验分位数基线（零泄漏）。

层次回退链（仅使用 sign_time < t_c 的训练池计算 y_rem_hours 的 P90 分位数）：
  L1: (lgs_company_nm, shpp_chnl, stk_cate_tp_nm, shpp_prvn_nm), min_cnt=50
  L2: (lgs_company_nm, shpp_chnl, shpp_prvn_nm),                 min_cnt=50
  L3: (lgs_company_nm, shpp_prvn_nm),                            min_cnt=50
  L4: (lgs_company_nm),                                          min_cnt=20
  L5: global P90

还原公式:
  pred_hours = pre_issue_hours + lookup_p90
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.evaluate_detail import evaluate_and_log
from src.sync_checkpoint import load_config, resolve_runtime_paths

HIERARCHY_LEVELS: list[tuple[str, list[str], int]] = [
    ("L1", ["lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "shpp_prvn_nm"], 50),
    ("L2", ["lgs_company_nm", "shpp_chnl", "shpp_prvn_nm"], 50),
    ("L3", ["lgs_company_nm", "shpp_prvn_nm"], 50),
    ("L4", ["lgs_company_nm"], 20),
]


def _parse_ts(ts_str: str) -> datetime:
    return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")


def predict_hierarchical_p90(
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    quantile: float = 0.90,
) -> pl.DataFrame:
    global_q = float(df_train["y_rem_hours"].quantile(quantile))
    pred = df_val.select(["pkg_no", "pre_issue_hours", "lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "shpp_prvn_nm"])

    lookup_cols: list[str] = []
    for lvl_name, keys, min_cnt in HIERARCHY_LEVELS:
        q_col = f"q_{lvl_name}"
        agg = (
            df_train.group_by(keys)
            .agg(
                pl.len().alias("_cnt"),
                pl.col("y_rem_hours").quantile(quantile).alias(q_col),
            )
            .filter(pl.col("_cnt") >= min_cnt)
            .drop("_cnt")
        )
        pred = pred.join(agg, on=keys, how="left")
        lookup_cols.append(q_col)

    pred = pred.with_columns(
        pl.coalesce([pl.col(c) for c in lookup_cols] + [pl.lit(global_q)]).alias("lookup_p90")
    ).with_columns(
        (pl.col("pre_issue_hours") + pl.col("lookup_p90")).clip(lower_bound=0.5).alias("pred_hours")
    )

    # 统计各级命中率，便于业务诊断
    hit_summary = {}
    covered = pl.lit(False)
    for c in lookup_cols:
        hit = (~covered) & pl.col(c).is_not_null()
        hit_summary[c] = round(float(pred.select(hit.mean()).item()), 4)
        covered = covered | pl.col(c).is_not_null()
    hit_summary["L5_global"] = round(float(pred.select((~covered).mean()).item()), 4)
    print(f"[BASELINE V0] 层次命中率: {hit_summary} | global_p90_rem={global_q:.2f}h")

    return pred.select(["pkg_no", "pred_hours"])


def run_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    dc = cfg["data_contract"]
    splits_cfg = cfg["splits"]

    train_pq = artifacts_dir / "train_core.parquet"
    cols_needed = [
        dc["id_col"],
        dc["pay_time_col"],
        dc["sign_time_col"],
        "pre_issue_hours",
        "y_rem_hours",
        "lgs_company_nm",
        "shpp_chnl",
        "stk_cate_tp_nm",
        "shpp_prvn_nm",
    ]
    df = pl.read_parquet(train_pq, columns=cols_needed)

    results: dict[str, Any] = {}
    for split_name in ["val_clean", "val_main"]:
        t0 = time.time()
        sc = splits_cfg[split_name]
        t_c = _parse_ts(sc["cutoff"])
        v_start = _parse_ts(sc["val_start"])
        v_end = _parse_ts(sc["val_end"])

        # 严格零泄漏：训练侧只用 sign_time < t_c
        df_tr = df.filter((pl.col(dc["pay_time_col"]) < t_c) & (pl.col(dc["sign_time_col"]) < t_c))
        df_val = df.filter((pl.col(dc["pay_time_col"]) >= v_start) & (pl.col(dc["pay_time_col"]) <= v_end))

        pred_df = predict_hierarchical_p90(df_tr, df_val, quantile=0.90)
        pred_path = artifacts_dir / f"pred_V0_{split_name}.csv"
        pred_df.write_csv(pred_path)

        elapsed = time.time() - t0
        truth_path = artifacts_dir / f"{split_name}_truth.csv"
        eval_res = evaluate_and_log(
            cfg=cfg,
            version="V0_hier_p90",
            split_name=split_name,
            truth_csv=truth_path,
            pred_csv=pred_path,
            feature_set="5level_hier_rem_p90",
            elapsed_sec=elapsed,
            decision="baseline",
            notes="Stage 1 zero-leakage 5-level empirical P90 of y_rem_hours + pre_issue_hours",
        )
        results[split_name] = eval_res
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: V0 五级层次化经验分位数基线")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_baseline(cfg)


if __name__ == "__main__":
    main()
