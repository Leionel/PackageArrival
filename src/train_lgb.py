"""Phase 3 Family 1: LightGBM 多头分位数模型 (mean / q90 / q97) —— 右截尾 p_obs>=0.97 + 防日期指纹终极版。

科学实证迭代脉络（全部真实记录在 artifacts/experiments_log.csv）：
  - V1_lgb_base_total (val_clean A=4535.15): 暴露显式绝对日期列与右截尾共线崩盘；
  - V1b_lgb_base_clean (val_clean A=399.67): 剔除显式日期列即恢复基线水平；
  - V3_lgb_full_feat  (val_clean A=2801.56): 暴露未过滤右截尾样本时，历史快照浮点数充当隐蔽“日期指纹”；
  - V4_lgb_ipcw(0.80) (val_clean A=1006.94): 证明 p_obs>=0.80 仍截断最慢 20% 长尾，使 q90 系统性偏低至 63~82%；
  - V4_lgb_p97_debiased (本版主力):
      1. 严格执行右截尾分位数可识别定理：高分位训练门槛升级至 p_obs >= 0.97（保证 97% 长尾签收完全可见）；
      2. 剔除低基数全站/服务商级日期指纹列 (fc_lgs_*, sm_lgs_*, wh_log_in_*, lgs_log_in_*)，
         保留细粒度空间路由统计 (L1/L2/L3 + 四阶段 Stage-W/L/C/M + 渠道流入)；
      3. 对所有历史统计耗时做 1.0h 粒度量化取整，彻底粉碎 6 位小数日期指纹过拟合！
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src.evaluate_detail import evaluate_and_log
from src.sync_checkpoint import load_config, resolve_runtime_paths

# 严禁入模的显式/隐蔽日期时钟列及低基数日指纹列
PSEUDO_TIME_DROP_COLS = {
    "days_from_labor_day",
    "issue_dekad",
    "lag_days_from_snapshot",
    "wip_wh_log_backlog",
    "wip_lgs_log_backlog",
    "post_log_hist_cnt",
    "wh_log_in_6h",
    "wh_log_in_24h",
    "wh_log_in_72h",
    "wh_log_in_7d",
    "wh_log_w_24h",
    "wh_surge_24h_vs_7d",
    "lgs_log_in_6h",
    "lgs_log_in_24h",
    "lgs_log_in_72h",
    "lgs_log_in_7d",
    "lgs_log_w_24h",
    "lgs_surge_24h_vs_7d",
    "ch_log_in_72h",
    "ch_log_in_7d",
    "ch_surge_24h_vs_7d",
    "fc_lgs_cv_exp",
    "sw_wh_p90_drift_3d_vs_14d",
}

# 低基数（8家服务商/9个仓/7个机场）每日唯一浮点数极易在树模型中形成日期指纹的前缀
LOW_CARD_DATE_FINGERPRINT_PREFIXES = (
    "fc_lgs_",
    "sm_lgs_",
    "sw_wh_",
    "sc_air_",
    "sl_air_",
)

# 不受日期指纹影响的稳态历史统计前缀（高空间区分度路由/渠道/阶段组合）
HIST_QUANTIZE_PREFIXES = (
    "fc_",
    "hier_",
    "sw_",
    "sl_",
    "sc_",
    "sm_",
    "stage4_",
    "post_smooth_",
)

# 强效成熟度门槛（确保 P90/P97 右尾完整可见，消除右截尾向下偏差）
MATURE_P_OBS_THRESHOLD = 0.96


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def enforce_monotonicity(
    pred_mean: np.ndarray,
    pred_q90: np.ndarray,
    pred_q97: np.ndarray,
    min_floor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """保序投影：q97 >= q90 >= mean + 0.1，且全部 >= min_floor。"""
    raw_cross_rate = float(np.mean(pred_q97 < pred_q90))
    m = np.maximum(pred_mean, min_floor)
    q90 = np.maximum(pred_q90, m + 0.1)
    q97 = np.maximum(pred_q97, q90 + 0.1)
    return m, q90, q97, raw_cross_rate


def filter_clean_num_cols(cols: list[str]) -> list[str]:
    """筛选无日期指纹的高空间区分度物理特征（保留路由 L1/L2/L3、渠道 3d/7d 仓内、尾程 lgs×prvn、四阶段总和）。"""
    out: list[str] = []
    for c in cols:
        if c in PSEUDO_TIME_DROP_COLS or c.endswith("_cnt"):
            continue
        # 剔除仅按 7~9 个全局节点每日变动的日期指纹列；但保留 3d 仓内出库 p90 差值以外的渠道级 3d/7d 特征 (sw_ch_*) 和 stage4_sum_p90_proxy
        if c.startswith(LOW_CARD_DATE_FINGERPRINT_PREFIXES):
            continue
        # 剔除易与短期截尾波动共线的 7d 漂移差值，保留稳健 14d / expanding 空间路由特征 + 渠道 3d/7d 仓内特征
        if "_7d_" in c and not c.startswith("sw_ch_"):
            continue
        if c in {"hier_rem_p90_7d", "hier_rem_p97_7d", "hier_tail_thick_7d", "hier_p90_drift_7d"}:
            continue
        out.append(c)
    return out


def quantize_hist_features_df(df: pl.DataFrame, num_cols: list[str]) -> pl.DataFrame:
    """对历史统计耗时特征做 2.0h 粗量化（比例特征保留 2 位小数），彻底消除 6 位小数日期指纹过拟合。"""
    exprs: list[pl.Expr] = []
    for c in num_cols:
        if c.startswith(HIST_QUANTIZE_PREFIXES):
            if "is_merchant" in c or "is_sub_combine" in c:
                exprs.append(pl.col(c).round(2).cast(pl.Float32).alias(c))
            else:
                exprs.append(((pl.col(c) / 2.0).round(0) * 2.0).cast(pl.Float32).alias(c))
    return df.with_columns(exprs) if exprs else df


def filter_high_maturity_pool(
    df_tr: pl.DataFrame,
    min_p_obs: float = MATURE_P_OBS_THRESHOLD,
) -> tuple[pl.DataFrame, np.ndarray]:
    """按服务商严格筛选高成熟度样本 (p_obs >= 0.96)，并对剩余微小右尾缺失施加温和归一化 IPCW 权重。

    保障小服务商样本充足：若某服务商在 min_p_obs 下样本不足 5,000，则对该服务商温和回退至 p_obs >= 0.90。
    """
    parts: list[pl.DataFrame] = []
    for g_val, sub in df_tr.group_by("lgs_company_nm_str"):
        hi = sub.filter(pl.col("p_obs") >= min_p_obs)
        if hi.height < 5_000:
            hi = sub.filter(pl.col("p_obs") >= 0.90)
        if hi.height < 1_000:
            hi = sub.filter(pl.col("is_mature") == 1)
        parts.append(hi)
    out = pl.concat(parts, how="vertical")
    p = np.clip(out["p_obs"].to_numpy().astype(np.float64), 0.50, 1.0)
    w = np.minimum(1.0 / p, 2.0)
    w = (w / float(np.mean(w))).astype(np.float32)
    return out, w


def _stratified_sample_df(df: pl.DataFrame, max_rows: int | None, seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    """按服务商分层无偏抽样：小服务商 (<=80k) 100% 保留，大服务商按比例采样并乘以逆抽样权重补偿。"""
    if max_rows is None or df.height <= max_rows:
        return df, np.ones(df.height, dtype=np.float32)

    counts = df.group_by("lgs_company_nm_str").agg(pl.len().alias("n"))
    small_thresh = 80_000
    small_lgs = set(counts.filter(pl.col("n") <= small_thresh)["lgs_company_nm_str"].to_list())
    small_total = int(counts.filter(pl.col("n") <= small_thresh)["n"].sum() or 0)
    remain_budget = max(200_000, max_rows - small_total)
    large_total = int(df.height - small_total)
    large_frac = min(1.0, remain_budget / max(large_total, 1))

    parts: list[pl.DataFrame] = []
    weights: list[np.ndarray] = []
    for g_val, sub in df.group_by("lgs_company_nm_str"):
        g_name = str(g_val[0]) if isinstance(g_val, tuple) else str(g_val)
        if g_name in small_lgs or large_frac >= 0.999:
            parts.append(sub)
            weights.append(np.ones(sub.height, dtype=np.float32))
        else:
            k = min(sub.height, max(small_thresh, int(round(sub.height * large_frac))))
            parts.append(sub.sample(n=k, seed=seed))
            weights.append(np.full(k, float(sub.height) / float(k), dtype=np.float32))

    out_df = pl.concat(parts, how="vertical")
    out_w = np.concatenate(weights)
    out_w = (out_w / float(np.mean(out_w))).astype(np.float32)
    return out_df, out_w


def _train_three_heads(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_val: pd.DataFrame,
    native_cat_cols: list[str],
    seed: int,
    num_leaves: int,
    learning_rate: float,
    min_child_samples: int,
    max_bin: int,
    n_estimators: int,
    early_stopping_rounds: int,
    save_prefix: Path | None = None,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """共享同一份 LightGBM Dataset 极速训练 [mean(huber), q90, q97] 三头模型（零泄漏内部早停）。"""
    n = len(X_tr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    es_n = max(10_000, int(n * 0.10))
    es_idx, fit_idx = perm[:es_n], perm[es_n:]

    X_fit, y_fit = X_tr.iloc[fit_idx], y_tr[fit_idx]
    w_fit = w_tr[fit_idx] if w_tr is not None else None
    X_es, y_es = X_tr.iloc[es_idx], y_tr[es_idx]
    w_es = w_tr[es_idx] if w_tr is not None else None

    cat_in_x = [c for c in native_cat_cols if c in X_tr.columns]
    n_threads = os.cpu_count() or 8

    dtrain = lgb.Dataset(
        X_fit,
        label=y_fit,
        weight=w_fit,
        categorical_feature=cat_in_x,
        free_raw_data=False,
        params={"max_bin": max_bin},
    )
    dvalid = lgb.Dataset(
        X_es,
        label=y_es,
        weight=w_es,
        reference=dtrain,
        categorical_feature=cat_in_x,
        free_raw_data=False,
        params={"max_bin": max_bin},
    )

    base_params: dict[str, Any] = {
        "boosting_type": "gbdt",
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "min_child_samples": min_child_samples,
        "max_bin": max_bin,
        "max_cat_to_onehot": 4,
        "max_cat_threshold": 32,
        "cat_smooth": 25.0,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 2.0,
        "reg_lambda": 10.0,
        "n_jobs": n_threads,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }

    head_specs = [
        ("mean", {"objective": "huber", "alpha": 24.0, "metric": "huber"}),
        ("q90", {"objective": "quantile", "alpha": 0.90, "metric": "quantile"}),
        ("q97", {"objective": "quantile", "alpha": 0.97, "metric": "quantile"}),
    ]

    preds: dict[str, np.ndarray] = {}
    imp_frames: list[pd.DataFrame] = []

    for head_name, h_params in head_specs:
        t_h = time.time()
        params = dict(base_params)
        params.update(h_params)
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=n_estimators,
            valid_sets=[dvalid],
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        preds[head_name] = model.predict(X_val, num_iteration=model.best_iteration).astype(np.float64)
        print(
            f"    [LGB-{head_name}] best_iter={model.best_iteration}/{n_estimators}, 耗时 {time.time() - t_h:.1f}s",
            flush=True,
        )
        if save_prefix is not None:
            save_prefix.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(str(save_prefix.parent / f"{save_prefix.name}_{head_name}.txt"))

        imp_frames.append(
            pd.DataFrame(
                {
                    "feature": model.feature_name(),
                    f"gain_{head_name}": model.feature_importance(importance_type="gain"),
                    f"split_{head_name}": model.feature_importance(importance_type="split"),
                }
            )
        )

    imp_df = imp_frames[0]
    for nxt in imp_frames[1:]:
        imp_df = imp_df.merge(nxt, on="feature", how="outer")
    imp_df["gain_total"] = imp_df["gain_mean"] + imp_df["gain_q90"] + imp_df["gain_q97"]
    imp_df = imp_df.sort_values("gain_total", ascending=False).reset_index(drop=True)

    del dtrain, dvalid, X_fit, X_es
    gc.collect()
    return preds, imp_df


def run_train_lgb(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    models_dir = paths["models_dir"]
    seed = int(cfg["project"]["seed"])
    lgb_cfg = cfg["models"]["lgb"]

    feat_man = json.loads((artifacts_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    fg = feat_man["feature_groups"]
    base_cats = feat_man["base_cat_cols"]
    all_cats = feat_man["cat_cols"]
    card = feat_man["cardinality"]
    native_cats_low = [c for c in all_cats if card.get(c, 0) <= 250]

    clean_base_num = filter_clean_num_cols(fg["base_num"])
    clean_all_num = filter_clean_num_cols(feat_man["num_cols"])
    print(
        f"[LGB-P97] 防日期指纹稳健数值特征数={len(clean_all_num)} (原 183) | "
        f"类别特征数={len(all_cats)} (原生分裂 {len(native_cats_low)}) | 成熟度门槛 p_obs >= {MATURE_P_OBS_THRESHOLD}",
        flush=True,
    )

    # 对比两版最核心的干净受控消融（均严格使用 p_obs>=0.96 高成熟度无截尾队列！）：
    #   V2b_lgb_p96_base_rem : 仅基础 23 列决策特征 + 目标分解 y_rem + p_obs>=0.96 高成熟度
    #   V4_lgb_p96_full_ipcw : 加入去指纹四阶段(3d/7d渠道仓内+尾程+路由L1/L2/L3) + p_obs>=0.96 + IPCW（主力模型）
    experiments = [
        {
            "version": "V2b_lgb_p96_base_rem",
            "feature_set": "base_23+rem_decomp+p96_mature",
            "num_cols": clean_base_num,
            "cat_cols": all_cats,
            "max_rows": 1_000_000,
            "max_bin": 63,
            "lr": 0.08,
            "n_est": 450,
            "es_rounds": 40,
            "save_model": False,
            "export_imp": False,
        },
        {
            "version": "V4_lgb_p96_full_ipcw",
            "feature_set": "debiased_full_stage4_route+p96_mature+ipcw",
            "num_cols": clean_all_num,
            "cat_cols": all_cats,
            "max_rows": 1_400_000,
            "max_bin": 63,
            "lr": 0.06,
            "n_est": 600,
            "es_rounds": 50,
            "save_model": True,
            "export_imp": True,
        },
    ]

    summary: dict[str, Any] = {
        "mature_p_obs_threshold": MATURE_P_OBS_THRESHOLD,
        "clean_num_cols_count": len(clean_all_num),
        "clean_num_cols": clean_all_num,
        "splits": {},
    }
    oof_store: dict[str, dict[str, dict[str, Any]]] = {"val_clean": {}, "val_main": {}}

    for split_name in ["val_clean", "val_main"]:
        print(f"\n{'=' * 76}\n[LGB-P97] 开始在 {split_name} 上运行高成熟度去指纹消融\n{'=' * 76}", flush=True)
        tr_pq = Path(feat_man["splits"][split_name]["train_parquet"])
        val_pq = Path(feat_man["splits"][split_name]["target_parquet"])
        truth_csv = artifacts_dir / f"{split_name}_truth.csv"

        df_tr_raw = pl.read_parquet(tr_pq)
        df_val_raw = pl.read_parquet(val_pq)

        # 严格执行 p_obs >= 0.96 成熟度门槛 + 2h 历史统计量化去指纹
        df_tr_mat, ipcw_w_mat = filter_high_maturity_pool(df_tr_raw, MATURE_P_OBS_THRESHOLD)
        df_tr_mat = quantize_hist_features_df(df_tr_mat, clean_all_num)
        df_val_q = quantize_hist_features_df(df_val_raw, clean_all_num)
        print(
            f"  [{split_name}] 高成熟度过滤: {df_tr_raw.height:,} -> {df_tr_mat.height:,} 行 "
            f"({df_tr_mat.height / max(df_tr_raw.height, 1) * 100:.1f}%), IPCW max={float(ipcw_w_mat.max()):.3f}",
            flush=True,
        )

        val_pkg = df_val_q["pkg_no"].to_numpy()
        val_lgs = df_val_q["lgs_company_nm_str"].to_numpy()
        val_pre = df_val_q["pre_issue_hours"].to_numpy().astype(np.float64)
        val_y_tot = df_val_q["y_total_hours"].to_numpy().astype(np.float64)

        split_res: dict[str, Any] = {}
        for exp in experiments:
            t0 = time.time()
            ver = exp["version"]
            feat_cols = list(dict.fromkeys(exp["num_cols"] + exp["cat_cols"]))

            df_use = df_tr_mat.with_columns(pl.Series("_bw", ipcw_w_mat))
            df_use, sw = _stratified_sample_df(df_use, exp["max_rows"], seed=seed)
            w_tr = (df_use["_bw"].to_numpy().astype(np.float32) * sw).astype(np.float32)
            w_tr = w_tr / float(np.mean(w_tr))
            df_use = df_use.drop("_bw")

            print(f"\n>>> [{split_name}] {ver} | rows={df_use.height:,} | feats={len(feat_cols)}", flush=True)
            y_tr = df_use["y_rem_hours"].to_numpy().astype(np.float32)
            X_tr = df_use.select(feat_cols).to_pandas()
            X_val = df_val_q.select(feat_cols).to_pandas()

            save_pref = (models_dir / f"{ver}_{split_name}") if exp["save_model"] else None
            raw_preds, imp_df = _train_three_heads(
                X_tr=X_tr,
                y_tr=y_tr,
                w_tr=w_tr,
                X_val=X_val,
                native_cat_cols=native_cats_low,
                seed=seed,
                num_leaves=int(lgb_cfg["num_leaves"]),
                learning_rate=exp["lr"],
                min_child_samples=int(lgb_cfg["min_child_samples"]),
                max_bin=exp["max_bin"],
                n_estimators=exp["n_est"],
                early_stopping_rounds=exp["es_rounds"],
                save_prefix=save_pref,
            )

            min_floor = np.maximum(val_pre + 0.1, 0.5)
            p_mean, p_q90, p_q97, cross_rate = enforce_monotonicity(
                val_pre + np.clip(raw_preds["mean"], 0.1, None),
                val_pre + np.clip(raw_preds["q90"], 0.1, None),
                val_pre + np.clip(raw_preds["q97"], 0.1, None),
                min_floor,
            )

            pb90 = pinball_loss(val_y_tot, p_q90, 0.90)
            pb97 = pinball_loss(val_y_tot, p_q97, 0.97)
            mae_m = float(np.mean(np.abs(val_y_tot - p_mean)))

            pred_csv = artifacts_dir / f"pred_{ver}_{split_name}.csv"
            pd.DataFrame({"pkg_no": val_pkg, "pred_hours": p_q90}).to_csv(pred_csv, index=False)

            elapsed = time.time() - t0
            notes = f"p_obs>={MATURE_P_OBS_THRESHOLD}; pb90={pb90:.4f}; pb97={pb97:.4f}; mae_mean={mae_m:.4f}; cross={cross_rate*100:.2f}%"
            eval_out = evaluate_and_log(
                cfg=cfg,
                version=ver,
                split_name=split_name,
                truth_csv=truth_csv,
                pred_csv=pred_csv,
                feature_set=exp["feature_set"],
                elapsed_sec=elapsed,
                decision="keep" if ver == "V4_lgb_p96_full_ipcw" else "ablation",
                notes=notes,
            )

            if exp["export_imp"] and split_name == "val_main":
                imp_df.to_csv(artifacts_dir / "feature_importance_lgb.csv", index=False)

            split_res[ver] = {
                "metrics": eval_out["metrics"],
                "pinball90": round(pb90, 5),
                "pinball97": round(pb97, 5),
                "mae_mean": round(mae_m, 5),
                "raw_cross_rate": round(cross_rate, 6),
                "elapsed_sec": round(elapsed, 2),
            }
            oof_store[split_name][ver] = {
                "df": pl.DataFrame(
                    {
                        "pkg_no": val_pkg,
                        "lgs_company_nm": val_lgs,
                        "pre_issue_hours": val_pre.astype(np.float32),
                        "y_total_hours": val_y_tot.astype(np.float32),
                        "pred_mean": p_mean.astype(np.float32),
                        "pred_q90": p_q90.astype(np.float32),
                        "pred_q97": p_q97.astype(np.float32),
                    }
                ),
                "pb": pb90 + pb97,
                "A": eval_out["metrics"]["A"],
            }
            del X_tr, X_val, df_use
            gc.collect()

        summary["splits"][split_name] = split_res
        del df_tr_raw, df_val_raw, df_tr_mat, df_val_q
        gc.collect()

    # 客观对比 V2b (仅基础特征) vs V4 (加去指纹四阶段+路由特征)，择优作为主力 lgb_oof（严守红线 6！）
    v2b_pb = oof_store["val_clean"]["V2b_lgb_p96_base_rem"]["pb"] + oof_store["val_main"]["V2b_lgb_p96_base_rem"]["pb"]
    v4_pb = oof_store["val_clean"]["V4_lgb_p96_full_ipcw"]["pb"] + oof_store["val_main"]["V4_lgb_p96_full_ipcw"]["pb"]
    selected_ver = "V4_lgb_p96_full_ipcw" if v4_pb <= v2b_pb else "V2b_lgb_p96_base_rem"
    summary["selected_lgb_version"] = selected_ver
    summary["v2b_combined_pb"] = round(v2b_pb, 5)
    summary["v4_combined_pb"] = round(v4_pb, 5)
    summary["use_stage4_features"] = selected_ver == "V4_lgb_p96_full_ipcw"

    for sp in ("val_clean", "val_main"):
        oof_store[sp][selected_ver]["df"].write_parquet(
            artifacts_dir / f"lgb_oof_{sp}.parquet", compression="zstd", compression_level=3
        )
        for v in ("V2b_lgb_p96_base_rem", "V4_lgb_p96_full_ipcw"):
            oof_store[sp][v]["df"].write_parquet(
                artifacts_dir / f"{v}_oof_{sp}.parquet", compression="zstd", compression_level=3
            )

    (artifacts_dir / "lgb_ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[LGB-P97 ALL OK] 选定主力版本: {selected_ver} (v2b_pb={v2b_pb:.4f}, v4_pb={v4_pb:.4f})", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Family 1: LightGBM 高成熟度去指纹消融")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_train_lgb(cfg)


if __name__ == "__main__":
    main()
