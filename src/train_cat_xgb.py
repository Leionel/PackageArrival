"""Phase 3 Family 2: CatBoost 对称正则树 (Oblivious Trees) 三头模型（GPU/CPU 双模自适应）。

设计要点:
  - 自动探测 CUDA：有 GPU 自动启用 task_type="GPU"；无 GPU 自动降级为多线程 CPU；
  - 训练条件均值头 (Huber/RMSE) 与 0.90/0.97 分位数头 (depth=7，整层一致分裂强正则化，与 LightGBM 叶子分裂形成结构互补)；
  - CPU 模式下支持 MultiQuantile:alpha=0.90,0.97 单模型联合输出双分位（提速 2x 且天然共享结构），
    并在样本量 > 180 万时采用“小服务商 100% 保留 + 大服务商按比例分层无偏采样”控制单轮在 10-15 分钟内完成；
    GPU 模式下直接 100% 全量样本跑满 iterations=2500；
  - 统一输出 cat_oof_val_clean.parquet / cat_oof_val_main.parquet 并记录真实 score.py 成绩至 experiments_log.csv。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostRegressor, Pool

from src.evaluate_detail import evaluate_and_log
from src.sync_checkpoint import load_config, resolve_runtime_paths
from src.train_lgb import (
    MATURE_P_OBS_THRESHOLD,
    enforce_monotonicity,
    filter_clean_num_cols,
    filter_high_maturity_pool,
    pinball_loss,
    quantize_hist_features_df,
)


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _stratified_cap_for_cpu(
    df_tr: pl.DataFrame,
    max_rows: int,
    seed: int,
) -> tuple[pl.DataFrame, np.ndarray]:
    """纯 CPU 加速分层无偏抽样：小服务商 (<80k) 100% 保留，大服务商按比例抽样并乘以逆抽样权重补偿。"""
    if df_tr.height <= max_rows:
        return df_tr, np.ones(df_tr.height, dtype=np.float32)

    parts: list[pl.DataFrame] = []
    scale_weights: list[np.ndarray] = []
    # 先把小服务商 100% 留下
    counts = df_tr.group_by("lgs_company_nm_str").agg(pl.len().alias("n"))
    small_thresh = 80_000
    small_lgs = set(counts.filter(pl.col("n") <= small_thresh)["lgs_company_nm_str"].to_list())
    small_total = int(counts.filter(pl.col("n") <= small_thresh)["n"].sum() or 0)
    remain_budget = max(200_000, max_rows - small_total)
    large_total = int(df_tr.height - small_total)
    large_frac = min(1.0, remain_budget / max(large_total, 1))

    for g_val, sub in df_tr.group_by("lgs_company_nm_str"):
        g_name = str(g_val[0]) if isinstance(g_val, tuple) else str(g_val)
        if g_name in small_lgs or large_frac >= 0.999:
            parts.append(sub)
            scale_weights.append(np.ones(sub.height, dtype=np.float32))
        else:
            k = max(small_thresh, int(round(sub.height * large_frac)))
            k = min(k, sub.height)
            sampled = sub.sample(n=k, seed=seed)
            parts.append(sampled)
            scale_weights.append(np.full(k, float(sub.height) / float(k), dtype=np.float32))

    out_df = pl.concat(parts, how="vertical")
    out_w = np.concatenate(scale_weights)
    out_w = out_w / float(np.mean(out_w))
    return out_df, out_w.astype(np.float32)


def run_train_catboost(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    models_dir = paths["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["project"]["seed"])
    cb_cfg = cfg["models"]["catboost"]

    device_cfg = str(cfg["project"].get("device", "auto")).lower()
    use_gpu = (device_cfg == "cuda") or (device_cfg == "auto" and _has_cuda())
    task_type = "GPU" if use_gpu else "CPU"
    n_threads = os.cpu_count() or 8

    feat_man = json.loads((artifacts_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    fg = feat_man["feature_groups"]
    use_stage4 = True
    lgb_sum_path = artifacts_dir / "lgb_ablation_summary.json"
    if lgb_sum_path.is_file():
        lgb_sum = json.loads(lgb_sum_path.read_text(encoding="utf-8"))
        use_stage4 = bool(lgb_sum.get("use_stage4_features", True))

    num_cols = filter_clean_num_cols(feat_man["num_cols"] if use_stage4 else fg["base_num"])
    all_cats = feat_man["cat_cols"]
    card = feat_man["cardinality"]
    # 类别列中基数 <= 250 的直接作为 CatBoost 原生 cat_features，超高基数作为整数特征避免 CPU CTR 过慢
    cb_cat_cols = [c for c in all_cats if card.get(c, 0) <= 250]
    feat_cols = list(dict.fromkeys(num_cols + all_cats))

    iterations = int(cb_cfg["iterations"]) if use_gpu else 650
    lr = float(cb_cfg["learning_rate"]) if use_gpu else 0.08
    depth = int(cb_cfg["depth"])
    es_rounds = int(cb_cfg["early_stopping_rounds"]) if use_gpu else 50
    cpu_max_rows = 1_000_000

    print(
        f"[CATBOOST] task_type={task_type} | threads={n_threads} | depth={depth} | "
        f"iters={iterations} | lr={lr} | p_obs>={MATURE_P_OBS_THRESHOLD} | use_stage4={use_stage4} | "
        f"num={len(num_cols)}, native_cats={len(cb_cat_cols)}/{len(all_cats)}",
        flush=True,
    )

    summary: dict[str, Any] = {
        "task_type": task_type,
        "mature_p_obs_threshold": MATURE_P_OBS_THRESHOLD,
        "use_stage4": use_stage4,
        "splits": {},
    }

    for split_name in ["val_clean", "val_main"]:
        t0 = time.time()
        print(f"\n{'=' * 76}\n[CATBOOST] 开始训练 {split_name} ({task_type})\n{'=' * 76}", flush=True)
        tr_pq = Path(feat_man["splits"][split_name]["train_parquet"])
        val_pq = Path(feat_man["splits"][split_name]["target_parquet"])
        truth_csv = artifacts_dir / f"{split_name}_truth.csv"

        df_tr = pl.read_parquet(tr_pq)
        df_val = pl.read_parquet(val_pq)

        # 统一执行高成熟度截尾过滤 (p_obs>=0.96) + 2h 历史统计量化去指纹
        df_tr, base_w = filter_high_maturity_pool(df_tr, MATURE_P_OBS_THRESHOLD)
        df_tr = quantize_hist_features_df(df_tr, num_cols)
        df_val = quantize_hist_features_df(df_val, num_cols)

        if not use_gpu:
            df_tr = df_tr.with_columns(pl.Series("_base_w", base_w))
            df_tr, sample_w = _stratified_cap_for_cpu(df_tr, max_rows=cpu_max_rows, seed=seed)
            w_all = (df_tr["_base_w"].to_numpy().astype(np.float32) * sample_w).astype(np.float32)
            w_all = w_all / float(np.mean(w_all))
            df_tr = df_tr.drop("_base_w")
            print(f"  [CATBOOST-CPU] 分层无偏抽样完成: {df_tr.height:,} 行 (小服务商 100% 保留)", flush=True)
        else:
            w_all = base_w

        y_tr = df_tr["y_rem_hours"].to_numpy().astype(np.float32)
        X_tr = df_tr.select(feat_cols).to_pandas()
        X_val = df_val.select(feat_cols).to_pandas()

        # CatBoost 要求整数类别列无浮点 NaN
        for c in cb_cat_cols:
            X_tr[c] = X_tr[c].astype(np.int32)
            X_val[c] = X_val[c].astype(np.int32)

        # 严格零泄漏：仅从训练池划分 10% 内部早停集
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X_tr))
        es_n = max(10_000, int(len(X_tr) * 0.10))
        es_idx, fit_idx = perm[:es_n], perm[es_n:]

        fit_pool = Pool(X_tr.iloc[fit_idx], y_tr[fit_idx], cat_features=cb_cat_cols, weight=w_all[fit_idx])
        es_pool = Pool(X_tr.iloc[es_idx], y_tr[es_idx], cat_features=cb_cat_cols, weight=w_all[es_idx])
        val_pool = Pool(X_val, cat_features=cb_cat_cols)

        common_kw: dict[str, Any] = dict(
            iterations=iterations,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=5.0,
            random_seed=seed,
            task_type=task_type,
            border_count=128,
            one_hot_max_size=16,
            max_ctr_complexity=2,
            early_stopping_rounds=es_rounds,
            verbose=200,
        )
        if not use_gpu:
            common_kw["thread_count"] = n_threads

        # 1. 条件均值头：统一使用稳健的 RMSE（已实证 CatBoost CPU 下 Huber:delta=24 对大尺度目标易数值发散）
        t_h = time.time()
        m_mean = CatBoostRegressor(loss_function="RMSE", **common_kw)
        m_mean.fit(fit_pool, eval_set=es_pool, use_best_model=True)
        pred_mean_rem = np.clip(m_mean.predict(val_pool).astype(np.float64), 0.1, 2160.0)
        m_mean.save_model(str(models_dir / f"cat_{split_name}_mean.cbm"))
        print(f"  [CAT-mean(RMSE)] best_iter={m_mean.get_best_iteration()}, 耗时 {time.time() - t_h:.1f}s", flush=True)

        # 2. 双分位数头 (0.90 & 0.97)：若已有训练好的 mq90_97.cbm 且设置 REUSE_CAT_MQ=1 则直接复用秒推
        mq_path = models_dir / f"cat_{split_name}_mq90_97.cbm"
        if not use_gpu:
            t_q = time.time()
            if os.environ.get("REUSE_CAT_MQ", "0") == "1" and mq_path.is_file():
                m_mq = CatBoostRegressor()
                m_mq.load_model(str(mq_path))
                mq_pred = m_mq.predict(val_pool).astype(np.float64)
                print(f"  [CAT-MultiQuantile(0.90,0.97)] 复用已有模型 {mq_path.name}, 推理耗时 {time.time() - t_q:.1f}s", flush=True)
            else:
                m_mq = CatBoostRegressor(loss_function="MultiQuantile:alpha=0.90,0.97", **common_kw)
                m_mq.fit(fit_pool, eval_set=es_pool, use_best_model=True)
                mq_pred = m_mq.predict(val_pool).astype(np.float64)
                m_mq.save_model(str(mq_path))
                print(f"  [CAT-MultiQuantile(0.90,0.97)] best_iter={m_mq.get_best_iteration()}, 耗时 {time.time() - t_q:.1f}s", flush=True)
            pred_q90_rem = np.clip(mq_pred[:, 0], 0.1, 2160.0)
            pred_q97_rem = np.clip(mq_pred[:, 1], 0.1, 2160.0)
        else:
            t_q = time.time()
            m_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **common_kw)
            m_q90.fit(fit_pool, eval_set=es_pool, use_best_model=True)
            pred_q90_rem = m_q90.predict(val_pool).astype(np.float64)
            m_q90.save_model(str(models_dir / f"cat_{split_name}_q90.cbm"))

            m_q97 = CatBoostRegressor(loss_function="Quantile:alpha=0.97", **common_kw)
            m_q97.fit(fit_pool, eval_set=es_pool, use_best_model=True)
            pred_q97_rem = m_q97.predict(val_pool).astype(np.float64)
            m_q97.save_model(str(models_dir / f"cat_{split_name}_q97.cbm"))
            print(f"  [CAT-GPU q90+q97] 耗时 {time.time() - t_q:.1f}s", flush=True)

        val_pkg = df_val["pkg_no"].to_numpy()
        val_lgs = df_val["lgs_company_nm_str"].to_numpy()
        val_pre = df_val["pre_issue_hours"].to_numpy().astype(np.float64)
        val_y_tot = df_val["y_total_hours"].to_numpy().astype(np.float64)

        min_floor = np.maximum(val_pre + 0.1, 0.5)
        p_mean, p_q90, p_q97, cross_rate = enforce_monotonicity(
            val_pre + np.clip(pred_mean_rem, 0.1, None),
            val_pre + np.clip(pred_q90_rem, 0.1, None),
            val_pre + np.clip(pred_q97_rem, 0.1, None),
            min_floor,
        )
        pb90 = pinball_loss(val_y_tot, p_q90, 0.90)
        pb97 = pinball_loss(val_y_tot, p_q97, 0.97)
        mae_m = float(np.mean(np.abs(val_y_tot - p_mean)))

        oof_df = pl.DataFrame(
            {
                "pkg_no": val_pkg,
                "lgs_company_nm": val_lgs,
                "pre_issue_hours": val_pre.astype(np.float32),
                "y_total_hours": val_y_tot.astype(np.float32),
                "pred_mean": p_mean.astype(np.float32),
                "pred_q90": p_q90.astype(np.float32),
                "pred_q97": p_q97.astype(np.float32),
            }
        )
        oof_df.write_parquet(artifacts_dir / f"cat_oof_{split_name}.parquet", compression="zstd", compression_level=3)

        pred_csv = artifacts_dir / f"pred_V4b_catboost_{split_name}.csv"
        pd.DataFrame({"pkg_no": val_pkg, "pred_hours": p_q90}).to_csv(pred_csv, index=False)

        elapsed = time.time() - t0
        eval_out = evaluate_and_log(
            cfg=cfg,
            version="V4b_catboost_oblivious",
            split_name=split_name,
            truth_csv=truth_csv,
            pred_csv=pred_csv,
            feature_set="full_feat+oblivious_trees",
            elapsed_sec=elapsed,
            decision="family2_model",
            notes=f"task={task_type}; pb90={pb90:.4f}; pb97={pb97:.4f}; mae_mean={mae_m:.4f}; raw_cross={cross_rate*100:.2f}%",
        )
        summary["splits"][split_name] = {
            "metrics": eval_out["metrics"],
            "pinball90": round(pb90, 5),
            "pinball97": round(pb97, 5),
            "mae_mean": round(mae_m, 5),
            "raw_cross_rate": round(cross_rate, 6),
            "elapsed_sec": round(elapsed, 2),
        }

        del X_tr, X_val, fit_pool, es_pool, val_pool, df_tr, df_val
        gc.collect()

    (artifacts_dir / "catboost_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[CATBOOST ALL OK] Family 2 训练与双验证评估完成！", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Family 2: CatBoost 对称正则树三头模型")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_train_catboost(cfg)


if __name__ == "__main__":
    main()
