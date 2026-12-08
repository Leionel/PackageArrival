"""快速量化诊断优化空间（纯只读分析，~15秒）：
1. 为什么 V7_envelope 退化为 V6_shift？测试严格 OOT (val_clean -> val_main) 的线性尾部组合与异方差包络
2. 检验 3 族各头 (lgb/cat/nn 的 mu/q90/q97) 直接面向尾部超额目标 Q_{1-s*}(y - S) - E[y - S] 的融合潜力
3. 剖析 LSP_0007 跨周减速 (+19.8h) 与 LSP_0004 极端重尾 (bias=300h) 的物理成因与阶段来源
4. 盘点 val_clean / val_main / full_test 在 p_obs>=0.96 下的全量成熟池规模
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from src.sync_checkpoint import load_config, resolve_runtime_paths


def tail_excess_score(y: np.ndarray, S: np.ndarray, q: float = 0.975) -> float:
    """给定基分 S，满足 P(y - T > 24) <= 1-q 的最小均值平移后的平均偏移 E[T] - E[y] = Q_q(y - S) - 24 - E[y - S]。"""
    resid = y - S
    return float(np.quantile(resid, q) - 24.0 - np.mean(resid))


def main() -> None:
    cfg = load_config("configs/default.yaml")
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    feat_dir = art / "features"

    # 1. 加载 blend_oof 及各单族 OOF
    bc = pl.read_parquet(art / "blend_oof_val_clean.parquet")
    bm = pl.read_parquet(art / "blend_oof_val_main.parquet")

    print("=" * 78)
    print("[DIAG 1] 分服务商尾部超额剖析: q90 vs q97 vs 线性尾部组合 (val_clean -> val_main OOT)")
    print("=" * 78)
    print(f"{'carrier':10s} | {'ME_q90_c':>8s} {'ME_q97_c':>8s} {'ME_opt_c':>8s} | {'a_97_90':>7s} {'b_90_mu':>7s} | {'ME_q90_m':>8s} {'ME_q97_m':>8s} {'ME_opt_m':>8s}")

    # 汇总全局表现
    for q_target, label in [(0.975, "s*=2.5%"), (0.980, "s*=2.0%")]:
        print(f"\n--- 目标分位 q = {q_target:.3f} ({label}) ---")
        tot_n_c = len(bc)
        tot_n_m = len(bm)
        sum_q90_c = sum_q97_c = sum_opt_c = 0.0
        sum_q90_m = sum_q97_m = sum_opt_m = 0.0
        for g in sorted(bc["lgs_company_nm"].unique().to_list()):
            dfc = bc.filter(pl.col("lgs_company_nm") == g)
            dfm = bm.filter(pl.col("lgs_company_nm") == g)
            yc = dfc["y_total_hours"].to_numpy().astype(np.float64)
            mc = dfc["pred_mean"].to_numpy().astype(np.float64)
            q90c = dfc["pred_q90"].to_numpy().astype(np.float64)
            q97c = dfc["pred_q97"].to_numpy().astype(np.float64)

            ym = dfm["y_total_hours"].to_numpy().astype(np.float64)
            mm = dfm["pred_mean"].to_numpy().astype(np.float64)
            q90m = dfm["pred_q90"].to_numpy().astype(np.float64)
            q97m = dfm["pred_q97"].to_numpy().astype(np.float64)

            e90_c = tail_excess_score(yc, q90c, q_target)
            e97_c = tail_excess_score(yc, q97c, q_target)
            e90_m = tail_excess_score(ym, q90m, q_target)
            e97_m = tail_excess_score(ym, q97m, q_target)

            # 在 val_clean 网格搜索最优 (a, b): S = q90 + a*(q97-q90) + b*(q90-mu)
            best_e = 1e9
            best_ab = (0.0, 0.0)
            d97c = np.maximum(q97c - q90c, 0.0)
            d90c = np.maximum(q90c - mc, 0.0)
            for a in np.linspace(0.0, 1.5, 16):
                for b in np.linspace(-0.4, 0.6, 11):
                    Sc = q90c + a * d97c + b * d90c
                    val = tail_excess_score(yc, Sc, q_target)
                    if val < best_e:
                        best_e = val
                        best_ab = (float(a), float(b))
            a_opt, b_opt = best_ab
            Sm = q90m + a_opt * np.maximum(q97m - q90m, 0.0) + b_opt * np.maximum(q90m - mm, 0.0)
            eopt_m = tail_excess_score(ym, Sm, q_target)

            sum_q90_c += e90_c * len(yc)
            sum_q97_c += e97_c * len(yc)
            sum_opt_c += best_e * len(yc)
            sum_q90_m += e90_m * len(ym)
            sum_q97_m += e97_m * len(ym)
            sum_opt_m += eopt_m * len(ym)

            print(
                f"{g:10s} | {e90_c:8.2f} {e97_c:8.2f} {best_e:8.2f} | "
                f"{a_opt:7.2f} {b_opt:7.2f} | {e90_m:8.2f} {e97_m:8.2f} {eopt_m:8.2f}"
            )
        print(
            f"{'WEIGHTED':10s} | {sum_q90_c/tot_n_c:8.2f} {sum_q97_c/tot_n_c:8.2f} {sum_opt_c/tot_n_c:8.2f} | "
            f"{'':7s} {'':7s} | {sum_q90_m/tot_n_m:8.2f} {sum_q97_m/tot_n_m:8.2f} {sum_opt_m/tot_n_m:8.2f}"
        )

    # 2. 单族对比：LGB vs CAT vs NN vs Blend 在 tail_excess_score(q=0.980) 上的表现
    print("\n" + "=" * 78)
    print("[DIAG 2] 各单族模型在 val_main 上的加权尾部超额 ME(q=0.980) 对比")
    print("=" * 78)
    for name, fn in [
        ("LGB_V2b", "lgb_oof_val_main.parquet"),
        ("CAT_V4b", "cat_oof_val_main.parquet"),
        ("NN_V4c", "nn_oof_val_main.parquet"),
        ("BLEND_V5", "blend_oof_val_main.parquet"),
    ]:
        df = pl.read_parquet(art / fn)
        n = len(df)
        w_q90 = w_q97 = w_mu = 0.0
        for g in sorted(df["lgs_company_nm"].unique().to_list()):
            sub = df.filter(pl.col("lgs_company_nm") == g)
            y = sub["y_total_hours"].to_numpy().astype(np.float64)
            w_mu += tail_excess_score(y, sub["pred_mean"].to_numpy().astype(np.float64), 0.980) * len(y)
            w_q90 += tail_excess_score(y, sub["pred_q90"].to_numpy().astype(np.float64), 0.980) * len(y)
            w_q97 += tail_excess_score(y, sub["pred_q97"].to_numpy().astype(np.float64), 0.980) * len(y)
        print(f"  {name:10s}: using_mu={w_mu/n:7.2f}h | using_q90={w_q90/n:7.2f}h | using_q97={w_q97/n:7.2f}h")

    # 3. 成熟池规模统计
    print("\n" + "=" * 78)
    print("[DIAG 3] 各切分 p_obs>=0.96 全量成熟池行数")
    print("=" * 78)
    for sp in ["val_clean", "val_main", "full_test"]:
        p = feat_dir / f"feat_{sp}_train.parquet"
        if p.exists():
            df_s = pl.scan_parquet(p).select(["p_obs"]).collect()
            n_tot = len(df_s)
            n_96 = int((df_s["p_obs"] >= 0.96).sum())
            n_97 = int((df_s["p_obs"] >= 0.97).sum())
            n_98 = int((df_s["p_obs"] >= 0.98).sum())
            print(f"  {sp:10s}: total={n_tot:,} | p>=0.96: {n_96:,} | p>=0.97: {n_97:,} | p>=0.98: {n_98:,}")

    # 4. 剖析 LSP_0007 跨周漂移 & LSP_0004 重尾成因
    print("\n" + "=" * 78)
    print("[DIAG 4] LSP_0007 跨周四阶段均值/P90 漂移 & LSP_0004 重尾渠道剖析")
    print("=" * 78)
    st = pl.read_parquet(art / "stage_events_clean.parquet")
    core = pl.read_parquet(paths["work_dir"] / "train_core.parquet").select([
        "pkg_no", "lgs_company_nm", "pay_time", "y_total_hours", "pre_issue_hours",
        "chnl_cd", "wh_id", "shpp_prvn_nm", "shpp_type", "is_combine_ord",
    ])
    j = core.join(st.select(["pkg_no", "dur_w", "dur_l", "dur_c", "dur_m", "is_3p_merchant"]), on="pkg_no", how="left")
    j = j.with_columns([
        (pl.col("y_total_hours") - pl.col("pre_issue_hours")).alias("y_rem"),
        pl.when(pl.col("pay_time") < pl.datetime(2026, 9, 3))
        .then(pl.lit("1_train_pre0903"))
        .when(pl.col("pay_time") < pl.datetime(2026, 9, 12))
        .then(pl.lit("2_val_clean"))
        .otherwise(pl.lit("3_val_main"))
        .alias("period"),
    ])

    lsp7 = (
        j.filter(pl.col("lgs_company_nm") == "LSP_0007")
        .group_by("period")
        .agg([
            pl.len().alias("n"),
            pl.col("y_rem").mean().round(2).alias("y_rem_mean"),
            pl.col("y_rem").quantile(0.90).round(2).alias("y_rem_p90"),
            pl.col("y_rem").quantile(0.975).round(2).alias("y_rem_p975"),
            pl.col("dur_w").mean().round(2).alias("W_mean"),
            pl.col("dur_l").mean().round(2).alias("L_mean"),
            pl.col("dur_c").mean().round(2).alias("C_mean"),
            pl.col("dur_m").mean().round(2).alias("M_mean"),
            pl.col("is_3p_merchant").mean().round(4).alias("rate_3p"),
        ])
        .sort("period")
    )
    print("\n[LSP_0007 按时期四阶段耗时拆解]:")
    print(lsp7)

    # LSP_0004 重尾分组剖析
    lsp4 = (
        j.filter((pl.col("lgs_company_nm") == "LSP_0004") & (pl.col("period") == "3_val_main"))
        .group_by(["chnl_cd", "shpp_type", "is_3p_merchant"])
        .agg([
            pl.len().alias("n"),
            pl.col("y_rem").mean().round(1).alias("mean"),
            pl.col("y_rem").quantile(0.90).round(1).alias("p90"),
            pl.col("y_rem").quantile(0.975).round(1).alias("p975"),
            (pl.col("y_rem") > 400).mean().round(4).alias("rate_gt400"),
        ])
        .filter(pl.col("n") >= 100)
        .sort("n", descending=True)
        .head(12)
    )
    print("\n[LSP_0004 val_main 按 (chnl_cd, shpp_type, is_3p) 尾部剖析]:")
    print(lsp4)


if __name__ == "__main__":
    main()
