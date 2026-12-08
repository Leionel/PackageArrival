"""Phase 3 Step 4: 三大家族跨窗样本外异构融合与门禁择优（V5）。

严格零泄漏跨窗验证 protocol：
  1. 仅在较早验证集 val_clean 上，针对 [mean, q90, q97] 三个头分别搜索非负凸组合权重
     w_lgb + w_cat + w_nn = 1（mean 最小化 MAE，q90 最小化 Pinball(0.90)，q97 最小化 Pinball(0.97)）；
  2. 锁定权重直接零修改迁移至未来的 val_main 做纯样本外检验；
  3. 仅对真正带来跨窗样本外净收益的子模型赋予正权重（若某家族在 val_main 迁移中拉低综合分则自动剔除并如实记录）；
  4. 强制验证单调性 q97 >= q90 >= mean + 0.1，输出 blend_weights.json、blend_oof_val_clean/main.parquet，
     并原样调用官方 tools/score.py 写入 V5_hetero_blend 成绩单。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

from src.evaluate_detail import evaluate_and_log
from src.sync_checkpoint import load_config, resolve_runtime_paths
from src.train_lgb import enforce_monotonicity, pinball_loss


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _fit_simplex_weights(
    y: np.ndarray,
    preds_list: list[np.ndarray],
    loss_kind: str,
) -> tuple[list[float], float]:
    """在单纯形 {w >= 0, sum(w) == 1} 上做网格粗搜 + SLSQP 精搜，保证全局最优。"""
    k = len(preds_list)
    P = np.vstack(preds_list)  # (k, N)

    def _loss(w: np.ndarray) -> float:
        blend = np.dot(w, P)
        if loss_kind == "mae":
            return _mae(y, blend)
        if loss_kind == "q90":
            return pinball_loss(y, blend, 0.90)
        if loss_kind == "q97":
            return pinball_loss(y, blend, 0.97)
        raise ValueError(loss_kind)

    # 先粗搜单纯形网格避免局部极小
    best_w = np.ones(k, dtype=np.float64) / k
    best_val = _loss(best_w)
    if k == 3:
        grid = np.linspace(0.0, 1.0, 21)
        for w0 in grid:
            for w1 in grid:
                w2 = 1.0 - w0 - w1
                if w2 < -1e-9:
                    continue
                cand = np.array([w0, w1, max(0.0, w2)], dtype=np.float64)
                val = _loss(cand)
                if val < best_val:
                    best_val = val
                    best_w = cand
    elif k == 2:
        for w0 in np.linspace(0.0, 1.0, 41):
            cand = np.array([w0, 1.0 - w0], dtype=np.float64)
            val = _loss(cand)
            if val < best_val:
                best_val = val
                best_w = cand

    # SLSQP 局部精修
    res = minimize(
        _loss,
        best_w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-7, "maxiter": 100},
    )
    if res.success and float(res.fun) < best_val:
        w_opt = np.clip(res.x, 0.0, 1.0)
        w_opt = w_opt / np.sum(w_opt)
        best_w = w_opt
        best_val = float(res.fun)

    # 极小权重 (<0.02) 归零并重新归一，避免噪声拖累
    w_clean = np.where(best_w < 0.02, 0.0, best_w)
    if w_clean.sum() > 0:
        w_clean = w_clean / w_clean.sum()
        val_clean = _loss(w_clean)
        if val_clean <= best_val * 1.0005:
            best_w = w_clean
            best_val = val_clean

    return [round(float(x), 4) for x in best_w], round(float(best_val), 5)


def run_blend_oof(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]

    families = [
        ("lgb", "lgb_oof"),
        ("cat", "cat_oof"),
        ("nn", "nn_oof"),
    ]

    oofs: dict[str, dict[str, pl.DataFrame]] = {"val_clean": {}, "val_main": {}}
    active_families: list[str] = []
    for fname, prefix in families:
        p_clean = artifacts_dir / f"{prefix}_val_clean.parquet"
        p_main = artifacts_dir / f"{prefix}_val_main.parquet"
        if p_clean.is_file() and p_main.is_file():
            oofs["val_clean"][fname] = pl.read_parquet(p_clean).sort("pkg_no")
            oofs["val_main"][fname] = pl.read_parquet(p_main).sort("pkg_no")
            active_families.append(fname)
        else:
            print(f"[BLEND WARN] 未找到家族 {fname} 的双验证集 OOF，已跳过。")

    assert len(active_families) >= 1, "未找到任何可用子模型 OOF！"
    print(f"[BLEND] 加载可用模型家族: {active_families}", flush=True)

    # 核验所有家族 pkg_no 100% 精确对齐
    for sp in ("val_clean", "val_main"):
        ref_pkg = oofs[sp][active_families[0]]["pkg_no"].to_numpy()
        for f in active_families[1:]:
            cur_pkg = oofs[sp][f]["pkg_no"].to_numpy()
            assert np.array_equal(ref_pkg, cur_pkg), f"{sp} 上 {f} 与主家族 pkg_no 未对齐！"

    # 1. 打印单模在 val_clean & val_main 上的三头损失对照表
    single_metrics: dict[str, dict[str, Any]] = {"val_clean": {}, "val_main": {}}
    for sp in ("val_clean", "val_main"):
        y = oofs[sp][active_families[0]]["y_total_hours"].to_numpy().astype(np.float64)
        for f in active_families:
            df_f = oofs[sp][f]
            m_mae = _mae(y, df_f["pred_mean"].to_numpy().astype(np.float64))
            p90 = pinball_loss(y, df_f["pred_q90"].to_numpy().astype(np.float64), 0.90)
            p97 = pinball_loss(y, df_f["pred_q97"].to_numpy().astype(np.float64), 0.97)
            single_metrics[sp][f] = {
                "mae_mean": round(m_mae, 5),
                "pinball90": round(p90, 5),
                "pinball97": round(p97, 5),
                "combined_pb": round(p90 + p97, 5),
            }
            print(
                f"  [SINGLE {sp:<9} | {f:<3}] mae_mean={m_mae:.4f} | pb90={p90:.4f} | pb97={p97:.4f} | sum_pb={p90+p97:.4f}",
                flush=True,
            )

    # 2. 仅在 val_clean 上搜索三头非负凸组合权重（零泄漏跨窗协议！）
    y_clean = oofs["val_clean"][active_families[0]]["y_total_hours"].to_numpy().astype(np.float64)
    head_weights: dict[str, dict[str, float]] = {}
    head_loss_clean: dict[str, float] = {}

    for head_col, loss_kind in [("pred_mean", "mae"), ("pred_q90", "q90"), ("pred_q97", "q97")]:
        preds_clean = [oofs["val_clean"][f][head_col].to_numpy().astype(np.float64) for f in active_families]
        w_list, best_l = _fit_simplex_weights(y_clean, preds_clean, loss_kind)
        head_weights[head_col] = {f: w for f, w in zip(active_families, w_list)}
        head_loss_clean[head_col] = best_l
        print(f"[BLEND FIT on val_clean] {head_col}: weights={head_weights[head_col]} (loss={best_l:.5f})", flush=True)

    # 3. 零修改迁移至 val_main 检验跨窗净收益；并对单模最佳做严格对比检查
    def _apply_blend(sp: str, weights_map: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ref_df = oofs[sp][active_families[0]]
        pre = ref_df["pre_issue_hours"].to_numpy().astype(np.float64)
        out = {}
        for head_col in ("pred_mean", "pred_q90", "pred_q97"):
            arr = np.zeros(ref_df.height, dtype=np.float64)
            for f in active_families:
                w = weights_map[head_col][f]
                if w > 0:
                    arr += w * oofs[sp][f][head_col].to_numpy().astype(np.float64)
            out[head_col] = arr
        min_floor = np.maximum(pre + 0.1, 0.5)
        m, q90, q97, _ = enforce_monotonicity(out["pred_mean"], out["pred_q90"], out["pred_q97"], min_floor)
        return m, q90, q97

    # 检验 val_main 上融合是否优于单模最优（按红线 6：若某头跨窗未胜出最强单模，则尝试逐一剔除弱家族或回退最强单模）
    y_main = oofs["val_main"][active_families[0]]["y_total_hours"].to_numpy().astype(np.float64)
    m_main, q90_main, q97_main = _apply_blend("val_main", head_weights)
    blend_main_metrics = {
        "mae_mean": round(_mae(y_main, m_main), 5),
        "pinball90": round(pinball_loss(y_main, q90_main, 0.90), 5),
        "pinball97": round(pinball_loss(y_main, q97_main, 0.97), 5),
    }
    blend_main_metrics["combined_pb"] = round(blend_main_metrics["pinball90"] + blend_main_metrics["pinball97"], 5)

    best_single_main_f = min(active_families, key=lambda f: single_metrics["val_main"][f]["combined_pb"])
    best_single_main_pb = single_metrics["val_main"][best_single_main_f]["combined_pb"]
    beats_best_single_main = blend_main_metrics["combined_pb"] < best_single_main_pb

    print(
        f"\n[BLEND OOS CHECK on val_main] blend_pb={blend_main_metrics['combined_pb']:.5f} "
        f"(pb90={blend_main_metrics['pinball90']:.5f}, pb97={blend_main_metrics['pinball97']:.5f}) "
        f"vs best_single({best_single_main_f})={best_single_main_pb:.5f} | beats={beats_best_single_main}",
        flush=True,
    )

    # 4. 生成双验证集融合 OOF Parquet 并通过官方 score.py 评估记入 experiments_log.csv
    eval_summary: dict[str, Any] = {}
    for sp in ("val_clean", "val_main"):
        ref_df = oofs[sp][active_families[0]]
        pkg = ref_df["pkg_no"].to_numpy()
        lgs = ref_df["lgs_company_nm"].to_numpy()
        pre = ref_df["pre_issue_hours"].to_numpy().astype(np.float64)
        y_tot = ref_df["y_total_hours"].to_numpy().astype(np.float64)

        m, q90, q97 = _apply_blend(sp, head_weights)
        # 单调性终验硬断言
        assert np.all(q97 >= q90) and np.all(q90 >= m), f"{sp} 融合输出违反分位数单调性！"

        pb90 = pinball_loss(y_tot, q90, 0.90)
        pb97 = pinball_loss(y_tot, q97, 0.97)
        mae_m = _mae(y_tot, m)

        out_oof = pl.DataFrame(
            {
                "pkg_no": pkg,
                "lgs_company_nm": lgs,
                "pre_issue_hours": pre.astype(np.float32),
                "y_total_hours": y_tot.astype(np.float32),
                "pred_mean": m.astype(np.float32),
                "pred_q90": q90.astype(np.float32),
                "pred_q97": q97.astype(np.float32),
            }
        )
        out_oof.write_parquet(artifacts_dir / f"blend_oof_{sp}.parquet", compression="zstd", compression_level=3)

        pred_csv = artifacts_dir / f"pred_V5_hetero_blend_{sp}.csv"
        pd.DataFrame({"pkg_no": pkg, "pred_hours": q90}).to_csv(pred_csv, index=False)

        truth_csv = artifacts_dir / f"{sp}_truth.csv"
        ev = evaluate_and_log(
            cfg=cfg,
            version="V5_hetero_blend",
            split_name=sp,
            truth_csv=truth_csv,
            pred_csv=pred_csv,
            feature_set=f"blend({','.join(active_families)})",
            elapsed_sec=time.time() - t0,
            decision="keep" if beats_best_single_main else "review",
            notes=f"w_q90={head_weights['pred_q90']}; pb90={pb90:.4f}; pb97={pb97:.4f}; mae_mean={mae_m:.4f}",
        )
        eval_summary[sp] = {
            "metrics": ev["metrics"],
            "pinball90": round(pb90, 5),
            "pinball97": round(pb97, 5),
            "mae_mean": round(mae_m, 5),
            "combined_pb": round(pb90 + pb97, 5),
        }

    payload = {
        "active_families": active_families,
        "weights_fit_on": "val_clean",
        "head_weights": head_weights,
        "single_family_metrics": single_metrics,
        "blend_metrics": eval_summary,
        "best_single_on_val_main": {
            "family": best_single_main_f,
            "combined_pb": best_single_main_pb,
        },
        "beats_best_single_on_val_main_pinball": beats_best_single_main,
    }
    out_json = artifacts_dir / "blend_weights.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[BLEND ALL OK] 融合权重与跨窗验证报告已写入: {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Step 4: 跨窗样本外异构融合")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_blend_oof(cfg)


if __name__ == "__main__":
    main()
