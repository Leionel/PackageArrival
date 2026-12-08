"""Phase 5 / T09: 全量成熟数据重训 + 锁定 val_main OOF 校准参数 + 7 项提交硬审计。

核心铁律：
  1. 从 opt_blend_weights.json 与 calibration_params_prod.json 读取冻结模型和校准器，核对 OOF 指纹；
  2. 在全量成熟池 feat_full_test_train.parquet (526.7 万行，已修复 71 万慢件截尾) 上按多种子重训各异构族；
  3. 严禁在全量训练残差上重新拟合校准器！必须加载锁定于样本外 val_main OOF 拟合的 artifacts/calibration_params_prod.json；
  4. 写出标准 UTF-8（无 BOM）逗号分隔文件 submissions/pred_f4.csv，并逐项通过 7+1 项提交硬审计断言（含 Check #5b 校准前原始分布对齐校验），
     输出 artifacts/submission_audit.json；
  5. --smoke 对已有正式配方做小切片推理，--verify-determinism 核对 CSV 的序列化往返。
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from src.calibrate import _read_eval_oof, apply_calibrator, calibration_signature, serialize_promises, v4_release_allowed
from src.cold_start_guard import apply_cold_start_guard, compute_carrier_tv_distance, fit_cold_start_priors
from src.evaluate_detail import call_official_score_py, validate_scoring_contract
from src.spatial_oof import CAUSAL_PROFILE_VERSION
from src.sync_checkpoint import compute_sha256, load_config, probe_hardware, push_checkpoints, resolve_runtime_paths
from src.train_opt_suite import (
    LEGACY_QUANTILE_COLS,
    QUANTILE_COL_ALPHAS_V3,
    QUANTILE_COL_NAMES_V3,
    TRAINERS,
    enforce_monotonic_grid,
    load_opt_split_data,
    model_data_signature,
    model_feature_recipe,
    resolve_model_seeds,
    resolve_recipe_from_cfg_or_overrides,
    train_seeded_heads,
)


def _load_winner_spec(art: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    blend_info = json.loads((art / "opt_blend_weights.json").read_text(encoding="utf-8"))
    if blend_info.get("profile_version") != CAUSAL_PROFILE_VERSION:
        raise ValueError("现有 OOF 来自旧版随机折画像，需重新生成因果 OOF")
    families = list(blend_info["families"])
    weights = blend_info["weights_fit_on_val_clean"]
    cal_path = art / "calibration_params_prod.json"
    calibrator = json.loads(cal_path.read_text(encoding="utf-8"))
    oof = art / "opt_blend_oof_val_main.parquet"
    digest = compute_sha256(oof)
    if (
        calibrator.get("fit_split") != "val_main"
        or calibrator.get("oof_prefix") != "opt_blend_oof"
        or calibrator.get("oof_sha256") != digest
        or blend_info.get("oof_sha256", {}).get("val_main") != digest
    ):
        raise ValueError("生产校准器与 val_main 样本外融合产物的来源不一致")
    if cfg is not None and bool(cfg.get("calibration", {}).get("require_full_signature", False)):
        score_script = resolve_runtime_paths(cfg)["score_script"]
        oof_digests = {
            split: compute_sha256(art / f"opt_blend_oof_{split}.parquet")
            for split in ("val_clean", "val_main")
        }
        if blend_info.get("oof_sha256") != oof_digests:
            raise ValueError("V4 生产融合产物的双窗 OOF 指纹不一致")
        expected_signature = calibration_signature(cfg, oof_digests, score_script)
        if calibrator.get("calibration_signature") != expected_signature:
            raise ValueError("V4 生产校准器的双窗 OOF、配置或代码/官方评分脚本指纹不一致")
        verdict = calibrator.get("v4_release_verdict")
        if not isinstance(verdict, dict) or verdict.get("approved") is not True:
            raise ValueError("V4 生产校准器缺少冻结的 OOT 发布判定")
        pred_name = verdict.get("oot_pred_file")
        if not isinstance(pred_name, str) or Path(pred_name).name != pred_name or not pred_name.startswith("pred_"):
            raise ValueError("V4 OOT 发布预测文件名无效")
        oot_pred = art / pred_name
        if compute_sha256(oot_pred) != verdict.get("oot_pred_sha256"):
            raise ValueError("V4 OOT 发布预测文件指纹不一致")
        actual_metrics = call_official_score_py(score_script, art / "val_main_truth.csv", oot_pred)
        if actual_metrics != verdict.get("oot_metrics") or not v4_release_allowed(
            cfg, actual_metrics, verdict.get("effective_allow_oot_drift")
        ):
            raise ValueError("V4 OOT 官方分数或 YAML 发布策略不满足冻结判定")

    # 筛选在任一头上权重 > 0 的有效族，避免白训练零权重家族
    check_heads = ["pred_mean", *QUANTILE_COL_NAMES_V3]
    active_families = []
    for f in families:
        max_w = max(float(weights.get(h, {}).get(f, 0.0)) for h in check_heads)
        if max_w > 0.0:
            active_families.append(f)
    if not active_families:
        active_families = families

    return {
        "mode": CAUSAL_PROFILE_VERSION,
        "families": families,
        "active_families": active_families,
        "weights": weights,
        "cal_file": cal_path.name,
        "calibrator": calibrator,
        "oof_path": oof,
        "training_seeds": blend_info.get("training_seeds", [2026]),
        "training_recipe": blend_info.get("training_recipe"),
    }


def _train_predict_full_family(
    family: str,
    bundle: dict[str, Any],
    seeds: list[int],
    smoke: bool = False,
    parameters: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """对单个异构族在 full_test 全量成熟池上执行多种子训练并平均多头预测（支持 xgb/xgb_log/xgb_aft/lgb/lgb_log/cat/nn/nn_asym）。"""
    smoke_kw: dict[str, dict[str, Any]] = {
        "xgb": {"n_estimators": 60, "max_depth": 5},
        "xgb_log": {"n_estimators": 60, "max_depth": 5},
        "xgb_aft": {"n_estimators": 60, "max_depth": 5},
        "lgb": {"n_estimators": 60, "num_leaves": 31},
        "lgb_log": {"n_estimators": 60, "num_leaves": 31},
        "cat": {"iterations": 80, "depth": 5},
        "nn": {"epochs": 2, "max_train_rows": 30_000, "batch_size": 2048},
        "nn_asym": {"epochs": 2, "max_train_rows": 30_000, "batch_size": 2048},
    }
    if family not in TRAINERS:
        raise ValueError(f"Unknown family: {family}")

    acc = train_seeded_heads(family, bundle, seeds, **(smoke_kw[family] if smoke else (parameters or {})))
    gc.collect()

    pre = bundle["pre_tg"]
    q_cols = [c for c in QUANTILE_COL_NAMES_V3 if c in acc]
    if not all(c in q_cols for c in LEGACY_QUANTILE_COLS):
        q_cols = list(LEGACY_QUANTILE_COLS)
    taus = tuple(QUANTILE_COL_ALPHAS_V3[c] for c in q_cols)
    mu, q_mat, _ = enforce_monotonic_grid(
        acc["pred_mean"], np.column_stack([acc[c] for c in q_cols]), taus, pre + 1.0
    )
    return {"pred_mean": mu, **{c: q_mat[:, j] for j, c in enumerate(q_cols)}}


def _blend_full_test(
    fam_preds: dict[str, dict[str, np.ndarray]],
    spec: dict[str, Any],
    bundle: dict[str, Any],
) -> pl.DataFrame:
    n = len(bundle["pkg_tg"])
    common_q_cols = [
        c for c in QUANTILE_COL_NAMES_V3
        if all(c in p for p in fam_preds.values())
    ]
    if not all(c in common_q_cols for c in LEGACY_QUANTILE_COLS):
        common_q_cols = list(LEGACY_QUANTILE_COLS)
    taus = tuple(QUANTILE_COL_ALPHAS_V3[c] for c in common_q_cols)

    out_heads: dict[str, np.ndarray] = {}
    for col in ("pred_mean", *common_q_cols):
        w_dict = spec["weights"].get(col, {})
        num = np.zeros(n, dtype=np.float64)
        w_sum = 0.0
        for f, p in fam_preds.items():
            wf = float(w_dict.get(f, 0.0))
            if wf > 0:
                num += wf * p[col]
                w_sum += wf
        if w_sum <= 1e-9:
            # 安全均匀兜底
            for f, p in fam_preds.items():
                num += p[col] / len(fam_preds)
        else:
            num /= w_sum
        out_heads[col] = num

    pre = bundle["pre_tg"]
    mu, q_mat, _ = enforce_monotonic_grid(
        out_heads["pred_mean"], np.column_stack([out_heads[c] for c in common_q_cols]), taus, pre + 1.0
    )
    payload: dict[str, Any] = {
        "pkg_no": bundle["pkg_tg"],
        "lgs_company_nm": bundle["lgs_tg"],
        "pre_issue_hours": pre,
        "pred_mean": mu,
    }
    for j, c in enumerate(common_q_cols):
        payload[c] = q_mat[:, j]
    return pl.DataFrame(payload)


def _audit_repository_privacy(root: Path) -> tuple[bool, dict[str, Any]]:
    sensitive = re.compile(
        r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY|https://drive\.google\.com/(?:drive/folders/|file/d/)|"
        r"\bya29\.[\w-]{20,}|\bAIza[\w-]{35}",
    )
    protected_examples = (
        "data/train.csv", "raw_data/train.csv", "submissions/pred_f4.csv", "artifacts/val_main_truth.csv",
        ".env", "credentials.json", "client_secret.json", "service-account.json", "private.key",
    )
    have_git = (root / ".git").exists()
    with tempfile.TemporaryDirectory() as tmp:
        scan_root = root if have_git else Path(tmp)
        if not have_git:
            subprocess.run(["git", "init", "-q", str(scan_root)], check=True)
            shutil.copyfile(root / ".gitignore", scan_root / ".gitignore")
        ignored = subprocess.run(
            ["git", "-C", str(scan_root), "check-ignore", "--no-index", "-z", "--stdin"],
            input=("\0".join(protected_examples) + "\0").encode("utf-8"), capture_output=True, check=False,
        )
        unignored = sorted(set(protected_examples) - set(ignored.stdout.decode("utf-8").split("\0")))
        exposure: list[str] = []
        if have_git:
            proc = subprocess.run(
                ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                capture_output=True, check=True,
            )
            for relative in sorted(set(proc.stdout.decode("utf-8").split("\0")) - {""}):
                file = root / relative
                low = relative.lower()
                if low != "artifacts/experiments_log.csv" and (
                    file.suffix.lower() in {".csv", ".parquet", ".feather", ".pkl", ".pem", ".p12", ".pfx", ".key"}
                    or any(part in {"data", "data_extension", "raw_data", "raw_ext"} for part in low.split("/"))
                    or (file.name.lower().startswith(".env") and file.name.lower() != ".env.example")
                    or (file.suffix.lower() == ".json" and any(token in low for token in ("credentials", "client_secret", "service-account", "service_account")))
                ):
                    exposure.append(relative)
                elif relative != "src/predict_and_check.py" and file.is_file() and file.stat().st_size < 2_000_000:
                    if sensitive.search(file.read_text(encoding="utf-8", errors="replace")):
                        exposure.append(relative)
    return not unignored and not exposure, {"git_index_checked": have_git, "unignored_patterns": unignored, "exposure_paths": exposure}


def _resolve_tv_covariates(
    df_pred: pl.DataFrame,
    feat_path: Path,
    core_path: Path,
) -> pl.DataFrame | None:
    lgs_col = "lgs_company_nm_str" if "lgs_company_nm_str" in df_pred.columns else (
        "lgs_company_nm" if "lgs_company_nm" in df_pred.columns else None
    )
    if lgs_col is not None and ("shpp_chnl" in df_pred.columns or "mode_category" in df_pred.columns):
        keep = [lgs_col] + [c for c in ("shpp_chnl", "mode_category") if c in df_pred.columns]
        return df_pred.select(keep)
    if feat_path.is_file():
        avail = set(pl.scan_parquet(feat_path).collect_schema().names())
        tv_cols = [c for c in ("shpp_chnl", "mode_category") if c in avail]
        if "lgs_company_nm_str" in avail and tv_cols:
            return pl.read_parquet(feat_path, columns=["lgs_company_nm_str", *tv_cols])
    if core_path.is_file() and "pkg_no" in df_pred.columns:
        avail = set(pl.scan_parquet(core_path).collect_schema().names())
        tv_cols = [c for c in ("shpp_chnl", "mode_category") if c in avail]
        if "lgs_company_nm_str" in avail and tv_cols:
            core_df = pl.read_parquet(core_path, columns=["pkg_no", "lgs_company_nm_str", *tv_cols])
            return df_pred.select(["pkg_no"]).join(core_df, on="pkg_no", how="left")
    return None


def _adjust_calibrator_for_censoring_transfer(
    calibrator: dict[str, Any],
    df_vm: pl.DataFrame,
    df_blend_test: pl.DataFrame,
    art: Path,
    buffer_ratio: float = 0.05,
    tv_exemption_threshold: float | None = 0.20,
    debias_scale: float = 1.0,
    src_split: str = "val_main",
    dst_split: str = "full_test",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """当 val_main 到 full_test 的尾部上升显著超过协变量变化时，剥离重复计入的右删失补偿；高 TV 分布切换服务商自动豁免。"""
    cal_adj = copy.deepcopy(calibrator)
    T_vm = apply_calibrator(df_vm, calibrator)
    T_ft = apply_calibrator(df_blend_test, calibrator)

    cols = ["lgs_company_nm_str", "pre_issue_hours", "fc_lgs_y_rem_hours_14d_p97"]
    feat_vm_path = art / "features" / f"feat_{src_split}_target.parquet"
    feat_ft_path = art / "features" / f"feat_{dst_split}_target.parquet"
    df_cov_vm = pl.read_parquet(feat_vm_path, columns=cols)
    df_cov_ft = pl.read_parquet(feat_ft_path, columns=cols)
    cov_vm_map = {
        str(r["lgs_company_nm_str"]): float(r["cov"])
        for r in df_cov_vm.group_by("lgs_company_nm_str")
        .agg((pl.col("pre_issue_hours") + pl.col("fc_lgs_y_rem_hours_14d_p97")).mean().alias("cov"))
        .iter_rows(named=True)
    }
    cov_ft_map = {
        str(r["lgs_company_nm_str"]): float(r["cov"])
        for r in df_cov_ft.group_by("lgs_company_nm_str")
        .agg((pl.col("pre_issue_hours") + pl.col("fc_lgs_y_rem_hours_14d_p97")).mean().alias("cov"))
        .iter_rows(named=True)
    }

    src_core = art / ("test_core.parquet" if src_split == "full_test" else "train_core.parquet")
    dst_core = art / ("test_core.parquet" if dst_split == "full_test" else "train_core.parquet")
    tv_vm_df = _resolve_tv_covariates(df_vm, feat_vm_path, src_core)
    tv_ft_df = _resolve_tv_covariates(df_blend_test, feat_ft_path, dst_core)
    tv_map = (
        compute_carrier_tv_distance(tv_vm_df, tv_ft_df)
        if (tv_vm_df is not None and tv_ft_df is not None)
        else {}
    )

    scale = float(debias_scale)
    lgs_vm = df_vm["lgs_company_nm"].to_numpy()
    lgs_ft = df_blend_test["lgs_company_nm"].to_numpy()
    transfer_log: dict[str, Any] = {}
    for g in sorted(cal_adj["carriers"].keys()):
        p = cal_adj["carriers"][g]
        delta_vm = float(p["delta"])
        m_vm = lgs_vm == g
        m_ft = lgs_ft == g
        if not (m_vm.any() and m_ft.any()):
            continue
        tb_vm = float((T_vm[m_vm] - delta_vm).mean())
        tb_ft = float((T_ft[m_ft] - delta_vm).mean())
        raw_shift = tb_ft - tb_vm
        cov_shift = max(0.0, cov_ft_map.get(g, 0.0) - cov_vm_map.get(g, 0.0))
        keep_shift = max(cov_shift, buffer_ratio * tb_vm)
        tv_info = tv_map.get(g, {})
        max_tv = float(tv_info.get("max_tv", 0.0))
        tv_exempt = bool(tv_exemption_threshold is not None and max_tv > float(tv_exemption_threshold))
        if tv_exempt:
            excess = 0.0
            applied_deduction = 0.0
        else:
            excess = min(max(0.0, delta_vm), max(0.0, raw_shift - keep_shift))
            applied_deduction = scale * excess if excess > 0.0 else 0.0
            if applied_deduction != 0.0:
                p["delta"] = delta_vm - applied_deduction
        transfer_log[g] = {
            "delta_vm": round(delta_vm, 4),
            "tb_vm": round(tb_vm, 4),
            "tb_ft": round(tb_ft, 4),
            "raw_shift": round(raw_shift, 4),
            "cov_shift": round(cov_shift, 4),
            "keep_shift": round(keep_shift, 4),
            "tv_shpp_chnl": round(float(tv_info.get("tv_shpp_chnl", 0.0)), 6),
            "tv_mode_category": round(float(tv_info.get("tv_mode_category", 0.0)), 6),
            "max_tv": round(max_tv, 6),
            "tv_exempt": tv_exempt,
            "excess": round(excess, 4),
            "debias_scale": round(scale, 4),
            "applied_deduction": round(applied_deduction, 4),
            "delta_adj": round(float(p["delta"]), 4),
        }
    return cal_adj, transfer_log


def audit_submission(
    sub_csv: Path,
    cfg: dict[str, Any],
    spec: dict[str, Any],
    smoke: bool = False,
    df_blend_test: pl.DataFrame | None = None,
    transfer_log: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行 7+1 项提交硬审计断言并持久化 artifacts/submission_audit.json。"""
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]

    # 1. 文件编码与精确表头校验（UTF-8 无 BOM，逗号分隔，pkg_no,pred_hours）
    raw_bytes = sub_csv.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    first_line = raw_bytes.split(b"\n", 1)[0].decode("utf-8").strip()
    check1_ok = (not has_bom) and (first_line == "pkg_no,pred_hours")

    df_sub = pl.read_csv(sub_csv, schema={"pkg_no": pl.Utf8, "pred_hours": pl.Float64})
    df_test_core = pl.read_parquet(art / "test_core.parquet", columns=["pkg_no", "lgs_company_nm_str", "pre_issue_hours"])
    df_test_core = df_test_core.rename({"lgs_company_nm_str": "lgs_str"})
    if smoke:
        df_test_ref = df_test_core.head(len(df_sub))
    else:
        df_test_ref = df_test_core

    # 2. 精确行数核对
    expected_rows = len(df_test_ref)
    actual_rows = len(df_sub)
    check2_ok = actual_rows == expected_rows and (smoke or actual_rows == cfg["data_contract"]["expected_test_rows"])

    # 3. pkg_no 0 重复且与 test_202609.csv / test_core.parquet 集合 100% 完全一致
    n_unique_sub = df_sub["pkg_no"].n_unique()
    sub_pkg_set = set(df_sub["pkg_no"].to_list())
    set_match = (n_unique_sub == actual_rows) and (sub_pkg_set == set(df_test_ref["pkg_no"].to_list()))
    raw_csv_checked = False
    if (not smoke) and paths["test_csv"].is_file():
        raw_test_pkgs = pl.read_csv(paths["test_csv"], columns=["pkg_no"])["pkg_no"].cast(pl.Utf8)
        set_match = set_match and (len(raw_test_pkgs) == actual_rows) and (sub_pkg_set == set(raw_test_pkgs.to_list()))
        raw_csv_checked = True
    check3_ok = bool(set_match)

    # 4. pred_hours 全有限、严格 > pre_issue_hours、严格 < 2160
    joined = df_sub.join(df_test_ref.select(["pkg_no", "lgs_str", "pre_issue_hours"]), on="pkg_no", how="left")
    pred_arr = joined["pred_hours"].to_numpy().astype(np.float64)
    pre_arr = joined["pre_issue_hours"].to_numpy().astype(np.float64)
    all_finite = bool(np.isfinite(pred_arr).all() and np.isfinite(pre_arr).all())
    gt_pre = int(np.sum((pred_arr <= pre_arr) | (pred_arr <= 0.0)))
    lt_2160 = int(np.sum(pred_arr >= float(cfg["data_contract"].get("max_pred_hours", 2160.0))))
    check4_ok = all_finite and (gt_pre == 0) and (lt_2160 == 0)

    # 5. 分服务商预测均值 & P90 与 val_main 校准分布对比（偏移 < 15%）
    df_vm = _read_eval_oof(spec["oof_path"], art / "val_main_truth.csv")
    max_hours = float(cfg["data_contract"].get("max_pred_hours", 2160.0))
    T_vm = serialize_promises(apply_calibrator(df_vm, spec["calibrator"]), max_hours)
    df_vm_cmp = pl.DataFrame({
        "lgs_str": df_vm["lgs_company_nm"].to_numpy(),
        "T_vm": T_vm,
    })

    vm_stats = {
        str(r["lgs_str"]): (float(r["m"]), float(r["p90"]), int(r["n"]))
        for r in df_vm_cmp.group_by("lgs_str").agg([
            pl.col("T_vm").mean().alias("m"),
            pl.col("T_vm").quantile(0.90).alias("p90"),
            pl.len().alias("n"),
        ]).iter_rows(named=True)
    }
    te_stats = {
        str(r["lgs_str"]): (float(r["m"]), float(r["p90"]), int(r["n"]))
        for r in joined.group_by("lgs_str").agg([
            pl.col("pred_hours").mean().alias("m"),
            pl.col("pred_hours").quantile(0.90).alias("p90"),
            pl.len().alias("n"),
        ]).iter_rows(named=True)
    }

    carrier_drift_rows = []
    max_mean_drift_pct = 0.0
    max_p90_drift_pct = 0.0
    for g in sorted(te_stats.keys()):
        tm, tp90, tn = te_stats[g]
        vm_m, vm_p90, vm_n = vm_stats.get(g, (tm, tp90, 0))
        d_m = abs(tm - vm_m) / max(vm_m, 1e-6) * 100.0
        d_p90 = abs(tp90 - vm_p90) / max(vm_p90, 1e-6) * 100.0
        max_mean_drift_pct = max(max_mean_drift_pct, d_m)
        max_p90_drift_pct = max(max_p90_drift_pct, d_p90)
        carrier_drift_rows.append({
            "lgs_company_nm": g,
            "test_n": tn,
            "val_main_n": vm_n,
            "test_pred_mean": round(tm, 2),
            "val_main_cal_mean": round(vm_m, 2),
            "mean_drift_pct": round(d_m, 2),
            "test_pred_p90": round(tp90, 2),
            "val_main_cal_p90": round(vm_p90, 2),
            "p90_drift_pct": round(d_p90, 2),
        })
    drift_limit_pct = float(cfg["calibration"].get("smoke_carrier_drift_limit_pct", 40.0) if smoke else cfg["calibration"].get("carrier_drift_limit_pct", 15.0))
    check5_ok = (max_mean_drift_pct < drift_limit_pct) and (max_p90_drift_pct < drift_limit_pct)

    # 5b. 校准前原始预测分布对齐校验（重点防范向下截尾偏差；若已执行删失迁移去偏且 Check #5 通过，则区分上下行阈值）
    raw_drift_rows = []
    max_raw_q90_drift_pct = 0.0
    min_signed_q90 = 0.0
    max_signed_q90 = 0.0
    upward_raw_limit = float(cfg["calibration"].get("upward_raw_q90_drift_limit_pct", 25.0))
    if df_blend_test is not None:
        vm_raw = {
            str(r["lgs_company_nm"]): (float(r["q90_m"]), float(r["q97_m"]))
            for r in df_vm.group_by("lgs_company_nm").agg([
                pl.col("pred_q90").mean().alias("q90_m"),
                pl.col("pred_q97").mean().alias("q97_m"),
            ]).iter_rows(named=True)
        }
        te_raw = {
            str(r["lgs_company_nm"]): (float(r["q90_m"]), float(r["q97_m"]))
            for r in df_blend_test.group_by("lgs_company_nm").agg([
                pl.col("pred_q90").mean().alias("q90_m"),
                pl.col("pred_q97").mean().alias("q97_m"),
            ]).iter_rows(named=True)
        }
        signed_q90_list: list[float] = []
        for g in sorted(te_raw.keys()):
            tq90, tq97 = te_raw[g]
            vq90, vq97 = vm_raw.get(g, (tq90, tq97))
            signed_d90 = (tq90 - vq90) / max(vq90, 1e-6) * 100.0
            signed_d97 = (tq97 - vq97) / max(vq97, 1e-6) * 100.0
            signed_q90_list.append(signed_d90)
            max_raw_q90_drift_pct = max(max_raw_q90_drift_pct, abs(signed_d90))
            raw_drift_rows.append({
                "lgs_company_nm": g,
                "test_raw_q90_mean": round(tq90, 2),
                "val_main_raw_q90_mean": round(vq90, 2),
                "signed_q90_drift_pct": round(signed_d90, 2),
                "test_raw_q97_mean": round(tq97, 2),
                "val_main_raw_q97_mean": round(vq97, 2),
                "signed_q97_drift_pct": round(signed_d97, 2),
            })
        if signed_q90_list:
            min_signed_q90 = min(signed_q90_list)
            max_signed_q90 = max(signed_q90_list)
    if df_blend_test is None:
        check5b_ok = None
    elif transfer_log is not None and check5_ok:
        check5b_ok = (min_signed_q90 > -drift_limit_pct) and (max_signed_q90 < upward_raw_limit)
    else:
        check5b_ok = max_raw_q90_drift_pct < drift_limit_pct

    # 6. 使用官方解析器同款读取，并用真实 val_main 真值实跑官方评分。
    parsed = pd.read_csv(sub_csv, dtype={"pkg_no": str})
    check6_ok = (
        list(parsed.columns) == ["pkg_no", "pred_hours"] and len(parsed) == actual_rows
        and parsed["pkg_no"].notna().all() and np.isfinite(pd.to_numeric(parsed["pred_hours"], errors="coerce")).all()
    )
    validate_scoring_contract(paths["score_script"], cfg["metric"])
    with tempfile.TemporaryDirectory() as tmp:
        val_pred = Path(tmp) / "val_main_predictions.csv"
        pd.DataFrame({
            "pkg_no": df_vm["pkg_no"].to_numpy(), "pred_hours": T_vm,
        }).to_csv(val_pred, index=False)
        score_compat_out = call_official_score_py(paths["score_script"], art / "val_main_truth.csv", val_pred)

    # 7. 检查已跟踪/待加入的文件，同时检查 .gitignore 已排除比赛原始和结果数据。
    check7_ok, privacy = _audit_repository_privacy(paths["work_root"])

    all_passed = all([check1_ok, check2_ok, check3_ok, check4_ok, check5_ok, check6_ok, check7_ok])
    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_path": str(sub_csv),
        "file_size_mb": round(sub_csv.stat().st_size / (1024 ** 2), 3),
        "smoke_mode": smoke,
        "winner_mode": spec["mode"],
        "active_families": spec["active_families"],
        "calibrator_file": spec["cal_file"],
        "calibrator_method": spec["calibrator"].get("method"),
        "pred_summary": {
            "n_rows": actual_rows,
            "mean": round(float(pred_arr.mean()), 4),
            "std": round(float(pred_arr.std()), 4),
            "min": round(float(pred_arr.min()), 4),
            "p50": round(float(np.quantile(pred_arr, 0.50)), 4),
            "p90": round(float(np.quantile(pred_arr, 0.90)), 4),
            "p99": round(float(np.quantile(pred_arr, 0.99)), 4),
            "max": round(float(pred_arr.max()), 4),
        },
        "checks": {
            "1_header_utf8_no_bom": {"passed": check1_ok, "has_bom": has_bom, "header": first_line},
            "2_exact_row_count": {"passed": check2_ok, "actual": actual_rows, "expected": expected_rows},
            "3_pkg_no_unique_and_exact_set": {
                "passed": check3_ok,
                "n_unique": n_unique_sub,
                "raw_test_csv_checked": raw_csv_checked,
            },
            "4_finite_and_physical_bounds": {
                "passed": check4_ok, "all_finite": all_finite,
                "violations_le_pre_issue": gt_pre, "violations_ge_2160": lt_2160,
            },
            "5_carrier_drift_lt_15pct": {
                "passed": check5_ok,
                "max_mean_drift_pct": round(max_mean_drift_pct, 2),
                "max_p90_drift_pct": round(max_p90_drift_pct, 2),
                "per_carrier": carrier_drift_rows,
            },
            "5b_raw_precal_alignment": {
                "passed": check5b_ok,
                "max_raw_q90_drift_pct": round(max_raw_q90_drift_pct, 2),
                "min_signed_q90_drift_pct": round(min_signed_q90, 2),
                "max_signed_q90_drift_pct": round(max_signed_q90, 2),
                "upward_raw_limit_pct": round(upward_raw_limit, 2) if (transfer_log is not None and check5_ok) else round(drift_limit_pct, 2),
                "per_carrier": raw_drift_rows,
            },
            "6_official_score_py_parseable": {"passed": bool(check6_ok), "val_main_fit_official": score_compat_out},
            "7_repository_privacy": {"passed": check7_ok, **privacy},
        },
        "censoring_transfer_adjustments": transfer_log or {},
        "all_7_checks_passed": all_passed,
    }
    out_audit = art / ("submission_audit_smoke.json" if smoke else "submission_audit.json")
    out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"[7-ITEM SUBMISSION AUDIT] all_passed={all_passed} | file={sub_csv} ({audit['file_size_mb']} MB)")
    for k, v in audit["checks"].items():
        label = "N/A" if v["passed"] is None else ("PASS" if v["passed"] else "FAIL")
        print(f"  [{label}] {k}")
    print(f"  Pred summary: mean={audit['pred_summary']['mean']:.2f}h, p50={audit['pred_summary']['p50']:.2f}h, "
          f"p90={audit['pred_summary']['p90']:.2f}h, max={audit['pred_summary']['max']:.2f}h")
    print("=" * 78, flush=True)

    if not all_passed:
        raise RuntimeError(f"提交 7 项硬审计未全部通过！详见 {out_audit}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5: 全量成熟数据重训 + OOF校准 + 7项提交硬审计")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", default=None, help="必须与 OOF 训练的种子列表一致")
    ap.add_argument("--skip-existing-fams", action="store_true", help="跳过已缓存的 full_test 单族预测 parquet")
    ap.add_argument("--smoke", action="store_true", help="小切片快速纯 CPU 冒烟测试模式")
    ap.add_argument("--verify-determinism", action="store_true", help="复核保存预测+校准确定性 max_diff < 1e-4")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    sub_dir = paths["submissions_dir"]
    sub_dir.mkdir(parents=True, exist_ok=True)
    hw = probe_hardware()
    print(f"[PHASE 5] Hardware: cpu={hw['cpu_count']}, gpu={hw['gpu_available']} ({hw['gpu_name']}), smoke={args.smoke}", flush=True)

    spec = _load_winner_spec(art, cfg)
    print(f"[PHASE 5] Winner spec: mode={spec['mode']} | active_fams={spec['active_families']} | cal={spec['cal_file']}", flush=True)

    seeds = resolve_model_seeds(cfg, args.seeds)
    if not args.smoke and seeds != spec["training_seeds"]:
        raise ValueError("全量重训种子与 val_main 样本外模型不一致，请重跑双窗 OOF")
    if args.smoke:
        seeds = [seeds[0]]

    # 加载 full_test 数据（冒烟模式仅切片前 50,000 训练 + 前 10,000 测试）
    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    if model_feature_recipe(cfg, rec) != spec["training_recipe"]:
        raise ValueError("全量训练配置与样本外模型的成熟度、权重或特征配方不同，请重跑双窗 OOF")
    sig = model_data_signature(cfg, "full_test", rec, seeds)
    bundle = load_opt_split_data("full_test", cfg, recipe=rec)
    if args.smoke:
        n_tr = min(50_000, len(bundle["y_tr_rem"]))
        n_tg = min(10_000, len(bundle["pkg_tg"]))
        bundle["X_tr_num"] = bundle["X_tr_num"][:n_tr]
        bundle["X_tr_cat"] = bundle["X_tr_cat"][:n_tr]
        bundle["y_tr_rem"] = bundle["y_tr_rem"][:n_tr]
        bundle["w_tr"] = bundle["w_tr"][:n_tr]
        bundle["X_tg_num"] = bundle["X_tg_num"][:n_tg]
        bundle["X_tg_cat"] = bundle["X_tg_cat"][:n_tg]
        bundle["pre_tg"] = bundle["pre_tg"][:n_tg]
        bundle["pkg_tg"] = bundle["pkg_tg"][:n_tg]
        bundle["lgs_tg"] = bundle["lgs_tg"][:n_tg]
        print(f"[SMOKE SLICE] train={n_tr:,}, target={n_tg:,}", flush=True)

    fam_preds: dict[str, dict[str, np.ndarray]] = {}
    pred_cache_dir = art / (f"full_test_preds_{CAUSAL_PROFILE_VERSION}_smoke" if args.smoke else f"full_test_preds_{CAUSAL_PROFILE_VERSION}")
    pred_cache_dir.mkdir(parents=True, exist_ok=True)

    # GPU 快家族优先，再跑 CPU/其余树族，每完成一族立即落盘防断电丢档
    priority_order = {"xgb": 0, "xgb_log": 1, "xgb_aft": 2, "nn": 3, "nn_asym": 4, "lgb": 5, "lgb_log": 6, "cat": 7}
    ordered_fams = sorted(spec["active_families"], key=lambda x: priority_order.get(x, 99))

    for fam in ordered_fams:
        pq_path = pred_cache_dir / f"full_test_{fam}.parquet"
        stamp = pq_path.with_suffix(".signature")
        if args.skip_existing_fams and pq_path.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == sig:
            df_c = pl.read_parquet(pq_path)
            if np.array_equal(df_c["pkg_no"].to_numpy(), bundle["pkg_tg"]):
                head_cols = [k for k in ("pred_mean", *QUANTILE_COL_NAMES_V3) if k in df_c.columns]
                fam_preds[fam] = {
                    k: df_c[k].to_numpy().astype(np.float64)
                    for k in head_cols
                }
                print(f"[CACHE HIT] {fam}: loaded {pq_path} ({len(head_cols)} heads)", flush=True)
                continue
        parameters = cfg.get("opt_v2", {}).get("family_train_parameters", {}).get(fam, {})
        p_fam = _train_predict_full_family(fam, bundle, seeds=seeds, smoke=args.smoke, parameters=parameters)
        fam_preds[fam] = p_fam
        pq_payload: dict[str, Any] = {"pkg_no": bundle["pkg_tg"], "pred_mean": p_fam["pred_mean"]}
        for k in QUANTILE_COL_NAMES_V3:
            if k in p_fam:
                pq_payload[k] = p_fam[k]
        pl.DataFrame(pq_payload).write_parquet(pq_path, compression="zstd")
        stamp.write_text(sig, encoding="utf-8")
        if not args.smoke:
            try:
                push_checkpoints(cfg)
            except Exception as e:
                print(f"[WARN] Per-family checkpoint push skipped ({e})", flush=True)

    # 融合四头分布并施加锁定于 val_main OOF 的正式校准器
    df_blend_test = _blend_full_test(fam_preds, spec, bundle)
    df_blend_test.write_parquet(pred_cache_dir / "full_test_blend_raw.parquet", compression="zstd")

    cal_eff = spec["calibrator"]
    transfer_log: dict[str, Any] | None = None
    if (not args.smoke) and cfg["calibration"].get("enable_censoring_transfer_debias", True):
        df_vm_oof = _read_eval_oof(spec["oof_path"], art / "val_main_truth.csv")
        tv_thresh = cfg["calibration"].get("tv_exemption_threshold", 0.20)
        debias_scale = float(cfg["calibration"].get("censoring_debias_scale", 1.0))
        cal_eff, transfer_log = _adjust_calibrator_for_censoring_transfer(
            cal_eff,
            df_vm_oof,
            df_blend_test,
            art,
            tv_exemption_threshold=(float(tv_thresh) if tv_thresh is not None else None),
            debias_scale=debias_scale,
        )
        adjusted = {g: v for g, v in transfer_log.items() if v["applied_deduction"] > 0.0}
        exempted = {g: v for g, v in transfer_log.items() if v.get("tv_exempt")}
        if adjusted:
            print(f"[CENSORING TRANSFER DEBIAS] Adjusted {len(adjusted)} carrier(s): {adjusted}", flush=True)
        else:
            print("[CENSORING TRANSFER DEBIAS] No excess censoring shift detected (0 carriers adjusted)", flush=True)
        if exempted:
            print(f"[CENSORING TRANSFER DEBIAS] TV-exempted {len(exempted)} carrier(s): {exempted}", flush=True)

    T_final = apply_calibrator(df_blend_test, cal_eff)
    guard_cfg = cfg.get("cold_start_guard", {}) or {}
    cold_guard_diag: dict[str, Any] | None = None
    max_hours = float(cfg["data_contract"].get("max_pred_hours", 2160.0))
    if (not args.smoke) and bool(guard_cfg.get("enabled", False)):
        cutoff_str = str(guard_cfg.get("cutoff") or cfg.get("splits", {}).get("full_train_cutoff") or "2026-09-21 00:00:00")
        train_cols = [
            "lgs_company_nm_str", "shpp_chnl", "mode_category", "route_cat",
            "start_airport_cd", "end_airport_cd", "pre_issue_hours", "y_total_hours", "sign_time",
        ]
        test_cols = [
            "pkg_no", "lgs_company_nm_str", "shpp_chnl", "mode_category", "route_cat",
            "start_airport_cd", "end_airport_cd", "pre_issue_hours",
        ]
        df_tr_core = pl.read_parquet(art / "train_core.parquet", columns=train_cols)
        df_te_core = pl.read_parquet(art / "test_core.parquet", columns=test_cols)
        df_te_aligned = df_blend_test.select(["pkg_no"]).join(df_te_core, on="pkg_no", how="left")
        priors = fit_cold_start_priors(
            df_tr_core,
            cutoff_str,
            min_rem_hours=float(guard_cfg.get("min_rem_hours", cfg["calibration"]["min_rem_hours"])),
            min_route_samples=int(guard_cfg.get("min_route_samples", 30)),
        )
        T_final, cold_guard_diag = apply_cold_start_guard(
            df_te_aligned,
            T_final,
            priors,
            guard_cfg=guard_cfg,
            max_pred_hours=max_hours,
        )
        print(
            f"[COLD START GUARD] eligible={cold_guard_diag['n_cold_eligible']} "
            f"| lifted={cold_guard_diag['n_triggered_lifted']} "
            f"| global_me_delta={cold_guard_diag['global_me_delta']:+.4f}h",
            flush=True,
        )

    sub_csv = sub_dir / ("pred_f4_smoke.csv" if args.smoke else "pred_f4.csv")
    serialized = serialize_promises(T_final, max_hours)
    with tempfile.TemporaryDirectory(dir=sub_dir) as staging:
        pending_csv = Path(staging) / sub_csv.name
        pd.DataFrame({
            "pkg_no": df_blend_test["pkg_no"].to_numpy(),
            "pred_hours": serialized,
        }).to_csv(pending_csv, index=False, encoding="utf-8", lineterminator="\n")
        if args.verify_determinism:
            saved = pl.read_csv(pending_csv)["pred_hours"].to_numpy()
            np.testing.assert_allclose(saved, serialized, rtol=0.0, atol=1e-9)
            print("[SERIALIZATION CHECK] CSV roundtrip matched this run", flush=True)
        audit = audit_submission(
            pending_csv, cfg, spec, smoke=args.smoke, df_blend_test=df_blend_test, transfer_log=transfer_log,
        )
        pending_csv.replace(sub_csv)
    audit["submission_path"] = str(sub_csv)
    audit["sha256"] = compute_sha256(sub_csv)
    if cold_guard_diag is not None:
        audit["cold_start_guard"] = cold_guard_diag
    audit_name = "submission_audit_smoke.json" if args.smoke else "submission_audit.json"
    (art / audit_name).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    cal_cfg = cfg.get("calibration", {}) or {}
    if (not args.smoke) and (
        bool(guard_cfg.get("enabled", False))
        or "censoring_debias_scale" in cal_cfg
        or "tv_exemption_threshold" in cal_cfg
    ):
        applied_payload = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_calibration_params": spec["calibrator"],
            "applied_calibrator": cal_eff,
            "censoring_transfer_adjustments": transfer_log or {},
            "cold_start_guard": cold_guard_diag if cold_guard_diag is not None else {"enabled": False},
            "submission_path": str(sub_csv),
            "submission_sha256": audit["sha256"],
        }
        (art / "calibration_params_prod_applied.json").write_text(
            json.dumps(applied_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 正式非冒烟提交通过全部 7 项硬审计后，刷新 stage_status.json 登记 STAGE_5_PASS
    if (not args.smoke) and audit["all_7_checks_passed"]:
        st_path = art / "stage_status.json"
        st_obj = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
        if (art / "opt_winner.json").is_file():
            st_obj["opt_ablation"] = json.loads((art / "opt_winner.json").read_text(encoding="utf-8"))
        st_obj["stage_5"] = {
            "status": "STAGE_5_PASS",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.time() - t0, 2),
            "hardware": f"{hw['cpu_count']}c | gpu={hw['gpu_name'] or 'CPU'}",
            "seeds": seeds,
            "winner_mode": spec["mode"],
            "active_families": spec["active_families"],
            "calibrator_file": spec["cal_file"],
            "submission_rows": audit["pred_summary"]["n_rows"],
            "submission_mb": audit["file_size_mb"],
            "pred_mean": audit["pred_summary"]["mean"],
            "pred_p90": audit["pred_summary"]["p90"],
            "all_7_checks_passed": True,
        }
        st_path.write_text(json.dumps(st_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n" + "=" * 72 + "\nSTAGE_5_PASS\n" + "=" * 72, flush=True)

    print(f"[PHASE 5 DONE] elapsed={time.time() - t0:.1f}s | all_7_checks={audit['all_7_checks_passed']}", flush=True)


if __name__ == "__main__":
    main()
