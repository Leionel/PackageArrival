"""Stage V4-4 remote full-data retraining & V4 production inference orchestrator.

Strictly enforces Stage V4-0 ~ V4-3 locked recipe:
  - Base 5 families: [xgb, xgb_log, xgb_aft, nn, cat] (V4-3 experimental switches OFF)
  - V4-2a: carrier_shrinkage blend weights (fitted on val_clean)
  - V4-2b: pchip_gpd continuous tail model
  - V4-2d: v10_emp + b4_slsqp_emp_e050 (B=4, eta=0.05, SLSQP, cal_emp_anchored)
  - V4-1b: censoring_debias_scale=0.0 + tv_exemption_threshold=0.20
  - V4-1a: LSP_0001 cold-start epistemic guard (cutoff=2026-09-21)

Supports isolated output under `artifacts/v4_prod/` and `submissions/v4_prod/`,
without mutating root `submissions/pred_f4.csv` or `artifacts/v4_oof/`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import apply_calibrator, serialize_promises, v4_release_allowed
from src.cold_start_guard import apply_cold_start_guard, fit_cold_start_priors
from src.evaluate_detail import call_official_score_py, validate_scoring_contract
from src.predict_and_check import (
    _adjust_calibrator_for_censoring_transfer,
    _audit_repository_privacy,
)
from src.sync_checkpoint import compute_sha256, load_config, probe_hardware, push_checkpoints, resolve_runtime_paths
from src.v4_blend import (
    FAMILIES as BASE_FAMILIES,
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
)
from src.v4_decision import (
    ISO_GRID_DELTAS,
    apply_iso_density_bucket_calibrator,
    compute_5fam_divergence,
    enforce_empirical_safety_floor,
    fit_iso_density_bucket_calibrator,
    fit_v10_emp_calibrator_with_controls,
    precompute_bucket_eval_grid,
)
from src.v4_tail_dist import QUANTILE_COLS as QUANTILE_COL_NAMES_V3, eval_pchip_gpd, fit_carrier_gpd_params


def _link_or_copy(src: Path, dst: Path) -> str:
    """Non-destructively map src to dst via symlink/hardlink/copy without mutating src."""
    if dst.exists() or dst.is_symlink():
        return "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())
        return "symlink"
    except OSError:
        pass
    if src.is_dir():
        shutil.copytree(src, dst)
        return "copytree"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy2"


def prepare_v4_prod_workspace(
    cfg: dict[str, Any],
    base_art_dir: Path,
    oof_dir: Path,
    prod_art_dir: Path,
    prod_sub_dir: Path | None = None,
) -> dict[str, Any]:
    """Step A: Non-destructively map existing artifacts & dual-window OOFs into artifacts/v4_prod."""
    prod_art_dir.mkdir(parents=True, exist_ok=True)
    if prod_sub_dir is not None:
        prod_sub_dir.mkdir(parents=True, exist_ok=True)
    (prod_art_dir / "models").mkdir(parents=True, exist_ok=True)

    search_roots = [base_art_dir, oof_dir, prod_art_dir.parent]
    mapped: dict[str, str] = {}

    for fname in (
        "train_core.parquet",
        "test_core.parquet",
        "stage_events_clean.parquet",
        "category_maps.json",
        "hist_stage_stats_manifest.json",
        "feature_manifest.json",
        "split_ipcw_full.parquet",
        "split_ipcw_val_clean.parquet",
        "split_ipcw_val_main.parquet",
        "val_early_truth.csv",
        "val_clean_truth.csv",
        "val_main_truth.csv",
    ):
        dst = prod_art_dir / fname
        if dst.exists() or dst.is_symlink():
            mapped[fname] = "exists"
            continue
        for root_cand in search_roots:
            src = root_cand / fname
            if src.is_file():
                mapped[fname] = f"{_link_or_copy(src, dst)}<-{root_cand}"
                break

    # Link stage_snaps directory if present
    dst_snaps = prod_art_dir / "stage_snaps"
    if not (dst_snaps.exists() or dst_snaps.is_symlink()):
        for root_cand in (base_art_dir, prod_art_dir.parent):
            src_snaps = root_cand / "stage_snaps"
            if src_snaps.is_dir():
                mapped["stage_snaps"] = f"{_link_or_copy(src_snaps, dst_snaps)}<-{root_cand}"
                break

    # For cache dirs (features, aft_cache, spatial_oof_v4): create a real dir in v4_prod and
    # symlink individual existing files from v4_base so new full_test caches never mutate v4_base.
    spatial_sub = str(cfg.get("opt_v2", {}).get("spatial_cache_subdir", "spatial_oof_v4"))
    for dname in ("features", "aft_cache", spatial_sub):
        dst_dir = prod_art_dir / dname
        dst_dir.mkdir(parents=True, exist_ok=True)
        linked_files = 0
        for root_cand in (base_art_dir, prod_art_dir.parent):
            src_dir = root_cand / dname
            if not src_dir.is_dir():
                continue
            for item in src_dir.iterdir():
                dst_item = dst_dir / item.name
                if not (dst_item.exists() or dst_item.is_symlink()):
                    _link_or_copy(item, dst_item)
                    linked_files += 1
        mapped[dname] = f"linked_{linked_files}"

    oof_reuse = prod_art_dir / "oof_reuse"
    oof_reuse.mkdir(parents=True, exist_ok=True)
    families = tuple(cfg.get("opt_v2", {}).get("families", BASE_FAMILIES))
    seeds = [int(s) for s in cfg.get("opt_v2", {}).get("seeds", [2026, 2027])]
    suffixes = ["", *(f"_seed{s}" for s in seeds)]
    oof_count = 0
    for sp in ("val_clean", "val_main"):
        for fam in families:
            for sfx in suffixes:
                fn = f"opt_{fam}_oof_{sp}{sfx}.parquet"
                src = oof_dir / fn
                dst = oof_reuse / fn
                if src.is_file() and not (dst.exists() or dst.is_symlink()):
                    _link_or_copy(src, dst)
                    oof_count += 1
    mapped["oof_reuse_linked"] = str(oof_count)
    return mapped


def _normalize_guard_cfg(raw_guard: dict[str, Any] | None) -> dict[str, Any]:
    g = dict(raw_guard or {})
    if "n_cold_threshold" not in g and "min_cell_support" in g:
        g["n_cold_threshold"] = int(g["min_cell_support"])
    if "eb_m0" not in g and "prior_smooth_m" in g:
        g["eb_m0"] = float(g["prior_smooth_m"])
    if "margin_min" not in g and "cap_min_hours" in g:
        g["margin_min"] = float(g["cap_min_hours"])
    if "margin_max" not in g and "cap_max_hours" in g:
        g["margin_max"] = float(g["cap_max_hours"])
    if "prior_quantile" not in g and "cold_quantile" in g:
        cq = float(g["cold_quantile"])
        pct_map = {0.50: "p50", 0.90: "p90", 0.95: "p95", 0.97: "p97", 0.98: "p98"}
        g["prior_quantile"] = pct_map.get(round(cq, 2), "p97")
    return g


def _enforce_grid_np(
    mu: np.ndarray,
    q_mat: np.ndarray,
    pre: np.ndarray,
    min_rem: float = 1.0,
    q90_idx: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    floor = np.maximum(np.asarray(pre, dtype=np.float64) + float(min_rem), 0.5)
    mu_out = np.maximum(np.asarray(mu, dtype=np.float64), floor)
    q_out = np.maximum(np.asarray(q_mat, dtype=np.float64), floor[:, None])
    q_out = np.maximum.accumulate(q_out, axis=1)
    if 0 <= q90_idx < q_out.shape[1]:
        q_out[:, q90_idx:] = np.maximum(q_out[:, q90_idx:], (mu_out + 0.1)[:, None])
        q_out = np.maximum.accumulate(q_out, axis=1)
    return mu_out, q_out


def train_or_load_full_test_family_seeds(
    cfg: dict[str, Any],
    prod_art_dir: Path,
    skip_existing_fams: bool = True,
    push_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> tuple[dict[str, dict[str, dict[str, np.ndarray]]], dict[str, Any]]:
    """Step B: Train/load per-family per-seed predictions on full_test (cutoff=2026-09-21)."""
    from src.train_opt_suite import (
        LEGACY_QUANTILE_COLS,
        QUANTILE_COL_ALPHAS_V3,
        QUANTILE_COL_NAMES_V3 as SUITE_Q_COLS,
        enforce_monotonic_grid,
        load_opt_split_data,
        model_data_signature,
        resolve_model_seeds,
        resolve_recipe_from_cfg_or_overrides,
        train_seeded_heads,
    )

    families = list(cfg.get("opt_v2", {}).get("families", BASE_FAMILIES))
    seeds = resolve_model_seeds(cfg)
    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    bundle = load_opt_split_data("full_test", cfg, recipe=rec)

    pred_cache_dir = prod_art_dir / "full_test_preds_v4"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)

    priority_order = {"xgb": 0, "xgb_log": 1, "xgb_aft": 2, "nn": 3, "nn_asym": 4, "lgb": 5, "lgb_log": 6, "cat": 7}
    ordered_fams = sorted(families, key=lambda x: priority_order.get(x, 99))

    per_fam_seed: dict[str, dict[int, dict[str, np.ndarray]]] = {f: {} for f in families}
    train_log: dict[str, Any] = {}
    pre = bundle["pre_tg"]

    for fam in ordered_fams:
        fam_params = cfg.get("opt_v2", {}).get("family_train_parameters", {}).get(fam, {})
        fam_t0 = time.monotonic()
        for sd in seeds:
            pq_path = pred_cache_dir / f"full_test_{fam}_s{sd}.parquet"
            stamp = pq_path.with_suffix(".signature")
            sig = model_data_signature(cfg, "full_test", rec, [sd])
            if skip_existing_fams and pq_path.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == sig:
                df_c = pl.read_parquet(pq_path)
                if np.array_equal(df_c["pkg_no"].to_numpy(), bundle["pkg_tg"]):
                    head_cols = [k for k in ("pred_mean", *SUITE_Q_COLS) if k in df_c.columns]
                    per_fam_seed[fam][sd] = {k: df_c[k].to_numpy().astype(np.float64) for k in head_cols}
                    print(f"[STEP B CACHE HIT] {fam}/seed{sd}: {pq_path}", flush=True)
                    continue

            t_sd = time.monotonic()
            acc = train_seeded_heads(fam, bundle, [sd], **(fam_params or {}))
            q_cols = [c for c in SUITE_Q_COLS if c in acc]
            if not all(c in q_cols for c in LEGACY_QUANTILE_COLS):
                q_cols = list(LEGACY_QUANTILE_COLS)
            taus = tuple(QUANTILE_COL_ALPHAS_V3[c] for c in q_cols)
            mu, q_mat, _ = enforce_monotonic_grid(
                acc["pred_mean"], np.column_stack([acc[c] for c in q_cols]), taus, pre + 1.0
            )
            p_sd = {"pred_mean": mu, **{c: q_mat[:, j] for j, c in enumerate(q_cols)}}
            per_fam_seed[fam][sd] = p_sd

            pq_payload: dict[str, Any] = {"pkg_no": bundle["pkg_tg"], "pred_mean": mu}
            for c in q_cols:
                pq_payload[c] = p_sd[c]
            pl.DataFrame(pq_payload).write_parquet(pq_path, compression="zstd")
            stamp.write_text(sig, encoding="utf-8")
            print(f"[STEP B TRAINED] {fam}/seed{sd} elapsed={time.monotonic() - t_sd:.1f}s -> {pq_path}", flush=True)
            gc.collect()

        train_log[fam] = {"elapsed_sec": round(time.monotonic() - fam_t0, 2), "seeds": list(seeds)}
        if push_fn is not None:
            try:
                push_fn(cfg)
            except Exception as exc:
                print(f"[WARN] Per-family checkpoint push skipped ({exc})", flush=True)

    # Assemble seed2026 and two_seed ensembles
    variants: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    if seeds[0] in per_fam_seed[families[0]]:
        s0 = seeds[0]
        variants[f"seed{s0}"] = {f: per_fam_seed[f][s0] for f in families}
    if len(seeds) >= 2:
        avg_map: dict[str, dict[str, np.ndarray]] = {}
        for fam in families:
            head_names = list(per_fam_seed[fam][seeds[0]].keys())
            raw_avg = {
                h: np.mean([per_fam_seed[fam][sd][h] for sd in seeds], axis=0)
                for h in head_names
            }
            q_cols = [c for c in SUITE_Q_COLS if c in raw_avg]
            q90_idx = q_cols.index("pred_q90") if "pred_q90" in q_cols else -1
            mu_a, q_a = _enforce_grid_np(
                raw_avg["pred_mean"], np.column_stack([raw_avg[c] for c in q_cols]), pre, q90_idx=q90_idx
            )
            avg_map[fam] = {"pred_mean": mu_a, **{c: q_a[:, j] for j, c in enumerate(q_cols)}}
        variants["two_seed"] = avg_map

    del bundle
    gc.collect()
    return variants, train_log


def _load_oof_frames(oof_dir: Path, families: tuple[str, ...], split: str, seed_suffix: str) -> dict[str, pl.DataFrame]:
    frames = {
        f: pl.read_parquet(oof_dir / f"opt_{f}_oof_{split}{seed_suffix}.parquet").sort("pkg_no")
        for f in families
    }
    ref_pkg = frames[families[0]]["pkg_no"]
    for f in families[1:]:
        if not frames[f]["pkg_no"].equals(ref_pkg):
            raise ValueError(f"OOF pkg_no misalignment in {split}{seed_suffix}/{f}")
    return frames


def _build_full_test_frames(
    fam_preds: dict[str, dict[str, np.ndarray]],
    df_test_meta: pl.DataFrame,
    families: tuple[str, ...],
) -> dict[str, pl.DataFrame]:
    lgs_col = "lgs_company_nm_str" if "lgs_company_nm_str" in df_test_meta.columns else "lgs_company_nm"
    base_meta = df_test_meta.select([
        pl.col("pkg_no"),
        pl.col(lgs_col).cast(pl.String).alias("lgs_company_nm"),
        pl.col("pre_issue_hours").cast(pl.Float64),
    ])
    pkg_arr = base_meta["pkg_no"].to_numpy()
    frames: dict[str, pl.DataFrame] = {}
    for f in families:
        pf = fam_preds[f]
        if len(pf["pred_mean"]) != len(pkg_arr):
            raise ValueError(f"full_test prediction length mismatch for {f}: {len(pf['pred_mean'])} != {len(pkg_arr)}")
        cols = [pl.Series(k, np.asarray(v, dtype=np.float64)) for k, v in pf.items()]
        frames[f] = base_meta.with_columns(cols).sort("pkg_no")
    return frames


def _compute_carrier_violations(
    df: pl.DataFrame,
    pred: np.ndarray,
    metric_cfg: dict[str, Any],
) -> dict[str, Any]:
    y = df["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df["lgs_company_nm"].to_numpy()
    ontime_target = float(metric_cfg["ontime_target"])
    severe_hours = float(metric_cfg["severe_hours"])
    severe_limit = float(metric_cfg["severe_limit"])
    ontime_viol = 0
    severe_viol = 0
    per_carrier: dict[str, dict[str, Any]] = {}
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        yg, tg = y[mg], pred[mg]
        rg = float(np.mean(yg <= tg))
        sg = float(np.mean((yg - tg) > severe_hours))
        if rg < ontime_target:
            ontime_viol += 1
        if sg > severe_limit:
            severe_viol += 1
        per_carrier[str(g)] = {
            "n": int(mg.sum()),
            "r_g": round(rg, 5),
            "s_g": round(sg, 5),
            "T_mean": round(float(np.mean(tg)), 4),
            "y_mean": round(float(np.mean(yg)), 4),
        }
    return {
        "ontime_violations": ontime_viol,
        "severe_violations": severe_viol,
        "per_carrier": per_carrier,
    }


def _audit_v4_prod_submission(
    sub_csv: Path,
    cfg: dict[str, Any],
    df_test_meta: pl.DataFrame,
    df_vm_blend: pl.DataFrame,
    T_vm_v4: np.ndarray,
    df_ft_blend: pl.DataFrame,
    val_main_truth_csv: Path,
    scorer_path: Path,
    transfer_log: dict[str, Any],
    raw_test_csv_path: Path | None = None,
    run_privacy_check: bool = True,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run full 7+1 submission hard audit matching predict_and_check.py semantics."""
    raw_bytes = sub_csv.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    first_line = raw_bytes.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    check1_ok = (not has_bom) and (first_line == "pkg_no,pred_hours")

    df_sub = pl.read_csv(sub_csv, schema={"pkg_no": pl.Utf8, "pred_hours": pl.Float64})
    lgs_col = "lgs_company_nm_str" if "lgs_company_nm_str" in df_test_meta.columns else "lgs_company_nm"
    df_test_ref = df_test_meta.select([
        pl.col("pkg_no"),
        pl.col(lgs_col).cast(pl.String).alias("lgs_str"),
        pl.col("pre_issue_hours").cast(pl.Float64),
    ])

    expected_rows = len(df_test_ref)
    actual_rows = len(df_sub)
    expected_contract = int(cfg["data_contract"].get("expected_test_rows", expected_rows))
    check2_ok = (actual_rows == expected_rows) and (smoke or actual_rows == expected_contract)

    n_unique_sub = df_sub["pkg_no"].n_unique()
    sub_pkg_set = set(df_sub["pkg_no"].to_list())
    set_match = (n_unique_sub == actual_rows) and (sub_pkg_set == set(df_test_ref["pkg_no"].to_list()))
    raw_csv_checked = False
    if (not smoke) and raw_test_csv_path is not None and raw_test_csv_path.is_file():
        raw_pkgs = pl.read_csv(raw_test_csv_path, columns=["pkg_no"])["pkg_no"].cast(pl.Utf8)
        set_match = set_match and (len(raw_pkgs) == actual_rows) and (sub_pkg_set == set(raw_pkgs.to_list()))
        raw_csv_checked = True
    check3_ok = bool(set_match)

    joined = df_sub.join(df_test_ref, on="pkg_no", how="left")
    pred_arr = joined["pred_hours"].to_numpy().astype(np.float64)
    pre_arr = joined["pre_issue_hours"].to_numpy().astype(np.float64)
    max_hours = float(cfg["data_contract"].get("max_pred_hours", 2160.0))
    all_finite = bool(np.isfinite(pred_arr).all() and np.isfinite(pre_arr).all())
    viol_pre = int(np.sum((pred_arr <= pre_arr) | (pred_arr <= 0.0)))
    viol_max = int(np.sum(pred_arr >= max_hours))
    check4_ok = all_finite and (viol_pre == 0) and (viol_max == 0)

    # Check #5: Full V4 calibrated + bucketed val_main vs test submission (< 15%)
    df_vm_cmp = pl.DataFrame({
        "lgs_str": df_vm_blend["lgs_company_nm"].to_numpy(),
        "T_vm": np.asarray(T_vm_v4, dtype=np.float64),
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
    carrier_drift_rows: list[dict[str, Any]] = []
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
    drift_limit_pct = float(cfg["calibration"].get("carrier_drift_limit_pct", 15.0))
    check5_ok = (max_mean_drift_pct < drift_limit_pct) and (max_p90_drift_pct < drift_limit_pct)

    # Check #5b: Pre-calibration raw blended alignment
    vm_raw = {
        str(r["lgs_company_nm"]): (float(r["q90_m"]), float(r["q97_m"]))
        for r in df_vm_blend.group_by("lgs_company_nm").agg([
            pl.col("pred_q90").mean().alias("q90_m"),
            pl.col("pred_q97").mean().alias("q97_m"),
        ]).iter_rows(named=True)
    }
    te_raw = {
        str(r["lgs_company_nm"]): (float(r["q90_m"]), float(r["q97_m"]))
        for r in df_ft_blend.group_by("lgs_company_nm").agg([
            pl.col("pred_q90").mean().alias("q90_m"),
            pl.col("pred_q97").mean().alias("q97_m"),
        ]).iter_rows(named=True)
    }
    raw_drift_rows: list[dict[str, Any]] = []
    max_raw_q90_drift_pct = 0.0
    signed_q90_list: list[float] = []
    for g in sorted(te_raw.keys()):
        tq90, tq97 = te_raw[g]
        vq90, vq97 = vm_raw.get(g, (tq90, tq97))
        sd90 = (tq90 - vq90) / max(vq90, 1e-6) * 100.0
        sd97 = (tq97 - vq97) / max(vq97, 1e-6) * 100.0
        signed_q90_list.append(sd90)
        max_raw_q90_drift_pct = max(max_raw_q90_drift_pct, abs(sd90))
        raw_drift_rows.append({
            "lgs_company_nm": g,
            "test_raw_q90_mean": round(tq90, 2),
            "val_main_raw_q90_mean": round(vq90, 2),
            "signed_q90_drift_pct": round(sd90, 2),
            "test_raw_q97_mean": round(tq97, 2),
            "val_main_raw_q97_mean": round(vq97, 2),
            "signed_q97_drift_pct": round(sd97, 2),
        })
    min_signed_q90 = min(signed_q90_list) if signed_q90_list else 0.0
    max_signed_q90 = max(signed_q90_list) if signed_q90_list else 0.0
    upward_raw_limit = float(cfg["calibration"].get("upward_raw_q90_drift_limit_pct", 25.0))
    if transfer_log is not None and check5_ok:
        check5b_ok = (min_signed_q90 > -drift_limit_pct) and (max_signed_q90 < upward_raw_limit)
    else:
        check5b_ok = max_raw_q90_drift_pct < drift_limit_pct

    # Check #6: Official parser + tools/score.py scoring on val_main
    parsed = pd.read_csv(sub_csv, dtype={"pkg_no": str})
    check6_ok = bool(
        list(parsed.columns) == ["pkg_no", "pred_hours"]
        and len(parsed) == actual_rows
        and parsed["pkg_no"].notna().all()
        and np.isfinite(pd.to_numeric(parsed["pred_hours"], errors="coerce")).all()
    )
    validate_scoring_contract(scorer_path, cfg["metric"])
    with tempfile.TemporaryDirectory() as tmp:
        val_pred = Path(tmp) / "val_main_v4_predictions.csv"
        pd.DataFrame({
            "pkg_no": df_vm_blend["pkg_no"].to_numpy(),
            "pred_hours": np.asarray(T_vm_v4, dtype=np.float64),
        }).to_csv(val_pred, index=False)
        score_compat_out = call_official_score_py(scorer_path, val_main_truth_csv, val_pred)

    # Check #7: Privacy check
    if run_privacy_check:
        check7_ok, privacy = _audit_repository_privacy(ROOT)
    else:
        check7_ok, privacy = True, {"skipped_in_unit_test": True}

    all_passed = all([check1_ok, check2_ok, check3_ok, check4_ok, check5_ok, check6_ok, check7_ok])
    return {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_path": str(sub_csv),
        "file_size_mb": round(sub_csv.stat().st_size / (1024 ** 2), 3),
        "sha256": compute_sha256(sub_csv),
        "smoke_mode": smoke,
        "winner_mode": "v4_locked_prod",
        "active_families": list(cfg.get("opt_v2", {}).get("families", BASE_FAMILIES)),
        "calibrator_method": "v10_emp+pchip_gpd+b4_slsqp_emp_e050",
        "pred_summary": {
            "n_rows": actual_rows,
            "mean": round(float(pred_arr.mean()), 4),
            "std": round(float(pred_arr.std()), 4),
            "min": round(float(pred_arr.min()), 4),
            "p50": round(float(np.quantile(pred_arr, 0.50)), 4),
            "p90": round(float(np.quantile(pred_arr, 0.90)), 4),
            "p97": round(float(np.quantile(pred_arr, 0.97)), 4),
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
                "passed": check4_ok,
                "all_finite": all_finite,
                "violations_le_pre_issue": viol_pre,
                "violations_ge_2160": viol_max,
            },
            "5_carrier_drift_lt_15pct": {
                "passed": check5_ok,
                "max_mean_drift_pct": round(max_mean_drift_pct, 2),
                "max_p90_drift_pct": round(max_p90_drift_pct, 2),
                "per_carrier": carrier_drift_rows,
            },
            "5b_raw_precal_alignment": {
                "passed": bool(check5b_ok),
                "max_raw_q90_drift_pct": round(max_raw_q90_drift_pct, 2),
                "min_signed_q90_drift_pct": round(min_signed_q90, 2),
                "max_signed_q90_drift_pct": round(max_signed_q90, 2),
                "upward_raw_limit_pct": round(upward_raw_limit, 2),
                "per_carrier": raw_drift_rows,
            },
            "6_official_score_py_parseable": {"passed": check6_ok, "val_main_fit_official": score_compat_out},
            "7_repository_privacy": {"passed": check7_ok, **privacy},
        },
        "censoring_transfer_adjustments": transfer_log,
        "all_7_checks_passed": all_passed,
    }


def _evaluate_and_predict_seed_variant(
    var_name: str,
    seed_suffix: str,
    ft_fam_preds: dict[str, dict[str, np.ndarray]],
    cfg: dict[str, Any],
    prod_art_dir: Path,
    oof_dir: Path,
    scorer_path: Path,
    df_test_meta: pl.DataFrame,
    df_train_meta: pl.DataFrame,
    priors_cold: dict[str, Any],
    test_counts: dict[str, int],
    raw_test_csv_path: Path | None,
    run_privacy_check: bool,
    smoke: bool,
) -> dict[str, Any]:
    """Run Steps C.1-C.4 & candidate audit for one seed variant (seed2026 or two_seed)."""
    families = tuple(cfg.get("opt_v2", {}).get("families", BASE_FAMILIES))
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    min_rem = float(cfg["calibration"]["min_rem_hours"])
    severe_hours = float(cfg["metric"]["severe_hours"])
    metric_cfg = cfg["metric"]
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    v4p = cfg.get("v4_prod", {})

    gammas = tuple(float(x) for x in v4p.get("blend_gammas", [0.05, 0.2, 0.5, 1.5, 5.0]))
    min_blend_samples = int(v4p.get("blend_min_carrier_samples", 500))
    xi_clip = tuple(float(x) for x in v4p.get("gpd_xi_clip", [0.0, 0.45]))
    n_buckets = int(v4p.get("n_buckets", 4))
    min_bucket_samples = int(v4p.get("min_bucket_carrier_samples", 10000))
    eta = float(v4p.get("eta", 0.05))
    solver = str(v4p.get("solver", "slsqp"))
    anchor_mode = str(v4p.get("anchor_mode", "cal_emp_anchored"))
    penalty_weight = float(v4p.get("penalty_weight", 500.0))
    d_lo, d_hi = (float(x) for x in v4p.get("delta_bounds", [-24.0, 36.0]))
    grid_deltas = tuple(d for d in ISO_GRID_DELTAS if d_lo <= d <= d_hi) or ISO_GRID_DELTAS

    # Load val_clean & val_main OOFs
    vc_fr = _load_oof_frames(oof_dir, families, "val_clean", seed_suffix)
    vm_fr = _load_oof_frames(oof_dir, families, "val_main", seed_suffix)
    ft_fr = _build_full_test_frames(ft_fam_preds, df_test_meta, families)

    vc_meta = vc_fr[families[0]].select("pkg_no").join(df_train_meta, on="pkg_no", how="left", validate="1:1", maintain_order="left")
    vm_meta = vm_fr[families[0]].select("pkg_no").join(df_train_meta, on="pkg_no", how="left", validate="1:1", maintain_order="left")
    if vc_meta["pay_time"].null_count() or vm_meta["pay_time"].null_count():
        raise ValueError(f"Missing pay_time metadata during {var_name} alignment")

    vc_div = compute_5fam_divergence(vc_fr, families=families)
    vm_div = compute_5fam_divergence(vm_fr, families=families)
    ft_div = compute_5fam_divergence(ft_fr, families=families)

    vc_ch = vc_meta["shpp_chnl"].to_numpy().astype(np.int64)
    vm_ch = vm_meta["shpp_chnl"].to_numpy().astype(np.int64)
    ft_meta_sorted = ft_fr[families[0]].select("pkg_no").join(df_test_meta, on="pkg_no", how="left", validate="1:1", maintain_order="left")
    ft_ch = ft_meta_sorted["shpp_chnl"].to_numpy().astype(np.int64)

    # C.1: V4-2a carrier_shrinkage blend fitted on val_clean
    vc_mask = np.ones(vc_fr[families[0]].height, dtype=bool)
    vc_pt = vc_meta["pay_time"].to_numpy()
    spec_hier = fit_carrier_shrinkage_blend_weights(
        vc_fr, vc_mask, vc_pt, gammas=gammas, min_carrier_samples=min_blend_samples
    )
    df_vc_blend = apply_carrier_blend_weights(vc_fr, spec_hier)
    df_vm_blend = apply_carrier_blend_weights(vm_fr, spec_hier)
    df_ft_blend = apply_carrier_blend_weights(ft_fr, spec_hier)
    del vc_fr, vm_fr, ft_fr
    gc.collect()

    # C.2: OOT locked gate (val_clean -> val_main)
    vc_cal = fit_v10_emp_calibrator_with_controls(df_vc_blend, test_counts, metric_cfg, cal_cfg)
    t0_vc = serialize_promises(apply_calibrator(df_vc_blend, vc_cal), max_hours)
    t0_vm_oot = serialize_promises(apply_calibrator(df_vm_blend, vc_cal), max_hours)
    gpd_oot = fit_carrier_gpd_params(df_vc_blend, xi_min=xi_clip[0], xi_max=xi_clip[1])
    grid_oot = precompute_bucket_eval_grid(
        df_vm_blend, t0_vm_oot, gpd_oot, grid_deltas=grid_deltas,
        severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
    )
    bcal_oot = fit_iso_density_bucket_calibrator(
        df_fit=df_vc_blend, t0_fit=t0_vc, std_5fam_fit=vc_div, fit_ch=vc_ch,
        gpd_params=gpd_oot,
        base_targets={g: dict(v["target"]) for g, v in vc_cal["carriers"].items()},
        n_buckets=n_buckets, solver=solver, rate_anchor=anchor_mode, eta=eta,
        penalty_weight=penalty_weight, min_carrier_samples=min_bucket_samples,
        severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
        df_target_cov=df_vm_blend, t0_target=t0_vm_oot, std_5fam_target=vm_div, target_ch=vm_ch,
        precomputed_eval_grid=grid_oot,
    )
    T_vm_oot = serialize_promises(
        apply_iso_density_bucket_calibrator(df_vm_blend, t0_vm_oot, vm_div, vm_ch, bcal_oot),
        max_hours,
    )
    oot_csv = prod_art_dir / f"pred_v4_oot_val_main_{var_name}.csv"
    pd.DataFrame({"pkg_no": df_vm_blend["pkg_no"].to_numpy(), "pred_hours": T_vm_oot}).to_csv(
        oot_csv, index=False, encoding="utf-8", lineterminator="\n"
    )
    val_main_truth = oof_dir / "val_main_truth.csv"
    oot_metrics = call_official_score_py(scorer_path, val_main_truth, oot_csv)
    oot_approved = bool(
        v4_release_allowed(cfg, oot_metrics, bool(cfg["calibration"].get("allow_oot_drift", False)))
    )
    oot_viol = _compute_carrier_violations(df_vm_blend, T_vm_oot, metric_cfg)
    del grid_oot
    gc.collect()

    # C.3: Prod calibrator + bucket decision refit strictly on val_main (df_target_cov=None -> frozen on val_main)
    base_cal_prod = fit_v10_emp_calibrator_with_controls(df_vm_blend, test_counts, metric_cfg, cal_cfg)
    t0_vm_prod = serialize_promises(apply_calibrator(df_vm_blend, base_cal_prod), max_hours)
    gpd_prod = fit_carrier_gpd_params(df_vm_blend, xi_min=xi_clip[0], xi_max=xi_clip[1])
    grid_prod = precompute_bucket_eval_grid(
        df_vm_blend, t0_vm_prod, gpd_prod, grid_deltas=grid_deltas,
        severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
    )
    bcal_prod = fit_iso_density_bucket_calibrator(
        df_fit=df_vm_blend, t0_fit=t0_vm_prod, std_5fam_fit=vm_div, fit_ch=vm_ch,
        gpd_params=gpd_prod,
        base_targets={g: dict(v["target"]) for g, v in base_cal_prod["carriers"].items()},
        n_buckets=n_buckets, solver=solver, rate_anchor=anchor_mode, eta=eta,
        penalty_weight=penalty_weight, min_carrier_samples=min_bucket_samples,
        severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
        df_target_cov=None, precomputed_eval_grid=grid_prod,
    )
    prod_ontime_floor = float(v4p.get("prod_ontime_floor", max(float(metric_cfg["ontime_target"]) + 0.005, 0.905)))
    prod_severe_ceiling = float(v4p.get("prod_severe_ceiling", min(float(metric_cfg["severe_limit"]) - 0.003, 0.027)))
    bcal_prod = enforce_empirical_safety_floor(
        df_fit=df_vm_blend,
        t0_fit=t0_vm_prod,
        std_5fam_fit=vm_div,
        ch_fit=vm_ch,
        bucket_cal=bcal_prod,
        ontime_floor=prod_ontime_floor,
        severe_ceiling=prod_severe_ceiling,
        severe_hours=severe_hours,
    )
    adj_emp = bcal_prod.get("empirical_safety_floor", {}).get("adjusted_carriers", {})
    if adj_emp:
        print(f"[PROD SAFETY FLOOR {var_name}] Adjusted {len(adj_emp)} carrier(s): {adj_emp}", flush=True)
    T_vm_v4 = serialize_promises(
        apply_iso_density_bucket_calibrator(df_vm_blend, t0_vm_prod, vm_div, vm_ch, bcal_prod),
        max_hours,
    )
    same_win_viol = _compute_carrier_violations(df_vm_blend, T_vm_v4, metric_cfg)
    with tempfile.TemporaryDirectory() as tmp:
        vm_pred_csv = Path(tmp) / "val_main_same_win.csv"
        pd.DataFrame({"pkg_no": df_vm_blend["pkg_no"].to_numpy(), "pred_hours": T_vm_v4}).to_csv(
            vm_pred_csv, index=False
        )
        same_win_official = call_official_score_py(scorer_path, val_main_truth, vm_pred_csv)
    del grid_prod
    gc.collect()

    # C.4: Apply to full_test -> V4-1b (debias_scale=0.0, tv=0.20) -> V4-1a (cold start guard) -> clip & serialize
    tv_cols = [c for c in ("shpp_chnl", "mode_category") if c in df_train_meta.columns and c in ft_meta_sorted.columns]
    df_vm_tv = df_vm_blend.join(
        df_train_meta.select(["pkg_no", *tv_cols]), on="pkg_no", how="left", validate="1:1", maintain_order="left"
    ) if tv_cols else df_vm_blend
    df_ft_tv = df_ft_blend.join(
        ft_meta_sorted.select(["pkg_no", *tv_cols]), on="pkg_no", how="left", validate="1:1", maintain_order="left"
    ) if tv_cols else df_ft_blend

    cal_eff = copy.deepcopy(base_cal_prod)
    transfer_log: dict[str, Any] = {}
    if cfg["calibration"].get("enable_censoring_transfer_debias", True):
        tv_thresh = cfg["calibration"].get("tv_exemption_threshold", 0.20)
        debias_scale = float(cfg["calibration"].get("censoring_debias_scale", 0.0))
        cal_eff, transfer_log = _adjust_calibrator_for_censoring_transfer(
            base_cal_prod,
            df_vm_tv,
            df_ft_tv,
            prod_art_dir,
            tv_exemption_threshold=(float(tv_thresh) if tv_thresh is not None else None),
            debias_scale=debias_scale,
        )

    t0_ft = serialize_promises(apply_calibrator(df_ft_blend, cal_eff), max_hours)
    T_ft_bcal = apply_iso_density_bucket_calibrator(df_ft_blend, t0_ft, ft_div, ft_ch, bcal_prod)

    guard_cfg = _normalize_guard_cfg(cfg.get("cold_start_guard", {}))
    cold_guard_diag: dict[str, Any] = {"enabled": False}
    T_ft_final = T_ft_bcal
    if bool(guard_cfg.get("enabled", False)):
        T_ft_final, cold_guard_diag = apply_cold_start_guard(
            ft_meta_sorted,
            T_ft_bcal,
            priors_cold,
            guard_cfg=guard_cfg,
            max_pred_hours=max_hours,
        )

    pre_ft = df_ft_blend["pre_issue_hours"].to_numpy().astype(np.float64)
    floor_ft = np.maximum(pre_ft + min_rem, 0.5)
    T_ft_clipped = np.clip(np.asarray(T_ft_final, dtype=np.float64), floor_ft, max_hours - 1e-4)
    serialized_sorted = serialize_promises(T_ft_clipped, max_hours)
    df_out_aligned = df_test_meta.select(["pkg_no"]).join(
        pl.DataFrame({"pkg_no": df_ft_blend["pkg_no"].to_numpy(), "pred_hours": serialized_sorted}),
        on="pkg_no",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    pkg_out = df_out_aligned["pkg_no"].to_numpy()
    serialized = df_out_aligned["pred_hours"].to_numpy().astype(np.float64)

    # Run candidate 7+1 audit in temp directory
    with tempfile.TemporaryDirectory() as tmp:
        cand_csv = Path(tmp) / "pred_f4.csv"
        pd.DataFrame({"pkg_no": pkg_out, "pred_hours": serialized}).to_csv(
            cand_csv, index=False, encoding="utf-8", lineterminator="\n"
        )
        saved_check = pl.read_csv(cand_csv)["pred_hours"].to_numpy()
        np.testing.assert_allclose(saved_check, serialized, rtol=0.0, atol=1e-9)
        audit = _audit_v4_prod_submission(
            sub_csv=cand_csv,
            cfg=cfg,
            df_test_meta=df_test_meta,
            df_vm_blend=df_vm_blend,
            T_vm_v4=T_vm_v4,
            df_ft_blend=df_ft_blend,
            val_main_truth_csv=val_main_truth,
            scorer_path=scorer_path,
            transfer_log=transfer_log,
            raw_test_csv_path=raw_test_csv_path,
            run_privacy_check=run_privacy_check,
            smoke=smoke,
        )

    return {
        "variant": var_name,
        "chosen_gamma": spec_hier["chosen_gamma"],
        "oot_approved": oot_approved,
        "oot_metrics": oot_metrics,
        "oot_violations": oot_viol,
        "oot_pred_csv": str(oot_csv),
        "val_main_same_window_official": same_win_official,
        "val_main_same_window_violations": same_win_viol,
        "v4_blend_spec": spec_hier,
        "v4_gpd_params": gpd_prod,
        "v4_decision_bcal": bcal_prod,
        "source_calibration_params": base_cal_prod,
        "applied_calibrator": cal_eff,
        "censoring_transfer_adjustments": transfer_log,
        "cold_start_guard": cold_guard_diag,
        "audit": audit,
        "df_ft_blend": df_ft_blend,
        "serialized": serialized,
        "pkg_no": pkg_out,
    }


def run_v4_prod_inference_pipeline(
    cfg: dict[str, Any],
    prod_art_dir: Path,
    prod_sub_dir: Path,
    scorer_path: Path,
    oof_dir: Path,
    ft_preds_by_variant: dict[str, dict[str, dict[str, np.ndarray]]],
    df_test_meta: pl.DataFrame | None = None,
    df_train_core: pl.DataFrame | None = None,
    df_train_meta: pl.DataFrame | None = None,
    test_counts: dict[str, int] | None = None,
    seed_mode: str = "auto",
    raw_test_csv_path: Path | None = None,
    run_privacy_check: bool = True,
    smoke: bool = False,
) -> dict[str, Any]:
    """Step C + D: Execute full V4 locked pipeline, seed gate, audit & artifact persistence."""
    t0 = time.monotonic()
    prod_art_dir.mkdir(parents=True, exist_ok=True)
    prod_sub_dir.mkdir(parents=True, exist_ok=True)

    if df_test_meta is None:
        df_test_meta = pl.read_parquet(
            prod_art_dir / "test_core.parquet",
            columns=[
                "pkg_no", "lgs_company_nm_str", "shpp_chnl", "mode_category",
                "route_cat", "start_airport_cd", "end_airport_cd", "pre_issue_hours",
            ],
        )
    lgs_col = "lgs_company_nm_str" if "lgs_company_nm_str" in df_test_meta.columns else "lgs_company_nm"
    if test_counts is None:
        test_counts = {
            str(g): int(n)
            for g, n in df_test_meta.group_by(lgs_col).len().iter_rows()
        }

    if df_train_meta is None:
        df_train_meta = pl.read_parquet(
            prod_art_dir / "train_core.parquet",
            columns=["pkg_no", "pay_time", "sign_time", "shpp_chnl", "mode_category"],
        )

    guard_cfg = _normalize_guard_cfg(cfg.get("cold_start_guard", {}))
    priors_cold: dict[str, Any] = {}
    if bool(guard_cfg.get("enabled", False)):
        if df_train_core is None:
            df_train_core = pl.read_parquet(
                prod_art_dir / "train_core.parquet",
                columns=[
                    "lgs_company_nm_str", "shpp_chnl", "mode_category", "route_cat",
                    "start_airport_cd", "end_airport_cd", "pre_issue_hours", "y_total_hours", "sign_time",
                ],
            )
        cutoff_str = str(guard_cfg.get("cutoff") or cfg.get("splits", {}).get("full_train_cutoff") or "2026-09-21 00:00:00")
        priors_cold = fit_cold_start_priors(
            df_train_core,
            cutoff_str,
            min_rem_hours=float(guard_cfg.get("min_rem_hours", cfg["calibration"]["min_rem_hours"])),
            min_route_samples=int(guard_cfg.get("min_route_samples", 30)),
        )

    if seed_mode == "auto":
        candidate_variants = [v for v in ("seed2026", "two_seed") if v in ft_preds_by_variant]
    else:
        if seed_mode not in ft_preds_by_variant:
            raise KeyError(f"Requested seed_mode '{seed_mode}' missing from full_test predictions: {list(ft_preds_by_variant)}")
        candidate_variants = [seed_mode]

    results_by_var: dict[str, dict[str, Any]] = {}
    for var_name in candidate_variants:
        sfx = "" if var_name == "two_seed" else f"_{var_name}"
        res = _evaluate_and_predict_seed_variant(
            var_name=var_name,
            seed_suffix=sfx,
            ft_fam_preds=ft_preds_by_variant[var_name],
            cfg=cfg,
            prod_art_dir=prod_art_dir,
            oof_dir=oof_dir,
            scorer_path=scorer_path,
            df_test_meta=df_test_meta,
            df_train_meta=df_train_meta,
            priors_cold=priors_cold,
            test_counts=test_counts,
            raw_test_csv_path=raw_test_csv_path,
            run_privacy_check=run_privacy_check,
            smoke=smoke,
        )
        results_by_var[var_name] = res
        print(
            f"[V4 PROD {var_name}] oot_A={res['oot_metrics']['A']:.4f} | same_win_A={res['val_main_same_window_official']['A']:.4f} "
            f"| same_win_viol={res['val_main_same_window_violations']['ontime_violations']}/{res['val_main_same_window_violations']['severe_violations']} "
            f"| drift_max={res['audit']['checks']['5_carrier_drift_lt_15pct']['max_mean_drift_pct']:.2f}%/"
            f"{res['audit']['checks']['5_carrier_drift_lt_15pct']['max_p90_drift_pct']:.2f}% "
            f"| audit={res['audit']['all_7_checks_passed']}",
            flush=True,
        )

    # Seed selection
    eligible: list[dict[str, Any]] = []
    for var_name in candidate_variants:
        r = results_by_var[var_name]
        v = r["val_main_same_window_violations"]
        if r["oot_approved"] and v["ontime_violations"] == 0 and v["severe_violations"] == 0 and r["audit"]["all_7_checks_passed"]:
            eligible.append(r)
    if not eligible:
        raise RuntimeError(
            "No seed variant passed all V4 production gates (OOT + val_main 0/0 violations + 7-item audit)!"
        )

    # Select eligible variant with lowest OOT A (tie-break prefers seed2026)
    eligible.sort(key=lambda r: (float(r["oot_metrics"]["A"]), 0 if r["variant"] == "seed2026" else 1))
    winner = eligible[0]
    win_name = str(winner["variant"])

    # Export prod_seed_comparison.json
    comparison_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed_mode_requested": seed_mode,
        "selected_winner": win_name,
        "selection_rule": "eligible(oot_approved & same_window_0_0 & all_7_checks) -> min(oot_A)",
        "variants": {
            vn: {
                "chosen_gamma": r["chosen_gamma"],
                "oot_approved": r["oot_approved"],
                "oot_metrics": r["oot_metrics"],
                "oot_violations": {
                    "ontime_violations": r["oot_violations"]["ontime_violations"],
                    "severe_violations": r["oot_violations"]["severe_violations"],
                },
                "val_main_same_window_official": r["val_main_same_window_official"],
                "val_main_same_window_violations": r["val_main_same_window_violations"],
                "check5_max_mean_drift_pct": r["audit"]["checks"]["5_carrier_drift_lt_15pct"]["max_mean_drift_pct"],
                "check5_max_p90_drift_pct": r["audit"]["checks"]["5_carrier_drift_lt_15pct"]["max_p90_drift_pct"],
                "check5b_passed": r["audit"]["checks"]["5b_raw_precal_alignment"]["passed"],
                "all_7_checks_passed": r["audit"]["all_7_checks_passed"],
                "cold_start_guard": r["cold_start_guard"],
                "censoring_transfer_adjustments": r["censoring_transfer_adjustments"],
                "pred_summary": r["audit"]["pred_summary"],
            }
            for vn, r in results_by_var.items()
        },
    }
    comp_path = prod_art_dir / "prod_seed_comparison.json"
    comp_path.write_text(json.dumps(comparison_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Persist winner OOT prediction + raw blend parquet + submission CSV atomically
    oot_main_csv = prod_art_dir / "pred_v4_oot_val_main.csv"
    shutil.copy2(Path(winner["oot_pred_csv"]), oot_main_csv)

    pred_cache_dir = prod_art_dir / "full_test_preds_v4"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    blend_raw_pq = pred_cache_dir / "full_test_blend_raw.parquet"
    winner["df_ft_blend"].write_parquet(blend_raw_pq, compression="zstd")

    sub_csv = prod_sub_dir / ("pred_f4_smoke.csv" if smoke else "pred_f4.csv")
    serialized = winner["serialized"]
    with tempfile.TemporaryDirectory(dir=prod_sub_dir) as staging:
        pending = Path(staging) / sub_csv.name
        pd.DataFrame({"pkg_no": winner["pkg_no"], "pred_hours": serialized}).to_csv(
            pending, index=False, encoding="utf-8", lineterminator="\n"
        )
        saved_roundtrip = pl.read_csv(pending)["pred_hours"].to_numpy()
        np.testing.assert_allclose(saved_roundtrip, serialized, rtol=0.0, atol=1e-9)
        pending.replace(sub_csv)

    sub_sha = compute_sha256(sub_csv)
    final_audit = copy.deepcopy(winner["audit"])
    final_audit["submission_path"] = str(sub_csv)
    final_audit["sha256"] = sub_sha
    final_audit["winner_seed_variant"] = win_name
    final_audit["cold_start_guard"] = winner["cold_start_guard"]
    audit_path = prod_art_dir / "submission_audit.json"
    audit_path.write_text(json.dumps(final_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    applied_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "winner_seed_variant": win_name,
        "oot_gate": {
            "oot_pred_csv": str(oot_main_csv),
            "oot_pred_sha256": compute_sha256(oot_main_csv),
            "oot_metrics": winner["oot_metrics"],
            "oot_approved": winner["oot_approved"],
        },
        "val_main_same_window": {
            "official": winner["val_main_same_window_official"],
            "ontime_violations": winner["val_main_same_window_violations"]["ontime_violations"],
            "severe_violations": winner["val_main_same_window_violations"]["severe_violations"],
            "per_carrier": winner["val_main_same_window_violations"]["per_carrier"],
        },
        "v4_blend_spec": winner["v4_blend_spec"],
        "v4_gpd_params": winner["v4_gpd_params"],
        "v4_decision_bcal": winner["v4_decision_bcal"],
        "source_calibration_params": winner["source_calibration_params"],
        "applied_calibrator": winner["applied_calibrator"],
        "censoring_transfer_adjustments": winner["censoring_transfer_adjustments"],
        "cold_start_guard": winner["cold_start_guard"],
        "submission_path": str(sub_csv),
        "submission_sha256": sub_sha,
    }
    applied_path = prod_art_dir / "calibration_params_prod_applied.json"
    applied_path.write_text(json.dumps(applied_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Package compressed submission + summaries tarball for fast download
    gz_sub = prod_sub_dir / f"{sub_csv.name}.gz"
    with sub_csv.open("rb") as f_in, gzip.open(gz_sub, "wb", compresslevel=6) as f_out:
        shutil.copyfileobj(f_in, f_out)

    tar_path = prod_art_dir / "v4_prod_summaries.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in (audit_path, applied_path, comp_path, oot_main_csv):
            if p.is_file():
                tf.add(p, arcname=p.name)

    print(
        f"\n[STAGE V4-4 PROD DONE] winner={win_name} | sha256={sub_sha[:16]}... | "
        f"oot_A={winner['oot_metrics']['A']:.4f} | same_win_viol=0/0 | elapsed={time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "winner_seed_variant": win_name,
        "submission_path": str(sub_csv),
        "submission_gz_path": str(gz_sub),
        "submission_sha256": sub_sha,
        "audit_path": str(audit_path),
        "applied_calibrator_path": str(applied_path),
        "comparison_path": str(comp_path),
        "summaries_tar_path": str(tar_path),
        "audit": final_audit,
        "comparison": comparison_payload,
    }


def _resolve_seed_list(cfg: dict[str, Any], seed_mode: str) -> list[int]:
    cfg_seeds = [int(s) for s in cfg.get("opt_v2", {}).get("seeds", [2026])]
    if seed_mode == "seed2026":
        return [2026]
    if seed_mode == "two_seed":
        return cfg_seeds if len(cfg_seeds) >= 2 else [2026, 2027]
    return cfg_seeds


def _run_prepare_features_phase(
    cfg: dict[str, Any],
    base_art: Path,
    oof_dir: Path,
    prod_art: Path,
    prod_sub: Path,
    skip_existing: bool = False,
    push_fn: Callable[[dict[str, Any]], Any] | None = push_checkpoints,
) -> dict[str, Any]:
    """Phase 1a: Map v4_base inputs & v4_oof, build full_test features if missing."""
    mapped = prepare_v4_prod_workspace(cfg, base_art, oof_dir, prod_art, prod_sub)
    print(f"[PHASE prepare-features] workspace={mapped}", flush=True)

    feat_tr = prod_art / "features/feat_full_test_train.parquet"
    feat_tg = prod_art / "features/feat_full_test_target.parquet"
    if feat_tr.is_file() and feat_tg.is_file():
        if skip_existing:
            print(f"[PHASE prepare-features] skip-existing cache hit: {feat_tr}", flush=True)
            return mapped
        print(f"[PHASE prepare-features] features full_test already present: {feat_tr}", flush=True)
    else:
        from src.features import run_features

        print("[PHASE prepare-features] Running run_features(target_splits=['full_test'])...", flush=True)
        run_features(cfg, target_splits=["full_test"])
        gc.collect()

    if push_fn is not None:
        try:
            push_fn(cfg)
        except Exception as exc:
            print(f"[WARN] prepare-features checkpoint push skipped ({exc})", flush=True)
    return mapped


def _run_prepare_spatial_phase(
    cfg: dict[str, Any],
    base_art: Path,
    oof_dir: Path,
    prod_art: Path,
    prod_sub: Path,
    skip_existing: bool = False,
    push_fn: Callable[[dict[str, Any]], Any] | None = push_checkpoints,
) -> list[str]:
    """Phase 1b: Build/verify spatial_oof_v4 full_test in an isolated subprocess."""
    import polars as pl
    from src.spatial_oof import build_or_load_spatial_oof, get_spatial_oof_cache_paths
    from src.train_opt_suite import resolve_recipe_from_cfg_or_overrides

    prepare_v4_prod_workspace(cfg, base_art, oof_dir, prod_art, prod_sub)
    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    opt = cfg.get("opt_v2", {})
    cutoff_dt = datetime.fromisoformat(cfg["splits"]["full_train_cutoff"])
    req_inputs = [
        prod_art / "train_core.parquet",
        prod_art / "test_core.parquet",
        prod_art / "stage_events_clean.parquet",
        prod_art / "features/feat_full_test_train.parquet",
        prod_art / "features/feat_full_test_target.parquet",
    ]
    if skip_existing and all(p.is_file() for p in req_inputs):
        tr_cache, tg_cache, _ = get_spatial_oof_cache_paths(
            split_name="full_test",
            artifacts_dir=prod_art,
            cutoff_dt=cutoff_dt,
            p_obs_min=float(opt.get("min_obs_prob", 0.96)),
            cache_subdir=str(rec["spatial_cache_subdir"]),
            drop_anomalous_dates=rec["drop_anomalous_dates"],
            include_post_oof=bool(rec["include_post_oof"]),
            split_end_dt=None,
            snapshot_every=str(opt.get("causal_snapshot_every", "1w")),
            burnin_days=int(rec.get("burnin_days", 0)),
        )
        if tr_cache.is_file() and tg_cache.is_file():
            sp_cols = [c for c in pl.scan_parquet(tg_cache).collect_schema().names() if c != "pkg_no"]
            print(f"[PHASE prepare-spatial] skip-existing cache hit: {tr_cache} (n_sp={len(sp_cols)})", flush=True)
            return sp_cols

    _, _, sp_cols = build_or_load_spatial_oof(
        split_name="full_test",
        artifacts_dir=prod_art,
        cutoff_dt=cutoff_dt,
        p_obs_min=float(opt.get("min_obs_prob", 0.96)),
        force=False,
        cache_subdir=str(rec["spatial_cache_subdir"]),
        drop_anomalous_dates=rec["drop_anomalous_dates"],
        include_post_oof=bool(rec["include_post_oof"]),
        split_end_dt=None,
        snapshot_every=str(opt.get("causal_snapshot_every", "1w")),
        burnin_days=int(rec.get("burnin_days", 0)),
        load_train_df=False,
    )
    gc.collect()
    print(f"[PHASE prepare-spatial] spatial_oof_v4 full_test ready (n_sp={len(sp_cols)})", flush=True)

    if push_fn is not None:
        try:
            push_fn(cfg)
        except Exception as exc:
            print(f"[WARN] prepare-spatial checkpoint push skipped ({exc})", flush=True)
    return sp_cols


def _run_prepare_data_phase(
    cfg: dict[str, Any],
    base_art: Path,
    oof_dir: Path,
    prod_art: Path,
    prod_sub: Path,
    skip_existing: bool = False,
    push_fn: Callable[[dict[str, Any]], Any] | None = push_checkpoints,
) -> dict[str, Any]:
    """Combined prepare helper (runs features then spatial)."""
    mapped = _run_prepare_features_phase(
        cfg, base_art, oof_dir, prod_art, prod_sub, skip_existing=skip_existing, push_fn=None
    )
    _run_prepare_spatial_phase(
        cfg, base_art, oof_dir, prod_art, prod_sub, skip_existing=skip_existing, push_fn=push_fn
    )
    return mapped


def _run_prepare_aft_phase(
    cfg: dict[str, Any],
    skip_existing: bool = False,
    push_fn: Callable[[dict[str, Any]], Any] | None = push_checkpoints,
) -> Path:
    """Phase 2: Build/verify aft_cache for full_test without loading 3.8GB X_tr_num."""
    from src.train_opt_suite import check_aft_cache_ready, ensure_aft_cache, resolve_recipe_from_cfg_or_overrides

    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    if skip_existing:
        fast_pq, is_ready = check_aft_cache_ready("full_test", cfg, recipe=rec)
        if is_ready and fast_pq is not None:
            print(f"[PHASE prepare-aft] skip-existing cache hit: {fast_pq}", flush=True)
            return fast_pq
    cache_pq = ensure_aft_cache("full_test", cfg, recipe=rec)
    print(f"[PHASE prepare-aft] ready: {cache_pq}", flush=True)
    if push_fn is not None:
        try:
            push_fn(cfg)
        except Exception as exc:
            print(f"[WARN] prepare-aft checkpoint push skipped ({exc})", flush=True)
    return cache_pq


def _run_train_fam_phase(
    cfg: dict[str, Any],
    prod_art: Path,
    family: str,
    seed: int,
    skip_existing_fams: bool = True,
    push_fn: Callable[[dict[str, Any]], Any] | None = push_checkpoints,
) -> Path:
    """Phase 3: Train & cache a single (family, seed) on full_test with free_bundle_inputs=True."""
    from src.train_opt_suite import (
        LEGACY_QUANTILE_COLS,
        QUANTILE_COL_ALPHAS_V3,
        QUANTILE_COL_NAMES_V3 as SUITE_Q_COLS,
        enforce_monotonic_grid,
        load_opt_split_data,
        model_data_signature,
        resolve_recipe_from_cfg_or_overrides,
        train_seeded_heads,
    )

    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    pred_cache_dir = prod_art / "full_test_preds_v4"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    pq_path = pred_cache_dir / f"full_test_{family}_s{seed}.parquet"
    stamp = pq_path.with_suffix(".signature")
    sig = model_data_signature(cfg, "full_test", rec, [seed])

    if skip_existing_fams and pq_path.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == sig:
        df_c = pl.read_parquet(pq_path, columns=["pkg_no"])
        df_te = pl.read_parquet(prod_art / "test_core.parquet", columns=["pkg_no"])
        if df_c["pkg_no"].equals(df_te["pkg_no"]):
            print(f"[PHASE train-fam CACHE HIT] {family}/seed{seed}: {pq_path}", flush=True)
            return pq_path

    load_tr_mat = family != "xgb_aft"
    bundle = load_opt_split_data("full_test", cfg, recipe=rec, load_train_matrices=load_tr_mat)
    fam_params = dict(cfg.get("opt_v2", {}).get("family_train_parameters", {}).get(family, {}) or {})
    fam_params["free_bundle_inputs"] = True

    t0 = time.monotonic()
    acc = train_seeded_heads(family, bundle, [seed], **fam_params)
    pre = bundle["pre_tg"]
    pkg_tg = bundle["pkg_tg"]
    q_cols = [c for c in SUITE_Q_COLS if c in acc]
    if not all(c in q_cols for c in LEGACY_QUANTILE_COLS):
        q_cols = list(LEGACY_QUANTILE_COLS)
    taus = tuple(QUANTILE_COL_ALPHAS_V3[c] for c in q_cols)
    mu, q_mat, _ = enforce_monotonic_grid(
        acc["pred_mean"], np.column_stack([acc[c] for c in q_cols]), taus, pre + 1.0
    )

    pq_payload: dict[str, Any] = {"pkg_no": pkg_tg, "pred_mean": mu}
    for j, c in enumerate(q_cols):
        pq_payload[c] = q_mat[:, j]
    pl.DataFrame(pq_payload).write_parquet(pq_path, compression="zstd")
    stamp.write_text(sig, encoding="utf-8")
    print(f"[PHASE train-fam DONE] {family}/seed{seed} elapsed={time.monotonic() - t0:.1f}s -> {pq_path}", flush=True)
    del bundle, acc, pq_payload
    gc.collect()

    if push_fn is not None:
        try:
            push_fn(cfg)
        except Exception as exc:
            print(f"[WARN] train-fam ({family}/s{seed}) checkpoint push skipped ({exc})", flush=True)
    return pq_path


def _load_cached_full_test_variants(
    cfg: dict[str, Any],
    prod_art: Path,
    seed_mode: str,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    families = list(cfg.get("opt_v2", {}).get("families", BASE_FAMILIES))
    seeds = _resolve_seed_list(cfg, seed_mode)
    pred_cache_dir = prod_art / "full_test_preds_v4"
    per_fam_seed: dict[str, dict[int, dict[str, np.ndarray]]] = {f: {} for f in families}
    df_te_core = pl.read_parquet(prod_art / "test_core.parquet", columns=["pkg_no", "pre_issue_hours"])
    pre = df_te_core["pre_issue_hours"].to_numpy().astype(np.float64)
    for fam in families:
        for sd in seeds:
            pq_p = pred_cache_dir / f"full_test_{fam}_s{sd}.parquet"
            if not pq_p.is_file():
                raise FileNotFoundError(f"Missing cached full_test prediction for {fam}/seed{sd}: {pq_p}")
            df_c = pl.read_parquet(pq_p)
            head_cols = [k for k in ("pred_mean", *QUANTILE_COL_NAMES_V3) if k in df_c.columns]
            per_fam_seed[fam][sd] = {k: df_c[k].to_numpy().astype(np.float64) for k in head_cols}

    ft_variants: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    s0 = seeds[0]
    ft_variants[f"seed{s0}"] = {f: per_fam_seed[f][s0] for f in families}
    if len(seeds) >= 2 and seed_mode in ("two_seed", "auto"):
        avg_map: dict[str, dict[str, np.ndarray]] = {}
        for fam in families:
            raw_avg = {
                h: np.mean([per_fam_seed[fam][sd][h] for sd in seeds], axis=0)
                for h in per_fam_seed[fam][s0].keys()
            }
            q_cols = [c for c in QUANTILE_COL_NAMES_V3 if c in raw_avg]
            q90_idx = q_cols.index("pred_q90") if "pred_q90" in q_cols else -1
            mu_a, q_a = _enforce_grid_np(
                raw_avg["pred_mean"], np.column_stack([raw_avg[c] for c in q_cols]), pre, q90_idx=q90_idx
            )
            avg_map[fam] = {"pred_mean": mu_a, **{c: q_a[:, j] for j, c in enumerate(q_cols)}}
        ft_variants["two_seed"] = avg_map
    return ft_variants


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V4-4 full-data production retraining & V4 pipeline")
    ap.add_argument("--config", default="configs/exp_v4_prod.yaml")
    ap.add_argument("--base-art-dir", default="artifacts/v4_base")
    ap.add_argument("--oof-dir", default="artifacts/v4_oof")
    ap.add_argument("--skip-existing-fams", action="store_true")
    ap.add_argument("--seed-mode", choices=("seed2026", "two_seed", "auto"), default=None)
    ap.add_argument(
        "--phase",
        choices=("all", "prepare-features", "prepare-spatial", "prepare-data", "prepare-aft", "train-fam", "infer-audit"),
        default="all",
        help="Subprocess phase isolation mode (default: all orchestrates phases sequentially in fresh subprocesses)",
    )
    ap.add_argument("--family", default=None, help="Target model family for --phase train-fam")
    ap.add_argument("--seed", type=int, default=2026, help="Single seed for --phase train-fam")
    ap.add_argument("--eval-only", action="store_true", help="Skip prepare/train phases and run infer-audit from cached parquets")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    paths = resolve_runtime_paths(cfg, ROOT)
    hw = probe_hardware()
    eff_seed_mode = str(args.seed_mode or cfg.get("v4_prod", {}).get("seed_mode", "seed2026"))
    print(
        f"[V4 PROD phase={args.phase}] Hardware: cpu={hw['cpu_count']}, gpu={hw['gpu_available']} ({hw['gpu_name']}) | seed_mode={eff_seed_mode}",
        flush=True,
    )

    prod_art = paths["artifacts_dir"]
    prod_sub = paths["submissions_dir"]
    base_art = paths["work_root"] / args.base_art_dir
    oof_dir = paths["work_root"] / args.oof_dir

    if args.phase == "prepare-features":
        _run_prepare_features_phase(
            cfg, base_art, oof_dir, prod_art, prod_sub,
            skip_existing=bool(args.skip_existing_fams), push_fn=push_checkpoints,
        )
        return

    if args.phase == "prepare-spatial":
        _run_prepare_spatial_phase(
            cfg, base_art, oof_dir, prod_art, prod_sub,
            skip_existing=bool(args.skip_existing_fams), push_fn=push_checkpoints,
        )
        return

    if args.phase == "prepare-data":
        _run_prepare_data_phase(
            cfg, base_art, oof_dir, prod_art, prod_sub,
            skip_existing=bool(args.skip_existing_fams), push_fn=push_checkpoints,
        )
        return

    if args.phase == "prepare-aft":
        _run_prepare_aft_phase(
            cfg, skip_existing=bool(args.skip_existing_fams), push_fn=push_checkpoints,
        )
        return

    if args.phase == "train-fam":
        if not args.family:
            raise ValueError("--family is required when --phase train-fam")
        _run_train_fam_phase(
            cfg, prod_art, family=str(args.family), seed=int(args.seed),
            skip_existing_fams=args.skip_existing_fams, push_fn=push_checkpoints,
        )
        return

    if args.phase == "infer-audit":
        ft_variants = _load_cached_full_test_variants(cfg, prod_art, eff_seed_mode)
        raw_test_csv = paths["test_csv"] if paths.get("test_csv") is not None else None
        run_v4_prod_inference_pipeline(
            cfg=cfg,
            prod_art_dir=prod_art,
            prod_sub_dir=prod_sub,
            scorer_path=paths["score_script"],
            oof_dir=oof_dir,
            ft_preds_by_variant=ft_variants,
            seed_mode=eff_seed_mode,
            raw_test_csv_path=raw_test_csv,
            run_privacy_check=True,
            smoke=False,
        )
        try:
            push_checkpoints(cfg)
        except Exception as exc:
            print(f"[WARN] infer-audit checkpoint push skipped ({exc})", flush=True)
        return

    # --phase all: parent orchestrator runs each step in a fresh subprocess so OS reclaims 100% RAM
    script_path = Path(__file__).resolve()
    base_cmd = [
        sys.executable,
        str(script_path),
        "--config",
        args.config,
        "--base-art-dir",
        args.base_art_dir,
        "--oof-dir",
        args.oof_dir,
        "--seed-mode",
        eff_seed_mode,
    ]
    if not args.eval_only:
        for ph in ("prepare-features", "prepare-spatial", "prepare-aft"):
            cmd = [*base_cmd, "--phase", ph]
            if args.skip_existing_fams:
                cmd.append("--skip-existing-fams")
            print(f"[ORCHESTRATOR] Running {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)

        families = list(cfg.get("opt_v2", {}).get("families", BASE_FAMILIES))
        priority_order = {"xgb": 0, "xgb_log": 1, "xgb_aft": 2, "nn": 3, "nn_asym": 4, "lgb": 5, "lgb_log": 6, "cat": 7}
        ordered_fams = sorted(families, key=lambda x: priority_order.get(x, 99))
        seeds = _resolve_seed_list(cfg, eff_seed_mode)
        for fam in ordered_fams:
            for sd in seeds:
                cmd = [*base_cmd, "--phase", "train-fam", "--family", fam, "--seed", str(sd)]
                if args.skip_existing_fams:
                    cmd.append("--skip-existing-fams")
                print(f"[ORCHESTRATOR] Running {' '.join(cmd)}", flush=True)
                subprocess.run(cmd, check=True)

    cmd_inf = [*base_cmd, "--phase", "infer-audit"]
    print(f"[ORCHESTRATOR] Running {' '.join(cmd_inf)}", flush=True)
    subprocess.run(cmd_inf, check=True)


if __name__ == "__main__":
    main()
