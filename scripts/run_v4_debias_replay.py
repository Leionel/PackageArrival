"""Stage V4-1 Track B: Historical truth replay for LSP_0004 censoring transfer debias (0% / 50% / 100%).

Strictly zero-leakage:
  - Group 1 (val_early < 08-25 -> val_clean < 09-03, scored on val_clean_truth.csv 899,162 rows):
      * f1: val_early cutoff (p_obs >= 0.96) five families applied to val_early & val_clean
      * f2: val_clean cutoff (< 09-03) p_obs >= 0.96 vs relaxed p_obs >= 0.80
  - Group 2 (val_clean < 09-03 -> val_main < 09-12, scored on val_main_truth.csv 904,093 rows):
      * Calibration baselines reported separately:
          - G2_causal_vis: val_clean filtered strictly to sign_time < 2026-09-12 & visible counts prior
          - G2_adev_ref:   A_dev reference (all val_clean & unlabeled test_core counts prior)
      * f2: val_main cutoff (< 09-12) relaxed p_obs >= 0.80 vs existing p_obs >= 0.96, plus fixed-f1 snapshot control
  - Evaluates debias_scale in (0.0, 0.5, 1.0) via subprocess tools/score.py and saves v4_s1_debias_replay.json.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import apply_calibrator, fit_calibrator, serialize_promises
from src.evaluate_detail import append_experiment_log, call_official_score_py
from src.predict_and_check import _adjust_calibrator_for_censoring_transfer
from src.sync_checkpoint import load_config, resolve_runtime_paths
from src.train_opt_suite import (
    load_opt_split_data,
    resolve_recipe_from_cfg_or_overrides,
    train_seeded_heads,
    write_family_oof,
)

FAMILIES = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
TAUS = {
    "pred_q50": 0.50,
    "pred_q75": 0.75,
    "pred_q85": 0.85,
    "pred_q90": 0.90,
    "pred_q93": 0.93,
    "pred_q95": 0.95,
    "pred_q965": 0.965,
    "pred_q97": 0.97,
    "pred_q98": 0.98,
    "pred_q988": 0.988,
    "pred_q994": 0.994,
}


def _read_family_dict(paths: dict[str, Path]) -> dict[str, pl.DataFrame]:
    return {f: pl.read_parquet(p).sort("pkg_no") for f, p in paths.items()}


def _build_cross_bundle(bundle_tr: dict[str, Any], bundle_tg: dict[str, Any]) -> dict[str, Any]:
    """Combine training matrices from bundle_tr (< cutoff_A) with target matrices from bundle_tg."""
    num_cols_tr: list[str] = bundle_tr["num_cols"]
    cat_cols_tr: list[str] = bundle_tr["cat_cols"]
    num_cols_tg: list[str] = bundle_tg["num_cols"]
    cat_cols_tg: list[str] = bundle_tg["cat_cols"]

    if num_cols_tr == num_cols_tg:
        X_tg_num = bundle_tg["X_tg_num"]
    else:
        tg_num_idx = {c: i for i, c in enumerate(num_cols_tg)}
        X_tg_num = np.column_stack([bundle_tg["X_tg_num"][:, tg_num_idx[c]] for c in num_cols_tr]).astype(np.float32)

    if cat_cols_tr == cat_cols_tg:
        X_tg_cat = bundle_tg["X_tg_cat"].copy()
    else:
        tg_cat_idx = {c: i for i, c in enumerate(cat_cols_tg)}
        X_tg_cat = np.column_stack([bundle_tg["X_tg_cat"][:, tg_cat_idx[c]] for c in cat_cols_tr]).astype(np.int32)

    for j, cname in enumerate(cat_cols_tr):
        known = set(np.unique(bundle_tr["X_tr_cat"][:, j]).tolist())
        card = int(bundle_tr["cat_card"][cname])
        col = X_tg_cat[:, j]
        bad = (~np.isin(col, list(known))) | (col < 0) | (col >= card)
        if np.any(bad):
            X_tg_cat[bad, j] = 0

    cross = dict(bundle_tr)
    cross["X_tg_num"] = X_tg_num
    cross["X_tg_cat"] = X_tg_cat
    cross["pre_tg"] = bundle_tg["pre_tg"]
    cross["pkg_tg"] = bundle_tg["pkg_tg"]
    cross["lgs_tg"] = bundle_tg["lgs_tg"]
    cross["y_tg_total"] = bundle_tg["y_tg_total"]
    return cross


def _ensure_cross_predictions(
    train_split: str,
    target_split: str,
    cfg: dict[str, Any],
    seed: int,
    cache_dir: Path,
    skip_existing: bool = True,
) -> dict[str, Path]:
    out_paths = {
        f: cache_dir / f"opt_{f}_cross_{train_split}_to_{target_split}_seed{seed}.parquet"
        for f in FAMILIES
    }
    if skip_existing and all(p.is_file() for p in out_paths.values()):
        print(f"[CACHE HIT] cross {train_split}->{target_split} all 5 families", flush=True)
        return out_paths

    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    bundle_tr = load_opt_split_data(train_split, cfg, p_obs_min=0.96, recipe=rec)
    bundle_tg = load_opt_split_data(target_split, cfg, p_obs_min=0.96, recipe=rec)
    cross_bundle = _build_cross_bundle(bundle_tr, bundle_tg)
    del bundle_tr, bundle_tg
    gc.collect()

    fam_params = cfg.get("opt_v2", {}).get("family_train_parameters", {}) or {}
    for fam in FAMILIES:
        p_out = out_paths[fam]
        if skip_existing and p_out.is_file():
            print(f"[CACHE HIT] {p_out.name}", flush=True)
            continue
        t0 = time.time()
        preds = train_seeded_heads(fam, cross_bundle, [seed], **fam_params.get(fam, {}))
        write_family_oof(p_out, cross_bundle, preds)
        print(f"[CROSS TRAINED] {train_split}->{target_split} | {fam} | elapsed={time.time()-t0:.1f}s", flush=True)
    del cross_bundle
    gc.collect()
    return out_paths


def _ensure_pobs_predictions(
    split_name: str,
    p_obs_min: float,
    cfg: dict[str, Any],
    seed: int,
    cache_dir: Path,
    skip_existing: bool = True,
) -> dict[str, Path]:
    tag = f"p{int(round(p_obs_min * 100))}"
    out_paths = {
        f: cache_dir / f"opt_{f}_oof_{split_name}_{tag}_seed{seed}.parquet"
        for f in FAMILIES
    }
    if skip_existing and all(p.is_file() for p in out_paths.values()):
        print(f"[CACHE HIT] {split_name} p_obs>={p_obs_min:.2f} all 5 families", flush=True)
        return out_paths

    base_rec = resolve_recipe_from_cfg_or_overrides(cfg)
    rec = {**base_rec, "spatial_cache_subdir": f"{base_rec['spatial_cache_subdir']}_{tag}"}
    bundle = load_opt_split_data(split_name, cfg, p_obs_min=p_obs_min, recipe=rec)

    fam_params = cfg.get("opt_v2", {}).get("family_train_parameters", {}) or {}
    for fam in FAMILIES:
        p_out = out_paths[fam]
        if skip_existing and p_out.is_file():
            print(f"[CACHE HIT] {p_out.name}", flush=True)
            continue
        t0 = time.time()
        preds = train_seeded_heads(fam, bundle, [seed], **fam_params.get(fam, {}))
        write_family_oof(p_out, bundle, preds)
        print(f"[POBS TRAINED] {split_name} p_obs>={p_obs_min:.2f} | {fam} | elapsed={time.time()-t0:.1f}s", flush=True)
    del bundle
    gc.collect()
    return out_paths


def _fit_blend_weights(frames: dict[str, pl.DataFrame], mask: np.ndarray | None = None) -> tuple[dict[str, list[float]], list[str]]:
    base = frames[FAMILIES[0]]
    cols = [c for c in TAUS if all(c in frames[f].columns for f in FAMILIES)]
    y_full = base["y_total_hours"].to_numpy().astype(float)
    y = y_full if mask is None else y_full[mask]
    weights: dict[str, list[float]] = {}
    for col in ["pred_mean", *cols]:
        p_full = np.column_stack([frames[f][col].to_numpy().astype(float) for f in FAMILIES])
        p = p_full if mask is None else p_full[mask]
        tau = TAUS.get(col)

        def objective(w: np.ndarray) -> float:
            res = y - p @ w
            return float(np.mean(res ** 2)) if tau is None else float(np.maximum(tau * res, (tau - 1.0) * res).mean())

        x0 = np.full(len(FAMILIES), 1.0 / len(FAMILIES))
        opt_res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(FAMILIES),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        )
        w = np.clip(opt_res.x, 0.0, 1.0) if opt_res.success and np.isfinite(opt_res.x).all() else x0
        weights[col] = (w / w.sum()).tolist()
    return weights, cols


def _apply_blend_weights(frames: dict[str, pl.DataFrame], cols: list[str], weights: dict[str, list[float]]) -> pl.DataFrame:
    base = frames[FAMILIES[0]]
    result = {
        c: np.column_stack([frames[f][c].to_numpy().astype(float) for f in FAMILIES]) @ np.asarray(weights[c])
        for c in ["pred_mean", *cols]
    }
    floor = base["pre_issue_hours"].to_numpy().astype(float) + 1.0
    result["pred_mean"] = np.maximum(result["pred_mean"], floor)
    prev = floor
    for col in cols:
        prev = np.maximum(result[col], prev)
        result[col] = prev
    if "pred_q90" in cols:
        i90 = cols.index("pred_q90")
        prev = result["pred_mean"] + 0.1
        for col in cols[i90:]:
            prev = np.maximum(result[col], prev)
            result[col] = prev
    return base.select(["pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours"]).with_columns(
        [pl.Series(col, vals) for col, vals in result.items()]
    )


def _base_before_delta(df_blend: pl.DataFrame, calibrator: dict[str, Any]) -> np.ndarray:
    T_cal = apply_calibrator(df_blend, calibrator)
    lgs = df_blend["lgs_company_nm"].to_numpy()
    out = T_cal.copy()
    for g, p in calibrator["carriers"].items():
        m = lgs == g
        if np.any(m):
            out[m] -= float(p.get("delta", 0.0))
    return out


def _decompose_shifts(
    df_f1_src: pl.DataFrame,
    df_f1_dst: pl.DataFrame,
    df_f2_dst: pl.DataFrame,
    calibrator: dict[str, Any],
) -> dict[str, Any]:
    b_f1_src = _base_before_delta(df_f1_src, calibrator)
    b_f1_dst = _base_before_delta(df_f1_dst, calibrator)
    b_f2_dst = _base_before_delta(df_f2_dst, calibrator)

    lgs_src = df_f1_src["lgs_company_nm"].to_numpy()
    lgs_dst = df_f2_dst["lgs_company_nm"].to_numpy()
    carriers = sorted(set(lgs_src.tolist()) & set(lgs_dst.tolist()))

    per_carrier: dict[str, dict[str, float]] = {}
    for g in carriers:
        ms = lgs_src == g
        md = lgs_dst == g
        ea_f1 = float(np.mean(b_f1_src[ms]))
        eb_f1 = float(np.mean(b_f1_dst[md]))
        eb_f2 = float(np.mean(b_f2_dst[md]))
        per_carrier[g] = {
            "E_A_f1": round(ea_f1, 4),
            "E_B_f1": round(eb_f1, 4),
            "E_B_f2": round(eb_f2, 4),
            "input_shift_E_B_f1_minus_E_A_f1": round(eb_f1 - ea_f1, 4),
            "model_shift_E_B_f2_minus_f1": round(eb_f2 - eb_f1, 4),
            "total_raw_shift": round(eb_f2 - ea_f1, 4),
        }

    ea_all = float(np.mean(b_f1_src))
    eb1_all = float(np.mean(b_f1_dst))
    eb2_all = float(np.mean(b_f2_dst))
    return {
        "overall": {
            "E_A_f1": round(ea_all, 4),
            "E_B_f1": round(eb1_all, 4),
            "E_B_f2": round(eb2_all, 4),
            "input_shift_E_B_f1_minus_E_A_f1": round(eb1_all - ea_all, 4),
            "model_shift_E_B_f2_minus_f1": round(eb2_all - eb1_all, 4),
            "total_raw_shift": round(eb2_all - ea_all, 4),
        },
        "per_carrier": per_carrier,
    }


def _score_with_carrier_breakdown(
    scorer: Path,
    truth_csv: Path,
    df_dst: pl.DataFrame,
    raw_T: np.ndarray,
    metric_cfg: dict[str, Any],
    max_hours: float,
) -> dict[str, Any]:
    pre = df_dst["pre_issue_hours"].to_numpy().astype(np.float64)
    clipped = np.clip(raw_T, pre + 1.0, max_hours - 1e-4)
    serialized = serialize_promises(clipped, max_hours)
    pkg = df_dst["pkg_no"].to_numpy()
    y = df_dst["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df_dst["lgs_company_nm"].to_numpy()

    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = Path(tmp) / "pred.csv"
        pd.DataFrame({"pkg_no": pkg, "pred_hours": serialized}).to_csv(pred_csv, index=False)
        official = call_official_score_py(scorer, truth_csv, pred_csv)

    res_err = y - serialized
    pb97_all = float(np.maximum(0.97 * res_err, -0.03 * res_err).mean())
    ontime_target = float(metric_cfg["ontime_target"])
    severe_hours = float(metric_cfg["severe_hours"])
    severe_limit = float(metric_cfg["severe_limit"])
    pw = float(metric_cfg["penalty_weight_per_pct"])
    n_total = len(y)

    carriers_detail: dict[str, dict[str, Any]] = {}
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        yg = y[mg]
        tg = serialized[mg]
        ng = int(mg.sum())
        r_g = float(np.mean(yg <= tg))
        s_g = float(np.mean((yg - tg) > severe_hours))
        pen_on_g = pw * max(0.0, (ontime_target - r_g) * 100.0)
        pen_sev_g = pw * max(0.0, (s_g - severe_limit) * 100.0)
        bias_g = float(np.mean(tg - yg))
        me_contrib_g = (float(ng) / float(n_total)) * bias_g
        err_g = yg - tg
        pb97_g = float(np.maximum(0.97 * err_g, -0.03 * err_g).mean())
        carriers_detail[str(g)] = {
            "n": ng,
            "y_mean": round(float(np.mean(yg)), 4),
            "T_mean": round(float(np.mean(tg)), 4),
            "bias_T_minus_y": round(bias_g, 4),
            "me_contrib_signed": round(me_contrib_g, 4),
            "r_g": round(r_g, 5),
            "s_g": round(s_g, 5),
            "pen_ontime_g": round(pen_on_g, 4),
            "pen_severe_g": round(pen_sev_g, 4),
            "net_A_g": round(me_contrib_g + pen_on_g + pen_sev_g, 4),
            "pb97_g": round(pb97_g, 6),
        }

    return {
        "official": {**official, "promise_pb97": round(pb97_all, 6)},
        "LSP_0004": carriers_detail.get("LSP_0004", {}),
        "all_carriers": carriers_detail,
    }


def _evaluate_replay_case(
    case_name: str,
    src_split: str,
    dst_split: str,
    calib_mode: str,
    visible_cutoff: str | None,
    use_test_counts_prior: bool,
    f1_src_frames: dict[str, pl.DataFrame],
    f1_dst_frames: dict[str, pl.DataFrame],
    f2_dst_frames: dict[str, pl.DataFrame],
    f2_tag: str,
    signs: pd.Series,
    test_counts: dict[str, int],
    cfg: dict[str, Any],
    art: Path,
    scorer: Path,
    skip_log: bool,
) -> dict[str, Any]:
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    base_src = f1_src_frames[FAMILIES[0]]
    if visible_cutoff is not None:
        ids = pd.Index(base_src["pkg_no"].to_list())
        vis_mask = signs.loc[ids].to_numpy() < np.datetime64(visible_cutoff)
    else:
        vis_mask = np.ones(base_src.height, dtype=bool)

    weights, cols = _fit_blend_weights(f1_src_frames, vis_mask)
    df_f1_src = _apply_blend_weights(f1_src_frames, cols, weights)
    df_fit_vis = df_f1_src.filter(pl.Series(vis_mask))
    df_f1_dst = _apply_blend_weights(f1_dst_frames, cols, weights)
    df_f2_dst = _apply_blend_weights(f2_dst_frames, cols, weights)

    prior_counts = (
        test_counts
        if use_test_counts_prior
        else dict(df_fit_vis.group_by("lgs_company_nm").len().iter_rows())
    )
    calibrator = fit_calibrator(
        df_fit_vis,
        prior_counts,
        cfg["metric"],
        cal_cfg,
        method="v10_emp",
        kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
        mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
    )

    decomps = _decompose_shifts(df_f1_src, df_f1_dst, df_f2_dst, calibrator)
    truth_csv = art / f"{dst_split}_truth.csv"
    tv_thresh = cfg["calibration"].get("tv_exemption_threshold", 0.20)
    tv_val = float(tv_thresh) if tv_thresh is not None else None

    tiers: dict[str, Any] = {}
    for scale in (0.0, 0.5, 1.0):
        t0 = time.monotonic()
        cal_adj, transfer_log = _adjust_calibrator_for_censoring_transfer(
            calibrator,
            df_f1_src,
            df_f2_dst,
            art,
            buffer_ratio=0.05,
            tv_exemption_threshold=tv_val,
            debias_scale=scale,
            src_split=src_split,
            dst_split=dst_split,
        )
        raw_T = apply_calibrator(df_f2_dst, cal_adj)
        scored = _score_with_carrier_breakdown(scorer, truth_csv, df_f2_dst, raw_T, cfg["metric"], max_hours)
        tier_key = f"scale_{int(round(scale * 100))}pct"
        tiers[tier_key] = {
            "debias_scale": scale,
            "lsp4_transfer": transfer_log.get("LSP_0004", {}),
            "lsp1_transfer": transfer_log.get("LSP_0001", {}),
            "transfer_log": transfer_log,
            **scored,
        }
        print(
            f"[{case_name} | {f2_tag} | {tier_key}] A={scored['official']['A']:.4f} "
            f"ME={scored['official']['ME']:.4f} PB97={scored['official']['promise_pb97']:.6f} "
            f"| LSP4(T={scored['LSP_0004'].get('T_mean')}, r={scored['LSP_0004'].get('r_g')}, "
            f"s={scored['LSP_0004'].get('s_g')}, ded={transfer_log.get('LSP_0004', {}).get('applied_deduction')})",
            flush=True,
        )
        if not skip_log:
            worst_g = max(scored["all_carriers"].items(), key=lambda kv: kv[1]["pen_ontime_g"] + kv[1]["pen_severe_g"])
            append_experiment_log(art / "experiments_log.csv", {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "version": f"v4_s1_replay_{case_name}_{f2_tag}_{tier_key}",
                "split": dst_split,
                "hardware": "NVIDIA L4 / replay",
                "feature_set": f"src={src_split};dst={dst_split};cal={calib_mode};f2={f2_tag}",
                "elapsed_sec": round(time.monotonic() - t0, 3),
                **scored["official"],
                "worst_carrier": worst_g[0],
                "worst_r_g": worst_g[1]["r_g"],
                "worst_s_g": worst_g[1]["s_g"],
                "decision": "diagnostic",
                "notes": (
                    f"debias_scale={scale};lsp4_ded={transfer_log.get('LSP_0004', {}).get('applied_deduction')};"
                    f"lsp4_s={scored['LSP_0004'].get('s_g')};lsp4_r={scored['LSP_0004'].get('r_g')};"
                    f"pb97={scored['official']['promise_pb97']}"
                ),
            })

    return {
        "case_name": case_name,
        "src_split": src_split,
        "dst_split": dst_split,
        "calib_mode": calib_mode,
        "visible_cutoff": visible_cutoff,
        "n_fit_visible": df_fit_vis.height,
        "prior_mode": "unlabeled_test_counts" if use_test_counts_prior else "visible_calib_counts",
        "f2_tag": f2_tag,
        "shift_decomposition": decomps,
        "tiers": tiers,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V4-1 Track B: LSP_0004 0%/50%/100% debias historical replay")
    ap.add_argument("--config", default="configs/exp_v4_base.yaml")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.add_argument("--skip-log", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    scorer = paths["score_script"]
    cache_dir = art / "v4_s1_replay_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    core = pd.read_parquet(art / "train_core.parquet", columns=["pkg_no", "sign_time"])
    signs = pd.Series(pd.to_datetime(core["sign_time"]).to_numpy(), index=core["pkg_no"])
    del core
    test_counts = dict(
        pl.read_parquet(art / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )

    # Prepare cross-window & relaxed-maturity predictions
    cross_ec_paths = _ensure_cross_predictions("val_early", "val_clean", cfg, seed, cache_dir, args.skip_existing)
    cross_cm_paths = _ensure_cross_predictions("val_clean", "val_main", cfg, seed, cache_dir, args.skip_existing)
    p80_clean_paths = _ensure_pobs_predictions("val_clean", 0.80, cfg, seed, cache_dir, args.skip_existing)
    p80_main_paths = _ensure_pobs_predictions("val_main", 0.80, cfg, seed, cache_dir, args.skip_existing)

    # Load existing p_obs >= 0.96 OOFs
    early_p96 = _read_family_dict({f: art / f"opt_{f}_oof_val_early_seed{seed}.parquet" for f in FAMILIES})
    clean_p96 = _read_family_dict({f: art / f"opt_{f}_oof_val_clean_seed{seed}.parquet" for f in FAMILIES})
    main_p96 = _read_family_dict({f: art / f"opt_{f}_oof_val_main_seed{seed}.parquet" for f in FAMILIES})
    cross_ec = _read_family_dict(cross_ec_paths)
    cross_cm = _read_family_dict(cross_cm_paths)
    clean_p80 = _read_family_dict(p80_clean_paths)
    main_p80 = _read_family_dict(p80_main_paths)

    results: list[dict[str, Any]] = []

    # Group 1: val_early (< 08-25) -> val_clean (< 09-03)
    for f2_tag, f2_frames in [
        ("f2_pobs96", clean_p96),
        ("f2_pobs80", clean_p80),
        ("f1_fixed_snapshot", cross_ec),
    ]:
        results.append(_evaluate_replay_case(
            case_name="G1_early_to_clean_causal",
            src_split="val_early",
            dst_split="val_clean",
            calib_mode="causal_vis_lt_0903",
            visible_cutoff="2026-09-03 00:00:00",
            use_test_counts_prior=False,
            f1_src_frames=early_p96,
            f1_dst_frames=cross_ec,
            f2_dst_frames=f2_frames,
            f2_tag=f2_tag,
            signs=signs,
            test_counts=test_counts,
            cfg=cfg,
            art=art,
            scorer=scorer,
            skip_log=args.skip_log,
        ))

    # Group 2: val_clean (< 09-03) -> val_main (< 09-12) under both causal visible and A_dev baselines
    for calib_mode, vis_cut, use_tc in [
        ("G2_causal_vis_lt_0912", "2026-09-12 00:00:00", False),
        ("G2_adev_ref", None, True),
    ]:
        for f2_tag, f2_frames in [
            ("f2_pobs80", main_p80),
            ("f2_pobs96", main_p96),
            ("f1_fixed_snapshot", cross_cm),
        ]:
            results.append(_evaluate_replay_case(
                case_name=calib_mode,
                src_split="val_clean",
                dst_split="val_main",
                calib_mode=calib_mode,
                visible_cutoff=vis_cut,
                use_test_counts_prior=use_tc,
                f1_src_frames=clean_p96,
                f1_dst_frames=cross_cm,
                f2_dst_frames=f2_frames,
                f2_tag=f2_tag,
                signs=signs,
                test_counts=test_counts,
                cfg=cfg,
                art=art,
                scorer=scorer,
                skip_log=args.skip_log,
            ))

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "cases": results,
    }
    out_json = art / "v4_s1_debias_replay.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[REPLAY COMPLETE] saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
