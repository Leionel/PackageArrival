"""Stage V4-2 pure-CPU single-variable ablations (step-by-step gatekeeping).

Currently implements:
  --step v4_2a : Carrier-regularized hierarchical blend weights (src/v4_blend.py)
  --step v4_2b : PCHIP + GPD POT tail stitching & probability layer validation (src/v4_tail_dist.py)
  --step v4_2c : NEX-CRC + Day-Block variance safety targets + Causal WIP aging PID (src/v4_decision.py)
  --step v4_2d : Iso-density risk bucket allocation + single-carrier shift benchmarks (src/v4_decision.py)

All official metrics are computed by calling tools/score.py in a subprocess.
"""

from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import apply_calibrator, fit_calibrator, serialize_promises
from src.evaluate_detail import call_official_score_py
from src.sync_checkpoint import load_config
from src.v4_blend import (
    FAMILIES,
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
    fit_global_blend_weights,
)
from src.v4_tail_dist import (
    compute_brier_and_ece,
    eval_anchored_isotonic,
    eval_pchip_gpd,
    eval_pure_pchip,
    fit_anchored_isotonic_model,
    fit_carrier_gpd_params,
)
from src.v4_decision import (
    ISO_DISC_DELTAS,
    ISO_GRID_DELTAS,
    apply_iso_density_bucket_calibrator,
    apply_wip_pid_tightening,
    compute_5fam_divergence,
    compute_day_block_targets,
    compute_nex_crc_weights,
    compute_wip_aging_pid_signals,
    fit_iso_density_bucket_calibrator,
    fit_v10_emp_calibrator_with_controls,
    precompute_bucket_eval_grid,
)

KEY_CARRIERS = ("LSP_0004", "LSP_0007", "LSP_0006")
TAIL_CHECK_CARRIERS = ("LSP_0004", "LSP_0006", "LSP_0007", "LSP_0008")


def _pinball(y: np.ndarray, p: np.ndarray, tau: float) -> float:
    r = y - p
    return float(np.maximum(tau * r, (tau - 1.0) * r).mean())


def _load_oof_split(oof_dir: Path, split: str, seed_suffix: str) -> dict[str, pl.DataFrame]:
    frames = {
        f: pl.read_parquet(oof_dir / f"opt_{f}_oof_{split}{seed_suffix}.parquet").sort("pkg_no")
        for f in FAMILIES
    }
    ref_pkg = frames[FAMILIES[0]]["pkg_no"]
    for f in FAMILIES[1:]:
        if not frames[f]["pkg_no"].equals(ref_pkg):
            raise ValueError(f"OOF pkg_no misalignment in {split}{seed_suffix}/{f}")
    return frames


def _raw_head_metrics(df_blend: pl.DataFrame) -> dict[str, Any]:
    y = df_blend["y_total_hours"].to_numpy().astype(np.float64)
    mu = df_blend["pred_mean"].to_numpy().astype(np.float64)
    q90 = df_blend["pred_q90"].to_numpy().astype(np.float64)
    q97 = df_blend["pred_q97"].to_numpy().astype(np.float64)
    q98 = df_blend["pred_q98"].to_numpy().astype(np.float64)
    lgs = df_blend["lgs_company_nm"].to_numpy()

    per_carrier: dict[str, Any] = {}
    for g in KEY_CARRIERS:
        mg = lgs == g
        if np.any(mg):
            per_carrier[g] = {
                "n": int(mg.sum()),
                "raw_mean": round(float(np.mean(mu[mg])), 4),
                "raw_q97_mean": round(float(np.mean(q97[mg])), 4),
                "raw_pb97": round(_pinball(y[mg], q97[mg], 0.97), 6),
            }
    return {
        "ME_raw_mean": round(float(abs(np.mean(mu) - np.mean(y))), 4),
        "pb90": round(_pinball(y, q90, 0.90), 6),
        "pb97": round(_pinball(y, q97, 0.97), 6),
        "pb98": round(_pinball(y, q98, 0.98), 6),
        "key_carriers": per_carrier,
    }


def _calibrated_official_metrics(
    scorer: Path,
    truth_csv: Path,
    df_fit: pl.DataFrame,
    df_target: pl.DataFrame,
    prior_counts: dict[str, int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    calibrator = fit_calibrator(
        df_fit,
        prior_counts,
        cfg["metric"],
        cal_cfg,
        method="v10_emp",
        kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
        mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
    )
    promise = serialize_promises(apply_calibrator(df_target, calibrator), max_hours)
    pkg = df_target["pkg_no"].to_numpy()
    y = df_target["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df_target["lgs_company_nm"].to_numpy()

    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = Path(tmp) / "pred.csv"
        pd.DataFrame({"pkg_no": pkg, "pred_hours": promise}).to_csv(pred_csv, index=False)
        official = call_official_score_py(scorer, truth_csv, pred_csv)

    pb97 = _pinball(y, promise, 0.97)
    severe_hours = float(cfg["metric"]["severe_hours"])
    ontime_target = float(cfg["metric"]["ontime_target"])
    severe_limit = float(cfg["metric"]["severe_limit"])
    pw = float(cfg["metric"]["penalty_weight_per_pct"])

    key_carriers: dict[str, Any] = {}
    all_worst = ("", 1.0, 0.0, -1.0)
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        yg = y[mg]
        tg = promise[mg]
        rg = float(np.mean(yg <= tg))
        sg = float(np.mean((yg - tg) > severe_hours))
        pen_on = pw * max(0.0, (ontime_target - rg) * 100.0)
        pen_sev = pw * max(0.0, (sg - severe_limit) * 100.0)
        pen_tot = pen_on + pen_sev
        if pen_tot > all_worst[3]:
            all_worst = (str(g), rg, sg, pen_tot)
        if g in KEY_CARRIERS:
            key_carriers[str(g)] = {
                "n": int(mg.sum()),
                "T_mean": round(float(np.mean(tg)), 4),
                "y_mean": round(float(np.mean(yg)), 4),
                "r_g": round(rg, 5),
                "s_g": round(sg, 5),
                "pen_ontime_g": round(pen_on, 4),
                "pen_severe_g": round(pen_sev, 4),
                "pb97_g": round(_pinball(yg, tg, 0.97), 6),
            }

    return {
        "official": {
            **official,
            "promise_pb97": round(pb97, 6),
            "worst_carrier": all_worst[0],
            "worst_r_g": round(all_worst[1], 5),
            "worst_s_g": round(all_worst[2], 5),
        },
        "key_carriers": key_carriers,
    }


def _eval_pair_v4_2a(
    label: str,
    fit_frames: dict[str, pl.DataFrame],
    fit_mask: np.ndarray,
    fit_pay_times: np.ndarray,
    target_frames: dict[str, pl.DataFrame],
    target_truth_csv: Path,
    prior_counts_mode: str,
    test_counts: dict[str, int],
    cfg: dict[str, Any],
    scorer: Path,
) -> dict[str, Any]:
    t0 = time.monotonic()
    w_global = fit_global_blend_weights(fit_frames, mask=fit_mask)
    spec_hier = fit_carrier_shrinkage_blend_weights(
        fit_frames,
        fit_mask,
        fit_pay_times,
        gammas=(0.05, 0.2, 0.5, 1.5, 5.0),
        min_carrier_samples=500,
    )

    fit_vis_frames = {f: fit_frames[f].filter(pl.Series(fit_mask)) for f in FAMILIES}
    prior_counts = (
        test_counts
        if prior_counts_mode == "test_counts"
        else dict(fit_vis_frames[FAMILIES[0]].group_by("lgs_company_nm").len().iter_rows())
    )

    out_methods: dict[str, Any] = {}
    for m_name, spec in [("w_global", w_global), ("carrier_shrinkage", spec_hier)]:
        df_fit = apply_carrier_blend_weights(fit_vis_frames, spec)
        df_tg = apply_carrier_blend_weights(target_frames, spec)
        raw_tg = _raw_head_metrics(df_tg)
        cal_tg = _calibrated_official_metrics(scorer, target_truth_csv, df_fit, df_tg, prior_counts, cfg)
        out_methods[m_name] = {"raw_target": raw_tg, "calibrated_target": cal_tg}

    off_g = out_methods["w_global"]["calibrated_target"]["official"]
    off_h = out_methods["carrier_shrinkage"]["calibrated_target"]["official"]
    raw_g = out_methods["w_global"]["raw_target"]
    raw_h = out_methods["carrier_shrinkage"]["raw_target"]
    print(
        f"[{label}] gamma={spec_hier['chosen_gamma']} | "
        f"raw_pb97: {raw_g['pb97']:.6f}->{raw_h['pb97']:.6f} | "
        f"A: {off_g['A']:.4f}->{off_h['A']:.4f} (dA={off_h['A']-off_g['A']:+.4f}) | "
        f"PB97: {off_g['promise_pb97']:.6f}->{off_h['promise_pb97']:.6f} | "
        f"elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "label": label,
        "n_fit_visible": int(fit_mask.sum()),
        "n_target": target_frames[FAMILIES[0]].height,
        "prior_counts_mode": prior_counts_mode,
        "chosen_gamma": spec_hier["chosen_gamma"],
        "gamma_cv_scores": spec_hier["gamma_cv_scores"],
        "n_sub_train": spec_hier["n_sub_train"],
        "n_sub_val": spec_hier["n_sub_val"],
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "methods": out_methods,
    }


def run_v4_2a(cfg: dict[str, Any], oof_dir: Path, art_root: Path, scorer: Path) -> dict[str, Any]:
    tr_meta = pl.read_parquet(art_root / "train_core.parquet", columns=["pkg_no", "pay_time", "sign_time"])
    test_counts = dict(
        pl.read_parquet(art_root / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )

    def attach_times(frames: dict[str, pl.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
        joined = frames[FAMILIES[0]].select("pkg_no").join(tr_meta, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        if joined["pay_time"].null_count() or joined["sign_time"].null_count():
            raise ValueError("Missing pay_time or sign_time during train_core alignment")
        return joined["pay_time"].to_numpy(), joined["sign_time"].to_numpy()

    variants_out: dict[str, Any] = {}
    for variant_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
        early = _load_oof_split(oof_dir, "val_early", suffix)
        clean = _load_oof_split(oof_dir, "val_clean", suffix)
        main_f = _load_oof_split(oof_dir, "val_main", suffix)

        pt_early, st_early = attach_times(early)
        pt_clean, st_clean = attach_times(clean)

        # 1) A_dev (val_clean -> val_main)
        res_adev = _eval_pair_v4_2a(
            f"{variant_name}/A_dev_val_clean_to_val_main",
            clean,
            np.ones(clean[FAMILIES[0]].height, dtype=bool),
            pt_clean,
            main_f,
            oof_dir / "val_main_truth.csv",
            "test_counts",
            test_counts,
            cfg,
            scorer,
        )

        # 2) B_early_to_clean (< 2026-09-03)
        mask_e2c = st_early < np.datetime64("2026-09-03T00:00:00")
        res_e2c = _eval_pair_v4_2a(
            f"{variant_name}/B_early_to_clean_lt_0903",
            early,
            mask_e2c,
            pt_early,
            clean,
            oof_dir / "val_clean_truth.csv",
            "visible_counts",
            test_counts,
            cfg,
            scorer,
        )

        # 3) B_ec_to_main (< 2026-09-12)
        ec_frames = {f: pl.concat([early[f], clean[f]]) for f in FAMILIES}
        pt_ec = np.concatenate([pt_early, pt_clean])
        st_ec = np.concatenate([st_early, st_clean])
        mask_ec2m = st_ec < np.datetime64("2026-09-12T00:00:00")
        res_ec2m = _eval_pair_v4_2a(
            f"{variant_name}/B_ec_to_main_lt_0912",
            ec_frames,
            mask_ec2m,
            pt_ec,
            main_f,
            oof_dir / "val_main_truth.csv",
            "visible_counts",
            test_counts,
            cfg,
            scorer,
        )

        variants_out[variant_name] = {
            "A_dev": res_adev,
            "B_early_to_clean": res_e2c,
            "B_ec_to_main": res_ec2m,
        }

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gammas": [0.05, 0.2, 0.5, 1.5, 5.0],
        "min_carrier_samples": 500,
        "variants": variants_out,
    }


def _oos_summary(
    t_vals: np.ndarray,
    q50: np.ndarray,
    q994: np.ndarray,
    lgs: np.ndarray,
) -> dict[str, Any]:
    lt_q50 = t_vals < q50
    gt_q994 = t_vals > q994
    oos = lt_q50 | gt_q994
    out: dict[str, Any] = {
        "overall": {
            "n": int(len(t_vals)),
            "pct_lt_q50": round(float(np.mean(lt_q50)) * 100.0, 3),
            "pct_gt_q994": round(float(np.mean(gt_q994)) * 100.0, 3),
            "oos_pct": round(float(np.mean(oos)) * 100.0, 3),
        },
        "carriers": {},
    }
    for g in TAIL_CHECK_CARRIERS:
        mg = lgs == g
        if np.any(mg):
            out["carriers"][g] = {
                "n": int(mg.sum()),
                "pct_lt_q50": round(float(np.mean(lt_q50[mg])) * 100.0, 3),
                "pct_gt_q994": round(float(np.mean(gt_q994[mg])) * 100.0, 3),
                "oos_pct": round(float(np.mean(oos[mg])) * 100.0, 3),
            }
    return out


def _line_prob_metrics(
    y_ind: np.ndarray,
    prob: np.ndarray,
    y_hours: np.ndarray,
    line_hours: np.ndarray,
    lgs: np.ndarray,
    prob_band: tuple[float, float],
) -> dict[str, Any]:
    overall = compute_brier_and_ece(y_ind, prob)
    near_margin = int(np.sum(np.abs(y_hours - line_hours) <= 6.0))
    near_prob = int(np.sum((prob >= prob_band[0]) & (prob <= prob_band[1])))
    per_carrier = {}
    for g in TAIL_CHECK_CARRIERS:
        mg = lgs == g
        if np.any(mg):
            per_carrier[g] = {
                **compute_brier_and_ece(y_ind[mg], prob[mg]),
                "near_margin_6h": int(np.sum(np.abs(y_hours[mg] - line_hours[mg]) <= 6.0)),
                "near_prob_band": int(np.sum((prob[mg] >= prob_band[0]) & (prob[mg] <= prob_band[1]))),
            }
    return {
        "overall": {
            **overall,
            "near_margin_6h": near_margin,
            "near_prob_band": near_prob,
        },
        "carriers": per_carrier,
    }


def _eval_pair_v4_2b(
    label: str,
    fit_frames: dict[str, pl.DataFrame],
    fit_mask: np.ndarray,
    fit_pay_times: np.ndarray,
    target_frames: dict[str, pl.DataFrame],
    prior_counts_mode: str,
    test_counts: dict[str, int],
    cfg: dict[str, Any],
    chosen_gamma: float,
) -> dict[str, Any]:
    t0 = time.monotonic()
    spec_hier = fit_carrier_shrinkage_blend_weights(
        fit_frames,
        fit_mask,
        fit_pay_times,
        gammas=(float(chosen_gamma),),
        min_carrier_samples=500,
    )
    fit_vis_frames = {f: fit_frames[f].filter(pl.Series(fit_mask)) for f in FAMILIES}
    df_fit = apply_carrier_blend_weights(fit_vis_frames, spec_hier)
    df_tg = apply_carrier_blend_weights(target_frames, spec_hier)

    prior_counts = (
        test_counts
        if prior_counts_mode == "test_counts"
        else dict(df_fit.group_by("lgs_company_nm").len().iter_rows())
    )
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    calibrator = fit_calibrator(
        df_fit,
        prior_counts,
        cfg["metric"],
        cal_cfg,
        method="v10_emp",
        kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
        mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
    )

    t0_fit = serialize_promises(apply_calibrator(df_fit, calibrator), max_hours)
    t0_tg = serialize_promises(apply_calibrator(df_tg, calibrator), max_hours)
    severe_hours = float(cfg["metric"]["severe_hours"])
    t0_tg_sev = t0_tg + severe_hours

    # Fit tail models strictly on fitting window
    gpd_params = fit_carrier_gpd_params(df_fit)
    iso_model = fit_anchored_isotonic_model(
        df_fit,
        t0_fit,
        fit_pay_times[fit_mask],
        severe_hours=severe_hours,
    )

    # Evaluate all 3 bases on target window at T0 (ontime) and T0 + 24 (severe_ok)
    s_pure_on, mae_pure = eval_pure_pchip(df_tg, t0_tg)
    s_pure_sv, _ = eval_pure_pchip(df_tg, t0_tg_sev)
    p_pure_on = 1.0 - s_pure_on
    p_pure_sv = 1.0 - s_pure_sv

    s_gpd_on, mae_gpd = eval_pchip_gpd(df_tg, t0_tg, gpd_params)
    s_gpd_sv, _ = eval_pchip_gpd(df_tg, t0_tg_sev, gpd_params)
    p_gpd_on = 1.0 - s_gpd_on
    p_gpd_sv = 1.0 - s_gpd_sv

    p_iso_on, p_iso_sv = eval_anchored_isotonic(df_tg, t0_tg, iso_model, delta=0.0)

    y_tg = df_tg["y_total_hours"].to_numpy().astype(np.float64)
    mu_tg = df_tg["pred_mean"].to_numpy().astype(np.float64)
    lgs_tg = df_tg["lgs_company_nm"].to_numpy()
    q50_tg = df_tg["pred_q50"].to_numpy().astype(np.float64)
    q994_tg = df_tg["pred_q994"].to_numpy().astype(np.float64)

    ind_on = (y_tg <= t0_tg).astype(np.float64)
    ind_sv = (y_tg <= t0_tg_sev).astype(np.float64)

    bases = {}
    for bname, pon, psv in [
        ("pure_pchip", p_pure_on, p_pure_sv),
        ("pchip_gpd", p_gpd_on, p_gpd_sv),
        ("anchored_isotonic", p_iso_on, p_iso_sv),
    ]:
        bases[bname] = {
            "ontime_line": _line_prob_metrics(ind_on, pon, y_tg, t0_tg, lgs_tg, (0.85, 0.95)),
            "severe_ok_line": _line_prob_metrics(ind_sv, psv, y_tg, t0_tg_sev, lgs_tg, (0.95, 0.99)),
        }

    emp_mae = np.abs(y_tg - t0_tg)
    mae_consistency = {}
    for mname, exp_mae in [("pure_pchip", mae_pure), ("pchip_gpd", mae_gpd)]:
        per_c = {}
        for g in TAIL_CHECK_CARRIERS:
            mg = lgs_tg == g
            if np.any(mg):
                em = float(np.mean(emp_mae[mg]))
                xm = float(np.mean(exp_mae[mg]))
                per_c[g] = {
                    "emp_mae": round(em, 4),
                    "exp_mae": round(xm, 4),
                    "diff_exp_minus_emp": round(xm - em, 4),
                    "abs_diff_per_pkg": round(float(np.mean(np.abs(exp_mae[mg] - emp_mae[mg]))), 4),
                }
        em_all = float(np.mean(emp_mae))
        xm_all = float(np.mean(exp_mae))
        corr_all = float(np.corrcoef(emp_mae, exp_mae)[0, 1]) if np.std(exp_mae) > 1e-9 else 0.0
        mae_consistency[mname] = {
            "overall": {
                "emp_mae": round(em_all, 4),
                "exp_mae": round(xm_all, 4),
                "diff_exp_minus_emp": round(xm_all - em_all, 4),
                "abs_diff_per_pkg": round(float(np.mean(np.abs(exp_mae - emp_mae))), 4),
                "corr": round(corr_all, 5),
            },
            "carriers": per_c,
        }

    print(
        f"[V4-2b {label}] xi_g={gpd_params['xi_global']:.4f} "
        f"| OOS(T0)={_oos_summary(t0_tg, q50_tg, q994_tg, lgs_tg)['overall']['oos_pct']:.2f}% "
        f"| Brier_on(pure/gpd/iso)="
        f"{bases['pure_pchip']['ontime_line']['overall']['brier']:.5f}/"
        f"{bases['pchip_gpd']['ontime_line']['overall']['brier']:.5f}/"
        f"{bases['anchored_isotonic']['ontime_line']['overall']['brier']:.5f} "
        f"| Brier_sev(pure/gpd/iso)="
        f"{bases['pure_pchip']['severe_ok_line']['overall']['brier']:.5f}/"
        f"{bases['pchip_gpd']['severe_ok_line']['overall']['brier']:.5f}/"
        f"{bases['anchored_isotonic']['severe_ok_line']['overall']['brier']:.5f} "
        f"| elapsed={time.monotonic()-t0:.1f}s",
        flush=True,
    )

    return {
        "label": label,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "gpd_params": gpd_params,
        "anchored_isotonic_cv": {
            "n_pay_days": iso_model["n_pay_days"],
            "forward_payday_brier_ontime": iso_model["forward_payday_brier_ontime"],
            "forward_payday_brier_severe_ok": iso_model["forward_payday_brier_severe_ok"],
        },
        "out_of_support_T0": _oos_summary(t0_tg, q50_tg, q994_tg, lgs_tg),
        "out_of_support_T0_plus_24": _oos_summary(t0_tg_sev, q50_tg, q994_tg, lgs_tg),
        "probability_bases": bases,
        "expected_mae_consistency": mae_consistency,
        "me_check": {
            "actual_ME_T0": round(float(abs(np.mean(t0_tg) - np.mean(y_tg))), 4),
            "model_mu_ME_T0": round(float(abs(np.mean(t0_tg) - np.mean(mu_tg))), 4),
        },
    }


def run_v4_2b(
    cfg: dict[str, Any],
    oof_dir: Path,
    art_root: Path,
    summary: dict[str, Any],
) -> dict[str, Any]:
    tr_meta = pl.read_parquet(art_root / "train_core.parquet", columns=["pkg_no", "pay_time", "sign_time"])
    test_counts = dict(
        pl.read_parquet(art_root / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )

    def attach_times(frames: dict[str, pl.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
        joined = frames[FAMILIES[0]].select("pkg_no").join(tr_meta, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        return joined["pay_time"].to_numpy(), joined["sign_time"].to_numpy()

    v42a_vars = summary.get("v4_2a", {}).get("variants", {})
    out: dict[str, Any] = {}

    for variant_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
        clean = _load_oof_split(oof_dir, "val_clean", suffix)
        main_f = _load_oof_split(oof_dir, "val_main", suffix)
        pt_clean, st_clean = attach_times(clean)
        gamma_adev = float(v42a_vars.get(variant_name, {}).get("A_dev", {}).get("chosen_gamma", 0.05))
        res_adev = _eval_pair_v4_2b(
            f"{variant_name}/A_dev_val_clean_to_val_main",
            clean,
            np.ones(clean[FAMILIES[0]].height, dtype=bool),
            pt_clean,
            main_f,
            "test_counts",
            test_counts,
            cfg,
            gamma_adev,
        )
        out[f"{variant_name}_A_dev"] = res_adev

        if variant_name == "seed2026":
            early = _load_oof_split(oof_dir, "val_early", suffix)
            pt_early, st_early = attach_times(early)
            ec_frames = {f: pl.concat([early[f], clean[f]]) for f in FAMILIES}
            pt_ec = np.concatenate([pt_early, pt_clean])
            st_ec = np.concatenate([st_early, st_clean])
            mask_ec2m = st_ec < np.datetime64("2026-09-12T00:00:00")
            gamma_ec = float(v42a_vars.get(variant_name, {}).get("B_ec_to_main", {}).get("chosen_gamma", 0.05))
            out["seed2026_B_ec_to_main"] = _eval_pair_v4_2b(
                "seed2026/B_ec_to_main_lt_0912",
                ec_frames,
                mask_ec2m,
                pt_ec,
                main_f,
                "visible_counts",
                test_counts,
                cfg,
                gamma_ec,
            )

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evaluations": out,
    }


def _score_calibrator_v4_2c(
    scorer: Path,
    truth_csv: Path,
    df_target: pl.DataFrame,
    target_ch: np.ndarray,
    calibrator: dict[str, Any],
    cfg: dict[str, Any],
    ch69_id: int | None = 67,
) -> dict[str, Any]:
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    promise = serialize_promises(apply_calibrator(df_target, calibrator), max_hours)
    pkg = df_target["pkg_no"].to_numpy()
    y = df_target["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df_target["lgs_company_nm"].to_numpy()

    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = Path(tmp) / "pred.csv"
        pd.DataFrame({"pkg_no": pkg, "pred_hours": promise}).to_csv(pred_csv, index=False)
        official = call_official_score_py(scorer, truth_csv, pred_csv)

    pb97 = _pinball(y, promise, 0.97)
    severe_hours = float(cfg["metric"]["severe_hours"])
    ontime_target = float(cfg["metric"]["ontime_target"])
    severe_limit = float(cfg["metric"]["severe_limit"])
    pw = float(cfg["metric"]["penalty_weight_per_pct"])

    carriers_diag: dict[str, Any] = {}
    all_worst = ("", 1.0, 0.0, -1.0)
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        yg = y[mg]
        tg = promise[mg]
        rg = float(np.mean(yg <= tg))
        sg = float(np.mean((yg - tg) > severe_hours))
        pen_on = pw * max(0.0, (ontime_target - rg) * 100.0)
        pen_sev = pw * max(0.0, (sg - severe_limit) * 100.0)
        pen_tot = pen_on + pen_sev
        if pen_tot > all_worst[3]:
            all_worst = (str(g), rg, sg, pen_tot)
        if g in TAIL_CHECK_CARRIERS:
            t_mean = float(np.mean(tg))
            y_mean = float(np.mean(yg))
            carriers_diag[str(g)] = {
                "n": int(mg.sum()),
                "T_mean": round(t_mean, 4),
                "y_mean": round(y_mean, 4),
                "bias_T_minus_y": round(t_mean - y_mean, 4),
                "r_g": round(rg, 5),
                "s_g": round(sg, 5),
                "pen_ontime_g": round(pen_on, 4),
                "pen_severe_g": round(pen_sev, 4),
                "pb97_g": round(_pinball(yg, tg, 0.97), 6),
            }

    ch69_diag: dict[str, Any] | None = None
    if ch69_id is not None:
        mc = target_ch == ch69_id
        if np.any(mc):
            yc = y[mc]
            tc = promise[mc]
            ch69_diag = {
                "shpp_chnl_id": int(ch69_id),
                "n": int(mc.sum()),
                "T_mean": round(float(np.mean(tc)), 4),
                "y_mean": round(float(np.mean(yc)), 4),
                "r_g": round(float(np.mean(yc <= tc)), 5),
                "s_g": round(float(np.mean((yc - tc) > severe_hours)), 5),
                "pb97": round(_pinball(yc, tc, 0.97), 6),
            }

    return {
        "official": {
            **official,
            "promise_pb97": round(pb97, 6),
            "worst_carrier": all_worst[0],
            "worst_r_g": round(all_worst[1], 5),
            "worst_s_g": round(all_worst[2], 5),
        },
        "carriers": carriers_diag,
        "CH_0069": ch69_diag,
    }


def _select_v4_2c_decision(
    base_res: dict[str, Any],
    cand_results: dict[str, dict[str, Any]],
    mode: str,
) -> tuple[str | None, dict[str, Any]]:
    """Strict admission rules per switch across all 6 evaluations (2 variants x 3 windows)."""
    windows = ("A_dev", "B_early_to_clean", "B_ec_to_main")
    variants = ("seed2026", "two_seed")
    eval_table: dict[str, Any] = {}
    best_name: str | None = None
    best_score = float("inf")

    for name, c_res in cand_results.items():
        deltas: dict[str, float] = {}
        all_pos = True
        sum_da = 0.0
        max_regress = -float("inf")
        adev_ok = True
        for v in variants:
            for w in windows:
                k = f"{v}/{w}"
                da = float(c_res[v][w]["official"]["A"]) - float(base_res[v][w]["official"]["A"])
                deltas[k] = round(da, 4)
                sum_da += da
                max_regress = max(max_regress, da)
                if da >= 0.0:
                    all_pos = False
                if w == "A_dev" and da >= -0.05:
                    adev_ok = False

        if mode == "strict_all3":
            passed = all_pos
        else:
            passed = adev_ok and (sum_da < -0.1) and (max_regress <= 1.0)

        eval_table[name] = {
            "passed": bool(passed),
            "sum_dA_6win": round(sum_da, 4),
            "max_regress_dA": round(max_regress, 4),
            "dA_by_eval": deltas,
        }
        if passed and sum_da < best_score:
            best_score = sum_da
            best_name = name

    return best_name, {
        "decision": "KEEP" if best_name is not None else "ROLLBACK",
        "chosen_config": best_name,
        "candidates": eval_table,
    }


def run_v4_2c(
    cfg: dict[str, Any],
    oof_dir: Path,
    art_root: Path,
    scorer: Path,
    prior_summary: dict[str, Any],
) -> dict[str, Any]:
    t0_all = time.monotonic()
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    metric_cfg = cfg["metric"]

    tr_meta = pl.read_parquet(
        art_root / "train_core.parquet",
        columns=["pkg_no", "lgs_company_nm_str", "pay_time", "sign_time", "shpp_chnl", "start_airport_cd"],
    )
    stage_ev = pl.read_parquet(
        art_root / "stage_events_clean.parquet",
        columns=["pkg_no", "l_linehaul_h", "l_linehaul_h_known_at"],
    )
    test_counts = dict(
        pl.read_parquet(art_root / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )
    cm = json.loads((art_root / "category_maps.json").read_text(encoding="utf-8"))
    ch69_id = cm.get("maps", cm).get("shpp_chnl", {}).get("CH_0069", 67)

    # Precompute strictly causal WIP PID signals per cutoff_dt
    pid_signals_by_cutoff = {
        "2026-09-03T00:00:00": compute_wip_aging_pid_signals(tr_meta, stage_ev, "2026-09-03 00:00:00"),
        "2026-09-12T00:00:00": compute_wip_aging_pid_signals(tr_meta, stage_ev, "2026-09-12 00:00:00"),
    }

    def attach_meta(df: pl.DataFrame) -> pl.DataFrame:
        joined = df.select("pkg_no").join(
            tr_meta.select(["pkg_no", "pay_time", "sign_time", "shpp_chnl", "start_airport_cd"]),
            on="pkg_no",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if joined["pay_time"].null_count() or joined["sign_time"].null_count():
            raise ValueError("Missing metadata during train_core alignment")
        return joined

    v42a_vars = prior_summary.get("v4_2a", {}).get("variants", {})

    sw1_grid = [
        ("nex_rho100_chnl", 1.00, ("shpp_chnl",)),
        ("nex_rho095_chnl", 0.95, ("shpp_chnl",)),
        ("nex_rho090_chnl", 0.90, ("shpp_chnl",)),
        ("nex_rho100_chnl_ap", 1.00, ("shpp_chnl", "start_airport_cd")),
        ("nex_rho095_chnl_ap", 0.95, ("shpp_chnl", "start_airport_cd")),
        ("nex_rho090_chnl_ap", 0.90, ("shpp_chnl", "start_airport_cd")),
    ]
    sw2_grid = [
        ("db_k15", 1.5, 1.5, (0.908, 0.945), (0.012, 0.026)),
        ("db_k20", 2.0, 2.0, (0.908, 0.945), (0.012, 0.025)),
        ("db_k25", 2.0, 2.5, (0.910, 0.945), (0.012, 0.024)),
    ]
    sw3_grid = [
        ("wip_c25", 0.25, 0.03),
        ("wip_c50", 0.50, 0.05),
    ]

    baseline_res: dict[str, dict[str, Any]] = {"seed2026": {}, "two_seed": {}}
    sw1_res: dict[str, Any] = {n: {"rho": rho, "cov_cols": list(cc), "seed2026": {}, "two_seed": {}} for n, rho, cc in sw1_grid}
    sw2_res: dict[str, Any] = {n: {"k_r": kr, "k_s": ks, "r_bounds": list(rb), "s_bounds": list(sb), "seed2026": {}, "two_seed": {}} for n, kr, ks, rb, sb in sw2_grid}
    sw3_res: dict[str, Any] = {n: {"k_wip": kw, "k_lh": klh, "seed2026": {}, "two_seed": {}} for n, kw, klh in sw3_grid}

    def iter_variant_windows(variant_name: str, suffix: str):
        early = _load_oof_split(oof_dir, "val_early", suffix)
        clean = _load_oof_split(oof_dir, "val_clean", suffix)
        main_f = _load_oof_split(oof_dir, "val_main", suffix)

        meta_early = attach_meta(early[FAMILIES[0]])
        meta_clean = attach_meta(clean[FAMILIES[0]])
        meta_main = attach_meta(main_f[FAMILIES[0]])

        pt_early = meta_early["pay_time"].to_numpy()
        st_early = meta_early["sign_time"].to_numpy()
        pt_clean = meta_clean["pay_time"].to_numpy()

        ec_frames = {f: pl.concat([early[f], clean[f]]) for f in FAMILIES}
        meta_ec = pl.concat([meta_early, meta_clean])
        pt_ec = meta_ec["pay_time"].to_numpy()
        st_ec = meta_ec["sign_time"].to_numpy()

        win_specs = [
            (
                "A_dev",
                clean,
                np.ones(clean[FAMILIES[0]].height, dtype=bool),
                pt_clean,
                meta_clean,
                main_f,
                meta_main,
                oof_dir / "val_main_truth.csv",
                "test_counts",
                "2026-09-12T00:00:00",
            ),
            (
                "B_early_to_clean",
                early,
                st_early < np.datetime64("2026-09-03T00:00:00"),
                pt_early,
                meta_early,
                clean,
                meta_clean,
                oof_dir / "val_clean_truth.csv",
                "visible_counts",
                "2026-09-03T00:00:00",
            ),
            (
                "B_ec_to_main",
                ec_frames,
                st_ec < np.datetime64("2026-09-12T00:00:00"),
                pt_ec,
                meta_ec,
                main_f,
                meta_main,
                oof_dir / "val_main_truth.csv",
                "visible_counts",
                "2026-09-12T00:00:00",
            ),
        ]

        for w_name, fit_fr, fit_mask, fit_pt, fit_meta_all, tg_fr, tg_meta, truth_csv, prior_mode, cutoff_key in win_specs:
            chosen_gamma = float(v42a_vars.get(variant_name, {}).get(w_name, {}).get("chosen_gamma", 0.05))
            spec_hier = fit_carrier_shrinkage_blend_weights(
                fit_fr, fit_mask, fit_pt, gammas=(chosen_gamma,), min_carrier_samples=500
            )
            fit_vis_frames = {f: fit_fr[f].filter(pl.Series(fit_mask)) for f in FAMILIES}
            df_fit = apply_carrier_blend_weights(fit_vis_frames, spec_hier)
            df_tg = apply_carrier_blend_weights(tg_fr, spec_hier)

            fit_meta = fit_meta_all.filter(pl.Series(fit_mask))
            df_fit_meta = df_fit.select(["lgs_company_nm"]).with_columns([
                fit_meta["pay_time"],
                fit_meta["shpp_chnl"],
                fit_meta["start_airport_cd"],
            ])
            df_tg_meta = df_tg.select(["lgs_company_nm"]).with_columns([
                tg_meta["shpp_chnl"],
                tg_meta["start_airport_cd"],
            ])

            prior_counts = (
                test_counts
                if prior_mode == "test_counts"
                else dict(df_fit.group_by("lgs_company_nm").len().iter_rows())
            )
            yield {
                "w_name": w_name,
                "df_fit": df_fit,
                "df_tg": df_tg,
                "df_fit_meta": df_fit_meta,
                "df_tg_meta": df_tg_meta,
                "tg_ch": tg_meta["shpp_chnl"].to_numpy(),
                "truth_csv": truth_csv,
                "prior_counts": prior_counts,
                "pay_times_fit": fit_meta["pay_time"].to_numpy(),
                "cutoff_key": cutoff_key,
            }
            del fit_vis_frames, df_fit, df_tg, df_fit_meta, df_tg_meta, spec_hier
            gc.collect()

        del early, clean, main_f, ec_frames, meta_early, meta_clean, meta_main, meta_ec
        gc.collect()

    for variant_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
        for p in iter_variant_windows(variant_name, suffix):
            t_pair = time.monotonic()
            w_name = p["w_name"]
            base_cal = fit_v10_emp_calibrator_with_controls(p["df_fit"], p["prior_counts"], metric_cfg, cal_cfg)
            t0_fit = serialize_promises(apply_calibrator(p["df_fit"], base_cal), max_hours)
            base_targets = {g: dict(info["target"]) for g, info in base_cal["carriers"].items()}
            b_eval = _score_calibrator_v4_2c(scorer, p["truth_csv"], p["df_tg"], p["tg_ch"], base_cal, cfg, ch69_id=ch69_id)
            baseline_res[variant_name][w_name] = b_eval
            off = b_eval["official"]
            print(
                f"[V4-2c BASE] {variant_name}/{w_name} | A={off['A']:.4f} | ME={off['ME']:.4f} | "
                f"PB97={off['promise_pb97']:.6f} | worst={off['worst_carrier']}({off['worst_r_g']:.4f}/{off['worst_s_g']:.4f})",
                flush=True,
            )

            for cfg_name, rho, cov_cols in sw1_grid:
                w_nex, kish = compute_nex_crc_weights(
                    p["df_fit_meta"], p["df_tg_meta"], rho=rho, cov_cols=cov_cols
                )
                cal = fit_v10_emp_calibrator_with_controls(
                    p["df_fit"],
                    p["prior_counts"],
                    metric_cfg,
                    cal_cfg,
                    sample_weights=w_nex,
                    kish_summary=kish,
                )
                ev = _score_calibrator_v4_2c(
                    scorer, p["truth_csv"], p["df_tg"], p["tg_ch"], cal, cfg, ch69_id=ch69_id
                )
                ev["kish_summary"] = {g: kish[g] for g in TAIL_CHECK_CARRIERS if g in kish}
                sw1_res[cfg_name][variant_name][w_name] = ev
                da = ev["official"]["A"] - off["A"]
                print(
                    f"[SW1 {cfg_name}] {variant_name}/{w_name} | A={ev['official']['A']:.4f} (dA={da:+.4f}) | "
                    f"PB97={ev['official']['promise_pb97']:.6f} | "
                    f"LSP7_kish={ev['kish_summary'].get('LSP_0007', {}).get('n_eff_kish')}",
                    flush=True,
                )

            for cfg_name, kr, ks, rb, sb in sw2_grid:
                db_targets = compute_day_block_targets(
                    p["df_fit"],
                    t0_fit,
                    p["pay_times_fit"],
                    p["prior_counts"],
                    metric_cfg,
                    cal_cfg,
                    k_r=kr,
                    k_s=ks,
                    r_bounds=rb,
                    s_bounds=sb,
                    severe_hours=float(metric_cfg["severe_hours"]),
                )
                cal = fit_v10_emp_calibrator_with_controls(
                    p["df_fit"], p["prior_counts"], metric_cfg, cal_cfg, targets_override=db_targets
                )
                ev = _score_calibrator_v4_2c(
                    scorer, p["truth_csv"], p["df_tg"], p["tg_ch"], cal, cfg, ch69_id=ch69_id
                )
                ev["target_diagnostics"] = {
                    g: {
                        "d_eff": db_targets[g].get("d_eff"),
                        "se_day_r": db_targets[g].get("se_day_r"),
                        "se_day_s": db_targets[g].get("se_day_s"),
                        "r_star": db_targets[g]["r_star"],
                        "s_star": db_targets[g]["s_star"],
                    }
                    for g in TAIL_CHECK_CARRIERS
                    if g in db_targets
                }
                sw2_res[cfg_name][variant_name][w_name] = ev
                da = ev["official"]["A"] - off["A"]
                lsp6_dt = ev["carriers"]["LSP_0006"]["T_mean"] - b_eval["carriers"]["LSP_0006"]["T_mean"]
                print(
                    f"[SW2 {cfg_name}] {variant_name}/{w_name} | A={ev['official']['A']:.4f} (dA={da:+.4f}) | "
                    f"PB97={ev['official']['promise_pb97']:.6f} | LSP6_dT={lsp6_dt:+.4f}",
                    flush=True,
                )

            sigs = pid_signals_by_cutoff[p["cutoff_key"]]
            for cfg_name, kw, klh in sw3_grid:
                pid_targets = apply_wip_pid_tightening(
                    base_targets, sigs, cal_cfg, k_wip=kw, k_lh=klh
                )
                cal = fit_v10_emp_calibrator_with_controls(
                    p["df_fit"], p["prior_counts"], metric_cfg, cal_cfg, targets_override=pid_targets
                )
                ev = _score_calibrator_v4_2c(
                    scorer, p["truth_csv"], p["df_tg"], p["tg_ch"], cal, cfg, ch69_id=ch69_id
                )
                ev["pid_diagnostics"] = {
                    g: {
                        "delta_wip_aging": sigs.get(g, {}).get("delta_wip_aging"),
                        "rel_lh_p90": sigs.get(g, {}).get("rel_lh_p90"),
                        "pid_s_tightened": pid_targets[g].get("pid_s_tightened"),
                        "pid_r_tightened": pid_targets[g].get("pid_r_tightened"),
                    }
                    for g in TAIL_CHECK_CARRIERS
                    if g in pid_targets
                }
                sw3_res[cfg_name][variant_name][w_name] = ev
                da = ev["official"]["A"] - off["A"]
                print(
                    f"[SW3 {cfg_name}] {variant_name}/{w_name} | A={ev['official']['A']:.4f} (dA={da:+.4f}) | "
                    f"PB97={ev['official']['promise_pb97']:.6f}",
                    flush=True,
                )
            print(f"[PAIR DONE] {variant_name}/{w_name} in {time.monotonic()-t_pair:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Gate decisions & KEEP-only combined verification
    # ------------------------------------------------------------------
    sw1_best, sw1_dec = _select_v4_2c_decision(baseline_res, sw1_res, mode="improve")
    sw2_best, sw2_dec = _select_v4_2c_decision(baseline_res, sw2_res, mode="improve")
    sw3_best, sw3_dec = _select_v4_2c_decision(baseline_res, sw3_res, mode="strict_all3")

    kept_switches = []
    if sw1_best is not None:
        kept_switches.append(("sw1", sw1_best))
    if sw2_best is not None:
        kept_switches.append(("sw2", sw2_best))
    if sw3_best is not None:
        kept_switches.append(("sw3", sw3_best))

    combo_res: dict[str, Any] = {
        "kept_switches": [f"{k}:{v}" for k, v in kept_switches],
        "evaluations": {},
    }
    if len(kept_switches) >= 2:
        for variant_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
            combo_res["evaluations"][variant_name] = {}
            for p in iter_variant_windows(variant_name, suffix):
                w_name = p["w_name"]
                w_nex = None
                kish = None
                if sw1_best is not None:
                    rho = float(sw1_res[sw1_best]["rho"])
                    cov_cols = tuple(sw1_res[sw1_best]["cov_cols"])
                    w_nex, kish = compute_nex_crc_weights(
                        p["df_fit_meta"], p["df_tg_meta"], rho=rho, cov_cols=cov_cols
                    )
                targets_cmb = None
                if sw2_best is not None:
                    base_cal_c = fit_v10_emp_calibrator_with_controls(p["df_fit"], p["prior_counts"], metric_cfg, cal_cfg)
                    t0_fit_c = serialize_promises(apply_calibrator(p["df_fit"], base_cal_c), max_hours)
                    c2 = sw2_res[sw2_best]
                    targets_cmb = compute_day_block_targets(
                        p["df_fit"],
                        t0_fit_c,
                        p["pay_times_fit"],
                        p["prior_counts"],
                        metric_cfg,
                        cal_cfg,
                        k_r=float(c2["k_r"]),
                        k_s=float(c2["k_s"]),
                        r_bounds=tuple(c2["r_bounds"]),
                        s_bounds=tuple(c2["s_bounds"]),
                        severe_hours=float(metric_cfg["severe_hours"]),
                    )
                if sw3_best is not None:
                    c3 = sw3_res[sw3_best]
                    if targets_cmb is None:
                        base_cal_c = fit_v10_emp_calibrator_with_controls(p["df_fit"], p["prior_counts"], metric_cfg, cal_cfg)
                        base_t = {g: dict(info["target"]) for g, info in base_cal_c["carriers"].items()}
                    else:
                        base_t = targets_cmb
                    targets_cmb = apply_wip_pid_tightening(
                        base_t,
                        pid_signals_by_cutoff[p["cutoff_key"]],
                        cal_cfg,
                        k_wip=float(c3["k_wip"]),
                        k_lh=float(c3["k_lh"]),
                    )
                cal = fit_v10_emp_calibrator_with_controls(
                    p["df_fit"],
                    p["prior_counts"],
                    metric_cfg,
                    cal_cfg,
                    sample_weights=w_nex,
                    kish_summary=kish,
                    targets_override=targets_cmb,
                )
                ev = _score_calibrator_v4_2c(
                    scorer, p["truth_csv"], p["df_tg"], p["tg_ch"], cal, cfg, ch69_id=ch69_id
                )
                combo_res["evaluations"][variant_name][w_name] = ev
                da = ev["official"]["A"] - baseline_res[variant_name][w_name]["official"]["A"]
                print(
                    f"[V4-2c KEEP COMBO] {variant_name}/{w_name} | A={ev['official']['A']:.4f} (dA={da:+.4f}) | "
                    f"PB97={ev['official']['promise_pb97']:.6f}",
                    flush=True,
                )
    elif len(kept_switches) == 1:
        k_sw, cfg_n = kept_switches[0]
        src_map = {"sw1": sw1_res, "sw2": sw2_res, "sw3": sw3_res}[k_sw][cfg_n]
        combo_res["note"] = "Single switch kept; matches individual ablation result."
        combo_res["evaluations"] = {v: src_map[v] for v in ("seed2026", "two_seed")}
    else:
        combo_res["note"] = "Zero switches passed admission; V4-2a + v10_emp baseline retained."

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0_all, 2),
        "ch69_id": ch69_id,
        "pid_signals_by_cutoff": pid_signals_by_cutoff,
        "baseline_v4_2a_v10_emp": baseline_res,
        "switch1_nex_crc": sw1_res,
        "switch2_day_block": sw2_res,
        "switch3_wip_pid": sw3_res,
        "decisions": {
            "switch1_nex_crc": sw1_dec,
            "switch2_day_block": sw2_dec,
            "switch3_wip_pid": sw3_dec,
        },
        "keep_combo": combo_res,
    }


def _score_promise_v4_2d(
    scorer: Path,
    truth_csv: Path,
    df_target: pl.DataFrame,
    target_ch: np.ndarray,
    promise: np.ndarray,
    cfg: dict[str, Any],
    ch69_id: int | None = 67,
) -> dict[str, Any]:
    pkg = df_target["pkg_no"].to_numpy()
    y = df_target["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df_target["lgs_company_nm"].to_numpy()

    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = Path(tmp) / "pred.csv"
        pd.DataFrame({"pkg_no": pkg, "pred_hours": promise}).to_csv(pred_csv, index=False)
        official = call_official_score_py(scorer, truth_csv, pred_csv)

    pb97 = _pinball(y, promise, 0.97)
    severe_hours = float(cfg["metric"]["severe_hours"])
    ontime_target = float(cfg["metric"]["ontime_target"])
    severe_limit = float(cfg["metric"]["severe_limit"])
    pw = float(cfg["metric"]["penalty_weight_per_pct"])

    carriers_diag: dict[str, Any] = {}
    all_worst = ("", 1.0, 0.0, -1.0)
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        yg = y[mg]
        tg = promise[mg]
        rg = float(np.mean(yg <= tg))
        sg = float(np.mean((yg - tg) > severe_hours))
        pen_on = pw * max(0.0, (ontime_target - rg) * 100.0)
        pen_sev = pw * max(0.0, (sg - severe_limit) * 100.0)
        pen_tot = pen_on + pen_sev
        if pen_tot > all_worst[3]:
            all_worst = (str(g), rg, sg, pen_tot)
        if g in TAIL_CHECK_CARRIERS:
            t_mean = float(np.mean(tg))
            y_mean = float(np.mean(yg))
            carriers_diag[str(g)] = {
                "n": int(mg.sum()),
                "T_mean": round(t_mean, 4),
                "y_mean": round(y_mean, 4),
                "bias_T_minus_y": round(t_mean - y_mean, 4),
                "r_g": round(rg, 5),
                "s_g": round(sg, 5),
                "pen_ontime_g": round(pen_on, 4),
                "pen_severe_g": round(pen_sev, 4),
                "pb97_g": round(_pinball(yg, tg, 0.97), 6),
            }

    ch69_diag: dict[str, Any] | None = None
    if ch69_id is not None:
        mc = target_ch == ch69_id
        if np.any(mc):
            yc = y[mc]
            tc = promise[mc]
            ch69_diag = {
                "shpp_chnl_id": int(ch69_id),
                "n": int(mc.sum()),
                "T_mean": round(float(np.mean(tc)), 4),
                "y_mean": round(float(np.mean(yc)), 4),
                "r_g": round(float(np.mean(yc <= tc)), 5),
                "s_g": round(float(np.mean((yc - tc) > severe_hours)), 5),
                "pb97": round(_pinball(yc, tc, 0.97), 6),
            }

    return {
        "official": {
            **official,
            "promise_pb97": round(pb97, 6),
            "worst_carrier": all_worst[0],
            "worst_r_g": round(all_worst[1], 5),
            "worst_s_g": round(all_worst[2], 5),
        },
        "carriers": carriers_diag,
        "CH_0069": ch69_diag,
    }


def run_v4_2d(
    cfg: dict[str, Any],
    oof_dir: Path,
    art_root: Path,
    scorer: Path,
    prior_summary: dict[str, Any],
) -> dict[str, Any]:
    t0_all = time.monotonic()
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    min_rem = float(cfg["calibration"]["min_rem_hours"])
    severe_hours = float(cfg["metric"]["severe_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    metric_cfg = cfg["metric"]

    tr_meta = pl.read_parquet(
        art_root / "train_core.parquet",
        columns=["pkg_no", "pay_time", "sign_time", "shpp_chnl"],
    )
    test_counts = dict(
        pl.read_parquet(art_root / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )
    cm = json.loads((art_root / "category_maps.json").read_text(encoding="utf-8"))
    ch69_id = cm.get("maps", cm).get("shpp_chnl", {}).get("CH_0069", 67)
    v42a_vars = prior_summary.get("v4_2a", {}).get("variants", {})

    def attach_meta(df: pl.DataFrame) -> pl.DataFrame:
        joined = df.select("pkg_no").join(
            tr_meta,
            on="pkg_no",
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        if joined["pay_time"].null_count() or joined["sign_time"].null_count():
            raise ValueError("Missing metadata during train_core alignment")
        return joined

    def iter_variant_windows(variant_name: str, suffix: str):
        # Load strictly one window pair at a time and release raw 5-family OOFs BEFORE yielding
        for w_name in ("A_dev", "B_early_to_clean", "B_ec_to_main"):
            if w_name == "A_dev":
                fit_fr = _load_oof_split(oof_dir, "val_clean", suffix)
                fit_meta_all = attach_meta(fit_fr[FAMILIES[0]])
                fit_div_all = compute_5fam_divergence(fit_fr)
                fit_mask = np.ones(fit_fr[FAMILIES[0]].height, dtype=bool)
                fit_pt = fit_meta_all["pay_time"].to_numpy()
                tg_split = "val_main"
                truth_csv = oof_dir / "val_main_truth.csv"
                prior_mode = "test_counts"
            elif w_name == "B_early_to_clean":
                fit_fr = _load_oof_split(oof_dir, "val_early", suffix)
                fit_meta_all = attach_meta(fit_fr[FAMILIES[0]])
                fit_div_all = compute_5fam_divergence(fit_fr)
                fit_mask = fit_meta_all["sign_time"].to_numpy() < np.datetime64("2026-09-03T00:00:00")
                fit_pt = fit_meta_all["pay_time"].to_numpy()
                tg_split = "val_clean"
                truth_csv = oof_dir / "val_clean_truth.csv"
                prior_mode = "visible_counts"
            else:
                cutoff = np.datetime64("2026-09-12T00:00:00")
                e_fr = _load_oof_split(oof_dir, "val_early", suffix)
                m_e = attach_meta(e_fr[FAMILIES[0]])
                mk_e = m_e["sign_time"].to_numpy() < cutoff
                d_e = compute_5fam_divergence(e_fr)[mk_e]
                e_vis = {f: e_fr[f].filter(pl.Series(mk_e)) for f in FAMILIES}
                m_e_vis = m_e.filter(pl.Series(mk_e))
                del e_fr, m_e
                gc.collect()

                c_fr = _load_oof_split(oof_dir, "val_clean", suffix)
                m_c = attach_meta(c_fr[FAMILIES[0]])
                mk_c = m_c["sign_time"].to_numpy() < cutoff
                d_c = compute_5fam_divergence(c_fr)[mk_c]
                c_vis = {f: c_fr[f].filter(pl.Series(mk_c)) for f in FAMILIES}
                m_c_vis = m_c.filter(pl.Series(mk_c))
                del c_fr, m_c
                gc.collect()

                fit_fr = {f: pl.concat([e_vis[f], c_vis[f]]) for f in FAMILIES}
                fit_meta_all = pl.concat([m_e_vis, m_c_vis])
                fit_div_all = np.concatenate([d_e, d_c])
                fit_mask = np.ones(fit_fr[FAMILIES[0]].height, dtype=bool)
                fit_pt = fit_meta_all["pay_time"].to_numpy()
                del e_vis, c_vis, m_e_vis, m_c_vis, d_e, d_c
                gc.collect()
                tg_split = "val_main"
                truth_csv = oof_dir / "val_main_truth.csv"
                prior_mode = "visible_counts"

            chosen_gamma = float(v42a_vars.get(variant_name, {}).get(w_name, {}).get("chosen_gamma", 0.05))
            spec_hier = fit_carrier_shrinkage_blend_weights(
                fit_fr, fit_mask, fit_pt, gammas=(chosen_gamma,), min_carrier_samples=500
            )
            fit_vis_frames = {f: fit_fr[f].filter(pl.Series(fit_mask)) for f in FAMILIES}
            del fit_fr
            gc.collect()
            df_fit = apply_carrier_blend_weights(fit_vis_frames, spec_hier)
            del fit_vis_frames
            gc.collect()

            fit_meta = fit_meta_all.filter(pl.Series(fit_mask))
            fit_ch = fit_meta["shpp_chnl"].to_numpy()
            fit_pt_vis = fit_pt[fit_mask]
            fit_div_vis = fit_div_all[fit_mask]
            del fit_meta_all, fit_meta, fit_div_all, fit_mask, fit_pt

            tg_fr = _load_oof_split(oof_dir, tg_split, suffix)
            tg_meta = attach_meta(tg_fr[FAMILIES[0]])
            tg_div = compute_5fam_divergence(tg_fr)
            tg_ch = tg_meta["shpp_chnl"].to_numpy()
            df_tg = apply_carrier_blend_weights(tg_fr, spec_hier)
            del tg_fr, tg_meta, spec_hier
            gc.collect()

            prior_counts = (
                test_counts
                if prior_mode == "test_counts"
                else dict(df_fit.group_by("lgs_company_nm").len().iter_rows())
            )
            payload = {
                "w_name": w_name,
                "df_fit": df_fit,
                "df_tg": df_tg,
                "fit_pt": fit_pt_vis,
                "fit_ch": fit_ch,
                "tg_ch": tg_ch,
                "fit_div": fit_div_vis,
                "tg_div": tg_div,
                "truth_csv": truth_csv,
                "prior_counts": prior_counts,
            }
            del df_fit, df_tg
            yield payload
            payload.clear()
            gc.collect()

    lsp7_shifts = (2.0, 4.0, 6.0, 8.0, 12.0)
    lsp6_shifts = (-2.0, -4.0, -6.0, -8.0, -12.0)
    iso_configs = [
        ("b4_slsqp_emp_e005", 4, "slsqp", "cal_emp_anchored", 0.005),
        ("b4_slsqp_emp_e020", 4, "slsqp", "cal_emp_anchored", 0.020),
        ("b4_slsqp_emp_e050", 4, "slsqp", "cal_emp_anchored", 0.050),
        ("b6_slsqp_emp_e020", 6, "slsqp", "cal_emp_anchored", 0.020),
        ("b6_slsqp_emp_e050", 6, "slsqp", "cal_emp_anchored", 0.050),
        ("b4_disc_emp_e020", 4, "discrete", "cal_emp_anchored", 0.020),
        ("b6_disc_emp_e020", 6, "discrete", "cal_emp_anchored", 0.020),
        ("b4_slsqp_pure_e020", 4, "slsqp", "pure_model", 0.020),
        ("b6_slsqp_pure_e020", 6, "slsqp", "pure_model", 0.020),
    ]

    baseline_res: dict[str, dict[str, Any]] = {"seed2026": {}, "two_seed": {}}
    shift_bench: dict[str, dict[str, Any]] = {
        "LSP_0007": {f"+{int(d)}h": {"delta": d, "seed2026": {}, "two_seed": {}} for d in lsp7_shifts},
        "LSP_0006": {f"{int(d)}h": {"delta": d, "seed2026": {}, "two_seed": {}} for d in lsp6_shifts},
    }
    iso_res: dict[str, Any] = {
        name: {
            "n_buckets": nb,
            "solver": slv,
            "rate_anchor": anc,
            "eta": eta,
            "seed2026": {},
            "two_seed": {},
        }
        for name, nb, slv, anc, eta in iso_configs
    }
    union_deltas = tuple(sorted(set(ISO_GRID_DELTAS) | set(ISO_DISC_DELTAS)))

    for variant_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
        for p in iter_variant_windows(variant_name, suffix):
            t_pair = time.monotonic()
            w_name = p["w_name"]
            df_fit, df_tg = p["df_fit"], p["df_tg"]
            tg_ch = p["tg_ch"]
            truth_csv = p["truth_csv"]

            base_cal = fit_v10_emp_calibrator_with_controls(df_fit, p["prior_counts"], metric_cfg, cal_cfg)
            t0_fit = serialize_promises(apply_calibrator(df_fit, base_cal), max_hours)
            t0_tg = serialize_promises(apply_calibrator(df_tg, base_cal), max_hours)
            base_targets = {g: dict(info["target"]) for g, info in base_cal["carriers"].items()}

            b_eval = _score_promise_v4_2d(scorer, truth_csv, df_tg, tg_ch, t0_tg, cfg, ch69_id=ch69_id)
            baseline_res[variant_name][w_name] = b_eval
            off_b = b_eval["official"]
            print(
                f"[V4-2d BASE] {variant_name}/{w_name} | A={off_b['A']:.4f} | ME={off_b['ME']:.4f} | "
                f"PB97={off_b['promise_pb97']:.6f}",
                flush=True,
            )

            # Part 1: Single-carrier shift benchmarks
            tg_lgs = df_tg["lgs_company_nm"].to_numpy()
            tg_floor = np.maximum(df_tg["pre_issue_hours"].to_numpy().astype(np.float64) + min_rem, 0.5)
            for carrier, shifts, fmt_fn in [
                ("LSP_0007", lsp7_shifts, lambda x: f"+{int(x)}h"),
                ("LSP_0006", lsp6_shifts, lambda x: f"{int(x)}h"),
            ]:
                mc = tg_lgs == carrier
                for d in shifts:
                    prom = t0_tg.copy()
                    prom[mc] = np.clip(prom[mc] + d, tg_floor[mc], max_hours - 1e-4)
                    ev = _score_promise_v4_2d(scorer, truth_csv, df_tg, tg_ch, prom, cfg, ch69_id=ch69_id)
                    shift_bench[carrier][fmt_fn(d)][variant_name][w_name] = ev
                    da = ev["official"]["A"] - off_b["A"]
                    print(
                        f"[SHIFT {carrier} {fmt_fn(d)}] {variant_name}/{w_name} | A={ev['official']['A']:.4f} (dA={da:+.4f}) | "
                        f"ME={ev['official']['ME']:.4f} | PB97={ev['official']['promise_pb97']:.6f}",
                        flush=True,
                    )

            # Part 2: Iso-density bucket allocation ablations
            gpd_params = fit_carrier_gpd_params(df_fit)
            surv_rf, _ = eval_pchip_gpd(df_fit, t0_fit, gpd_params)
            surv_sf, _ = eval_pchip_gpd(df_fit, t0_fit + severe_hours, gpd_params)
            fit_base_prob = (1.0 - surv_rf, surv_sf)
            eval_grid = precompute_bucket_eval_grid(
                df_tg, t0_tg, gpd_params, grid_deltas=union_deltas,
                severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
            )

            for cfg_name, nb, slv, anc, eta in iso_configs:
                bcal = fit_iso_density_bucket_calibrator(
                    df_fit=df_fit,
                    t0_fit=t0_fit,
                    std_5fam_fit=p["fit_div"],
                    fit_ch=p["fit_ch"],
                    gpd_params=gpd_params,
                    base_targets=base_targets,
                    n_buckets=nb,
                    solver=slv,
                    rate_anchor=anc,
                    eta=eta,
                    penalty_weight=500.0,
                    min_carrier_samples=10000,
                    severe_hours=severe_hours,
                    min_rem_hours=min_rem,
                    max_pred_hours=max_hours,
                    df_target_cov=df_tg,
                    t0_target=t0_tg,
                    std_5fam_target=p["tg_div"],
                    target_ch=tg_ch,
                    precomputed_eval_grid=eval_grid,
                    precomputed_fit_base_prob=fit_base_prob,
                )
                prom = apply_iso_density_bucket_calibrator(df_tg, t0_tg, p["tg_div"], tg_ch, bcal)
                ev = _score_promise_v4_2d(scorer, truth_csv, df_tg, tg_ch, prom, cfg, ch69_id=ch69_id)
                ev["carrier_diagnostics"] = {
                    g: bcal["carrier_diagnostics"][g]
                    for g in sorted(bcal["carrier_diagnostics"].keys())
                }
                iso_res[cfg_name][variant_name][w_name] = ev
                da = ev["official"]["A"] - off_b["A"]
                print(
                    f"[ISO {cfg_name}] {variant_name}/{w_name} | A={ev['official']['A']:.4f} (dA={da:+.4f}) | "
                    f"ME={ev['official']['ME']:.4f} | pen_sev={ev['official']['pen_severe']:.4f} | "
                    f"PB97={ev['official']['promise_pb97']:.6f}",
                    flush=True,
                )
            del eval_grid, fit_base_prob, df_fit, df_tg, t0_fit, t0_tg, base_cal, gpd_params
            gc.collect()
            print(f"[V4-2d PAIR DONE] {variant_name}/{w_name} in {time.monotonic()-t_pair:.1f}s", flush=True)

    # Select winning V4-2d configuration
    winner_name, decision_summary = _select_v4_2c_decision(baseline_res, iso_res, mode="improve")
    if winner_name is None:
        # Fallback: check least sum_dA_6win among candidates with both A_dev improved
        cands = decision_summary["candidates"]
        adev_good = [
            (v["sum_dA_6win"], k)
            for k, v in cands.items()
            if v["dA_by_eval"]["seed2026/A_dev"] < -0.05 and v["dA_by_eval"]["two_seed/A_dev"] < -0.05
        ]
        if adev_good:
            adev_good.sort()
            if adev_good[0][0] < -0.1:
                winner_name = adev_good[0][1]

    # Optional supplemental check: Winner V4-2d + pure covariate NEX-CRC (rho=1.0, shpp_chnl)
    nex_supp: dict[str, Any] = {
        "base_iso_config": winner_name,
        "evaluations": {"seed2026": {}, "two_seed": {}},
    }
    if winner_name is not None:
        w_cfg = next(x for x in iso_configs if x[0] == winner_name)
        _, w_nb, w_slv, w_anc, w_eta = w_cfg
        for variant_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
            for p in iter_variant_windows(variant_name, suffix):
                w_name = p["w_name"]
                df_fit, df_tg = p["df_fit"], p["df_tg"]
                df_fit_meta = df_fit.select(["lgs_company_nm"]).with_columns([
                    pl.Series("pay_time", p["fit_pt"]),
                    pl.Series("shpp_chnl", p["fit_ch"]),
                ])
                df_tg_meta = df_tg.select(["lgs_company_nm"]).with_columns([
                    pl.Series("shpp_chnl", p["tg_ch"]),
                ])
                w_nex, kish = compute_nex_crc_weights(df_fit_meta, df_tg_meta, rho=1.0, cov_cols=("shpp_chnl",))
                cal = fit_v10_emp_calibrator_with_controls(
                    df_fit, p["prior_counts"], metric_cfg, cal_cfg, sample_weights=w_nex, kish_summary=kish
                )
                t0_fit = serialize_promises(apply_calibrator(df_fit, cal), max_hours)
                t0_tg = serialize_promises(apply_calibrator(df_tg, cal), max_hours)
                base_targets = {g: dict(info["target"]) for g, info in cal["carriers"].items()}
                gpd_params = fit_carrier_gpd_params(df_fit)
                bcal = fit_iso_density_bucket_calibrator(
                    df_fit=df_fit,
                    t0_fit=t0_fit,
                    std_5fam_fit=p["fit_div"],
                    fit_ch=p["fit_ch"],
                    gpd_params=gpd_params,
                    base_targets=base_targets,
                    n_buckets=w_nb,
                    solver=w_slv,
                    rate_anchor=w_anc,
                    eta=w_eta,
                    penalty_weight=500.0,
                    min_carrier_samples=10000,
                    severe_hours=severe_hours,
                    min_rem_hours=min_rem,
                    max_pred_hours=max_hours,
                    df_target_cov=df_tg,
                    t0_target=t0_tg,
                    std_5fam_target=p["tg_div"],
                    target_ch=p["tg_ch"],
                )
                prom = apply_iso_density_bucket_calibrator(df_tg, t0_tg, p["tg_div"], p["tg_ch"], bcal)
                ev = _score_promise_v4_2d(scorer, p["truth_csv"], df_tg, p["tg_ch"], prom, cfg, ch69_id=ch69_id)
                ev["carrier_diagnostics"] = bcal["carrier_diagnostics"]
                nex_supp["evaluations"][variant_name][w_name] = ev
                da_base = ev["official"]["A"] - baseline_res[variant_name][w_name]["official"]["A"]
                da_iso = ev["official"]["A"] - iso_res[winner_name][variant_name][w_name]["official"]["A"]
                print(
                    f"[V4-2d + NEX100] {variant_name}/{w_name} | A={ev['official']['A']:.4f} "
                    f"(vs_base={da_base:+.4f}, vs_iso={da_iso:+.4f}) | PB97={ev['official']['promise_pb97']:.6f}",
                    flush=True,
                )
                del df_fit, df_tg, t0_fit, t0_tg, cal, gpd_params, bcal
                gc.collect()

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0_all, 2),
        "ch69_id": ch69_id,
        "baseline_v4_2a_v10_emp": baseline_res,
        "single_carrier_shift_benchmark": shift_bench,
        "iso_density_ablation": iso_res,
        "decision": {
            **decision_summary,
            "winner_config": winner_name,
        },
        "supplemental_nex_rho100_chnl": nex_supp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V4-2 single-variable ablation runner")
    ap.add_argument("--step", choices=("v4_2a", "v4_2b", "v4_2c", "v4_2d"), required=True)
    ap.add_argument("--config", default="configs/exp_v4_base.yaml")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    oof_dir = ROOT / "artifacts/v4_oof"
    art_root = ROOT / "artifacts"
    scorer = ROOT / "tools/score.py"
    summary_path = art_root / "v4_base/v4_s2_ablation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    if args.step == "v4_2a":
        summary["v4_2a"] = run_v4_2a(cfg, oof_dir, art_root, scorer)
    elif args.step == "v4_2b":
        summary["v4_2b"] = run_v4_2b(cfg, oof_dir, art_root, summary)
    elif args.step == "v4_2c":
        summary["v4_2c"] = run_v4_2c(cfg, oof_dir, art_root, scorer, summary)
    elif args.step == "v4_2d":
        summary["v4_2d"] = run_v4_2d(cfg, oof_dir, art_root, scorer, summary)

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
