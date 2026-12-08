"""Stage V5-0 local CPU ablation script (zero-retrain blend, v5_decision, dual-boundary risk reshaping).

All official metrics ME / pen_ontime / pen_severe / B / A are measured strictly by
invoking `python tools/score.py --truth <truth_csv> --pred <pred_csv>` in a subprocess.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import apply_calibrator, compute_carrier_targets_v9, fit_calibrator, serialize_promises
from src.evaluate_detail import LOG_HEADER, call_official_score_py, compute_carrier_diagnostics
from src.sync_checkpoint import load_config, probe_hardware
from src.v4_blend import (
    FAMILIES,
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
    fit_multi_window_carrier_blend_weights,
)
from src.v4_decision import (
    apply_iso_density_bucket_calibrator,
    compute_5fam_divergence,
    fit_iso_density_bucket_calibrator,
)
from src.v4_tail_dist import fit_carrier_gpd_params
from src.v5_decision import apply_v5_calibrator, compute_dow_importance_weights, fit_v5_calibrator
from src.v5_risk_reshape import apply_dual_boundary_risk_reshaper, fit_dual_boundary_risk_reshaper

META_COLS = [
    "pkg_no", "lgs_company_nm_str", "pay_time", "issue_time", "sign_time", "pre_issue_hours",
    "weight", "pkg_goods_cnt", "shpp_chnl", "stk_cate_tp_nm",
    "start_airport_cd", "end_airport_cd", "shpp_prvn_nm", "business_tp",
    "route_cat", "mode_category", "combine_flag", "is_send_country_null",
]


def _pinball(y: np.ndarray, p: np.ndarray, tau: float) -> float:
    d = y - p
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def _oracle_me(lgs: np.ndarray, y: np.ndarray, T: np.ndarray, pre: np.ndarray) -> float:
    T_or = np.empty_like(T)
    floor = np.maximum(pre + 1.0, 0.5)
    for g in np.unique(lgs):
        mg = lgs == g
        yg, tg, flg = y[mg], T[mg], floor[mg]
        sh = max(float(np.quantile(yg - tg, 0.90)), float(np.quantile(yg - tg - 24.0, 0.97)))
        T_or[mg] = np.clip(np.maximum(flg, tg + sh), flg, 2160.0 - 1e-4)
    return float(abs(np.mean(T_or) - np.mean(y)))


def _load_oof_split(oof_dir: Path, split: str, tr_meta: pl.DataFrame, suffix: str = "_seed2026") -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    truth = pl.read_csv(oof_dir / f"{split}_truth.csv")
    frames: dict[str, pl.DataFrame] = {}
    for f in FAMILIES:
        df = pl.read_parquet(oof_dir / f"opt_{f}_oof_{split}{suffix}.parquet").sort("pkg_no")
        if "y_total_hours" not in df.columns:
            df = df.join(truth.select(["pkg_no", "y_total_hours"]), on="pkg_no", how="left")
        frames[f] = df
    ref_pkg = frames[FAMILIES[0]]["pkg_no"]
    for f in FAMILIES[1:]:
        if not frames[f]["pkg_no"].equals(ref_pkg):
            raise ValueError(f"Aligned pkg_no mismatch in {split}/{f}")
    meta = frames[FAMILIES[0]].select("pkg_no").join(tr_meta, on="pkg_no", how="left")
    return frames, meta


def _filter_frames(frames: dict[str, pl.DataFrame], mask: np.ndarray) -> dict[str, pl.DataFrame]:
    s = pl.Series(mask)
    return {f: df.filter(s) for f, df in frames.items()}


def _score_and_diag(
    name: str,
    split_name: str,
    df_tg: pl.DataFrame,
    meta_tg: pl.DataFrame,
    preds_raw: np.ndarray,
    truth_csv: Path,
    scorer: Path,
    metric_cfg: dict[str, Any],
    tmp_dir: Path,
    max_hours: float,
    stress_slice: bool = False,
) -> dict[str, Any]:
    preds = serialize_promises(preds_raw, max_hours)
    tmp_csv = tmp_dir / f"{name}_{split_name}.csv"
    pl.DataFrame({"pkg_no": df_tg["pkg_no"], "pred_hours": preds}).write_csv(tmp_csv)

    official = call_official_score_py(scorer, truth_csv, tmp_csv)
    diag_df, worst = compute_carrier_diagnostics(truth_csv, tmp_csv, metric_cfg)

    y = df_tg["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df_tg["lgs_company_nm"].to_numpy()
    pre = df_tg["pre_issue_hours"].to_numpy().astype(np.float64)
    pb97 = _pinball(y, preds, 0.97)
    or_me = _oracle_me(lgs, y, preds, pre)

    per_carrier = {
        str(r["lgs_company_nm"]): {
            "n": int(r["n"]),
            "T_mean": float(r["T_mean"]),
            "bias": float(r["bias_T_minus_y"]),
            "r_g": float(r["r_g"]),
            "s_g": float(r["s_g"]),
            "pen_sev": float(r["pen_severe_g"]),
        }
        for r in diag_df.to_dict(orient="records")
    }

    stress_out: dict[str, Any] = {}
    if stress_slice and "pay_time" in meta_tg.columns:
        pt = meta_tg["pay_time"].to_numpy()
        m_st = pt >= np.datetime64("2026-09-17T00:00:00")
        if np.any(m_st):
            ys = y[m_st]
            ts = preds[m_st]
            ls = lgs[m_st]
            for g in sorted(set(ls.tolist())):
                mg = ls == g
                stress_out[str(g)] = {
                    "n": int(mg.sum()),
                    "r_g": round(float(np.mean(ys[mg] <= ts[mg])), 5),
                    "s_g": round(float(np.mean((ys[mg] - ts[mg]) > 24.0)), 5),
                }

    return {
        "name": name,
        "split": split_name,
        "official": {k: round(float(v), 4) for k, v in official.items()},
        "pb97": round(pb97, 6),
        "oracle_me": round(or_me, 4),
        "worst_carrier": worst["worst_carrier"],
        "worst_r_g": round(float(worst["worst_r_g"]), 5),
        "worst_s_g": round(float(worst["worst_s_g"]), 5),
        "per_carrier": per_carrier,
        "stress_0917_20": stress_out,
    }


def _append_log_rows_dedup(log_csv: Path, new_rows: list[dict[str, Any]]) -> int:
    existing_keys: set[tuple[str, str]] = set()
    if log_csv.is_file():
        with log_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing_keys.add((str(r.get("version", "")), str(r.get("split", ""))))
    added = 0
    with log_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_HEADER)
        for r in new_rows:
            k = (str(r["version"]), str(r["split"]))
            if k in existing_keys:
                continue
            writer.writerow({col: r.get(col, "") for col in LOG_HEADER})
            existing_keys.add(k)
            added += 1
    return added


def main() -> None:
    t_start = time.time()
    cfg = load_config("configs/exp_v5_base.yaml")
    v5_cfg = cfg["v5_s0"]
    metric_cfg = cfg["metric"]
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}

    oof_dir = ROOT / "artifacts/v4_oof"
    art_root = ROOT / "artifacts"
    dev_dir = ROOT / "artifacts/v5_dev"
    tmp_dir = dev_dir / "tmp_preds"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    scorer = ROOT / "tools/score.py"

    tr_meta = pl.read_parquet(art_root / "train_core.parquet", columns=META_COLS)
    test_meta = pl.read_parquet(art_root / "test_core.parquet", columns=["pkg_no", "lgs_company_nm_str", "pay_time"])
    test_counts = dict(test_meta.group_by("lgs_company_nm_str").len().iter_rows())

    fe, me = _load_oof_split(oof_dir, "val_early", tr_meta)
    fc, mc = _load_oof_split(oof_dir, "val_clean", tr_meta)
    fm, mm = _load_oof_split(oof_dir, "val_main", tr_meta)

    truth_c_csv = oof_dir / "val_clean_truth.csv"
    truth_m_csv = oof_dir / "val_main_truth.csv"
    lgs_c = fc["xgb"]["lgs_company_nm"].to_numpy()
    lgs_m = fm["xgb"]["lgs_company_nm"].to_numpy()
    c_counts_c = {str(g): int((lgs_c == g).sum()) for g in np.unique(lgs_c)}
    c_counts_m = {str(g): int((lgs_m == g).sum()) for g in np.unique(lgs_m)}
    ym = fm["xgb"]["y_total_hours"].to_numpy().astype(np.float64)

    all_results: list[dict[str, Any]] = []
    hw = probe_hardware()
    hw_tag = f"CPU-{hw['cpu_count']}c-{hw['ram_total_gb']}G"
    ts_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # =========================================================================
    # 1. V4 Reference Baselines on A_dev (val_clean -> val_main)
    # =========================================================================
    print("\n=== 1. V4 REFERENCE BASELINES (A_dev: val_clean -> val_main) ===")
    blend_v4 = fit_carrier_shrinkage_blend_weights(
        fc, None, mc["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500,
    )
    dfc_v4 = apply_carrier_blend_weights(fc, blend_v4)
    dfm_v4 = apply_carrier_blend_weights(fm, blend_v4)
    cal_v4 = fit_calibrator(dfc_v4, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
    t0_c_v4 = apply_calibrator(dfc_v4, cal_v4)
    t0_m_v4 = apply_calibrator(dfm_v4, cal_v4)

    res_v4_v10 = _score_and_diag("v5_s0_ref_v4_v10_emp", "val_main", dfm_v4, mm, t0_m_v4, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
    res_v4_v10["raw_pb90"] = round(_pinball(ym, dfm_v4["pred_q90"].to_numpy(), 0.90), 6)
    res_v4_v10["raw_pb97"] = round(_pinball(ym, dfm_v4["pred_q97"].to_numpy(), 0.97), 6)
    res_v4_v10["decision"] = "baseline"
    all_results.append(res_v4_v10)
    print(f"  [V4_ref_v10_emp] A={res_v4_v10['official']['A']:.4f} ME={res_v4_v10['official']['ME']:.4f} sev={res_v4_v10['official']['pen_severe']:.4f} PB97={res_v4_v10['pb97']:.4f} OR_ME={res_v4_v10['oracle_me']:.4f}")

    # Re-verify V4 locked B=4 SLSQP baseline
    gpd_v4 = fit_carrier_gpd_params(dfc_v4, xi_min=0.0, xi_max=0.45)
    std_c = compute_5fam_divergence(fc)
    std_m = compute_5fam_divergence(fm)
    ch_c = mc["shpp_chnl"].to_numpy()
    ch_m = mm["shpp_chnl"].to_numpy()
    targets_v9_cm = compute_carrier_targets_v9(c_counts_c, c_counts_m, metric_cfg, cal_cfg)
    bcal_v4 = fit_iso_density_bucket_calibrator(
        dfc_v4, t0_c_v4, std_c, ch_c, gpd_v4, targets_v9_cm,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
        penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=dfm_v4, t0_target=t0_m_v4, std_5fam_target=std_m, target_ch=ch_m,
    )
    t_m_v4_locked = apply_iso_density_bucket_calibrator(dfm_v4, t0_m_v4, std_m, ch_m, bcal_v4)
    res_v4_locked = _score_and_diag("v5_s0_ref_v4_locked", "val_main", dfm_v4, mm, t_m_v4_locked, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
    res_v4_locked["raw_pb90"] = res_v4_v10["raw_pb90"]
    res_v4_locked["raw_pb97"] = res_v4_v10["raw_pb97"]
    res_v4_locked["decision"] = "baseline"
    all_results.append(res_v4_locked)
    print(f"  [V4_ref_locked ] A={res_v4_locked['official']['A']:.4f} ME={res_v4_locked['official']['ME']:.4f} sev={res_v4_locked['official']['pen_severe']:.4f} PB97={res_v4_locked['pb97']:.4f} OR_ME={res_v4_locked['oracle_me']:.4f}")

    # =========================================================================
    # 2. V5-0a: Multi-Window Blend Ablation (keep v10_emp fixed)
    # =========================================================================
    print("\n=== 2. V5-0a MULTI-WINDOW BLEND ABLATION ===")
    blend_cands = [
        ("mw_035_065_nn100", (0.35, 0.65), None),
        ("mw_035_065_nn025", (0.35, 0.65), {"nn": 0.25}),
        ("mw_035_065_nn015", (0.35, 0.65), {"nn": 0.15}),
        ("mw_035_065_nn000", (0.35, 0.65), {"nn": 0.00}),
        ("mw_050_050_nn015", (0.50, 0.50), {"nn": 0.15}),
    ]
    blend_cache_path = dev_dir / "v5_0a_blend_cache.json"
    blend_specs: dict[str, dict[str, Any]] = json.loads(blend_cache_path.read_text(encoding="utf-8")) if blend_cache_path.is_file() else {}
    best_blend_name = ""
    best_blend_key = (float("inf"), float("inf"))
    for bname, ww, mf in blend_cands:
        if bname in blend_specs:
            spec = blend_specs[bname]
        else:
            spec = fit_multi_window_carrier_blend_weights(
                window_frames=[fe, fc],
                window_pay_times=[me["pay_time"], mc["pay_time"]],
                window_weights=ww,
                gammas=(0.05, 0.2, 0.5, 1.5, 5.0),
                min_carrier_samples=500,
                max_family_weights=mf,
            )
            blend_specs[bname] = spec
            blend_cache_path.write_text(json.dumps(blend_specs), encoding="utf-8")
        dfc_b = apply_carrier_blend_weights(fc, spec)
        dfm_b = apply_carrier_blend_weights(fm, spec)
        raw_pb90 = _pinball(ym, dfm_b["pred_q90"].to_numpy(), 0.90)
        raw_pb97 = _pinball(ym, dfm_b["pred_q97"].to_numpy(), 0.97)

        cal_b = fit_calibrator(dfc_b, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
        tm_b = apply_calibrator(dfm_b, cal_b)
        r_b = _score_and_diag(f"v5_0a_{bname}", "val_main", dfm_b, mm, tm_b, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r_b["raw_pb90"] = round(raw_pb90, 6)
        r_b["raw_pb97"] = round(raw_pb97, 6)
        r_b["decision"] = "ablation"
        all_results.append(r_b)
        print(f"  [{bname:18s}] raw_pb90={raw_pb90:.4f} raw_pb97={raw_pb97:.4f} | A={r_b['official']['A']:.4f} ME={r_b['official']['ME']:.4f} sev={r_b['official']['pen_severe']:.4f} PB97={r_b['pb97']:.4f}")
        # Select by raw_pb97 primary + A secondary
        cur_key = (round(raw_pb97, 5), r_b["official"]["A"])
        if cur_key < best_blend_key:
            best_blend_key = cur_key
            best_blend_name = bname

    print(f"  >>> V5-0a Winner: {best_blend_name}")
    win_spec = blend_specs[best_blend_name]
    for r in all_results:
        if r["name"] == f"v5_0a_{best_blend_name}":
            r["decision"] = "keep"

    dfe_w = apply_carrier_blend_weights(fe, win_spec)
    dfc_w = apply_carrier_blend_weights(fc, win_spec)
    dfm_w = apply_carrier_blend_weights(fm, win_spec)

    # =========================================================================
    # 3. V5-0b: Decision Layer Single-Variable Ablation (on winning blend)
    # =========================================================================
    print("\n=== 3. V5-0b DECISION LAYER ABLATION ===")
    dec_variants = [
        ("base_v9targets", {"use_dow_reweight": False, "use_pre_issue_term": False, "use_bt_split": False, "use_asymmetric_tiers": False}),
        ("dow_only",       {"use_dow_reweight": True,  "use_pre_issue_term": False, "use_bt_split": False, "use_asymmetric_tiers": False}),
        ("pre_only",       {"use_dow_reweight": False, "use_pre_issue_term": True,  "use_bt_split": False, "use_asymmetric_tiers": False}),
        ("bt_only",        {"use_dow_reweight": False, "use_pre_issue_term": False, "use_bt_split": True,  "use_asymmetric_tiers": False}),
        ("asym_only",      {"use_dow_reweight": False, "use_pre_issue_term": False, "use_bt_split": False, "use_asymmetric_tiers": True}),
        ("combo_all",      {"use_dow_reweight": True,  "use_pre_issue_term": True,  "use_bt_split": True,  "use_asymmetric_tiers": True}),
    ]
    base_dec_cfg = dict(v5_cfg["decision"])
    dec_cals: dict[str, dict[str, Any]] = {}
    dec_results: dict[str, dict[str, Any]] = {}

    for dname, overrides in dec_variants:
        dcfg = {**base_dec_cfg, **overrides}
        cal_d = fit_v5_calibrator(dfc_w, mc, mm, metric_cfg, cal_cfg, dcfg)
        tm_d = apply_v5_calibrator(dfm_w, mm, cal_d)
        r_d = _score_and_diag(f"v5_0b_{dname}", "val_main", dfm_w, mm, tm_d, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r_d["decision"] = "ablation"
        all_results.append(r_d)
        dec_cals[dname] = cal_d
        dec_results[dname] = r_d
        print(f"  [{dname:16s}] A={r_d['official']['A']:.4f} ME={r_d['official']['ME']:.4f} on={r_d['official']['pen_ontime']:.4f} sev={r_d['official']['pen_severe']:.4f} PB97={r_d['pb97']:.4f} OR_ME={r_d['oracle_me']:.4f}")

    # Pick winning V5-0b switches cleanly based on A_dev vs base_v9targets (with asym tiers evaluated transparently)
    base_A = dec_results["base_v9targets"]["official"]["A"]
    win_switches = {
        "use_dow_reweight": dec_results["dow_only"]["official"]["A"] <= base_A + 0.05,
        "use_pre_issue_term": dec_results["pre_only"]["official"]["A"] <= base_A - 0.01,
        "use_bt_split": dec_results["bt_only"]["official"]["A"] <= base_A - 0.01,
        "use_asymmetric_tiers": True,  # Structural safety requirement; check combo_win vs combo_v9targets too
    }
    print(f"  >>> V5-0b Switch Check vs base_v9targets ({base_A:.4f}): {win_switches}")
    # Also evaluate win_switches combo if different from combo_all
    win_dec_cfg = {**base_dec_cfg, **win_switches}
    if win_switches != {"use_dow_reweight": True, "use_pre_issue_term": True, "use_bt_split": True, "use_asymmetric_tiers": True}:
        cal_w0b = fit_v5_calibrator(dfc_w, mc, mm, metric_cfg, cal_cfg, win_dec_cfg)
        tm_w0b = apply_v5_calibrator(dfm_w, mm, cal_w0b)
        r_w0b = _score_and_diag("v5_0b_combo_win", "val_main", dfm_w, mm, tm_w0b, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
        r_w0b["decision"] = "keep"
        all_results.append(r_w0b)
        win_cal = cal_w0b
        win_0b_name = "combo_win"
    else:
        win_cal = dec_cals["combo_all"]
        dec_results["combo_all"]["decision"] = "keep"
        win_0b_name = "combo_all"

    t0_e_w = apply_v5_calibrator(dfe_w, me, win_cal)
    t0_c_w = apply_v5_calibrator(dfc_w, mc, win_cal)
    t0_m_w = apply_v5_calibrator(dfm_w, mm, win_cal)
    w_dow_c = (
        compute_dow_importance_weights(mc["pay_time"], mm["pay_time"], tuple(base_dec_cfg.get("dow_weight_clip", (0.5, 2.0))))
        if win_switches["use_dow_reweight"]
        else np.ones(dfc_w.height, dtype=np.float64)
    )

    # =========================================================================
    # 4. V5-0c: Dual-Boundary Risk Reshaping Ablation
    # =========================================================================
    print("\n=== 4. V5-0c DUAL-BOUNDARY RISK RESHAPING ABLATION ===")
    # 4a) Clean attribution on V4_ref_v10_emp
    resh_v4, _ = fit_dual_boundary_risk_reshaper(
        df_fit=dfc_v4, frames_fit=fc, meta_fit=mc, t0_fit=t0_c_v4, targets=targets_v9_cm,
        v5_risk_cfg={**v5_cfg["risk_reshape"], "n_rounds": 1},
        aux_hist={"df": apply_carrier_blend_weights(fe, blend_v4), "frames": fe, "meta": me, "t0": apply_calibrator(apply_carrier_blend_weights(fe, blend_v4), cal_v4)},
    )
    tm_r_on_v4 = apply_dual_boundary_risk_reshaper(dfm_v4, fm, mm, t0_m_v4, resh_v4)
    r_v4_risk1 = _score_and_diag("v5_0c_risk1_on_v4ref", "val_main", dfm_v4, mm, tm_r_on_v4, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_v4_risk1["decision"] = "ablation"
    all_results.append(r_v4_risk1)
    print(f"  [risk1_on_v4ref] A={r_v4_risk1['official']['A']:.4f} ME={r_v4_risk1['official']['ME']:.4f} sev={r_v4_risk1['official']['pen_severe']:.4f} PB97={r_v4_risk1['pb97']:.4f} OR_ME={r_v4_risk1['oracle_me']:.4f}")

    # 4b) risk_1round & risk_2round on winning V5-0b
    risk_diags: dict[str, Any] = {}
    win_risk_cfg = {**v5_cfg["risk_reshape"], "n_rounds": 1}
    win_reshaper = None
    best_0c_A = float("inf")
    best_0c_name = ""

    for n_r in (1, 2):
        rcfg_n = {**v5_cfg["risk_reshape"], "n_rounds": n_r}
        resh_n, tc_rn = fit_dual_boundary_risk_reshaper(
            df_fit=dfc_w, frames_fit=fc, meta_fit=mc, t0_fit=t0_c_w, targets=win_cal["targets"],
            v5_risk_cfg=rcfg_n,
            aux_hist={"df": dfe_w, "frames": fe, "meta": me, "t0": t0_e_w},
            fit_weights=w_dow_c,
        )
        tm_rn = apply_dual_boundary_risk_reshaper(dfm_w, fm, mm, t0_m_w, resh_n)
        r_rn = _score_and_diag(f"v5_0c_risk{n_r}r", "val_main", dfm_w, mm, tm_rn, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
        r_rn["decision"] = "ablation"
        all_results.append(r_rn)
        print(f"  [risk_{n_r}round  ] A={r_rn['official']['A']:.4f} ME={r_rn['official']['ME']:.4f} on={r_rn['official']['pen_ontime']:.4f} sev={r_rn['official']['pen_severe']:.4f} PB97={r_rn['pb97']:.4f} OR_ME={r_rn['oracle_me']:.4f}")

        # Log Round-1 per-carrier AUC and Top10%/Bot50% lift
        if n_r == 1:
            from src.v5_risk_reshape import build_risk_features
            c_list = resh_n["carrier_list"]
            X_m = build_risk_features(dfm_w, fm, mm, t0_m_w, c_list)
            p_late_m = resh_n["rounds"][0]["clf_late"].predict_proba(X_m)[:, 1]
            p_sev_m = resh_n["rounds"][0]["clf_sev"].predict_proba(X_m)[:, 1]
            z_late_m = (ym > t0_m_w).astype(np.int32)
            z_sev_m = ((ym - t0_m_w) > 24.0).astype(np.int32)
            auc_diag: dict[str, Any] = {
                "overall_auc_late": round(float(roc_auc_score(z_late_m, p_late_m)), 4),
                "overall_auc_sev": round(float(roc_auc_score(z_sev_m, p_sev_m)), 4),
                "overall_ap_sev": round(float(average_precision_score(z_sev_m, p_sev_m)), 4),
                "per_carrier": {},
            }
            for g in c_list:
                mg = lgs_m == g
                if len(np.unique(z_sev_m[mg])) < 2:
                    continue
                t90 = float(np.quantile(p_sev_m[mg], 0.90))
                t50 = float(np.quantile(p_sev_m[mg], 0.50))
                s_top10 = float(np.mean(z_sev_m[mg][p_sev_m[mg] >= t90]))
                s_bot50 = float(np.mean(z_sev_m[mg][p_sev_m[mg] <= t50]))
                auc_diag["per_carrier"][g] = {
                    "auc_late": round(float(roc_auc_score(z_late_m[mg], p_late_m[mg])), 4),
                    "auc_sev": round(float(roc_auc_score(z_sev_m[mg], p_sev_m[mg])), 4),
                    "s_bot50_pct": round(s_bot50 * 100.0, 2),
                    "s_top10_pct": round(s_top10 * 100.0, 2),
                    "lift": round(s_top10 / max(s_bot50, 1e-4), 2),
                    "gamma_r": resh_n["rounds"][0]["carrier_params"][g]["gamma_r"],
                    "gamma_s": resh_n["rounds"][0]["carrier_params"][g]["gamma_s"],
                    "delta": round(resh_n["rounds"][0]["carrier_params"][g]["delta"], 3),
                }
            risk_diags["round1_auc"] = auc_diag

        if r_rn["official"]["A"] < best_0c_A:
            best_0c_A = r_rn["official"]["A"]
            best_0c_name = f"v5_0c_risk{n_r}r"
            win_reshaper = resh_n
            win_risk_cfg = rcfg_n

    for r in all_results:
        if r["name"] == best_0c_name:
            r["decision"] = "keep"

    # =========================================================================
    # 5. Causal Replay Guardrails (B_ec_to_main <09-12 & B_early_to_clean <09-03)
    # =========================================================================
    print("\n=== 5. CAUSAL REPLAY GUARDRAILS ===")
    guardrails: list[dict[str, Any]] = []

    # 5a) B_ec_to_main: cutoff = 2026-09-12 00:00:00
    cutoff_0912 = np.datetime64("2026-09-12T00:00:00")
    m_e_vis = me["sign_time"].to_numpy() < cutoff_0912
    m_c_vis = mc["sign_time"].to_numpy() < cutoff_0912
    fe_vis, me_vis = _filter_frames(fe, m_e_vis), me.filter(pl.Series(m_e_vis))
    fc_vis, mc_vis = _filter_frames(fc, m_c_vis), mc.filter(pl.Series(m_c_vis))

    # Reference V4_ref_v10_emp on B_ec_to_main (fit on visible early+clean or visible clean)
    fec_vis = {f: pl.concat([fe_vis[f], fc_vis[f]]) for f in FAMILIES}
    mec_vis = pl.concat([me_vis, mc_vis])
    b_v4_ec = fit_carrier_shrinkage_blend_weights(fec_vis, None, mec_vis["pay_time"], gammas=(0.05,0.2,0.5,1.5,5.0), min_carrier_samples=500)
    df_ec_v4 = apply_carrier_blend_weights(fec_vis, b_v4_ec)
    df_m_v4ec = apply_carrier_blend_weights(fm, b_v4_ec)
    cal_v4_ec = fit_calibrator(df_ec_v4, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
    tm_v4_ec = apply_calibrator(df_m_v4ec, cal_v4_ec)
    r_ec_v4 = _score_and_diag("v4_ref_B_ec_to_main", "val_main", df_m_v4ec, mm, tm_v4_ec, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_ec_v4["decision"] = "baseline"
    guardrails.append(r_ec_v4)
    all_results.append(r_ec_v4)

    # Winning V5-0 on B_ec_to_main
    b_v5_ec = fit_multi_window_carrier_blend_weights(
        [fe_vis, fc_vis], [me_vis["pay_time"], mc_vis["pay_time"]],
        window_weights=tuple(win_spec["window_weights"]),
        gammas=(0.05, 0.2, 0.5, 1.5, 5.0),
        min_carrier_samples=500,
        max_family_weights=win_spec.get("max_family_weights") or None,
    )
    df_e_v5ec = apply_carrier_blend_weights(fe_vis, b_v5_ec)
    df_c_v5ec = apply_carrier_blend_weights(fc_vis, b_v5_ec)
    df_ec_v5 = apply_carrier_blend_weights(fec_vis, b_v5_ec)
    df_m_v5ec = apply_carrier_blend_weights(fm, b_v5_ec)
    cal_v5_ec = fit_v5_calibrator(df_ec_v5, mec_vis, mm, metric_cfg, cal_cfg, win_dec_cfg)
    t0_ec_v5 = apply_v5_calibrator(df_ec_v5, mec_vis, cal_v5_ec)
    t0_m_v5ec = apply_v5_calibrator(df_m_v5ec, mm, cal_v5_ec)
    w_ec = (
        compute_dow_importance_weights(mec_vis["pay_time"], mm["pay_time"], tuple(base_dec_cfg.get("dow_weight_clip", (0.5, 2.0))))
        if win_switches["use_dow_reweight"] else np.ones(df_ec_v5.height, dtype=np.float64)
    )
    resh_v5_ec, _ = fit_dual_boundary_risk_reshaper(
        df_fit=df_ec_v5, frames_fit=fec_vis, meta_fit=mec_vis, t0_fit=t0_ec_v5,
        targets=cal_v5_ec["targets"], v5_risk_cfg=win_risk_cfg, fit_weights=w_ec,
    )
    tm_v5_ec = apply_dual_boundary_risk_reshaper(df_m_v5ec, fm, mm, t0_m_v5ec, resh_v5_ec)
    r_ec_v5 = _score_and_diag("v5_0_win_B_ec_to_main", "val_main", df_m_v5ec, mm, tm_v5_ec, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_ec_v5["decision"] = "keep"
    guardrails.append(r_ec_v5)
    all_results.append(r_ec_v5)
    print(f"  [B_ec_to_main] V4_ref={r_ec_v4['official']['A']:.4f} vs V5_0_win={r_ec_v5['official']['A']:.4f} (dA={r_ec_v5['official']['A']-r_ec_v4['official']['A']:+.4f})")

    # 5b) B_early_to_clean: cutoff = 2026-09-03 00:00:00
    cutoff_0903 = np.datetime64("2026-09-03T00:00:00")
    m_e03 = me["sign_time"].to_numpy() < cutoff_0903
    fe03, me03 = _filter_frames(fe, m_e03), me.filter(pl.Series(m_e03))

    b_v4_e2c = fit_carrier_shrinkage_blend_weights(fe03, None, me03["pay_time"], gammas=(0.05,0.2,0.5,1.5,5.0), min_carrier_samples=500)
    df_e_v4e2c = apply_carrier_blend_weights(fe03, b_v4_e2c)
    df_c_v4e2c = apply_carrier_blend_weights(fc, b_v4_e2c)
    cal_v4_e2c = fit_calibrator(df_e_v4e2c, c_counts_c, metric_cfg, cal_cfg, method="v10_emp")
    tc_v4_e2c = apply_calibrator(df_c_v4e2c, cal_v4_e2c)
    r_e2c_v4 = _score_and_diag("v4_ref_B_early_to_clean", "val_clean", df_c_v4e2c, mc, tc_v4_e2c, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_e2c_v4["decision"] = "baseline"
    guardrails.append(r_e2c_v4)
    all_results.append(r_e2c_v4)

    b_v5_e2c = fit_multi_window_carrier_blend_weights(
        [fe03], [me03["pay_time"]], gammas=(0.05,0.2,0.5,1.5,5.0),
        min_carrier_samples=500, max_family_weights=win_spec.get("max_family_weights") or None,
    )
    df_e_v5e2c = apply_carrier_blend_weights(fe03, b_v5_e2c)
    df_c_v5e2c = apply_carrier_blend_weights(fc, b_v5_e2c)
    cal_v5_e2c = fit_v5_calibrator(df_e_v5e2c, me03, mc, metric_cfg, cal_cfg, win_dec_cfg)
    t0_e_v5e2c = apply_v5_calibrator(df_e_v5e2c, me03, cal_v5_e2c)
    t0_c_v5e2c = apply_v5_calibrator(df_c_v5e2c, mc, cal_v5_e2c)
    w_e03 = (
        compute_dow_importance_weights(me03["pay_time"], mc["pay_time"], tuple(base_dec_cfg.get("dow_weight_clip", (0.5, 2.0))))
        if win_switches["use_dow_reweight"] else np.ones(df_e_v5e2c.height, dtype=np.float64)
    )
    resh_v5_e2c, _ = fit_dual_boundary_risk_reshaper(
        df_fit=df_e_v5e2c, frames_fit=fe03, meta_fit=me03, t0_fit=t0_e_v5e2c,
        targets=cal_v5_e2c["targets"], v5_risk_cfg=win_risk_cfg, fit_weights=w_e03,
    )
    tc_v5_e2c = apply_dual_boundary_risk_reshaper(df_c_v5e2c, fc, mc, t0_c_v5e2c, resh_v5_e2c)
    r_e2c_v5 = _score_and_diag("v5_0_win_B_early_to_clean", "val_clean", df_c_v5e2c, mc, tc_v5_e2c, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_e2c_v5["decision"] = "keep"
    guardrails.append(r_e2c_v5)
    all_results.append(r_e2c_v5)
    print(f"  [B_early_to_clean] V4_ref={r_e2c_v4['official']['A']:.4f} vs V5_0_win={r_e2c_v5['official']['A']:.4f} (dA={r_e2c_v5['official']['A']-r_e2c_v4['official']['A']:+.4f})")

    # =========================================================================
    # 6. Save Summary, Clean Tmp Preds, Append experiments_log.csv
    # =========================================================================
    elapsed_tot = round(time.time() - t_start, 2)
    summary = {
        "created_utc": ts_utc,
        "elapsed_sec": elapsed_tot,
        "hardware": hw_tag,
        "v5_0a_winner": best_blend_name,
        "v5_0a_spec": {k: v for k, v in win_spec.items() if k != "per_carrier_weights"} | {"per_carrier_q97": {g: cw["pred_q97"] for g, cw in win_spec["per_carrier_weights"].items()}},
        "v5_0b_winner": win_0b_name,
        "v5_0b_switches": win_switches,
        "v5_0c_winner": best_0c_name,
        "risk_diagnostics": risk_diags,
        "results": all_results,
    }
    (dev_dir / "v5_s0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Clean tmp_preds directory
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Append to root experiments_log.csv cleanly
    log_csv = art_root / "experiments_log.csv"
    log_rows = []
    for r in all_results:
        off = r["official"]
        log_rows.append({
            "timestamp_utc": ts_utc,
            "version": r["name"],
            "split": r["split"],
            "hardware": hw_tag,
            "feature_set": "v4_oof_zero_retrain_s0",
            "elapsed_sec": elapsed_tot,
            "ME": off["ME"],
            "pen_ontime": off["pen_ontime"],
            "pen_severe": off["pen_severe"],
            "B": off["B"],
            "A": off["A"],
            "worst_carrier": r["worst_carrier"],
            "worst_r_g": r["worst_r_g"],
            "worst_s_g": r["worst_s_g"],
            "decision": r["decision"],
            "notes": f"pb97={r['pb97']:.6f};oracle_me={r['oracle_me']:.4f}",
        })
    added = _append_log_rows_dedup(log_csv, log_rows)
    print(f"\n[STAGE V5-0 DONE] elapsed={elapsed_tot}s | appended={added} rows to {log_csv}")


if __name__ == "__main__":
    main()
