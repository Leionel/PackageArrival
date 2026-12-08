"""Stage V5-0 clean verification of V5-0c Dual-Boundary Risk Reshaping on V4-2a + v10_emp & V4-2d."""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_s0_ablation import (  # noqa: E402
    META_COLS,
    _append_log_rows_dedup,
    _filter_frames,
    _load_oof_split,
    _pinball,
    _score_and_diag,
)
from src.calibrate import apply_calibrator, compute_carrier_targets_v9, fit_calibrator  # noqa: E402
from src.sync_checkpoint import load_config, probe_hardware  # noqa: E402
from src.v4_blend import FAMILIES, apply_carrier_blend_weights, fit_carrier_shrinkage_blend_weights  # noqa: E402
from src.v4_decision import (  # noqa: E402
    apply_iso_density_bucket_calibrator,
    compute_5fam_divergence,
    fit_iso_density_bucket_calibrator,
)
from src.v4_tail_dist import fit_carrier_gpd_params  # noqa: E402
from src.v5_risk_reshape import (  # noqa: E402
    apply_dual_boundary_risk_reshaper,
    build_risk_features,
    fit_dual_boundary_risk_reshaper,
)


def _compute_auc_diag(
    df_tg: pl.DataFrame,
    frames_tg: dict[str, pl.DataFrame],
    meta_tg: pl.DataFrame,
    t0_tg: np.ndarray,
    y_tg: np.ndarray,
    reshaper: dict[str, Any],
) -> dict[str, Any]:
    c_list = reshaper["carrier_list"]
    X_tg = build_risk_features(df_tg, frames_tg, meta_tg, t0_tg, c_list)
    p_late = reshaper["rounds"][0]["clf_late"].predict_proba(X_tg)[:, 1]
    p_sev = reshaper["rounds"][0]["clf_sev"].predict_proba(X_tg)[:, 1]
    z_late = (y_tg > t0_tg).astype(np.int32)
    z_sev = ((y_tg - t0_tg) > 24.0).astype(np.int32)
    out: dict[str, Any] = {
        "overall_auc_late": round(float(roc_auc_score(z_late, p_late)), 4),
        "overall_auc_sev": round(float(roc_auc_score(z_sev, p_sev)), 4),
        "overall_ap_sev": round(float(average_precision_score(z_sev, p_sev)), 4),
        "per_carrier": {},
    }
    lgs = df_tg["lgs_company_nm"].to_numpy()
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        zl, zs = z_late[mg], z_sev[mg]
        pl_g, ps_g = p_late[mg], p_sev[mg]
        auc_l = float(roc_auc_score(zl, pl_g)) if len(np.unique(zl)) > 1 else float("nan")
        auc_s = float(roc_auc_score(zs, ps_g)) if len(np.unique(zs)) > 1 else float("nan")
        q90_s, q50_s = np.quantile(ps_g, 0.90), np.quantile(ps_g, 0.50)
        top10_s = float(np.mean(zs[ps_g >= q90_s])) if np.any(ps_g >= q90_s) else 0.0
        bot50_s = float(np.mean(zs[ps_g <= q50_s])) if np.any(ps_g <= q50_s) else 0.0
        out["per_carrier"][str(g)] = {
            "n": int(mg.sum()),
            "base_late": round(float(np.mean(zl)), 5),
            "base_sev": round(float(np.mean(zs)), 5),
            "auc_late": round(auc_l, 4),
            "auc_sev": round(auc_s, 4),
            "top10_sev": round(top10_s, 5),
            "bot50_sev": round(bot50_s, 5),
            "lift_top10_vs_bot50": round(top10_s / max(bot50_s, 1e-6), 2),
        }
    return out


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
    tmp_dir = dev_dir / "tmp_preds_clean"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    scorer = ROOT / "tools/score.py"

    tr_meta = pl.read_parquet(art_root / "train_core.parquet", columns=META_COLS)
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

    hw = probe_hardware()
    hw_tag = f"CPU-{hw['cpu_count']}c-{hw['ram_total_gb']}G"
    ts_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    all_results: list[dict[str, Any]] = []
    log_only_results: list[dict[str, Any]] = []

    # =========================================================================
    # 1. A_dev (val_clean -> val_main): Clean V4-2a + v10_emp + V5-0c (+ V4-2d)
    # =========================================================================
    print("\n=== 1. CLEAN V5-0c ON A_dev (val_clean -> val_main) ===")
    blend_v4 = fit_carrier_shrinkage_blend_weights(
        fc, None, mc["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500,
    )
    dfe_v4 = apply_carrier_blend_weights(fe, blend_v4)
    dfc_v4 = apply_carrier_blend_weights(fc, blend_v4)
    dfm_v4 = apply_carrier_blend_weights(fm, blend_v4)
    cal_v4 = fit_calibrator(dfc_v4, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
    t0_e_v4 = apply_calibrator(dfe_v4, cal_v4)
    t0_c_v4 = apply_calibrator(dfc_v4, cal_v4)
    t0_m_v4 = apply_calibrator(dfm_v4, cal_v4)

    res_v4_v10 = _score_and_diag("v5_s0_ref_v4_v10_emp", "val_main", dfm_v4, mm, t0_m_v4, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
    res_v4_v10["raw_pb90"] = round(_pinball(ym, dfm_v4["pred_q90"].to_numpy(), 0.90), 6)
    res_v4_v10["raw_pb97"] = round(_pinball(ym, dfm_v4["pred_q97"].to_numpy(), 0.97), 6)
    res_v4_v10["decision"] = "baseline"
    all_results.append(res_v4_v10)
    print(f"  [V4_ref_v10_emp] A={res_v4_v10['official']['A']:.4f} ME={res_v4_v10['official']['ME']:.4f} sev={res_v4_v10['official']['pen_severe']:.4f} PB97={res_v4_v10['pb97']:.4f} OR_ME={res_v4_v10['oracle_me']:.4f}")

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
    tm_v4_locked = apply_iso_density_bucket_calibrator(dfm_v4, t0_m_v4, std_m, ch_m, bcal_v4)
    res_v4_locked = _score_and_diag("v5_s0_ref_v4_locked", "val_main", dfm_v4, mm, tm_v4_locked, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
    res_v4_locked["decision"] = "baseline"
    all_results.append(res_v4_locked)
    print(f"  [V4_ref_locked ] A={res_v4_locked['official']['A']:.4f} ME={res_v4_locked['official']['ME']:.4f} sev={res_v4_locked['official']['pen_severe']:.4f} PB97={res_v4_locked['pb97']:.4f} OR_ME={res_v4_locked['oracle_me']:.4f}")

    auc_diag_1r: dict[str, Any] = {}
    for n_r in (1, 2):
        rcfg_n = {**v5_cfg["risk_reshape"], "n_rounds": n_r}
        resh_n, tc_rn = fit_dual_boundary_risk_reshaper(
            df_fit=dfc_v4, frames_fit=fc, meta_fit=mc, t0_fit=t0_c_v4, targets=targets_v9_cm,
            v5_risk_cfg=rcfg_n,
            aux_hist={"df": dfe_v4, "frames": fe, "meta": me, "t0": t0_e_v4},
        )
        tm_rn = apply_dual_boundary_risk_reshaper(dfm_v4, fm, mm, t0_m_v4, resh_n)
        r_rn = _score_and_diag(f"v5_0c_clean_risk{n_r}r", "val_main", dfm_v4, mm, tm_rn, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
        r_rn["n_rounds"] = n_r
        r_rn["round_params"] = [
            {k: v for k, v in rnd["carrier_params"].items()} for rnd in resh_n["rounds"]
        ]
        r_rn["decision"] = "ablation"
        all_results.append(r_rn)
        log_only_results.append(r_rn)
        print(f"  [clean_risk{n_r}r     ] A={r_rn['official']['A']:.4f} ME={r_rn['official']['ME']:.4f} on={r_rn['official']['pen_ontime']:.4f} sev={r_rn['official']['pen_severe']:.4f} PB97={r_rn['pb97']:.4f} OR_ME={r_rn['oracle_me']:.4f} (dA_v10={r_rn['official']['A']-res_v4_v10['official']['A']:+.4f})")

        if n_r == 1:
            auc_diag_1r = _compute_auc_diag(dfm_v4, fm, mm, t0_m_v4, ym, resh_n)
            print(f"    -> AUC_late={auc_diag_1r['overall_auc_late']}, AUC_sev={auc_diag_1r['overall_auc_sev']}, AP_sev={auc_diag_1r['overall_ap_sev']}")

        # Chain with V4-2d (B=4 SLSQP emp eta=0.05)
        bcal_rn = fit_iso_density_bucket_calibrator(
            dfc_v4, tc_rn, std_c, ch_c, gpd_v4, targets_v9_cm,
            n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
            penalty_weight=500.0, min_carrier_samples=10000,
            df_target_cov=dfm_v4, t0_target=tm_rn, std_5fam_target=std_m, target_ch=ch_m,
        )
        tm_rn_2d = apply_iso_density_bucket_calibrator(dfm_v4, tm_rn, std_m, ch_m, bcal_rn)
        r_rn_2d = _score_and_diag(f"v5_0c_clean_risk{n_r}r_v4_2d", "val_main", dfm_v4, mm, tm_rn_2d, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
        r_rn_2d["n_rounds"] = n_r
        r_rn_2d["decision"] = "ablation"
        all_results.append(r_rn_2d)
        log_only_results.append(r_rn_2d)
        print(f"  [clean_risk{n_r}r+v42d] A={r_rn_2d['official']['A']:.4f} ME={r_rn_2d['official']['ME']:.4f} on={r_rn_2d['official']['pen_ontime']:.4f} sev={r_rn_2d['official']['pen_severe']:.4f} PB97={r_rn_2d['pb97']:.4f} OR_ME={r_rn_2d['oracle_me']:.4f} (dA_locked={r_rn_2d['official']['A']-res_v4_locked['official']['A']:+.4f})")

    # =========================================================================
    # 2. Causal Replay Guardrails: B_ec_to_main (<09-12) & B_early_to_clean (<09-03)
    # =========================================================================
    print("\n=== 2. CAUSAL REPLAY GUARDRAILS FOR CLEAN V5-0c ===")
    guardrails: list[dict[str, Any]] = []

    # 2a) B_ec_to_main: cutoff = 2026-09-12 00:00:00
    cutoff_0912 = np.datetime64("2026-09-12T00:00:00")
    m_e_vis = me["sign_time"].to_numpy() < cutoff_0912
    m_c_vis = mc["sign_time"].to_numpy() < cutoff_0912
    fe_vis, me_vis = _filter_frames(fe, m_e_vis), me.filter(pl.Series(m_e_vis))
    fc_vis, mc_vis = _filter_frames(fc, m_c_vis), mc.filter(pl.Series(m_c_vis))
    fec_vis = {f: pl.concat([fe_vis[f], fc_vis[f]]) for f in FAMILIES}
    mec_vis = pl.concat([me_vis, mc_vis])
    lgs_ec_vis = fec_vis["xgb"]["lgs_company_nm"].to_numpy()
    c_counts_ec_vis = {str(g): int((lgs_ec_vis == g).sum()) for g in np.unique(lgs_ec_vis)}
    targets_ec_m = compute_carrier_targets_v9(c_counts_ec_vis, c_counts_m, metric_cfg, cal_cfg)

    b_v4_ec = fit_carrier_shrinkage_blend_weights(fec_vis, None, mec_vis["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500)
    df_ec_v4 = apply_carrier_blend_weights(fec_vis, b_v4_ec)
    df_m_v4ec = apply_carrier_blend_weights(fm, b_v4_ec)
    cal_v4_ec = fit_calibrator(df_ec_v4, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
    t0_ec_v4 = apply_calibrator(df_ec_v4, cal_v4_ec)
    t0_m_v4ec = apply_calibrator(df_m_v4ec, cal_v4_ec)

    r_ec_v4 = _score_and_diag("v4_ref_B_ec_to_main", "val_main", df_m_v4ec, mm, t0_m_v4ec, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_ec_v4["decision"] = "baseline"
    guardrails.append(r_ec_v4)
    all_results.append(r_ec_v4)

    gpd_ec = fit_carrier_gpd_params(df_ec_v4, xi_min=0.0, xi_max=0.45)
    std_ec = compute_5fam_divergence(fec_vis)
    ch_ec = mec_vis["shpp_chnl"].to_numpy()
    bcal_ec_v4 = fit_iso_density_bucket_calibrator(
        df_ec_v4, t0_ec_v4, std_ec, ch_ec, gpd_ec, targets_ec_m,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
        penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=df_m_v4ec, t0_target=t0_m_v4ec, std_5fam_target=std_m, target_ch=ch_m,
    )
    tm_ec_v4_locked = apply_iso_density_bucket_calibrator(df_m_v4ec, t0_m_v4ec, std_m, ch_m, bcal_ec_v4)
    r_ec_v4_locked = _score_and_diag("v4_locked_B_ec_to_main", "val_main", df_m_v4ec, mm, tm_ec_v4_locked, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_ec_v4_locked["decision"] = "baseline"
    guardrails.append(r_ec_v4_locked)
    all_results.append(r_ec_v4_locked)
    log_only_results.append(r_ec_v4_locked)

    for n_r in (1, 2):
        resh_ec, tec_rn = fit_dual_boundary_risk_reshaper(
            df_fit=df_ec_v4, frames_fit=fec_vis, meta_fit=mec_vis, t0_fit=t0_ec_v4,
            targets=targets_ec_m, v5_risk_cfg={**v5_cfg["risk_reshape"], "n_rounds": n_r},
        )
        tm_ec_rn = apply_dual_boundary_risk_reshaper(df_m_v4ec, fm, mm, t0_m_v4ec, resh_ec)
        r_ec_rn = _score_and_diag(f"v5_0c_clean_risk{n_r}r_B_ec_to_main", "val_main", df_m_v4ec, mm, tm_ec_rn, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r_ec_rn["decision"] = "ablation"
        guardrails.append(r_ec_rn)
        all_results.append(r_ec_rn)
        log_only_results.append(r_ec_rn)

        bcal_ec_rn = fit_iso_density_bucket_calibrator(
            df_ec_v4, tec_rn, std_ec, ch_ec, gpd_ec, targets_ec_m,
            n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
            penalty_weight=500.0, min_carrier_samples=10000,
            df_target_cov=df_m_v4ec, t0_target=tm_ec_rn, std_5fam_target=std_m, target_ch=ch_m,
        )
        tm_ec_rn_2d = apply_iso_density_bucket_calibrator(df_m_v4ec, tm_ec_rn, std_m, ch_m, bcal_ec_rn)
        r_ec_rn_2d = _score_and_diag(f"v5_0c_clean_risk{n_r}r_v4_2d_B_ec_to_main", "val_main", df_m_v4ec, mm, tm_ec_rn_2d, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r_ec_rn_2d["decision"] = "ablation"
        guardrails.append(r_ec_rn_2d)
        all_results.append(r_ec_rn_2d)
        log_only_results.append(r_ec_rn_2d)

        print(
            f"  [B_ec_to_main r={n_r}] V4_v10={r_ec_v4['official']['A']:.4f} -> V5_0c={r_ec_rn['official']['A']:.4f} ({r_ec_rn['official']['A']-r_ec_v4['official']['A']:+.4f}) | "
            f"V4_locked={r_ec_v4_locked['official']['A']:.4f} -> V5_0c+2d={r_ec_rn_2d['official']['A']:.4f} ({r_ec_rn_2d['official']['A']-r_ec_v4_locked['official']['A']:+.4f})"
        )

    # 2b) B_early_to_clean: cutoff = 2026-09-03 00:00:00
    cutoff_0903 = np.datetime64("2026-09-03T00:00:00")
    m_e03 = me["sign_time"].to_numpy() < cutoff_0903
    fe03, me03 = _filter_frames(fe, m_e03), me.filter(pl.Series(m_e03))
    lgs_e03 = fe03["xgb"]["lgs_company_nm"].to_numpy()
    c_counts_e03 = {str(g): int((lgs_e03 == g).sum()) for g in np.unique(lgs_e03)}
    targets_e2c = compute_carrier_targets_v9(c_counts_e03, c_counts_c, metric_cfg, cal_cfg)

    b_v4_e2c = fit_carrier_shrinkage_blend_weights(fe03, None, me03["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500)
    df_e_v4e2c = apply_carrier_blend_weights(fe03, b_v4_e2c)
    df_c_v4e2c = apply_carrier_blend_weights(fc, b_v4_e2c)
    cal_v4_e2c = fit_calibrator(df_e_v4e2c, c_counts_c, metric_cfg, cal_cfg, method="v10_emp")
    t0_e_v4e2c = apply_calibrator(df_e_v4e2c, cal_v4_e2c)
    t0_c_v4e2c = apply_calibrator(df_c_v4e2c, cal_v4_e2c)

    r_e2c_v4 = _score_and_diag("v4_ref_B_early_to_clean", "val_clean", df_c_v4e2c, mc, t0_c_v4e2c, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_e2c_v4["decision"] = "baseline"
    guardrails.append(r_e2c_v4)
    all_results.append(r_e2c_v4)

    gpd_e03 = fit_carrier_gpd_params(df_e_v4e2c, xi_min=0.0, xi_max=0.45)
    std_e03 = compute_5fam_divergence(fe03)
    ch_e03 = me03["shpp_chnl"].to_numpy()
    bcal_e2c_v4 = fit_iso_density_bucket_calibrator(
        df_e_v4e2c, t0_e_v4e2c, std_e03, ch_e03, gpd_e03, targets_e2c,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
        penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=df_c_v4e2c, t0_target=t0_c_v4e2c, std_5fam_target=std_c, target_ch=ch_c,
    )
    tc_e2c_v4_locked = apply_iso_density_bucket_calibrator(df_c_v4e2c, t0_c_v4e2c, std_c, ch_c, bcal_e2c_v4)
    r_e2c_v4_locked = _score_and_diag("v4_locked_B_early_to_clean", "val_clean", df_c_v4e2c, mc, tc_e2c_v4_locked, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_e2c_v4_locked["decision"] = "baseline"
    guardrails.append(r_e2c_v4_locked)
    all_results.append(r_e2c_v4_locked)
    log_only_results.append(r_e2c_v4_locked)

    for n_r in (1, 2):
        resh_e2c, te_rn = fit_dual_boundary_risk_reshaper(
            df_fit=df_e_v4e2c, frames_fit=fe03, meta_fit=me03, t0_fit=t0_e_v4e2c,
            targets=targets_e2c, v5_risk_cfg={**v5_cfg["risk_reshape"], "n_rounds": n_r},
        )
        tc_e2c_rn = apply_dual_boundary_risk_reshaper(df_c_v4e2c, fc, mc, t0_c_v4e2c, resh_e2c)
        r_e2c_rn = _score_and_diag(f"v5_0c_clean_risk{n_r}r_B_early_to_clean", "val_clean", df_c_v4e2c, mc, tc_e2c_rn, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r_e2c_rn["decision"] = "ablation"
        guardrails.append(r_e2c_rn)
        all_results.append(r_e2c_rn)
        log_only_results.append(r_e2c_rn)

        bcal_e2c_rn = fit_iso_density_bucket_calibrator(
            df_e_v4e2c, te_rn, std_e03, ch_e03, gpd_e03, targets_e2c,
            n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
            penalty_weight=500.0, min_carrier_samples=10000,
            df_target_cov=df_c_v4e2c, t0_target=tc_e2c_rn, std_5fam_target=std_c, target_ch=ch_c,
        )
        tc_e2c_rn_2d = apply_iso_density_bucket_calibrator(df_c_v4e2c, tc_e2c_rn, std_c, ch_c, bcal_e2c_rn)
        r_e2c_rn_2d = _score_and_diag(f"v5_0c_clean_risk{n_r}r_v4_2d_B_early_to_clean", "val_clean", df_c_v4e2c, mc, tc_e2c_rn_2d, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r_e2c_rn_2d["decision"] = "ablation"
        guardrails.append(r_e2c_rn_2d)
        all_results.append(r_e2c_rn_2d)
        log_only_results.append(r_e2c_rn_2d)

        print(
            f"  [B_e2c r={n_r}] V4_v10={r_e2c_v4['official']['A']:.4f} -> V5_0c={r_e2c_rn['official']['A']:.4f} ({r_e2c_rn['official']['A']-r_e2c_v4['official']['A']:+.4f}) | "
            f"V4_locked={r_e2c_v4_locked['official']['A']:.4f} -> V5_0c+2d={r_e2c_rn_2d['official']['A']:.4f} ({r_e2c_rn_2d['official']['A']-r_e2c_v4_locked['official']['A']:+.4f})"
        )

    elapsed_tot = round(time.time() - t_start, 2)
    out = {
        "created_utc": ts_utc,
        "elapsed_sec": elapsed_tot,
        "hardware": hw_tag,
        "auc_diag_1r": auc_diag_1r,
        "results": all_results,
    }
    (dev_dir / "v5_s0_clean_verify.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    log_csv = art_root / "experiments_log.csv"
    log_rows = []
    for r in log_only_results:
        off = r["official"]
        log_rows.append({
            "timestamp_utc": ts_utc,
            "version": r["name"],
            "split": r["split"],
            "hardware": hw_tag,
            "feature_set": "v4_oof_zero_retrain_s0_clean",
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
    print(f"\n[CLEAN VERIFY DONE] elapsed={elapsed_tot}s | appended={added} rows to {log_csv}")


if __name__ == "__main__":
    main()
