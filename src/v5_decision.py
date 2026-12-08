"""Stage V5-0b: DOW 重要性加权 + 双模态 v11_emp + 硬经验约束不对称安全底线校准器。

严格遵守红线 3（零特征穿越）与红线 1/7：
  - 仅使用已知的确定性日历分布 (pay_dow) 与拟合窗历史真值；
  - 彻底摒弃存在右尾低估的软松弛盲砍，所有服务商强制满足硬经验 (r_star, s_star)；
  - 支持单变量独立开关（use_dow_reweight / use_pre_issue_term / use_bt_split / use_asymmetric_tiers）。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from src.calibrate import (
    _compute_tail_base_v10,
    _fit_v8_all_carriers,
    compute_carrier_targets_v9,
)
from src.v4_decision import _weighted_dual_shift


def _extract_dow_array(pay_times: np.ndarray | pl.Series | pd.Series | list[Any]) -> np.ndarray:
    if isinstance(pay_times, pl.Series):
        return pay_times.dt.weekday().to_numpy().astype(np.int32) % 7
    if isinstance(pay_times, pd.Series):
        return pd.to_datetime(pay_times).dt.weekday.to_numpy().astype(np.int32)
    arr = np.asarray(pay_times)
    return pd.DatetimeIndex(arr).weekday.to_numpy().astype(np.int32)


def compute_dow_importance_weights(
    fit_pay_times: np.ndarray | pl.Series | pd.Series,
    target_pay_times: np.ndarray | pl.Series | pd.Series,
    clip_bounds: tuple[float, float] = (0.5, 2.0),
) -> np.ndarray:
    """Compute zero-leakage day-of-week importance weights P_target(dow) / P_fit(dow)."""
    dow_fit = _extract_dow_array(fit_pay_times)
    dow_tgt = _extract_dow_array(target_pay_times)
    if len(dow_fit) == 0:
        return np.empty(0, dtype=np.float64)
    if len(dow_tgt) == 0:
        return np.ones(len(dow_fit), dtype=np.float64)

    c_fit = np.bincount(dow_fit, minlength=7).astype(np.float64) + 1.0
    c_tgt = np.bincount(dow_tgt, minlength=7).astype(np.float64) + 1.0
    p_fit = c_fit / float(np.sum(c_fit))
    p_tgt = c_tgt / float(np.sum(c_tgt))

    lo, hi = float(clip_bounds[0]), float(clip_bounds[1])
    ratios = np.clip(p_tgt / np.maximum(p_fit, 1e-9), lo, hi)
    w = ratios[dow_fit]
    mean_w = float(np.mean(w))
    return (w / mean_w) if mean_w > 1e-12 else np.ones(len(dow_fit), dtype=np.float64)


def weighted_dual_shift(
    y: np.ndarray,
    base: np.ndarray,
    floor: np.ndarray,
    weights: np.ndarray | None,
    r_star: float,
    s_star: float,
    severe_hours: float = 24.0,
) -> tuple[float, float, float]:
    """Exact minimal scalar shift ensuring weighted r_g >= r_star and weighted s_g <= s_star."""
    if weights is None:
        w = np.ones(len(y), dtype=np.float64)
        uniform = True
    else:
        w = np.asarray(weights, dtype=np.float64)
        uniform = bool(np.allclose(w, w[0]))
    return _weighted_dual_shift(
        y=np.asarray(y, dtype=np.float64),
        base=np.asarray(base, dtype=np.float64),
        floor=np.asarray(floor, dtype=np.float64),
        weights=w,
        r_star=float(r_star),
        s_star=float(s_star),
        severe_hours=float(severe_hours),
        uniform_weights=uniform,
    )


def compute_asymmetric_carrier_targets(
    carrier_val_counts: dict[str, int],
    carrier_test_counts: dict[str, int],
    metric_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    v5_dec_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute 4-tier asymmetric safety targets (small / high_drift / mid / mega) with binomial floors."""
    base_targets = compute_carrier_targets_v9(
        carrier_val_counts=carrier_val_counts,
        carrier_test_counts=carrier_test_counts,
        metric_cfg=metric_cfg,
        cal_cfg=cal_cfg,
    )
    tiers = (v5_dec_cfg or {}).get("asymmetric_tiers", {}) or {}
    small_w_thr = float(tiers.get("small_weight_threshold", 0.05))
    mega_w_thr = float(tiers.get("mega_weight_threshold", 0.25))
    high_drift = set(str(x) for x in tiers.get("high_drift_carriers", ["LSP_0007"]))

    small_cfg = tiers.get("small_tier", {"r_star_min": 0.925, "s_star_max": 0.017})
    hd_cfg = tiers.get("high_drift_tier", {"r_star_min": 0.915, "s_star_max": 0.021})
    mid_cfg = tiers.get("mid_tier", {"r_star_min": 0.912, "s_star_max": 0.023})
    mega_cfg = tiers.get("mega_tier", {"r_star_min": 0.910, "s_star_max": 0.024})

    ontime_base = float(metric_cfg["ontime_target"])
    severe_base = float(metric_cfg["severe_limit"])
    r_max = float(cal_cfg["max_target_ontime"])
    s_min = float(cal_cfg["min_target_severe"])

    out: dict[str, dict[str, float]] = {}
    for g, info in base_targets.items():
        w_g = float(info["w_g"])
        z_g = float(info["z_g"])
        se_r = float(info["se_r"])
        se_s = float(info["se_s"])

        if w_g < small_w_thr:
            tier_name = "small_tier"
            t_cfg = small_cfg
        elif g in high_drift:
            tier_name = "high_drift_tier"
            t_cfg = hd_cfg
        elif w_g >= mega_w_thr:
            tier_name = "mega_tier"
            t_cfg = mega_cfg
        else:
            tier_name = "mid_tier"
            t_cfg = mid_cfg

        r_floor_tier = float(t_cfg.get("r_star_min", ontime_base))
        s_ceil_tier = float(t_cfg.get("s_star_max", severe_base))

        r_star = min(r_max, max(r_floor_tier, ontime_base + z_g * se_r))
        s_star = max(s_min, min(s_ceil_tier, severe_base - z_g * se_s))

        updated = dict(info)
        updated["tier"] = tier_name
        updated["r_star"] = round(r_star, 6)
        updated["s_star"] = round(s_star, 6)
        out[g] = updated
    return out


def _eval_v11_base(
    mu: np.ndarray,
    q90: np.ndarray,
    q95: np.ndarray | None,
    q97: np.ndarray,
    q98: np.ndarray | None,
    pre: np.ndarray,
    a: float,
    b: float,
    c: float,
    d: float,
    alpha_tail: float,
    e_pre: float,
    cap97: float,
    cap98: float | None,
) -> np.ndarray:
    base = _compute_tail_base_v10(
        mu=mu, q90=q90, q95=q95, q97=q97, q98=q98,
        a=a, b=b, c=c, d=d, alpha_tail=alpha_tail,
        cap97=cap97, cap98=cap98,
    )
    if abs(e_pre) > 1e-9:
        stuck = np.where(pre > 2.0, np.log1p(np.maximum(pre, 0.0)), 0.0)
        base = base + float(e_pre) * stuck
    return base


def _weighted_mean(vals: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(vals * weights) / max(float(np.sum(weights)), 1e-12))


def _weighted_rate_le(y: np.ndarray, T: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum((y <= T).astype(np.float64) * weights) / max(float(np.sum(weights)), 1e-12))


def _weighted_rate_sev(y: np.ndarray, T: np.ndarray, weights: np.ndarray, severe_hours: float) -> float:
    return float(np.sum(((y - T) > severe_hours).astype(np.float64) * weights) / max(float(np.sum(weights)), 1e-12))


def fit_v5_calibrator(
    df_fit: pl.DataFrame,
    meta_fit: pl.DataFrame | None,
    target_meta_or_counts: pl.DataFrame | dict[str, int],
    metric_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    v5_dec_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit V5 decision calibrator (DOW reweighting + v11_emp pre-issue term + bt split + hard targets)."""
    dec_cfg = v5_dec_cfg or {}
    severe_hours = float(metric_cfg["severe_hours"])
    min_rem = float(cal_cfg["min_rem_hours"])
    max_pred_hours = float(cal_cfg.get("max_pred_hours", 2160.0))

    use_dow = bool(dec_cfg.get("use_dow_reweight", True))
    dow_clip = tuple(float(x) for x in dec_cfg.get("dow_weight_clip", (0.5, 2.0)))
    use_pre_term = bool(dec_cfg.get("use_pre_issue_term", True))
    use_bt_split = bool(dec_cfg.get("use_bt_split", True))
    min_bt_samples = int(dec_cfg.get("min_bt_samples", 15000))
    use_asym = bool(dec_cfg.get("use_asymmetric_tiers", True))

    lgs_fit = df_fit["lgs_company_nm"].to_numpy()
    val_counts = {str(g): int((lgs_fit == g).sum()) for g in np.unique(lgs_fit)}

    if isinstance(target_meta_or_counts, dict):
        test_counts = {str(k): int(v) for k, v in target_meta_or_counts.items()}
        tgt_pay_times = None
    else:
        tgt_lgs = target_meta_or_counts["lgs_company_nm_str"].to_numpy() if "lgs_company_nm_str" in target_meta_or_counts.columns else target_meta_or_counts["lgs_company_nm"].to_numpy()
        test_counts = {str(g): int((tgt_lgs == g).sum()) for g in np.unique(tgt_lgs)}
        tgt_pay_times = target_meta_or_counts["pay_time"] if "pay_time" in target_meta_or_counts.columns else None

    if use_asym:
        targets = compute_asymmetric_carrier_targets(
            carrier_val_counts=val_counts,
            carrier_test_counts=test_counts,
            metric_cfg=metric_cfg,
            cal_cfg=cal_cfg,
            v5_dec_cfg=dec_cfg,
        )
    else:
        targets = compute_carrier_targets_v9(
            carrier_val_counts=val_counts,
            carrier_test_counts=test_counts,
            metric_cfg=metric_cfg,
            cal_cfg=cal_cfg,
        )

    if use_dow and meta_fit is not None and ("pay_time" in meta_fit.columns) and (tgt_pay_times is not None):
        w_all = compute_dow_importance_weights(meta_fit["pay_time"], tgt_pay_times, clip_bounds=(dow_clip[0], dow_clip[1]))
    else:
        w_all = np.ones(df_fit.height, dtype=np.float64)

    y_arr = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    mu_arr = df_fit["pred_mean"].to_numpy().astype(np.float64)
    q90_arr = df_fit["pred_q90"].to_numpy().astype(np.float64)
    q95_arr = df_fit["pred_q95"].to_numpy().astype(np.float64) if "pred_q95" in df_fit.columns else None
    q97_arr = df_fit["pred_q97"].to_numpy().astype(np.float64)
    q98_arr = df_fit["pred_q98"].to_numpy().astype(np.float64) if "pred_q98" in df_fit.columns else None
    pre_arr = df_fit["pre_issue_hours"].to_numpy().astype(np.float64)

    has_bt = use_bt_split and (meta_fit is not None) and ("business_tp" in meta_fit.columns)
    bt_arr = meta_fit["business_tp"].to_numpy().astype(np.int32) if has_bt else None

    # Base V9 priors per carrier (uses existing V9 fitter as anchor)
    v9_params = _fit_v8_all_carriers(
        lgs_fit, y_arr, mu_arr, q90_arr, q97_arr, q98_arr, pre_arr, targets,
        severe_hours, min_rem, use_cap=True, mode_name="v9_lagrange",
    )

    has_q95 = q95_arr is not None
    cap97 = float(np.quantile(np.maximum(q97_arr - q90_arr, 0.0), 0.99))
    cap98 = float(np.quantile(np.maximum(q98_arr - q97_arr, 0.0), 0.99)) if q98_arr is not None else None

    alpha_grid = (0.70, 0.85, 1.0)
    d_grid = (-0.25, 0.0, 0.25, 0.50) if has_q95 else (0.0,)
    e_grid = (0.0, 1.5, 3.0, 5.0) if use_pre_term else (0.0,)

    carriers_out: dict[str, dict[str, Any]] = {}
    for g, t in targets.items():
        mk = lgs_fit == g
        if not np.any(mk):
            continue
        v9_fb = v9_params[g]
        yg, mug, q90g, q97g, preg, wg = y_arr[mk], mu_arr[mk], q90_arr[mk], q97_arr[mk], pre_arr[mk], w_all[mk]
        q95g = q95_arr[mk] if has_q95 else None
        q98g = q98_arr[mk] if q98_arr is not None else None
        floor = np.maximum(preg + min_rem, 0.5)
        r_star, s_star = float(t["r_star"]), float(t["s_star"])
        n_eff = max(int(t["n_eff"]), 1)

        if v9_fb["mode"] != "v9_lagrange":
            # Re-solve weighted shift on fallback q90 base so DOW weights & asymmetric targets are strictly respected
            delta_fb, dr_fb, ds_fb = weighted_dual_shift(yg, q90g, floor, wg, r_star, s_star, severe_hours)
            T_fb = np.clip(np.maximum(floor, q90g + delta_fb), floor, max_pred_hours - 1e-4)
            carriers_out[g] = {
                "mode": v9_fb["mode"],
                "delta": float(delta_fb),
                "fit_T_mean": round(_weighted_mean(T_fb, wg), 4),
                "fit_r_g": round(_weighted_rate_le(yg, T_fb, wg), 5),
                "fit_s_g": round(_weighted_rate_sev(yg, T_fb, wg, severe_hours), 5),
                "target": t,
            }
            continue

        ag0 = float(v9_fb["a"])
        bg0 = float(v9_fb["b"])
        cg0 = float(v9_fb.get("c", 0.0))

        # Baseline V9 weighted score under current targets & weights
        S_v9 = _eval_v11_base(mug, q90g, q95g, q97g, q98g, preg, ag0, bg0, cg0, 0.0, 1.0, 0.0, cap97, cap98)
        delta_v9, _, _ = weighted_dual_shift(yg, S_v9, floor, wg, r_star, s_star, severe_hours)
        T_v9 = np.clip(np.maximum(floor, S_v9 + delta_v9), floor, max_pred_hours - 1e-4)
        m_v9_w = _weighted_mean(T_v9, wg)

        l2_w = 0.03 * max(1.0, 15000.0 / float(n_eff))
        best_reg_obj = float("inf")
        best_choice = (ag0, bg0, cg0, 0.0, 1.0, 0.0)
        best_metrics = (m_v9_w, delta_v9, T_v9, S_v9)

        for alpha_try in alpha_grid:
            for d_try in d_grid:
                a_cands = (ag0,) if abs(alpha_try - 1.0) < 1e-6 and abs(d_try) < 1e-6 else tuple(
                    sorted({ag0, float(np.clip(ag0 - 0.15, 0.0, 1.5)), float(np.clip(ag0 + 0.15, 0.0, 1.5))})
                )
                for a_try in a_cands:
                    for e_try in e_grid:
                        Sg = _eval_v11_base(
                            mug, q90g, q95g, q97g, q98g, preg,
                            a_try, bg0, cg0, d_try, alpha_try, e_try, cap97, cap98,
                        )
                        delta, _, _ = weighted_dual_shift(yg, Sg, floor, wg, r_star, s_star, severe_hours)
                        Tg = np.clip(np.maximum(floor, Sg + delta), floor, max_pred_hours - 1e-4)
                        m_val = _weighted_mean(Tg, wg)
                        reg = l2_w * (d_try ** 2 + (1.0 - alpha_try) ** 2 + 0.25 * (a_try - ag0) ** 2 + (e_try / 5.0) ** 2)
                        if m_val + reg < best_reg_obj:
                            best_reg_obj = m_val + reg
                            best_choice = (a_try, bg0, cg0, d_try, alpha_try, e_try)
                            best_metrics = (m_val, delta, Tg, Sg)

        m_v11, delta, T_v11, S_v11 = best_metrics
        a_sel, b_sel, c_sel, d_sel, alpha_sel, e_sel = best_choice
        is_nontrivial = (abs(alpha_sel - 1.0) > 1e-6) or (abs(d_sel) > 1e-6) or (abs(e_sel) > 1e-6)
        if not (is_nontrivial and (m_v11 < m_v9_w - 0.15)):
            a_sel, b_sel, c_sel, d_sel, alpha_sel, e_sel = ag0, bg0, cg0, 0.0, 1.0, 0.0
            delta, T_v11, S_v11, m_v11 = delta_v9, T_v9, S_v9, m_v9_w
            base_mode = "v9_lagrange_w"
        else:
            base_mode = "v11_emp"

        # Optional dual-modality (lgs x business_tp) residual envelope + relative bt shift
        bt_params: dict[str, Any] = {}
        if has_bt and bt_arr is not None:
            bt_g = bt_arr[mk]
            uniq_bt = [int(x) for x in np.unique(bt_g) if int((bt_g == x).sum()) >= min_bt_samples]
            if len(uniq_bt) >= 2:
                # For each major business_tp inside carrier g, search small shrinkage residual adjustment to (a, e) and bt offset
                S_bt = S_v11.copy()
                bt_cand_params: dict[str, dict[str, float]] = {}
                for bt_val in uniq_bt:
                    mb = bt_g == bt_val
                    n_bt = int(mb.sum())
                    # Compute per-bt optimal local (a_bt, e_bt) & delta_bt relative to carrier S_v11
                    yb, mub, q90b, q97b, preb, wb = yg[mb], mug[mb], q90g[mb], q97g[mb], preg[mb], wg[mb]
                    q95b = q95g[mb] if q95g is not None else None
                    q98b = q98g[mb] if q98g is not None else None
                    flb = floor[mb]

                    # Local weighted shift needed at (r_star, s_star) to capture bt-specific tail thickness difference
                    best_bt_obj = float("inf")
                    best_bt_tuple = (a_sel, e_sel, 0.0)
                    best_Sb = S_v11[mb]
                    reg_bt_w = 0.04 * max(1.0, 20000.0 / float(n_bt))
                    for da_bt in (-0.25, -0.10, 0.0, 0.10, 0.25):
                        a_b = float(np.clip(a_sel + da_bt, 0.0, 1.5))
                        for e_b in ((0.0, e_sel, 3.0) if use_pre_term else (e_sel,)):
                            Sb_raw = _eval_v11_base(
                                mub, q90b, q95b, q97b, q98b, preb,
                                a_b, b_sel, c_sel, d_sel, alpha_sel, e_b, cap97, cap98,
                            )
                            d_loc, _, _ = weighted_dual_shift(yb, Sb_raw, flb, wb, r_star, s_star, severe_hours)
                            Tb_loc = np.clip(np.maximum(flb, Sb_raw + d_loc), flb, max_pred_hours - 1e-4)
                            obj_b = _weighted_mean(Tb_loc, wb) + reg_bt_w * ((a_b - a_sel) ** 2 + ((e_b - e_sel) / 5.0) ** 2)
                            if obj_b < best_bt_obj:
                                best_bt_obj = obj_b
                                best_bt_tuple = (a_b, e_b, float(d_loc - delta))
                                best_Sb = Sb_raw

                    a_b, e_b, rel_off = best_bt_tuple
                    # Shrink relative bt offset toward 0 to avoid overfit
                    shrink_off = float(n_bt) / (float(n_bt) + 20000.0) * rel_off
                    S_bt[mb] = best_Sb + shrink_off
                    bt_cand_params[str(bt_val)] = {
                        "n": n_bt,
                        "a": float(a_b),
                        "e_pre": float(e_b),
                        "bt_offset": round(float(shrink_off), 4),
                    }

                delta_bt, _, _ = weighted_dual_shift(yg, S_bt, floor, wg, r_star, s_star, severe_hours)
                T_bt = np.clip(np.maximum(floor, S_bt + delta_bt), floor, max_pred_hours - 1e-4)
                m_bt = _weighted_mean(T_bt, wg)
                if m_bt < m_v11 - 0.15:
                    m_v11 = m_bt
                    delta = delta_bt
                    T_v11 = T_bt
                    bt_params = bt_cand_params
                    base_mode = "v11_emp_bt"

        carriers_out[g] = {
            "mode": base_mode,
            "a": float(a_sel),
            "b": float(b_sel),
            "c": float(c_sel),
            "d": float(d_sel),
            "alpha_tail": float(alpha_sel),
            "e_pre": float(e_sel),
            "cap97": float(cap97),
            "cap98": cap98,
            "bt_params": bt_params,
            "delta": float(delta),
            "fit_T_mean": round(float(m_v11), 4),
            "fit_r_g": round(_weighted_rate_le(yg, T_v11, wg), 5),
            "fit_s_g": round(_weighted_rate_sev(yg, T_v11, wg, severe_hours), 5),
            "target": t,
        }

    return {
        "method": "v5_decision",
        "severe_hours": severe_hours,
        "min_rem_hours": min_rem,
        "max_pred_hours": max_pred_hours,
        "use_dow_reweight": use_dow,
        "use_pre_issue_term": use_pre_term,
        "use_bt_split": use_bt_split,
        "use_asymmetric_tiers": use_asym,
        "fit_weight_range": [round(float(w_all.min()), 4), round(float(w_all.max()), 4)],
        "targets": targets,
        "carriers": carriers_out,
    }


def apply_v5_calibrator(
    df_pred: pl.DataFrame,
    meta_pred: pl.DataFrame | None,
    calibrator: dict[str, Any],
) -> np.ndarray:
    """Apply frozen V5 calibrator with exact floor and physical cap."""
    severe_hours = float(calibrator.get("severe_hours", 24.0))
    min_rem = float(calibrator.get("min_rem_hours", 1.0))
    max_h = float(calibrator.get("max_pred_hours", 2160.0))

    lgs = df_pred["lgs_company_nm"].to_numpy()
    mu = df_pred["pred_mean"].to_numpy().astype(np.float64)
    q90 = df_pred["pred_q90"].to_numpy().astype(np.float64)
    q95 = df_pred["pred_q95"].to_numpy().astype(np.float64) if "pred_q95" in df_pred.columns else None
    q97 = df_pred["pred_q97"].to_numpy().astype(np.float64)
    q98 = df_pred["pred_q98"].to_numpy().astype(np.float64) if "pred_q98" in df_pred.columns else None
    pre = df_pred["pre_issue_hours"].to_numpy().astype(np.float64)
    floor = np.maximum(pre + min_rem, 0.5)

    has_bt = (meta_pred is not None) and ("business_tp" in meta_pred.columns)
    bt_arr = meta_pred["business_tp"].to_numpy().astype(np.int32) if has_bt else None

    out = np.empty(len(mu), dtype=np.float64)
    carriers_cfg = calibrator["carriers"]
    for g in np.unique(lgs):
        mk = lgs == g
        p = carriers_cfg.get(str(g))
        if p is None:
            out[mk] = np.clip(np.maximum(floor[mk], q97[mk]), floor[mk], max_h - 1e-4)
            continue
        mode = p.get("mode", "v6_shift")
        if mode in ("v6_shift", "v7_envelope", "v8_tail") and "a" not in p:
            out[mk] = np.clip(np.maximum(floor[mk], q90[mk] + float(p["delta"])), floor[mk], max_h - 1e-4)
            continue

        a_g = float(p["a"])
        b_g = float(p["b"])
        c_g = float(p.get("c", 0.0))
        d_g = float(p.get("d", 0.0))
        alpha_g = float(p.get("alpha_tail", 1.0))
        e_g = float(p.get("e_pre", 0.0))
        cap97 = float(p["cap97"])
        cap98 = p.get("cap98")
        delta = float(p["delta"])

        q95m = q95[mk] if q95 is not None else None
        q98m = q98[mk] if q98 is not None else None
        Sg = _eval_v11_base(
            mu[mk], q90[mk], q95m, q97[mk], q98m, pre[mk],
            a_g, b_g, c_g, d_g, alpha_g, e_g, cap97, cap98,
        )

        bt_params = p.get("bt_params") or {}
        if has_bt and bt_arr is not None and bt_params:
            bt_m = bt_arr[mk]
            for bt_str, bp in bt_params.items():
                mb = bt_m == int(bt_str)
                if not np.any(mb):
                    continue
                q95b = q95m[mb] if q95m is not None else None
                q98b = q98m[mb] if q98m is not None else None
                Sg[mb] = _eval_v11_base(
                    mu[mk][mb], q90[mk][mb], q95b, q97[mk][mb], q98b, pre[mk][mb],
                    float(bp["a"]), b_g, c_g, d_g, alpha_g, float(bp["e_pre"]), cap97, cap98,
                ) + float(bp["bt_offset"])

        out[mk] = np.clip(np.maximum(floor[mk], Sg + delta), floor[mk], max_h - 1e-4)

    _ = severe_hours
    return out
