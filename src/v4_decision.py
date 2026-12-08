"""Stage V4-2c: Three independent calibration decision modules.

Switch 1: NEX-CRC non-exchangeable covariate + recency reweighting with Kish n_eff.
Switch 2: Day-Block empirical variance safety targets replacing IID binomial SE.
Switch 3: Strictly causal WIP aging & linehaul P90 one-way PID tightening.
"""

from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from src.calibrate import (
    _allowed_misses,
    _compute_tail_base,
    _compute_tail_base_v10,
    _fit_v6_group,
    _required_count,
    compute_carrier_targets_v9,
)
from src.v4_tail_dist import eval_pchip_gpd


def _weighted_required_shift(
    threshold: np.ndarray,
    base: np.ndarray,
    floor: np.ndarray,
    weights: np.ndarray,
    target_covered_weight: float,
    uniform_weights: bool = False,
) -> float:
    uncovered = threshold > floor
    w_free = float(np.sum(weights[~uncovered])) if not uniform_weights else float(len(threshold) - int(np.count_nonzero(uncovered)))
    needed_w = target_covered_weight - w_free
    if needed_w <= 1e-12:
        return -math.inf
    res = threshold[uncovered] - base[uncovered]
    n_u = len(res)
    if n_u == 0:
        return -math.inf

    if uniform_weights:
        k = min(n_u - 1, max(0, int(math.ceil(needed_w)) - 1))
        val = float(np.partition(res, k)[k])
        return val + 1e-9

    w_u = weights[uncovered]
    tot_w = float(np.sum(w_u))
    if needed_w >= tot_w:
        return float(np.max(res)) + 1e-9

    lo_arr = res
    lo_w = w_u
    rem = needed_w
    while len(lo_arr) > 4096:
        n_cur = len(lo_arr)
        frac = min(max(rem / max(tot_w, 1e-12), 0.0), 1.0)
        k = min(n_cur - 1, max(0, int(frac * (n_cur - 1))))
        piv = float(np.partition(lo_arr, k)[k])
        lt = lo_arr < piv
        w_lt = float(np.sum(lo_w[lt]))
        if rem <= w_lt:
            lo_arr = lo_arr[lt]
            lo_w = lo_w[lt]
            tot_w = w_lt
        else:
            le = lo_arr <= piv
            w_le = float(np.sum(lo_w[le]))
            if rem <= w_le:
                return piv + 1e-9
            gt = ~le
            if not np.any(gt):
                return piv + 1e-9
            lo_arr = lo_arr[gt]
            lo_w = lo_w[gt]
            rem -= w_le
            tot_w = float(np.sum(lo_w))

    order = np.argsort(lo_arr, kind="mergesort")
    res_s = lo_arr[order]
    cum_w = np.cumsum(lo_w[order])
    idx = int(np.searchsorted(cum_w, rem, side="left"))
    idx = min(idx, len(res_s) - 1)
    return float(res_s[idx]) + 1e-9


def _weighted_dual_shift(
    y: np.ndarray,
    base: np.ndarray,
    floor: np.ndarray,
    weights: np.ndarray,
    r_star: float,
    s_star: float,
    severe_hours: float,
    uniform_weights: bool = False,
) -> tuple[float, float, float]:
    w_tot = float(len(y)) if uniform_weights else float(np.sum(weights))
    severe = y - severe_hours
    d_r = _weighted_required_shift(y, base, floor, weights, r_star * w_tot, uniform_weights=uniform_weights)
    d_s = _weighted_required_shift(severe, base, floor, weights, (1.0 - s_star) * w_tot, uniform_weights=uniform_weights)
    delta = max(d_r, d_s)
    if not math.isfinite(delta):
        delta = float(np.min(floor - base))
    return delta, d_r, d_s


def compute_nex_crc_weights(
    df_cal_meta: pl.DataFrame,
    df_target_meta: pl.DataFrame,
    rho: float = 0.95,
    cov_cols: tuple[str, ...] = ("shpp_chnl",),
    smooth_alpha: float = 5.0,
    clip_bounds: tuple[float, float] = (0.35, 3.5),
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Compute per-sample NEX-CRC weights (normalized to mean=1 per carrier) and Kish n_eff."""
    lgs_cal = df_cal_meta["lgs_company_nm"].to_numpy()
    lgs_tg = df_target_meta["lgs_company_nm"].to_numpy()
    pay_cal = df_cal_meta["pay_time"].to_numpy().astype("datetime64[s]").astype(np.int64)

    cal_keys = list(zip(*(df_cal_meta[c].to_list() for c in cov_cols)))
    tg_keys = list(zip(*(df_target_meta[c].to_list() for c in cov_cols)))

    weights = np.ones(len(lgs_cal), dtype=np.float64)
    summary: dict[str, dict[str, float]] = {}
    lo_clip, hi_clip = float(clip_bounds[0]), float(clip_bounds[1])

    for g in sorted(set(lgs_cal.tolist())):
        mg_cal = lgs_cal == g
        mg_tg = lgs_tg == g
        idx_cal = np.flatnonzero(mg_cal)
        idx_tg = np.flatnonzero(mg_tg)
        n_cal = len(idx_cal)
        n_tg = len(idx_tg)

        # Recency factor rho^age_days relative to max pay_time in carrier's cal window
        t_ref = int(np.max(pay_cal[idx_cal]))
        age_days = np.maximum(0.0, (t_ref - pay_cal[idx_cal]).astype(np.float64) / 86400.0)
        w_rec = np.power(float(rho), age_days)

        if n_tg > 0 and cov_cols:
            cnt_cal: dict[tuple[Any, ...], int] = {}
            for i in idx_cal:
                k = cal_keys[i]
                cnt_cal[k] = cnt_cal.get(k, 0) + 1
            cnt_tg: dict[tuple[Any, ...], int] = {}
            for i in idx_tg:
                k = tg_keys[i]
                cnt_tg[k] = cnt_tg.get(k, 0) + 1
            vocab_size = max(1, len(set(cnt_cal.keys()) | set(cnt_tg.keys())))
            denom_cal = float(n_cal) + smooth_alpha * float(vocab_size)
            denom_tg = float(n_tg) + smooth_alpha * float(vocab_size)

            ratio = np.empty(n_cal, dtype=np.float64)
            for pos, i in enumerate(idx_cal):
                k = cal_keys[i]
                p_tg = (float(cnt_tg.get(k, 0)) + smooth_alpha) / denom_tg
                p_cal = (float(cnt_cal.get(k, 0)) + smooth_alpha) / denom_cal
                ratio[pos] = p_tg / max(p_cal, 1e-12)
            ratio = np.clip(ratio, lo_clip, hi_clip)
        else:
            ratio = np.ones(n_cal, dtype=np.float64)

        w_g = w_rec * ratio
        w_mean = float(np.mean(w_g))
        if w_mean > 1e-12:
            w_g = w_g / w_mean
        else:
            w_g = np.ones(n_cal, dtype=np.float64)
        weights[idx_cal] = w_g

        sum_w = float(np.sum(w_g))
        sum_w2 = float(np.sum(w_g * w_g))
        n_eff_kish = (sum_w * sum_w) / max(sum_w2, 1e-12)
        summary[str(g)] = {
            "n_cal": int(n_cal),
            "n_target": int(n_tg),
            "n_eff_kish": round(n_eff_kish, 2),
            "kish_ratio": round(n_eff_kish / max(float(n_cal), 1.0), 4),
            "w_min": round(float(np.min(w_g)), 4),
            "w_max": round(float(np.max(w_g)), 4),
        }
    return weights, summary


def compute_day_block_targets(
    df_fit: pl.DataFrame,
    t0_fit: np.ndarray,
    pay_times: np.ndarray | pl.Series,
    carrier_test_counts: dict[str, int],
    metric_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    k_r: float = 1.5,
    k_s: float = 1.5,
    r_bounds: tuple[float, float] = (0.908, 0.945),
    s_bounds: tuple[float, float] = (0.012, 0.026),
    severe_hours: float = 24.0,
) -> dict[str, dict[str, float]]:
    """Replace IID binomial SE with payment-day empirical std across pay_date blocks."""
    lgs_arr = df_fit["lgs_company_nm"].to_numpy()
    y_arr = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    t0_arr = np.asarray(t0_fit, dtype=np.float64)
    pt = pay_times.to_numpy() if isinstance(pay_times, pl.Series) else np.asarray(pay_times)
    days_arr = pt.astype("datetime64[D]")

    val_counts = {str(g): int((lgs_arr == g).sum()) for g in set(lgs_arr.tolist())}
    base_targets = compute_carrier_targets_v9(
        carrier_val_counts=val_counts,
        carrier_test_counts=carrier_test_counts,
        metric_cfg=metric_cfg,
        cal_cfg=cal_cfg,
        kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
        mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
    )

    ontime_base = float(metric_cfg["ontime_target"])
    severe_base = float(metric_cfg["severe_limit"])
    r_min, r_max = float(r_bounds[0]), float(r_bounds[1])
    s_min, s_max = float(s_bounds[0]), float(s_bounds[1])

    out: dict[str, dict[str, float]] = {}
    for g, bt in base_targets.items():
        mg = lgs_arr == g
        if not np.any(mg):
            out[g] = dict(bt)
            continue
        yg = y_arr[mg]
        tg = t0_arr[mg]
        dg = days_arr[mg]
        on_ind = (yg <= tg).astype(np.float64)
        sv_ind = ((yg - tg) > severe_hours).astype(np.float64)

        day_vals = np.unique(dg)
        w_days = []
        r_days = []
        s_days = []
        for dv in day_vals:
            md = dg == dv
            nd = int(md.sum())
            if nd > 0:
                w_days.append(float(nd))
                r_days.append(float(np.mean(on_ind[md])))
                s_days.append(float(np.mean(sv_ind[md])))

        w_d = np.asarray(w_days, dtype=np.float64)
        r_d = np.asarray(r_days, dtype=np.float64)
        s_d = np.asarray(s_days, dtype=np.float64)
        sum_w = float(np.sum(w_d))
        sum_w2 = float(np.sum(w_d * w_d))
        d_eff = (sum_w * sum_w) / max(sum_w2, 1e-12)

        if d_eff >= 2.0:
            r_bar = float(np.sum(w_d * r_d) / sum_w)
            s_bar = float(np.sum(w_d * s_d) / sum_w)
            bessel = d_eff / max(d_eff - 1.0, 1.0)
            sig_r = math.sqrt(max(0.0, float(np.sum(w_d * (r_d - r_bar) ** 2) / sum_w) * bessel))
            sig_s = math.sqrt(max(0.0, float(np.sum(w_d * (s_d - s_bar) ** 2) / sum_w) * bessel))
            se_day_r = sig_r / math.sqrt(d_eff)
            se_day_s = sig_s / math.sqrt(d_eff)
        else:
            sig_r = math.sqrt(ontime_base * (1.0 - ontime_base))
            sig_s = math.sqrt(severe_base * (1.0 - severe_base))
            se_day_r = float(bt["se_r"])
            se_day_s = float(bt["se_s"])

        r_star = float(np.clip(ontime_base + float(k_r) * se_day_r, r_min, r_max))
        s_star = float(np.clip(severe_base - float(k_s) * se_day_s, s_min, s_max))

        entry = dict(bt)
        entry.update({
            "d_eff": round(d_eff, 3),
            "sigma_day_r": round(sig_r, 6),
            "sigma_day_s": round(sig_s, 6),
            "se_day_r": round(se_day_r, 6),
            "se_day_s": round(se_day_s, 6),
            "r_star": round(r_star, 6),
            "s_star": round(s_star, 6),
        })
        out[g] = entry
    return out


def compute_wip_aging_pid_signals(
    df_train_core: pl.DataFrame,
    df_stage_events: pl.DataFrame | None,
    cutoff_dt: datetime | str,
) -> dict[str, dict[str, float]]:
    """Strictly causal (< cutoff_dt) WIP aging rate delta and completed linehaul P90 shift."""
    t_c = cutoff_dt if isinstance(cutoff_dt, datetime) else datetime.fromisoformat(str(cutoff_dt))
    t_prev_eval = t_c - timedelta(days=7)

    # Filter strictly orders paid before t_c; NEVER read sign_time >= t_c as signed!
    tr_c = df_train_core.filter(pl.col("pay_time") < t_c)
    cur_lo, cur_hi = t_c - timedelta(days=10), t_c - timedelta(days=5)
    prev_lo, prev_hi = t_c - timedelta(days=17), t_c - timedelta(days=12)

    df_cur = tr_c.filter((pl.col("pay_time") >= cur_lo) & (pl.col("pay_time") < cur_hi))
    df_prev = tr_c.filter((pl.col("pay_time") >= prev_lo) & (pl.col("pay_time") < prev_hi))

    cur_stats = {
        str(r["lgs_company_nm_str"]): (int(r["n"]), float(r["wip_rate"]))
        for r in df_cur.group_by("lgs_company_nm_str")
        .agg([
            pl.len().alias("n"),
            (pl.col("sign_time").is_null() | (pl.col("sign_time") >= t_c)).mean().alias("wip_rate"),
        ])
        .iter_rows(named=True)
    }
    prev_stats = {
        str(r["lgs_company_nm_str"]): (int(r["n"]), float(r["wip_rate"]))
        for r in df_prev.group_by("lgs_company_nm_str")
        .agg([
            pl.len().alias("n"),
            (pl.col("sign_time").is_null() | (pl.col("sign_time") >= t_prev_eval)).mean().alias("wip_rate"),
        ])
        .iter_rows(named=True)
    }

    lh_cur_map: dict[str, tuple[int, float]] = {}
    lh_prev_map: dict[str, tuple[int, float]] = {}
    if df_stage_events is not None:
        pkg_lgs = tr_c.select(["pkg_no", "lgs_company_nm_str"])
        ev = (
            df_stage_events.filter(
                pl.col("l_linehaul_h_known_at").is_not_null()
                & (pl.col("l_linehaul_h_known_at") < t_c)
                & pl.col("l_linehaul_h").is_not_null()
                & pl.col("l_linehaul_h").is_finite()
                & (pl.col("l_linehaul_h") >= 0.0)
            )
            .join(pkg_lgs, on="pkg_no", how="inner")
        )
        lh_lo_cur = t_c - timedelta(days=4)
        lh_lo_prev = t_c - timedelta(days=11)
        ev_cur = ev.filter(pl.col("l_linehaul_h_known_at") >= lh_lo_cur)
        ev_prev = ev.filter((pl.col("l_linehaul_h_known_at") >= lh_lo_prev) & (pl.col("l_linehaul_h_known_at") < lh_lo_cur))
        lh_cur_map = {
            str(r["lgs_company_nm_str"]): (int(r["n"]), float(r["p90"]))
            for r in ev_cur.group_by("lgs_company_nm_str")
            .agg([pl.len().alias("n"), pl.col("l_linehaul_h").quantile(0.90).alias("p90")])
            .iter_rows(named=True)
        }
        lh_prev_map = {
            str(r["lgs_company_nm_str"]): (int(r["n"]), float(r["p90"]))
            for r in ev_prev.group_by("lgs_company_nm_str")
            .agg([pl.len().alias("n"), pl.col("l_linehaul_h").quantile(0.90).alias("p90")])
            .iter_rows(named=True)
        }

    carriers = sorted(set(cur_stats.keys()) | set(prev_stats.keys()))
    signals: dict[str, dict[str, float]] = {}
    for g in carriers:
        nc, wc = cur_stats.get(g, (0, 0.0))
        np_cnt, wp = prev_stats.get(g, (0, 0.0))
        delta_wip = (wc - wp) if (nc >= 50 and np_cnt >= 50) else 0.0

        nlc, lhc = lh_cur_map.get(g, (0, 0.0))
        nlp, lhp = lh_prev_map.get(g, (0, 0.0))
        delta_lh = (lhc - lhp) if (nlc >= 50 and nlp >= 50) else 0.0
        rel_lh = (delta_lh / max(lhp, 24.0)) if (nlc >= 50 and nlp >= 50) else 0.0

        signals[g] = {
            "n_wip_cur": nc,
            "n_wip_prev": np_cnt,
            "wip_cur": round(wc, 5),
            "wip_prev": round(wp, 5),
            "delta_wip_aging": round(delta_wip, 5),
            "n_lh_cur": nlc,
            "n_lh_prev": nlp,
            "lh_p90_cur": round(lhc, 4),
            "lh_p90_prev": round(lhp, 4),
            "delta_lh_p90": round(delta_lh, 4),
            "rel_lh_p90": round(rel_lh, 5),
        }
    return signals


def apply_wip_pid_tightening(
    targets: dict[str, dict[str, float]],
    signals: dict[str, dict[str, float]],
    cal_cfg: dict[str, Any],
    k_wip: float = 0.25,
    k_lh: float = 0.03,
) -> dict[str, dict[str, float]]:
    """Conservative one-way tightening ONLY when deterioration signal > 0 (never relaxes)."""
    r_max = float(cal_cfg.get("max_target_ontime", 0.945))
    s_min = float(cal_cfg.get("min_target_severe", 0.012))
    out: dict[str, dict[str, float]] = {}
    for g, t in targets.items():
        entry = dict(t)
        sig = signals.get(g, {})
        aging_pos = max(0.0, float(sig.get("delta_wip_aging", 0.0)))
        lh_pos = max(0.0, float(sig.get("rel_lh_p90", 0.0)))
        det = float(k_wip) * aging_pos + float(k_lh) * lh_pos
        s_tight = min(0.008, det)
        r_tight = min(0.015, 1.5 * det)
        entry["s_star"] = round(max(s_min, float(t["s_star"]) - s_tight), 6)
        entry["r_star"] = round(min(r_max, float(t["r_star"]) + r_tight), 6)
        entry["pid_deterioration"] = round(det, 6)
        entry["pid_s_tightened"] = round(s_tight, 6)
        entry["pid_r_tightened"] = round(r_tight, 6)
        out[g] = entry
    return out


def fit_v10_emp_calibrator_with_controls(
    df_oof: pl.DataFrame,
    carrier_test_counts: dict[str, int],
    metric_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    sample_weights: np.ndarray | None = None,
    kish_summary: dict[str, dict[str, float]] | None = None,
    targets_override: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Fit v10_emp calibrator supporting sample weights (NEX-CRC) and custom targets (Day-Block / PID)."""
    severe_hours = float(metric_cfg["severe_hours"])
    min_rem = float(cal_cfg["min_rem_hours"])
    lgs_arr = df_oof["lgs_company_nm"].to_numpy()
    y_arr = df_oof["y_total_hours"].to_numpy().astype(np.float64)
    pre_arr = df_oof["pre_issue_hours"].to_numpy().astype(np.float64)
    mu_arr = df_oof["pred_mean"].to_numpy().astype(np.float64)
    q90_arr = df_oof["pred_q90"].to_numpy().astype(np.float64)
    q95_arr = df_oof["pred_q95"].to_numpy().astype(np.float64) if "pred_q95" in df_oof.columns else None
    q97_arr = df_oof["pred_q97"].to_numpy().astype(np.float64)
    q98_arr = df_oof["pred_q98"].to_numpy().astype(np.float64) if "pred_q98" in df_oof.columns else None

    uniform_weights = sample_weights is None
    w_all = np.ones(len(y_arr), dtype=np.float64) if uniform_weights else np.asarray(sample_weights, dtype=np.float64)

    if targets_override is not None:
        targets = {k: dict(v) for k, v in targets_override.items()}
    else:
        if kish_summary is not None:
            val_counts = {g: max(1, int(round(info["n_eff_kish"]))) for g, info in kish_summary.items()}
        else:
            val_counts = {str(g): int((lgs_arr == g).sum()) for g in set(lgs_arr.tolist())}
        targets = compute_carrier_targets_v9(
            carrier_val_counts=val_counts,
            carrier_test_counts=carrier_test_counts,
            metric_cfg=metric_cfg,
            cal_cfg=cal_cfg,
            kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
            mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
        )

    has_q95 = q95_arr is not None
    has_q98 = q98_arr is not None
    cap97 = float(np.quantile(np.maximum(q97_arr - q90_arr, 0.0), 0.99))
    cap98 = float(np.quantile(np.maximum(q98_arr - q97_arr, 0.0), 0.99)) if has_q98 else None

    carriers = [g for g in sorted(targets.keys()) if np.any(lgs_arr == g)]
    masks = {g: (lgs_arr == g) for g in carriers}
    w_tot_all = max(float(np.sum(w_all)), 1e-12)

    pre_sliced_g = {}
    for g in carriers:
        mk = masks[g]
        floor_g = np.maximum(pre_arr[mk] + min_rem, 0.5)
        pre_sliced_g[g] = (
            y_arr[mk],
            mu_arr[mk],
            q90_arr[mk],
            q97_arr[mk],
            q98_arr[mk] if has_q98 else None,
            floor_g,
            w_all[mk],
            float(targets[g]["r_star"]),
            float(targets[g]["s_star"]),
        )

    def eval_global_v9(a: float, b: float, c: float) -> float:
        acc = 0.0
        for g in carriers:
            yg, mug, q90g, q97g, q98g, floor_g, wg, r_st, s_st = pre_sliced_g[g]
            Sg = _compute_tail_base(mug, q90g, q97g, q98g, a, b, c, cap97=cap97, cap98=cap98)
            delta, _, _ = _weighted_dual_shift(
                yg, Sg, floor_g, wg, r_st, s_st, severe_hours, uniform_weights=uniform_weights
            )
            acc += float(np.sum(wg * np.maximum(floor_g, Sg + delta)))
        return acc / w_tot_all

    best_g = (1.0, -0.2, 0.0)
    best_val = float("inf")
    for a in (0.0, 0.4, 0.7, 1.0, 1.25):
        for b in (-0.35, -0.20, -0.10, 0.0, 0.15):
            for c in ((0.0, 0.5, 1.0) if has_q98 else (0.0,)):
                val = eval_global_v9(a, b, c)
                if val < best_val:
                    best_val = val
                    best_g = (a, b, c)
    a0, b0, c0 = best_g

    alpha_grid = (0.70, 0.85, 1.0)
    d_grid = (-0.25, 0.0, 0.25, 0.50) if has_q95 else (0.0,)

    carrier_params: dict[str, dict[str, Any]] = {}
    for g in carriers:
        mk = masks[g]
        t = targets[g]
        yg, mug, q90g, q97g, preg, wg = y_arr[mk], mu_arr[mk], q90_arr[mk], q97_arr[mk], pre_arr[mk], w_all[mk]
        q95g = q95_arr[mk] if has_q95 else None
        q98g = q98_arr[mk] if has_q98 else None
        r_star, s_star = float(t["r_star"]), float(t["s_star"])
        floor = np.maximum(preg + min_rem, 0.5)
        n_eff = max(int(t["n_eff"]), 1)
        wg_sum = max(float(np.sum(wg)), 1e-12)

        def w_mean(arr: np.ndarray) -> float:
            return float(np.sum(wg * arr) / wg_sum)

        if n_eff >= 2500:
            reg_strength = 1.5 * max(1.0, 15000.0 / float(n_eff))
            best_obj = float("inf")
            best_abc = (a0, b0, c0)
            for da in (-0.35, -0.15, 0.0, 0.15, 0.35):
                a_try = float(np.clip(a0 + da, 0.0, 1.5))
                for db in (-0.20, -0.10, 0.0, 0.10, 0.20):
                    b_try = float(np.clip(b0 + db, -0.40, 0.35))
                    for dc in ((-0.3, 0.0, 0.3) if has_q98 else (0.0,)):
                        c_try = float(np.clip(c0 + dc, 0.0, 1.5)) if has_q98 else 0.0
                        Sg = _compute_tail_base(mug, q90g, q97g, q98g, a_try, b_try, c_try, cap97=cap97, cap98=cap98)
                        delta_v9, _, _ = _weighted_dual_shift(
                            yg, Sg, floor, wg, r_star, s_star, severe_hours, uniform_weights=uniform_weights
                        )
                        m_val = w_mean(np.maximum(floor, Sg + delta_v9))
                        reg = reg_strength * ((a_try - a0) ** 2 + (b_try - b0) ** 2 + (c_try - c0) ** 2)
                        if m_val + reg < best_obj:
                            best_obj = m_val + reg
                            best_abc = (a_try, b_try, c_try)
            ag, bg, cg = best_abc
        else:
            ag, bg, cg = a0, b0, c0

        Sg_v9 = _compute_tail_base(mug, q90g, q97g, q98g, ag, bg, cg, cap97=cap97, cap98=cap98)
        d_v9, dr_v9, ds_v9 = _weighted_dual_shift(
            yg, Sg_v9, floor, wg, r_star, s_star, severe_hours, uniform_weights=uniform_weights
        )
        T_v9 = np.maximum(floor, Sg_v9 + d_v9)
        m_v9 = w_mean(T_v9)

        d_v6, dr_v6, ds_v6 = _weighted_dual_shift(
            yg, q90g, floor, wg, r_star, s_star, severe_hours, uniform_weights=uniform_weights
        )
        T_v6 = np.maximum(floor, q90g + d_v6)
        m_v6 = w_mean(T_v6)

        if m_v9 > m_v6 + 0.05:
            carrier_params[g] = {
                "mode": "v6_shift",
                "delta": float(d_v6),
                "delta_r_req": float(dr_v6) if math.isfinite(dr_v6) else None,
                "delta_s_req": float(ds_v6) if math.isfinite(ds_v6) else None,
                "fit_T_mean": round(m_v6, 4),
                "target": t,
            }
            continue

        best_reg_obj = float("inf")
        best_choice = (ag, bg, cg, 0.0, 1.0)
        best_metrics = (m_v9, d_v9, dr_v9, ds_v9, T_v9)
        l2_w = 0.03 * max(1.0, 15000.0 / float(n_eff))

        for alpha_try in alpha_grid:
            for d_try in d_grid:
                a_cands = (
                    (ag,)
                    if abs(alpha_try - 1.0) < 1e-6 and abs(d_try) < 1e-6
                    else tuple(sorted({ag, float(np.clip(ag - 0.15, 0.0, 1.5)), float(np.clip(ag + 0.15, 0.0, 1.5))}))
                )
                for a_try in a_cands:
                    Sg10 = _compute_tail_base_v10(
                        mug, q90g, q95g, q97g, q98g, a_try, bg, cg, d_try, alpha_try, cap97=cap97, cap98=cap98
                    )
                    delta10, dr10, ds10 = _weighted_dual_shift(
                        yg, Sg10, floor, wg, r_star, s_star, severe_hours, uniform_weights=uniform_weights
                    )
                    Tg10 = np.maximum(floor, Sg10 + delta10)
                    m_val = w_mean(Tg10)
                    reg = l2_w * (d_try ** 2 + (1.0 - alpha_try) ** 2 + 0.25 * (a_try - ag) ** 2)
                    if m_val + reg < best_reg_obj:
                        best_reg_obj = m_val + reg
                        best_choice = (a_try, bg, cg, d_try, alpha_try)
                        best_metrics = (m_val, delta10, dr10, ds10, Tg10)

        m_v10, d10, dr10, ds10, T_v10 = best_metrics
        a_sel, b_sel, c_sel, d_sel, alpha_sel = best_choice
        is_nontrivial = (abs(alpha_sel - 1.0) > 1e-6) or (abs(d_sel) > 1e-6)
        if is_nontrivial and (m_v10 < m_v9 - 0.15):
            carrier_params[g] = {
                "mode": "v10_emp",
                "a": float(a_sel),
                "b": float(b_sel),
                "c": float(c_sel),
                "d": float(d_sel),
                "alpha_tail": float(alpha_sel),
                "cap97": float(cap97),
                "cap98": cap98,
                "channel_offsets": {},
                "delta": float(d10),
                "delta_r_req": float(dr10) if math.isfinite(dr10) else None,
                "delta_s_req": float(ds10) if math.isfinite(ds10) else None,
                "fit_T_mean": round(m_v10, 4),
                "target": t,
            }
        else:
            carrier_params[g] = {
                "mode": "v9_lagrange",
                "a": float(ag),
                "b": float(bg),
                "c": float(cg),
                "cap97": cap97,
                "cap98": cap98,
                "delta": float(d_v9),
                "delta_r_req": float(dr_v9) if math.isfinite(dr_v9) else None,
                "delta_s_req": float(ds_v9) if math.isfinite(ds_v9) else None,
                "fit_T_mean": round(m_v9, 4),
                "target": t,
            }

    global_p = _fit_v6_group(
        y_arr, q90_arr, pre_arr,
        min(0.94, float(metric_cfg["ontime_target"]) + 0.02),
        max(0.015, float(metric_cfg["severe_limit"]) - 0.01),
        severe_hours, min_rem,
    )
    return {
        "method": "v10_emp_v4_controls",
        "severe_hours": severe_hours,
        "min_rem_hours": min_rem,
        "max_pred_hours": float(cal_cfg.get("max_pred_hours", 2160.0)),
        "carriers": carrier_params,
        "global_fallback": global_p,
    }


# ----------------------------------------------------------------------
# Stage V4-2d: Iso-Density Bucket Allocation (Convex SLSQP / 10-Level Discrete)
# ----------------------------------------------------------------------
ISO_GRID_DELTAS: tuple[float, ...] = (
    -24.0, -18.0, -14.0, -10.0, -6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0, 10.0, 14.0, 18.0, 24.0
)
ISO_DISC_DELTAS: tuple[float, ...] = (
    -12.0, -8.0, -5.0, -2.5, 0.0, 2.5, 5.0, 8.0, 12.0, 18.0
)


def compute_5fam_divergence(
    frames: dict[str, pl.DataFrame],
    families: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Per-package cross-family dispersion across model families (in hours)."""
    if families is None:
        v4_default = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
        families = v4_default if all(f in frames for f in v4_default) else tuple(frames.keys())
    if len(families) <= 1:
        n_rows = next(iter(frames.values())).height
        return np.zeros(n_rows, dtype=np.float64)
    q97_mat = np.column_stack([frames[f]["pred_q97"].to_numpy().astype(np.float64) for f in families])
    mean_mat = np.column_stack([frames[f]["pred_mean"].to_numpy().astype(np.float64) for f in families])
    return 0.5 * np.std(q97_mat, axis=1) + 0.5 * np.std(mean_mat, axis=1)


def _bucket_raw_features(
    df: pl.DataFrame,
    std_5fam: np.ndarray,
    ch_arr: np.ndarray,
    carrier_ch_risk: dict[str, dict[int, float]],
    carrier_mu: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q50 = df["pred_q50"].to_numpy().astype(np.float64)
    q97 = df["pred_q97"].to_numpy().astype(np.float64)
    rel_tail = np.maximum(q97 - q50, 0.0) / np.maximum(q50, 1.0)
    div = np.asarray(std_5fam, dtype=np.float64)

    lgs = df["lgs_company_nm"].to_numpy()
    ch_i = np.asarray(ch_arr, dtype=np.int64)
    ch_risk = np.empty(len(lgs), dtype=np.float64)
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        mu_g = float(carrier_mu.get(str(g), 0.1))
        rmap = carrier_ch_risk.get(str(g), {})
        if not rmap:
            ch_risk[mg] = mu_g
        else:
            u_ch, inv = np.unique(ch_i[mg], return_inverse=True)
            u_vals = np.array([rmap.get(int(c), mu_g) for c in u_ch], dtype=np.float64)
            ch_risk[mg] = u_vals[inv]
    return rel_tail, div, ch_risk


def fit_bucket_spec(
    df_fit: pl.DataFrame,
    t0_fit: np.ndarray,
    std_5fam_fit: np.ndarray,
    fit_ch: np.ndarray,
    n_buckets: int = 4,
    min_carrier_samples: int = 10000,
    ch_smooth_m0: float = 50.0,
    severe_hours: float = 24.0,
) -> dict[str, Any]:
    """Freeze per-carrier risk bucket boundaries strictly from df_fit labels and covariates."""
    y_fit = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    t0_arr = np.asarray(t0_fit, dtype=np.float64)
    lgs = df_fit["lgs_company_nm"].to_numpy()
    ch_i = np.asarray(fit_ch, dtype=np.int64)

    miss_score = (y_fit > t0_arr).astype(np.float64) + 2.0 * ((y_fit - t0_arr) > severe_hours).astype(np.float64)
    carrier_mu: dict[str, float] = {}
    carrier_ch_risk: dict[str, dict[int, float]] = {}
    carriers = sorted(set(lgs.tolist()))
    for g in carriers:
        mg = lgs == g
        mu_g = float(np.mean(miss_score[mg]))
        carrier_mu[str(g)] = mu_g
        rmap: dict[int, float] = {}
        ch_g = ch_i[mg]
        ms_g = miss_score[mg]
        for cid in np.unique(ch_g):
            mc = ch_g == cid
            nc = int(mc.sum())
            rmap[int(cid)] = (float(np.sum(ms_g[mc])) + ch_smooth_m0 * mu_g) / (float(nc) + ch_smooth_m0)
        carrier_ch_risk[str(g)] = rmap

    rel_tail, div, ch_risk = _bucket_raw_features(df_fit, std_5fam_fit, ch_i, carrier_ch_risk, carrier_mu)

    carrier_buckets: dict[str, dict[str, Any]] = {}
    for g in carriers:
        mg = lgs == g
        n_g = int(mg.sum())
        if n_g < min_carrier_samples or n_buckets <= 1:
            carrier_buckets[str(g)] = {
                "n_cal": n_g,
                "n_buckets": 1,
                "means": [0.0, 0.0, 0.0],
                "stds": [1.0, 1.0, 1.0],
                "edges": [],
            }
            continue

        f1, f2, f3 = rel_tail[mg], div[mg], ch_risk[mg]
        means = [float(np.mean(f1)), float(np.mean(f2)), float(np.mean(f3))]
        stds = [
            max(float(np.std(f1)), 1e-6),
            max(float(np.std(f2)), 1e-6),
            max(float(np.std(f3)), 1e-6),
        ]
        z1 = np.clip((f1 - means[0]) / stds[0], -4.0, 4.0)
        z2 = np.clip((f2 - means[1]) / stds[1], -4.0, 4.0)
        z3 = np.clip((f3 - means[2]) / stds[2], -4.0, 4.0)
        score = (z1 + z2 + z3) / 3.0
        q_probs = np.linspace(0.0, 1.0, int(n_buckets) + 1)[1:-1]
        edges = [float(x) for x in np.quantile(score, q_probs)]
        carrier_buckets[str(g)] = {
            "n_cal": n_g,
            "n_buckets": int(n_buckets),
            "means": means,
            "stds": stds,
            "edges": edges,
        }

    return {
        "n_buckets_requested": int(n_buckets),
        "min_carrier_samples": int(min_carrier_samples),
        "ch_smooth_m0": float(ch_smooth_m0),
        "carrier_mu": carrier_mu,
        "carrier_ch_risk": {g: {str(k): v for k, v in mp.items()} for g, mp in carrier_ch_risk.items()},
        "carriers": carrier_buckets,
    }


def assign_buckets(
    df: pl.DataFrame,
    std_5fam: np.ndarray,
    ch_arr: np.ndarray,
    bucket_spec: dict[str, Any],
) -> np.ndarray:
    """Assign each row to its frozen carrier risk bucket 0..B_g-1 (zero label access)."""
    ch_risk_int = {
        g: {int(k): float(v) for k, v in mp.items()}
        for g, mp in bucket_spec["carrier_ch_risk"].items()
    }
    rel_tail, div, ch_risk = _bucket_raw_features(
        df, std_5fam, ch_arr, ch_risk_int, bucket_spec["carrier_mu"]
    )
    lgs = df["lgs_company_nm"].to_numpy()
    out = np.zeros(len(lgs), dtype=np.int32)
    for g, info in bucket_spec["carriers"].items():
        if int(info["n_buckets"]) <= 1 or not info["edges"]:
            continue
        mg = lgs == g
        if not np.any(mg):
            continue
        means = info["means"]
        stds = info["stds"]
        z1 = np.clip((rel_tail[mg] - means[0]) / stds[0], -4.0, 4.0)
        z2 = np.clip((div[mg] - means[1]) / stds[1], -4.0, 4.0)
        z3 = np.clip((ch_risk[mg] - means[2]) / stds[2], -4.0, 4.0)
        score = (z1 + z2 + z3) / 3.0
        out[mg] = np.searchsorted(np.asarray(info["edges"], dtype=np.float64), score, side="right").astype(np.int32)
    return out


def precompute_bucket_eval_grid(
    df_eval: pl.DataFrame,
    t0_eval: np.ndarray,
    gpd_params: dict[str, Any],
    grid_deltas: tuple[float, ...] = ISO_GRID_DELTAS,
    severe_hours: float = 24.0,
    min_rem_hours: float = 1.0,
    max_pred_hours: float = 2160.0,
) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute per-package (r_prob, s_prob, exp_mae) on delta grid (strictly label-free)."""
    pre = df_eval["pre_issue_hours"].to_numpy().astype(np.float64)
    floor = np.maximum(pre + float(min_rem_hours), 0.5)
    t0_arr = np.asarray(t0_eval, dtype=np.float64)
    cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for d in sorted(set(float(x) for x in grid_deltas)):
        t_d = np.clip(t0_arr + d, floor, float(max_pred_hours) - 1e-4)
        surv_r, exp_mae = eval_pchip_gpd(df_eval, t_d, gpd_params)
        surv_s, _ = eval_pchip_gpd(df_eval, t_d + float(severe_hours), gpd_params)
        cache[d] = (1.0 - surv_r, surv_s, exp_mae)
    return cache


def _solve_carrier_slsqp(
    deltas_grid: np.ndarray,
    mae_curves: np.ndarray,
    r_curves: np.ndarray,
    s_curves: np.ndarray,
    n_g: int,
    n_tot: int,
    r_star: float,
    s_star: float,
    r_anch_shift: float,
    s_anch_shift: float,
    eta: float,
    penalty_weight: float,
) -> tuple[np.ndarray, float]:
    b_cnt = mae_curves.shape[0]
    mae_spl = [PchipInterpolator(deltas_grid, mae_curves[b], extrapolate=False) for b in range(b_cnt)]
    r_spl = [PchipInterpolator(deltas_grid, r_curves[b], extrapolate=False) for b in range(b_cnt)]
    s_spl = [PchipInterpolator(deltas_grid, s_curves[b], extrapolate=False) for b in range(b_cnt)]
    mae_d1 = [sp.derivative(1) for sp in mae_spl]
    r_d1 = [sp.derivative(1) for sp in r_spl]
    s_d1 = [sp.derivative(1) for sp in s_spl]

    inv_ntot = 1.0 / max(float(n_tot), 1.0)
    inv_ng = 1.0 / max(float(n_g), 1.0)
    lo_d, hi_d = float(deltas_grid[0]), float(deltas_grid[-1])

    def eval_r_hat(d_vec: np.ndarray) -> tuple[float, np.ndarray]:
        r_sum = sum(float(r_spl[b](d_vec[b])) for b in range(b_cnt))
        r_jac = np.array([float(r_d1[b](d_vec[b])) * inv_ng for b in range(b_cnt)], dtype=np.float64)
        return r_sum * inv_ng + r_anch_shift, r_jac

    def eval_s_hat(d_vec: np.ndarray) -> tuple[float, np.ndarray]:
        s_sum = sum(float(s_spl[b](d_vec[b])) for b in range(b_cnt))
        s_jac = np.array([float(s_d1[b](d_vec[b])) * inv_ng for b in range(b_cnt)], dtype=np.float64)
        return s_sum * inv_ng + s_anch_shift, s_jac

    # Variables: [delta_0..delta_{B-1}, u_r, u_s]
    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        d_vec = np.clip(x[:b_cnt], lo_d, hi_d)
        u_r = max(0.0, float(x[b_cnt]))
        u_s = max(0.0, float(x[b_cnt + 1]))
        mae_val = sum(float(mae_spl[b](d_vec[b])) for b in range(b_cnt)) * inv_ntot
        d_mean = float(np.mean(d_vec))
        diff = d_vec - d_mean
        reg_val = float(eta) * float(np.sum(diff * diff))
        obj = mae_val + float(penalty_weight) * (u_r + u_s) + reg_val

        g_d = np.array([float(mae_d1[b](d_vec[b])) * inv_ntot for b in range(b_cnt)], dtype=np.float64)
        g_d += 2.0 * float(eta) * diff
        grad = np.concatenate([g_d, np.array([float(penalty_weight), float(penalty_weight)], dtype=np.float64)])
        return obj, grad

    def c_r_fun(x: np.ndarray) -> float:
        d_vec = np.clip(x[:b_cnt], lo_d, hi_d)
        rh, _ = eval_r_hat(d_vec)
        return rh + float(x[b_cnt]) - float(r_star)

    def c_r_jac(x: np.ndarray) -> np.ndarray:
        d_vec = np.clip(x[:b_cnt], lo_d, hi_d)
        _, rj = eval_r_hat(d_vec)
        return np.concatenate([rj, np.array([1.0, 0.0], dtype=np.float64)])

    def c_s_fun(x: np.ndarray) -> float:
        d_vec = np.clip(x[:b_cnt], lo_d, hi_d)
        sh, _ = eval_s_hat(d_vec)
        return float(s_star) - sh + float(x[b_cnt + 1])

    def c_s_jac(x: np.ndarray) -> np.ndarray:
        d_vec = np.clip(x[:b_cnt], lo_d, hi_d)
        _, sj = eval_s_hat(d_vec)
        return np.concatenate([-sj, np.array([0.0, 1.0], dtype=np.float64)])

    d0 = np.zeros(b_cnt, dtype=np.float64)
    rh0, _ = eval_r_hat(d0)
    sh0, _ = eval_s_hat(d0)
    x0 = np.concatenate([d0, np.array([max(0.0, float(r_star) - rh0), max(0.0, sh0 - float(s_star))], dtype=np.float64)])
    bounds = [(lo_d, hi_d)] * b_cnt + [(0.0, 1.0), (0.0, 1.0)]
    res = minimize(
        obj_and_grad,
        x0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "ineq", "fun": c_r_fun, "jac": c_r_jac},
            {"type": "ineq", "fun": c_s_fun, "jac": c_s_jac},
        ],
        options={"maxiter": 120, "ftol": 1e-7},
    )

    def exact_obj(d_vec: np.ndarray) -> float:
        mv = sum(float(mae_spl[b](d_vec[b])) for b in range(b_cnt)) * inv_ntot
        rh, _ = eval_r_hat(d_vec)
        sh, _ = eval_s_hat(d_vec)
        pen = float(penalty_weight) * (max(0.0, float(r_star) - rh) + max(0.0, sh - float(s_star)))
        diff = d_vec - float(np.mean(d_vec))
        return mv + pen + float(eta) * float(np.sum(diff * diff))

    cand_d = np.clip(res.x[:b_cnt], lo_d, hi_d) if np.isfinite(res.x).all() else d0
    val_cand = exact_obj(cand_d)
    val_zero = exact_obj(d0)
    if val_zero < val_cand:
        return d0, val_zero
    return cand_d, val_cand


def _solve_carrier_discrete(
    disc_deltas: np.ndarray,
    mae_curves: np.ndarray,
    r_curves: np.ndarray,
    s_curves: np.ndarray,
    n_g: int,
    n_tot: int,
    r_star: float,
    s_star: float,
    r_anch_shift: float,
    s_anch_shift: float,
    eta: float,
    penalty_weight: float,
    warm_start: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    b_cnt = mae_curves.shape[0]
    m_cnt = len(disc_deltas)
    inv_ntot = 1.0 / max(float(n_tot), 1.0)
    inv_ng = 1.0 / max(float(n_g), 1.0)

    def eval_idx(idx_vec: np.ndarray) -> float:
        rows = np.arange(b_cnt)
        mv = float(np.sum(mae_curves[rows, idx_vec])) * inv_ntot
        rh = float(np.sum(r_curves[rows, idx_vec])) * inv_ng + r_anch_shift
        sh = float(np.sum(s_curves[rows, idx_vec])) * inv_ng + s_anch_shift
        pen = float(penalty_weight) * (max(0.0, float(r_star) - rh) + max(0.0, sh - float(s_star)))
        dv = disc_deltas[idx_vec]
        diff = dv - float(np.mean(dv))
        return mv + pen + float(eta) * float(np.sum(diff * diff))

    # Exact vectorized enumeration when B <= 4 (10^4 = 10,000 states)
    if b_cnt <= 4:
        grids = np.meshgrid(*([np.arange(m_cnt)] * b_cnt), indexing="ij")
        combos = np.column_stack([g.ravel() for g in grids])  # (M^B, B)
        mv = np.zeros(combos.shape[0], dtype=np.float64)
        rs = np.zeros(combos.shape[0], dtype=np.float64)
        ss = np.zeros(combos.shape[0], dtype=np.float64)
        dv = np.zeros_like(combos, dtype=np.float64)
        for b in range(b_cnt):
            ib = combos[:, b]
            mv += mae_curves[b, ib]
            rs += r_curves[b, ib]
            ss += s_curves[b, ib]
            dv[:, b] = disc_deltas[ib]
        rh = rs * inv_ng + r_anch_shift
        sh = ss * inv_ng + s_anch_shift
        pen = float(penalty_weight) * (np.maximum(0.0, float(r_star) - rh) + np.maximum(0.0, sh - float(s_star)))
        diff = dv - np.mean(dv, axis=1, keepdims=True)
        objs = mv * inv_ntot + pen + float(eta) * np.sum(diff * diff, axis=1)
        best_pos = int(np.argmin(objs))
        return disc_deltas[combos[best_pos]], float(objs[best_pos])

    # Multi-start 1-opt + 2-opt coordinate descent for B > 4
    zero_idx = int(np.argmin(np.abs(disc_deltas)))
    starts = [np.full(b_cnt, zero_idx, dtype=np.int64)]
    for k in range(m_cnt):
        starts.append(np.full(b_cnt, k, dtype=np.int64))
    if warm_start is not None:
        ws_idx = np.array([int(np.argmin(np.abs(disc_deltas - float(v)))) for v in warm_start], dtype=np.int64)
        starts.append(ws_idx)

    best_idx = starts[0].copy()
    best_obj = eval_idx(best_idx)
    for st in starts:
        cur = st.copy()
        cur_obj = eval_idx(cur)
        improved = True
        while improved:
            improved = False
            for b in range(b_cnt):
                orig = cur[b]
                for k in range(m_cnt):
                    if k == orig:
                        continue
                    cur[b] = k
                    cand = eval_idx(cur)
                    if cand < cur_obj - 1e-12:
                        cur_obj = cand
                        orig = k
                        improved = True
                    else:
                        cur[b] = orig
            if not improved:
                # 2-opt pairwise swap/step check
                for b1 in range(b_cnt):
                    for b2 in range(b1 + 1, b_cnt):
                        o1, o2 = cur[b1], cur[b2]
                        for k1 in range(m_cnt):
                            for k2 in range(m_cnt):
                                cur[b1], cur[b2] = k1, k2
                                cand = eval_idx(cur)
                                if cand < cur_obj - 1e-12:
                                    cur_obj = cand
                                    o1, o2 = k1, k2
                                    improved = True
                                else:
                                    cur[b1], cur[b2] = o1, o2
        if cur_obj < best_obj:
            best_obj = cur_obj
            best_idx = cur.copy()
    return disc_deltas[best_idx], best_obj


def fit_iso_density_bucket_calibrator(
    df_fit: pl.DataFrame,
    t0_fit: np.ndarray,
    std_5fam_fit: np.ndarray,
    fit_ch: np.ndarray,
    gpd_params: dict[str, Any],
    base_targets: dict[str, dict[str, float]],
    n_buckets: int = 4,
    solver: str = "slsqp",
    rate_anchor: str = "cal_emp_anchored",
    eta: float = 0.01,
    penalty_weight: float = 500.0,
    min_carrier_samples: int = 10000,
    severe_hours: float = 24.0,
    min_rem_hours: float = 1.0,
    max_pred_hours: float = 2160.0,
    df_target_cov: pl.DataFrame | None = None,
    t0_target: np.ndarray | None = None,
    std_5fam_target: np.ndarray | None = None,
    target_ch: np.ndarray | None = None,
    precomputed_eval_grid: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    precomputed_fit_base_prob: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit low-DoF iso-density bucket shifts Delta_{g,b} with zero target-label access."""
    if solver not in ("slsqp", "discrete"):
        raise ValueError(f"Unsupported solver: {solver}")
    if rate_anchor not in ("cal_emp_anchored", "pure_model"):
        raise ValueError(f"Unsupported rate_anchor: {rate_anchor}")

    bucket_spec = fit_bucket_spec(
        df_fit=df_fit,
        t0_fit=t0_fit,
        std_5fam_fit=std_5fam_fit,
        fit_ch=fit_ch,
        n_buckets=n_buckets,
        min_carrier_samples=min_carrier_samples,
        severe_hours=severe_hours,
    )

    # Fit-window empirical anchor rates + baseline model rates (strictly df_fit only)
    y_fit = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    t0_f_arr = np.asarray(t0_fit, dtype=np.float64)
    lgs_fit = df_fit["lgs_company_nm"].to_numpy()
    if precomputed_fit_base_prob is None:
        surv_rf, _ = eval_pchip_gpd(df_fit, t0_f_arr, gpd_params)
        surv_sf, _ = eval_pchip_gpd(df_fit, t0_f_arr + float(severe_hours), gpd_params)
        r_prob_f_all = 1.0 - surv_rf
        s_prob_f_all = surv_sf
    else:
        r_prob_f_all, s_prob_f_all = precomputed_fit_base_prob

    r_emp_fit: dict[str, float] = {}
    s_emp_fit: dict[str, float] = {}
    r_prob_fit: dict[str, float] = {}
    s_prob_fit: dict[str, float] = {}
    for g in sorted(set(lgs_fit.tolist())):
        mg = lgs_fit == g
        r_emp_fit[str(g)] = float(np.mean(y_fit[mg] <= t0_f_arr[mg]))
        s_emp_fit[str(g)] = float(np.mean((y_fit[mg] - t0_f_arr[mg]) > float(severe_hours)))
        r_prob_fit[str(g)] = float(np.mean(r_prob_f_all[mg]))
        s_prob_fit[str(g)] = float(np.mean(s_prob_f_all[mg]))

    use_target = df_target_cov is not None
    df_eval = df_target_cov if use_target else df_fit
    t0_eval = np.asarray(t0_target if use_target else t0_fit, dtype=np.float64)
    std_eval = np.asarray(std_5fam_target if use_target else std_5fam_fit, dtype=np.float64)
    ch_eval = np.asarray(target_ch if use_target else fit_ch, dtype=np.int64)
    buckets_eval = assign_buckets(df_eval, std_eval, ch_eval, bucket_spec)
    lgs_eval = df_eval["lgs_company_nm"].to_numpy()

    deltas_tuple = ISO_GRID_DELTAS if solver == "slsqp" else ISO_DISC_DELTAS
    deltas_arr = np.asarray(deltas_tuple, dtype=np.float64)
    if precomputed_eval_grid is None:
        eval_grid = precompute_bucket_eval_grid(
            df_eval, t0_eval, gpd_params, grid_deltas=deltas_tuple,
            severe_hours=severe_hours, min_rem_hours=min_rem_hours, max_pred_hours=max_pred_hours,
        )
    else:
        eval_grid = precomputed_eval_grid

    n_tot = len(t0_eval)
    carrier_deltas: dict[str, list[float]] = {}
    carrier_diag: dict[str, dict[str, Any]] = {}

    for g, b_info in bucket_spec["carriers"].items():
        b_cnt = int(b_info["n_buckets"])
        mg = lgs_eval == g
        n_g = int(mg.sum())
        if n_g == 0:
            carrier_deltas[g] = [0.0] * b_cnt
            continue

        bg_arr = buckets_eval[mg]
        n_gb = np.bincount(bg_arr, minlength=b_cnt)
        mae_curves = np.zeros((b_cnt, len(deltas_arr)), dtype=np.float64)
        r_curves = np.zeros((b_cnt, len(deltas_arr)), dtype=np.float64)
        s_curves = np.zeros((b_cnt, len(deltas_arr)), dtype=np.float64)

        for j, d in enumerate(deltas_arr):
            rp, sp, mp = eval_grid[float(d)]
            mae_curves[:, j] = np.bincount(bg_arr, weights=mp[mg], minlength=b_cnt)
            r_curves[:, j] = np.bincount(bg_arr, weights=rp[mg], minlength=b_cnt)
            s_curves[:, j] = np.bincount(bg_arr, weights=sp[mg], minlength=b_cnt)

        bt = base_targets.get(g, {})
        r_star = float(bt.get("r_star", 0.91))
        s_star = float(bt.get("s_star", 0.023))
        if rate_anchor == "cal_emp_anchored":
            r_anch_shift = float(r_emp_fit.get(g, r_star)) - float(r_prob_fit.get(g, r_star))
            s_anch_shift = float(s_emp_fit.get(g, s_star)) - float(s_prob_fit.get(g, s_star))
        else:
            r_anch_shift = 0.0
            s_anch_shift = 0.0

        if solver == "slsqp":
            d_opt, obj_val = _solve_carrier_slsqp(
                deltas_arr, mae_curves, r_curves, s_curves,
                n_g, n_tot, r_star, s_star, r_anch_shift, s_anch_shift, eta, penalty_weight,
            )
        else:
            # Optional warm start from continuous SLSQP on ISO_GRID_DELTAS if available
            warm_d = None
            if b_cnt > 4 and all(float(x) in eval_grid for x in ISO_GRID_DELTAS):
                g_arr = np.asarray(ISO_GRID_DELTAS, dtype=np.float64)
                m_c = np.zeros((b_cnt, len(g_arr)), dtype=np.float64)
                r_c = np.zeros((b_cnt, len(g_arr)), dtype=np.float64)
                s_c = np.zeros((b_cnt, len(g_arr)), dtype=np.float64)
                for j, d in enumerate(g_arr):
                    rp, sp, mp = eval_grid[float(d)]
                    m_c[:, j] = np.bincount(bg_arr, weights=mp[mg], minlength=b_cnt)
                    r_c[:, j] = np.bincount(bg_arr, weights=rp[mg], minlength=b_cnt)
                    s_c[:, j] = np.bincount(bg_arr, weights=sp[mg], minlength=b_cnt)
                warm_d, _ = _solve_carrier_slsqp(
                    g_arr, m_c, r_c, s_c,
                    n_g, n_tot, r_star, s_star, r_anch_shift, s_anch_shift, eta, penalty_weight,
                )
            d_opt, obj_val = _solve_carrier_discrete(
                deltas_arr, mae_curves, r_curves, s_curves,
                n_g, n_tot, r_star, s_star, r_anch_shift, s_anch_shift, eta, penalty_weight, warm_start=warm_d,
            )

        carrier_deltas[g] = [round(float(x), 4) for x in d_opt]
        mean_shift = float(np.sum(n_gb * d_opt) / max(n_g, 1))
        carrier_diag[g] = {
            "n_eval": n_g,
            "n_buckets": b_cnt,
            "bucket_counts": [int(x) for x in n_gb],
            "deltas": carrier_deltas[g],
            "mean_shift_h": round(mean_shift, 4),
            "r_star": round(r_star, 5),
            "s_star": round(s_star, 5),
            "r_emp_fit_0": round(float(r_emp_fit.get(g, 0.0)), 5),
            "s_emp_fit_0": round(float(s_emp_fit.get(g, 0.0)), 5),
            "r_prob_fit_0": round(float(r_prob_fit.get(g, 0.0)), 5),
            "s_prob_fit_0": round(float(s_prob_fit.get(g, 0.0)), 5),
            "obj_val": round(float(obj_val), 6),
        }

    return {
        "method": "iso_density_bucket",
        "n_buckets": int(n_buckets),
        "solver": solver,
        "rate_anchor": rate_anchor,
        "eta": float(eta),
        "penalty_weight": float(penalty_weight),
        "min_rem_hours": float(min_rem_hours),
        "max_pred_hours": float(max_pred_hours),
        "bucket_spec": bucket_spec,
        "carrier_deltas": carrier_deltas,
        "carrier_diagnostics": carrier_diag,
    }


def apply_iso_density_bucket_calibrator(
    df: pl.DataFrame,
    t0: np.ndarray,
    std_5fam: np.ndarray,
    ch_arr: np.ndarray,
    bucket_cal: dict[str, Any],
) -> np.ndarray:
    """Apply frozen Delta_{g,b} to t0 and enforce physical floor & cap bounds."""
    buckets = assign_buckets(df, std_5fam, ch_arr, bucket_cal["bucket_spec"])
    lgs = df["lgs_company_nm"].to_numpy()
    pre = df["pre_issue_hours"].to_numpy().astype(np.float64)
    min_rem = float(bucket_cal.get("min_rem_hours", 1.0))
    max_h = float(bucket_cal.get("max_pred_hours", 2160.0))
    floor = np.maximum(pre + min_rem, 0.5)

    shift = np.zeros(len(t0), dtype=np.float64)
    for g, d_list in bucket_cal["carrier_deltas"].items():
        mg = lgs == g
        if not np.any(mg):
            continue
        d_arr = np.asarray(d_list, dtype=np.float64)
        b_idx = np.clip(buckets[mg], 0, len(d_arr) - 1)
        shift[mg] = d_arr[b_idx]

    return np.clip(np.asarray(t0, dtype=np.float64) + shift, floor, max_h - 1e-4)


def enforce_empirical_safety_floor(
    df_fit: pl.DataFrame,
    t0_fit: np.ndarray,
    std_5fam_fit: np.ndarray,
    ch_fit: np.ndarray,
    bucket_cal: dict[str, Any],
    ontime_floor: float = 0.905,
    severe_ceiling: float = 0.027,
    severe_hours: float = 24.0,
) -> dict[str, Any]:
    """Enforce per-carrier empirical safety floor via minimal uniform monotone shift.

    For each carrier g, evaluates realized (r_g, s_g) on df_fit under bucket_cal.
    Only if r_g < ontime_floor or s_g > severe_ceiling, applies binary search to add
    the minimal non-negative scalar shift eps_g >= 0 uniformly across all bucket
    deltas of carrier g (preserving relative bucket ordering and iso-density gaps)
    until r_g >= ontime_floor and s_g <= severe_ceiling.
    """
    out = copy.deepcopy(bucket_cal)
    buckets = assign_buckets(df_fit, std_5fam_fit, ch_fit, out["bucket_spec"])
    y_all = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    lgs_all = df_fit["lgs_company_nm"].to_numpy()
    pre_all = df_fit["pre_issue_hours"].to_numpy().astype(np.float64)
    t0_all = np.asarray(t0_fit, dtype=np.float64)
    min_rem = float(out.get("min_rem_hours", 1.0))
    max_h = float(out.get("max_pred_hours", 2160.0))
    floor_all = np.maximum(pre_all + min_rem, 0.5)
    cap_val = max_h - 1e-4

    carrier_deltas = out.setdefault("carrier_deltas", {})
    carrier_diag = out.setdefault("carrier_diagnostics", {})
    adjusted_carriers: dict[str, dict[str, float]] = {}

    for g, d_list in carrier_deltas.items():
        mg = lgs_all == g
        d_arr = np.asarray(d_list, dtype=np.float64)
        diag_g = carrier_diag.setdefault(g, {})
        if not np.any(mg):
            diag_g["emp_guard_shift_h"] = 0.0
            continue

        y_g = y_all[mg]
        t0_g = t0_all[mg]
        fl_g = floor_all[mg]
        b_g = np.clip(buckets[mg], 0, len(d_arr) - 1)
        base_shift_g = d_arr[b_g]

        def _eval_shift(eps: float) -> tuple[float, float]:
            pred_g = np.clip(t0_g + base_shift_g + eps, fl_g, cap_val)
            rg = float(np.mean(y_g <= pred_g))
            sg = float(np.mean((y_g - pred_g) > severe_hours))
            return rg, sg

        r0, s0 = _eval_shift(0.0)
        if (r0 >= ontime_floor) and (s0 <= severe_ceiling):
            eps_g = 0.0
            new_deltas = [float(x) for x in d_list]
            r_after, s_after = r0, s0
        else:
            hi_need = float(np.max(y_g - (t0_g + base_shift_g))) + 1.0
            hi_cap = float(cap_val - np.min(t0_g + base_shift_g)) + 1.0
            hi = max(1.0, min(max(hi_need, 1.0), max(hi_cap, 1.0)))
            r_hi, s_hi = _eval_shift(hi)
            if not ((r_hi >= ontime_floor) and (s_hi <= severe_ceiling)):
                eps_g = hi
            else:
                lo = 0.0
                for _ in range(55):
                    mid = 0.5 * (lo + hi)
                    rm, sm = _eval_shift(mid)
                    if (rm >= ontime_floor) and (sm <= severe_ceiling):
                        hi = mid
                    else:
                        lo = mid
                eps_g = hi + 1e-7
            new_deltas = [float(x) + eps_g for x in d_list]
            new_d_arr = np.asarray(new_deltas, dtype=np.float64)
            pred_after = np.clip(t0_g + new_d_arr[b_g], fl_g, cap_val)
            r_after = float(np.mean(y_g <= pred_after))
            s_after = float(np.mean((y_g - pred_after) > severe_hours))
            adjusted_carriers[str(g)] = {
                "emp_guard_shift_h": round(float(eps_g), 6),
                "r_emp_before": round(float(r0), 5),
                "s_emp_before": round(float(s0), 5),
                "r_emp_after": round(float(r_after), 5),
                "s_emp_after": round(float(s_after), 5),
            }

        carrier_deltas[g] = new_deltas
        mean_shift_after = float(np.mean(np.asarray(new_deltas, dtype=np.float64)[b_g]))
        diag_g["deltas"] = new_deltas
        diag_g["mean_shift_h"] = round(mean_shift_after, 4)
        diag_g["emp_guard_shift_h"] = round(float(eps_g), 6)
        diag_g["r_emp_before"] = round(float(r0), 5)
        diag_g["s_emp_before"] = round(float(s0), 5)
        diag_g["r_emp_after"] = round(float(r_after), 5)
        diag_g["s_emp_after"] = round(float(s_after), 5)

    out["empirical_safety_floor"] = {
        "ontime_floor": float(ontime_floor),
        "severe_ceiling": float(severe_ceiling),
        "severe_hours": float(severe_hours),
        "adjusted_carriers": adjusted_carriers,
    }
    return out
