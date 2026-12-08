"""Cold-start channel guard and carrier distribution TV-distance helpers.

Strictly zero-leakage:
  - Priors are fit exclusively from records with `sign_time < cutoff_dt` and
    finite positive remaining durations (`y_total_hours > pre_issue_hours`).
  - TV distance compares distribution covariates (`shpp_chnl`, `mode_category`)
    between `val_main` and unlabeled target covariates without inspecting labels.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

QUANTILE_PROBS: dict[str, float] = {
    "p50": 0.50,
    "p90": 0.90,
    "p95": 0.95,
    "p97": 0.97,
    "p98": 0.98,
}

DEFAULT_GUARD_CFG: dict[str, Any] = {
    "enabled": False,
    "n_cold_threshold": 200,
    "eb_m0": 50.0,
    "prior_quantile": "p97",
    "margin_base": 24.0,
    "margin_min": 4.0,
    "margin_max": 24.0,
    "min_rem_hours": 1.0,
    "min_route_samples": 30,
}


def _resolve_lgs_col(df: pl.DataFrame) -> str:
    if "lgs_company_nm_str" in df.columns:
        return "lgs_company_nm_str"
    if "lgs_company_nm" in df.columns:
        return "lgs_company_nm"
    raise ValueError("DataFrame lacks carrier column ('lgs_company_nm_str' or 'lgs_company_nm')")


def _parse_cutoff(cutoff_dt: datetime | str) -> datetime:
    if isinstance(cutoff_dt, datetime):
        return cutoff_dt
    return datetime.fromisoformat(str(cutoff_dt))


def _key_join(parts: tuple[Any, ...]) -> str:
    return "|".join(str(p) for p in parts)


def compute_carrier_tv_distance(
    df_vm: pl.DataFrame,
    df_target: pl.DataFrame,
    cols: tuple[str, ...] = ("shpp_chnl", "mode_category"),
) -> dict[str, dict[str, float]]:
    """Compute per-carrier Total Variation distance 0.5 * sum(|P_target - P_vm|)."""
    lgs_vm_col = _resolve_lgs_col(df_vm)
    lgs_tg_col = _resolve_lgs_col(df_target)
    active_cols = [c for c in cols if c in df_vm.columns and c in df_target.columns]

    carriers = sorted(
        set(str(x) for x in df_vm[lgs_vm_col].drop_nulls().unique().to_list())
        | set(str(x) for x in df_target[lgs_tg_col].drop_nulls().unique().to_list())
    )
    out: dict[str, dict[str, float]] = {}
    for g in carriers:
        sub_vm = df_vm.filter(pl.col(lgs_vm_col).cast(pl.String) == g)
        sub_tg = df_target.filter(pl.col(lgs_tg_col).cast(pl.String) == g)
        n_vm = sub_vm.height
        n_tg = sub_tg.height
        entry: dict[str, float] = {}
        tv_vals: list[float] = []
        for c in active_cols:
            if n_vm == 0 and n_tg == 0:
                tv = 0.0
            elif n_vm == 0 or n_tg == 0:
                tv = 1.0
            else:
                p_vm = (
                    sub_vm.group_by(pl.col(c).cast(pl.String).fill_null("<NULL>").alias("_v"))
                    .len()
                    .with_columns((pl.col("len") / float(n_vm)).alias("p_vm"))
                    .select(["_v", "p_vm"])
                )
                p_tg = (
                    sub_tg.group_by(pl.col(c).cast(pl.String).fill_null("<NULL>").alias("_v"))
                    .len()
                    .with_columns((pl.col("len") / float(n_tg)).alias("p_tg"))
                    .select(["_v", "p_tg"])
                )
                merged = p_vm.join(p_tg, on="_v", how="full").fill_null(0.0)
                tv = float(0.5 * (merged["p_tg"] - merged["p_vm"]).abs().sum())
                tv = float(min(1.0, max(0.0, tv)))
            entry[f"tv_{c}"] = round(tv, 6)
            tv_vals.append(tv)
        entry["max_tv"] = round(max(tv_vals) if tv_vals else 0.0, 6)
        out[g] = entry
    return out


def _agg_quantile_map(
    df: pl.DataFrame,
    group_cols: list[str],
    min_samples: int = 1,
) -> dict[str, dict[str, float | int]]:
    if df.height == 0:
        return {}
    agg_exprs = [pl.len().alias("n")] + [
        pl.col("y_total_hours").quantile(prob).alias(name)
        for name, prob in QUANTILE_PROBS.items()
    ]
    grouped = df.group_by(group_cols).agg(agg_exprs)
    if min_samples > 1:
        grouped = grouped.filter(pl.col("n") >= min_samples)
    out: dict[str, dict[str, float | int]] = {}
    for row in grouped.iter_rows(named=True):
        key = _key_join(tuple(row[c] for c in group_cols))
        stats: dict[str, float | int] = {"n": int(row["n"])}
        for name in QUANTILE_PROBS:
            stats[name] = float(row[name])
        out[key] = stats
    return out


def fit_cold_start_priors(
    df_train: pl.DataFrame,
    cutoff_dt: datetime | str,
    min_rem_hours: float = 1.0,
    min_route_samples: int = 30,
) -> dict[str, Any]:
    """Fit causal support counts and market physical-route priors strictly < cutoff_dt."""
    cutoff = _parse_cutoff(cutoff_dt)
    lgs_col = _resolve_lgs_col(df_train)
    required = [
        lgs_col, "shpp_chnl", "mode_category", "route_cat",
        "start_airport_cd", "end_airport_cd", "pre_issue_hours", "y_total_hours", "sign_time",
    ]
    missing = [c for c in required if c not in df_train.columns]
    if missing:
        raise ValueError(f"fit_cold_start_priors missing columns: {missing}")

    df_m = (
        df_train.filter(
            pl.col("sign_time").is_not_null()
            & (pl.col("sign_time") < cutoff)
            & pl.col("y_total_hours").is_not_null()
            & pl.col("pre_issue_hours").is_not_null()
            & pl.col("y_total_hours").is_finite()
            & pl.col("pre_issue_hours").is_finite()
            & (pl.col("y_total_hours") > pl.col("pre_issue_hours"))
        )
        .with_columns(pl.col(lgs_col).cast(pl.String).alias("_lgs"))
    )

    cell_chnl = _agg_quantile_map(df_m, ["_lgs", "shpp_chnl"], min_samples=1)
    cell_mode_end = _agg_quantile_map(df_m, ["_lgs", "mode_category", "end_airport_cd"], min_samples=1)

    route_levels = {
        "l1_mode_route_start_end": _agg_quantile_map(
            df_m, ["mode_category", "route_cat", "start_airport_cd", "end_airport_cd"], min_samples=min_route_samples
        ),
        "l2_mode_route_end": _agg_quantile_map(
            df_m, ["mode_category", "route_cat", "end_airport_cd"], min_samples=min_route_samples
        ),
        "l3_mode_end": _agg_quantile_map(
            df_m, ["mode_category", "end_airport_cd"], min_samples=min_route_samples
        ),
        "l4_mode": _agg_quantile_map(
            df_m, ["mode_category"], min_samples=min_route_samples
        ),
    }

    if df_m.height > 0:
        y_all = df_m["y_total_hours"].to_numpy().astype(np.float64)
        global_fallback: dict[str, float | int] = {"n": int(len(y_all))}
        for name, prob in QUANTILE_PROBS.items():
            global_fallback[name] = float(np.quantile(y_all, prob))
    else:
        global_fallback = {"n": 0, **{name: 0.0 for name in QUANTILE_PROBS}}

    return {
        "cutoff_iso": cutoff.isoformat(),
        "min_rem_hours": float(min_rem_hours),
        "min_route_samples": int(min_route_samples),
        "n_mature_total": int(df_m.height),
        "cell_chnl": cell_chnl,
        "cell_mode_end": cell_mode_end,
        "route_levels": route_levels,
        "global_fallback": global_fallback,
    }


def _lookup_route_prior(
    mode: Any,
    route: Any,
    start_air: Any,
    end_air: Any,
    route_levels: dict[str, dict[str, dict[str, float | int]]],
    global_fallback: dict[str, float | int],
    q_key: str,
) -> tuple[float, str]:
    candidates = [
        ("l1_mode_route_start_end", _key_join((mode, route, start_air, end_air))),
        ("l2_mode_route_end", _key_join((mode, route, end_air))),
        ("l3_mode_end", _key_join((mode, end_air))),
        ("l4_mode", _key_join((mode,))),
    ]
    for level_name, key in candidates:
        bucket = route_levels.get(level_name, {}).get(key)
        if bucket is not None:
            return float(bucket[q_key]), level_name
    return float(global_fallback[q_key]), "global_fallback"


def _dist_summary(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p97": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.quantile(arr, 0.50)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "p97": round(float(np.quantile(arr, 0.97)), 4),
    }


def apply_cold_start_guard(
    df_target: pl.DataFrame,
    base_pred: np.ndarray,
    priors: dict[str, Any],
    guard_cfg: dict[str, Any] | None = None,
    max_pred_hours: float = 2160.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply empirical-Bayes + epistemic uncertainty floor to cold-start cells."""
    cfg = {**DEFAULT_GUARD_CFG, **(guard_cfg or {})}
    n_cold_threshold = int(cfg["n_cold_threshold"])
    eb_m0 = float(cfg["eb_m0"])
    q_key = str(cfg["prior_quantile"])
    if q_key not in QUANTILE_PROBS:
        raise ValueError(f"Unsupported prior_quantile: {q_key}")
    margin_base = float(cfg["margin_base"])
    margin_min = float(cfg["margin_min"])
    margin_max = float(cfg["margin_max"])
    min_rem = float(cfg.get("min_rem_hours", priors.get("min_rem_hours", 1.0)))

    lgs_col = _resolve_lgs_col(df_target)
    base = np.asarray(base_pred, dtype=np.float64).copy()
    pre = df_target["pre_issue_hours"].to_numpy().astype(np.float64)
    if len(base) != df_target.height:
        raise ValueError(f"base_pred length {len(base)} != df_target height {df_target.height}")

    cell_chnl = priors["cell_chnl"]
    cell_mode_end = priors["cell_mode_end"]
    route_levels = priors["route_levels"]
    global_fallback = priors["global_fallback"]

    lgs_vals = df_target[lgs_col].cast(pl.String).to_list()
    chnl_vals = df_target["shpp_chnl"].to_list()
    mode_vals = df_target["mode_category"].to_list()
    route_vals = df_target["route_cat"].to_list()
    start_vals = df_target["start_airport_cd"].to_list()
    end_vals = df_target["end_airport_cd"].to_list()

    combo_cache: dict[tuple[Any, ...], tuple[bool, float, int, int, int, str]] = {}
    cold_mask = np.zeros(len(base), dtype=bool)
    cold_floor = np.full(len(base), -np.inf, dtype=np.float64)
    n_cell_arr = np.empty(len(base), dtype=np.int64)
    fallback_counts: dict[str, int] = {}

    for i in range(len(base)):
        combo = (lgs_vals[i], chnl_vals[i], mode_vals[i], route_vals[i], start_vals[i], end_vals[i])
        cached = combo_cache.get(combo)
        if cached is None:
            g, ch, md, rt, sa, ea = combo
            ch_info = cell_chnl.get(_key_join((g, ch)))
            me_info = cell_mode_end.get(_key_join((g, md, ea)))
            n_ch = int(ch_info["n"]) if ch_info is not None else 0
            n_mode = int(me_info["n"]) if me_info is not None else 0
            n_cell = min(n_ch, n_mode)
            if n_cell < n_cold_threshold:
                route_p, fb_level = _lookup_route_prior(
                    md, rt, sa, ea, route_levels, global_fallback, q_key
                )
                if n_ch > 0 and (n_ch <= n_mode or n_mode == 0):
                    local_stat = float(ch_info[q_key])
                elif n_mode > 0:
                    local_stat = float(me_info[q_key])
                else:
                    local_stat = route_p
                alpha = float(n_cell) / (float(n_cell) + eb_m0) if (n_cell + eb_m0) > 0.0 else 0.0
                eb_prior = alpha * local_stat + (1.0 - alpha) * route_p
                uncertainty = float(np.clip(margin_base / math.sqrt(float(n_cell) + 1.0), margin_min, margin_max))
                cached = (True, eb_prior + uncertainty, n_cell, n_ch, n_mode, fb_level)
            else:
                cached = (False, -np.inf, n_cell, n_ch, n_mode, "none")
            combo_cache[combo] = cached
        is_cold, fl_val, n_cell, _, _, fb_level = cached
        n_cell_arr[i] = n_cell
        if is_cold:
            cold_mask[i] = True
            cold_floor[i] = fl_val
            fallback_counts[fb_level] = fallback_counts.get(fb_level, 0) + 1

    upper_cap = float(max_pred_hours) - 1e-4
    lower_cap = np.maximum(pre + min_rem, 0.5)
    base_bounded = np.clip(base, lower_cap, upper_cap)
    guarded = np.where(cold_mask, np.maximum(base_bounded, cold_floor), base_bounded)
    guarded = np.clip(guarded, lower_cap, upper_cap)
    lifted_mask = cold_mask & (guarded > base_bounded + 1e-9)

    lgs_np = np.asarray(lgs_vals, dtype=object)
    chnl_np = np.asarray(chnl_vals)
    by_carrier: dict[str, Any] = {}
    cold_carriers_by_channel: dict[str, dict[str, Any]] = {}

    for g in sorted(set(lgs_vals)):
        mg = lgs_np == g
        b_g = base_bounded[mg]
        a_g = guarded[mg]
        c_g = cold_mask[mg]
        l_g = lifted_mask[mg]
        sb = _dist_summary(b_g)
        sa = _dist_summary(a_g)
        by_carrier[g] = {
            "n_total": int(mg.sum()),
            "n_cold_eligible": int(c_g.sum()),
            "n_lifted": int(l_g.sum()),
            "me_before": sb["mean"],
            "me_after": sa["mean"],
            "me_delta": round(sa["mean"] - sb["mean"], 4),
            "p50_before": sb["p50"],
            "p50_after": sa["p50"],
            "p90_before": sb["p90"],
            "p90_after": sa["p90"],
            "p97_before": sb["p97"],
            "p97_after": sa["p97"],
        }
        if int(c_g.sum()) > 0:
            ch_diag: dict[str, Any] = {}
            for ch in sorted(set(chnl_np[mg].tolist())):
                mc = mg & (chnl_np == ch)
                sb_c = _dist_summary(base_bounded[mc])
                sa_c = _dist_summary(guarded[mc])
                ch_info = cell_chnl.get(_key_join((g, ch)))
                ch_diag[str(ch)] = {
                    "n": int(mc.sum()),
                    "n_cold_eligible": int(cold_mask[mc].sum()),
                    "n_lifted": int(lifted_mask[mc].sum()),
                    "train_n_ch": int(ch_info["n"]) if ch_info is not None else 0,
                    "min_n_cell": int(n_cell_arr[mc].min()) if mc.any() else 0,
                    "mean_before": sb_c["mean"],
                    "mean_after": sa_c["mean"],
                    "me_delta": round(sa_c["mean"] - sb_c["mean"], 4),
                    "p50_before": sb_c["p50"],
                    "p50_after": sa_c["p50"],
                    "p90_before": sb_c["p90"],
                    "p90_after": sa_c["p90"],
                    "p97_before": sb_c["p97"],
                    "p97_after": sa_c["p97"],
                }
            cold_carriers_by_channel[g] = ch_diag

    me_before = float(np.mean(base_bounded)) if len(base_bounded) else 0.0
    me_after = float(np.mean(guarded)) if len(guarded) else 0.0
    diag = {
        "cutoff_iso": priors.get("cutoff_iso"),
        "config": {
            "n_cold_threshold": n_cold_threshold,
            "eb_m0": eb_m0,
            "prior_quantile": q_key,
            "margin_base": margin_base,
            "margin_min": margin_min,
            "margin_max": margin_max,
            "min_rem_hours": min_rem,
        },
        "n_total": int(len(base)),
        "n_cold_eligible": int(cold_mask.sum()),
        "n_triggered_lifted": int(lifted_mask.sum()),
        "global_me_before": round(me_before, 4),
        "global_me_after": round(me_after, 4),
        "global_me_delta": round(me_after - me_before, 4),
        "route_fallback_counts": fallback_counts,
        "by_carrier": by_carrier,
        "cold_carriers_by_channel": cold_carriers_by_channel,
    }
    return guarded, diag
