"""Stage V4-2b: PCHIP + GPD POT tail stitching, pure PCHIP, and anchored isotonic layer.

Strictly zero-leakage:
  - GPD shape parameters xi_g and anchored residual isotonic curves are fit
    exclusively on the fitting window's visible signed labels.
  - Vectorized Fritsch-Carlson PCHIP + exact Gauss-Legendre / closed-form GPD
    integration computes per-package S_i(t) and expected MAE_i(T_i) in sub-second CPU time.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

QUANTILE_COLS: tuple[str, ...] = (
    "pred_q50",
    "pred_q75",
    "pred_q85",
    "pred_q90",
    "pred_q93",
    "pred_q95",
    "pred_q965",
    "pred_q97",
    "pred_q98",
    "pred_q988",
    "pred_q994",
)
QUANTILE_TAUS: np.ndarray = np.array(
    [0.50, 0.75, 0.85, 0.90, 0.93, 0.95, 0.965, 0.97, 0.98, 0.988, 0.994],
    dtype=np.float64,
)
GPD_TAUS: np.ndarray = np.array([0.0, 0.50, 0.75, 0.85, 0.90, 0.93, 0.95], dtype=np.float64)
PURE_TAUS: np.ndarray = np.concatenate([np.array([0.0], dtype=np.float64), QUANTILE_TAUS])
ACTION_DELTAS: tuple[float, ...] = (-18.0, -12.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0, 24.0, 36.0)

# 4-point Gauss-Legendre nodes and weights on [0, 1] (exact for polynomials up to degree 7)
_GL_NODES_01: np.ndarray = 0.5 * (
    1.0 + np.array([-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526])
)
_GL_WEIGHTS_01: np.ndarray = 0.5 * np.array(
    [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]
)


def _fit_gpd_xi_mle(excess: np.ndarray, xi_min: float = 0.0, xi_max: float = 0.45) -> tuple[float, float]:
    """Fit bounded GPD (xi in [0.0, 0.45], sigma > 0) MLE on positive exceedances z > 0."""
    z = np.asarray(excess, dtype=np.float64)
    z = z[np.isfinite(z) & (z > 0.0)]
    if len(z) < 10:
        sig = float(np.mean(z)) if len(z) > 0 else 10.0
        return 0.0, max(sig, 2.0)

    z_mean = float(np.mean(z))
    log_s0 = math.log(max(z_mean, 2.0))

    def nll(params: np.ndarray) -> float:
        xi = float(params[0])
        sigma = math.exp(float(params[1]))
        if xi <= 1e-6:
            return float(len(z) * math.log(sigma) + np.sum(z) / sigma)
        arg = 1.0 + xi * z / sigma
        if np.any(arg <= 1e-12):
            return 1e18
        return float(len(z) * math.log(sigma) + (1.0 + 1.0 / xi) * np.sum(np.log(arg)))

    best_xi = 0.0
    best_sig = max(z_mean, 2.0)
    best_val = nll(np.array([0.0, log_s0]))
    for xi_init in (0.05, 0.15, 0.30):
        res = minimize(
            nll,
            np.array([xi_init, log_s0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(xi_min, xi_max), (math.log(0.5), math.log(2000.0))],
        )
        if np.isfinite(res.fun) and res.fun < best_val:
            best_val = float(res.fun)
            best_xi = float(np.clip(res.x[0], xi_min, xi_max))
            best_sig = float(math.exp(res.x[1]))
    return best_xi, best_sig


def fit_carrier_gpd_params(
    df_fit: pl.DataFrame,
    mask: np.ndarray | None = None,
    xi_min: float = 0.0,
    xi_max: float = 0.45,
    shrink_m0: float = 200.0,
    min_tail_samples: int = 30,
) -> dict[str, Any]:
    """Estimate per-carrier GPD shape xi_g on Y > pred_q95 strictly inside mask."""
    idx = np.ones(df_fit.height, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    y_all = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    q95_all = df_fit["pred_q95"].to_numpy().astype(np.float64)
    pre_all = df_fit["pre_issue_hours"].to_numpy().astype(np.float64)
    lgs_all = df_fit["lgs_company_nm"].to_numpy()

    valid = idx & np.isfinite(y_all) & np.isfinite(q95_all) & np.isfinite(pre_all) & (y_all > pre_all)
    y = y_all[valid]
    q95 = q95_all[valid]
    lgs = lgs_all[valid]

    tail_mask = y > q95
    z_all = y[tail_mask] - q95[tail_mask]
    xi_global, sigma_global = _fit_gpd_xi_mle(z_all, xi_min=xi_min, xi_max=xi_max)

    carriers = sorted(set(lgs_all[idx].tolist()))
    per_carrier: dict[str, dict[str, Any]] = {}
    for g in carriers:
        mg = lgs == g
        n_g = int(mg.sum())
        mt = mg & tail_mask
        n_tail = int(mt.sum())
        if n_tail < min_tail_samples:
            xi_mle = xi_global
            sig_mle = sigma_global
            w = 0.0
            xi_shrunk = xi_global
        else:
            z_g = y[mt] - q95[mt]
            xi_mle, sig_mle = _fit_gpd_xi_mle(z_g, xi_min=xi_min, xi_max=xi_max)
            w = float(n_tail) / (float(n_tail) + float(shrink_m0))
            xi_shrunk = float(np.clip(w * xi_mle + (1.0 - w) * xi_global, xi_min, xi_max))
        per_carrier[str(g)] = {
            "n_fit": n_g,
            "n_tail": n_tail,
            "tail_frac": round(float(n_tail) / max(float(n_g), 1.0), 5),
            "xi_mle": round(float(xi_mle), 6),
            "sigma_mle": round(float(sig_mle), 4),
            "shrink_weight": round(float(w), 5),
            "xi": round(float(xi_shrunk), 6),
        }

    return {
        "xi_global": round(float(xi_global), 6),
        "sigma_global": round(float(sigma_global), 4),
        "n_fit_valid": int(valid.sum()),
        "n_tail_total": int(tail_mask.sum()),
        "xi_bounds": [float(xi_min), float(xi_max)],
        "shrink_m0": float(shrink_m0),
        "carriers": per_carrier,
    }


def _compute_pchip_derivatives(x: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Vectorized Fritsch-Carlson PCHIP nodal derivatives for rows of x (N, K) and fixed tau (K,)."""
    n, k = x.shape
    h = np.diff(x, axis=1)  # (N, K-1)
    dtau = np.diff(tau)[None, :]  # (1, K-1)
    safe_h = np.where(h > 1e-9, h, 1.0)
    delta = np.where(h > 1e-9, dtau / safe_h, 0.0)

    d = np.zeros((n, k), dtype=np.float64)
    if k >= 3:
        # Interior points j = 1..K-2
        d_prev = delta[:, :-1]
        d_next = delta[:, 1:]
        h_prev = h[:, :-1]
        h_next = h[:, 1:]
        pos = (d_prev > 0.0) & (d_next > 0.0) & (h_prev > 1e-9) & (h_next > 1e-9)
        w1 = 2.0 * h_next + h_prev
        w2 = h_next + 2.0 * h_prev
        denom = np.where(pos, (w1 / np.where(pos, d_prev, 1.0)) + (w2 / np.where(pos, d_next, 1.0)), 1.0)
        d[:, 1:-1] = np.where(pos, (w1 + w2) / denom, 0.0)

    # Edge derivatives matching scipy PchipInterpolator._edge_case
    if k >= 3:
        for idx_edge, i0, i1 in ((0, 0, 1), (k - 1, k - 2, k - 3)):
            if idx_edge == 0:
                h0, h1 = h[:, 0], h[:, 1]
                del0, del1 = delta[:, 0], delta[:, 1]
            else:
                h0, h1 = h[:, -1], h[:, -2]
                del0, del1 = delta[:, -1], delta[:, -2]
            hs = h0 + h1
            d_edge = np.where(hs > 1e-9, ((2.0 * h0 + h1) * del0 - h0 * del1) / np.where(hs > 1e-9, hs, 1.0), 0.0)
            d_edge = np.where(del0 <= 0.0, 0.0, d_edge)
            d_edge = np.where(d_edge < 0.0, 0.0, d_edge)
            d_edge = np.where((del1 < 0.0) & (d_edge > 3.0 * del0), 3.0 * del0, d_edge)
            d_edge = np.where(d_edge > 3.0 * del0, 3.0 * del0, d_edge)
            d[:, idx_edge] = d_edge
    elif k == 2:
        d[:, 0] = delta[:, 0]
        d[:, 1] = delta[:, 0]
    return d


def _eval_pchip_cdf_vectorized(
    t: np.ndarray,
    x: np.ndarray,
    tau: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Evaluate monotonic PCHIP CDF at t (N,) inside [x[:, 0], x[:, -1]]."""
    n, k = x.shape
    t_clip = np.clip(t, x[:, 0], x[:, -1])
    # Find interval j such that x[:, j] <= t_clip <= x[:, j+1]
    seg = np.zeros(n, dtype=np.int64)
    for j in range(1, k - 1):
        seg = np.where(t_clip >= x[:, j], j, seg)

    row_idx = np.arange(n)
    x0 = x[row_idx, seg]
    x1 = x[row_idx, seg + 1]
    t0 = tau[seg]
    t1 = tau[seg + 1]
    d0 = d[row_idx, seg]
    d1 = d[row_idx, seg + 1]

    h = x1 - x0
    valid_h = h > 1e-9
    u = np.where(valid_h, (t_clip - x0) / np.where(valid_h, h, 1.0), 1.0)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    val = h00 * t0 + h10 * h * d0 + h01 * t1 + h11 * h * d1
    val = np.where(valid_h, val, t1)
    return np.clip(val, tau[0], tau[-1])


def _integrate_pchip_survival_to_right_end(
    t: np.ndarray,
    x: np.ndarray,
    tau: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Exact Gauss-Legendre integral of S(y) = 1 - F(y) from max(t, x[:,0]) to x[:, -1]."""
    n, k = x.shape
    t_eff = np.clip(t, x[:, 0], x[:, -1])
    total = np.zeros(n, dtype=np.float64)

    for j in range(k - 1):
        xj0 = x[:, j]
        xj1 = x[:, j + 1]
        a = np.maximum(t_eff, xj0)
        b = xj1
        span = b - a
        active = span > 1e-9
        if not np.any(active):
            continue
        h = xj1 - xj0
        t0 = tau[j]
        t1 = tau[j + 1]
        d0 = d[:, j]
        d1 = d[:, j + 1]
        # Integrate over 4 Gauss-Legendre nodes on [a, b] mapped to normalized u in [0, 1]
        int_j = np.zeros(n, dtype=np.float64)
        for node, weight in zip(_GL_NODES_01, _GL_WEIGHTS_01):
            y_pt = a + node * span
            u = np.where(h > 1e-9, (y_pt - xj0) / np.where(h > 1e-9, h, 1.0), 1.0)
            u2 = u * u
            u3 = u2 * u
            cdf_pt = (
                (2.0 * u3 - 3.0 * u2 + 1.0) * t0
                + (u3 - 2.0 * u2 + u) * h * d0
                + (-2.0 * u3 + 3.0 * u2) * t1
                + (u3 - u2) * h * d1
            )
            cdf_pt = np.clip(cdf_pt, t0, t1)
            int_j += weight * (1.0 - cdf_pt)
        total += np.where(active, span * int_j, 0.0)
    return total


def _extract_quantile_nodes(df: pl.DataFrame, cols: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = df["pre_issue_hours"].to_numpy().astype(np.float64)
    floor = np.maximum(pre + 1.0, 0.5)
    q_mat = np.column_stack([df[c].to_numpy().astype(np.float64) for c in cols])
    x = np.column_stack([floor, q_mat])
    x = np.maximum.accumulate(x, axis=1)
    mu = df["pred_mean"].to_numpy().astype(np.float64)
    return x, mu, floor


def _gpd_sigma_per_package(q95: np.ndarray, q98: np.ndarray, xi_arr: np.ndarray) -> np.ndarray:
    spread = np.maximum(q98 - q95, 0.0)
    ratio = 0.05 / 0.02
    small = xi_arr <= 1e-6
    denom_exp = math.log(ratio)
    denom_gpd = np.where(small, 1.0, np.power(ratio, np.where(small, 0.0, xi_arr)) - 1.0)
    raw = np.where(small, spread / denom_exp, xi_arr * spread / np.maximum(denom_gpd, 1e-12))
    return np.maximum(2.0, raw)


def eval_pchip_gpd(
    df: pl.DataFrame,
    t: np.ndarray,
    gpd_params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (S_i(t), expected_mae_i(t)) under PCHIP[floor..q95] + GPD[q95..inf)."""
    t_arr = np.asarray(t, dtype=np.float64)
    body_cols = QUANTILE_COLS[:6]  # q50..q95
    x_body, mu, floor = _extract_quantile_nodes(df, body_cols)
    q95 = x_body[:, -1]
    q98 = np.maximum(df["pred_q98"].to_numpy().astype(np.float64), q95)

    lgs = df["lgs_company_nm"].to_numpy()
    xi_global = float(gpd_params["xi_global"])
    carriers_cfg = gpd_params["carriers"]
    xi_arr = np.full(len(t_arr), xi_global, dtype=np.float64)
    for g, info in carriers_cfg.items():
        mg = lgs == g
        if np.any(mg):
            xi_arr[mg] = float(info["xi"])

    sigma = _gpd_sigma_per_package(q95, q98, xi_arr)
    d_body = _compute_pchip_derivatives(x_body, GPD_TAUS)

    # Survival S_i(t)
    cdf_body = _eval_pchip_cdf_vectorized(t_arr, x_body, GPD_TAUS, d_body)
    s_body = np.where(t_arr <= floor, 1.0, 1.0 - cdf_body)

    u_tail = np.maximum(t_arr - q95, 0.0)
    small_xi = xi_arr <= 1e-6
    s_gpd = np.where(
        small_xi,
        0.05 * np.exp(-u_tail / sigma),
        0.05 * np.power(1.0 + np.where(small_xi, 0.0, xi_arr) * u_tail / sigma, -1.0 / np.where(small_xi, 1.0, xi_arr)),
    )
    surv = np.where(t_arr <= q95, s_body, s_gpd)
    surv = np.clip(surv, 0.0, 1.0)

    # Tail integral int_t^inf S_i(y) dy
    u_start = np.maximum(t_arr - q95, 0.0)
    s_at_start = np.where(
        small_xi,
        0.05 * np.exp(-u_start / sigma),
        0.05 * np.power(1.0 + np.where(small_xi, 0.0, xi_arr) * u_start / sigma, -1.0 / np.where(small_xi, 1.0, xi_arr)),
    )
    int_gpd = np.where(
        small_xi,
        s_at_start * sigma,
        s_at_start * (sigma + xi_arr * u_start) / np.maximum(1.0 - xi_arr, 1e-6),
    )
    int_body = np.where(
        t_arr < q95,
        _integrate_pchip_survival_to_right_end(t_arr, x_body, GPD_TAUS, d_body),
        0.0,
    )
    int_below_floor = np.maximum(floor - t_arr, 0.0)
    tail_int = int_below_floor + int_body + int_gpd
    exp_mae = t_arr - mu + 2.0 * tail_int
    return surv, exp_mae


def eval_pure_pchip(
    df: pl.DataFrame,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (S_i(t), expected_mae_i(t)) under PCHIP[floor..q994] + exponential tail."""
    t_arr = np.asarray(t, dtype=np.float64)
    x_full, mu, floor = _extract_quantile_nodes(df, QUANTILE_COLS)
    q988 = x_full[:, -2]
    q994 = x_full[:, -1]
    scale_tail = np.maximum(2.0, (q994 - q988) / math.log(2.0))
    d_full = _compute_pchip_derivatives(x_full, PURE_TAUS)

    cdf_body = _eval_pchip_cdf_vectorized(t_arr, x_full, PURE_TAUS, d_full)
    s_body = np.where(t_arr <= floor, 1.0, 1.0 - cdf_body)

    u_tail = np.maximum(t_arr - q994, 0.0)
    s_tail = 0.006 * np.exp(-u_tail / scale_tail)
    surv = np.where(t_arr <= q994, s_body, s_tail)
    surv = np.clip(surv, 0.0, 1.0)

    int_tail = s_tail * scale_tail
    int_body = np.where(
        t_arr < q994,
        _integrate_pchip_survival_to_right_end(t_arr, x_full, PURE_TAUS, d_full),
        0.0,
    )
    int_below_floor = np.maximum(floor - t_arr, 0.0)
    exp_mae = t_arr - mu + 2.0 * (int_below_floor + int_body + int_tail)
    return surv, exp_mae


def _margin_score(df: pl.DataFrame, t0: np.ndarray) -> np.ndarray:
    q90 = df["pred_q90"].to_numpy().astype(np.float64)
    q97 = df["pred_q97"].to_numpy().astype(np.float64)
    denom = np.maximum(q97 - q90, 5.0)
    return (t0 - q90) / denom


def fit_anchored_isotonic_model(
    df_fit: pl.DataFrame,
    t0_fit: np.ndarray,
    pay_times: np.ndarray | pl.Series,
    mask: np.ndarray | None = None,
    deltas: tuple[float, ...] = ACTION_DELTAS,
    n_bins: int = 4,
    severe_hours: float = 24.0,
) -> dict[str, Any]:
    """Fit anchored monotone probability curves P(Y <= T0 + delta) & P(Y <= T0 + delta + 24) by pay-day blocks."""
    idx = np.ones(df_fit.height, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    pt = pay_times.to_numpy() if isinstance(pay_times, pl.Series) else np.asarray(pay_times)
    days_all = pt.astype("datetime64[D]")

    y_all = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    pre_all = df_fit["pre_issue_hours"].to_numpy().astype(np.float64)
    lgs_all = df_fit["lgs_company_nm"].to_numpy()
    t0_all = np.asarray(t0_fit, dtype=np.float64)
    mscore_all = _margin_score(df_fit, t0_all)

    valid = idx & np.isfinite(y_all) & np.isfinite(t0_all) & (y_all > pre_all)
    y = y_all[valid]
    t0 = t0_all[valid]
    lgs = lgs_all[valid]
    days = days_all[valid]
    mscore = mscore_all[valid]

    delta_arr = np.asarray(deltas, dtype=np.float64)
    unique_days = np.sort(np.unique(days))

    def _fit_monotone_for_slice(mask_sl: np.ndarray) -> tuple[list[float], list[float]]:
        ys = y[mask_sl]
        ts = t0[mask_sl]
        ds = days[mask_sl]
        # Aggregate per payment-day block and run weighted IsotonicRegression across delta
        p_on_raw = []
        p_sv_raw = []
        weights_d = []
        day_masks = [ds == d for d in unique_days if np.any(ds == d)]
        for delta in delta_arr:
            on_rates = []
            sv_rates = []
            cnts = []
            for dm in day_masks:
                n_d = int(dm.sum())
                on_rates.append(float(np.mean(ys[dm] <= (ts[dm] + delta))))
                sv_rates.append(float(np.mean(ys[dm] <= (ts[dm] + delta + severe_hours))))
                cnts.append(float(n_d))
            w_tot = sum(cnts)
            p_on_raw.append(sum(r * c for r, c in zip(on_rates, cnts)) / w_tot)
            p_sv_raw.append(sum(r * c for r, c in zip(sv_rates, cnts)) / w_tot)
            weights_d.append(w_tot)
        iso_on = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True).fit_transform(delta_arr, p_on_raw, sample_weight=weights_d)
        iso_sv = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True).fit_transform(delta_arr, p_sv_raw, sample_weight=weights_d)
        # Guarantee P(Y <= T0 + delta + 24) >= P(Y <= T0 + delta)
        iso_sv = np.maximum(iso_sv, iso_on)
        return iso_on.tolist(), iso_sv.tolist()

    global_on, global_sv = _fit_monotone_for_slice(np.ones(len(y), dtype=bool))

    # Forward pay-day block consistency check within fitting window (each day >= day 2 scored by prior days)
    forward_brier_on: list[float] = []
    forward_brier_sv: list[float] = []
    if len(unique_days) >= 3:
        for d_idx in range(1, len(unique_days)):
            past_m = days < unique_days[d_idx]
            cur_m = days == unique_days[d_idx]
            if int(past_m.sum()) < 200 or int(cur_m.sum()) < 50:
                continue
            # Evaluate at delta = 0
            zero_i = int(np.argmin(np.abs(delta_arr)))
            p_on_cur = np.zeros(int(cur_m.sum()), dtype=np.float64)
            p_sv_cur = np.zeros(int(cur_m.sum()), dtype=np.float64)
            lgs_cur = lgs[cur_m]
            for g in set(lgs_cur.tolist()):
                mg_past = past_m & (lgs == g)
                mg_cur = lgs_cur == g
                if int(mg_past.sum()) >= 50:
                    pon_g = float(np.mean(y[mg_past] <= t0[mg_past]))
                    psv_g = float(np.mean(y[mg_past] <= (t0[mg_past] + severe_hours)))
                else:
                    pon_g = float(np.mean(y[past_m] <= t0[past_m]))
                    psv_g = float(np.mean(y[past_m] <= (t0[past_m] + severe_hours)))
                p_on_cur[mg_cur] = pon_g
                p_sv_cur[mg_cur] = psv_g
            forward_brier_on.append(float(np.mean((p_on_cur - (y[cur_m] <= t0[cur_m]).astype(float)) ** 2)))
            forward_brier_sv.append(float(np.mean((p_sv_cur - (y[cur_m] <= (t0[cur_m] + severe_hours)).astype(float)) ** 2)))
            _ = zero_i

    carriers_cfg: dict[str, Any] = {}
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        c_on, c_sv = _fit_monotone_for_slice(mg)
        ms_g = mscore[mg]
        edges = np.quantile(ms_g, np.linspace(0.0, 1.0, n_bins + 1)).tolist() if len(ms_g) >= n_bins * 50 else []
        bin_curves: list[dict[str, Any]] = []
        if len(edges) == n_bins + 1:
            for b in range(n_bins):
                if b == 0:
                    mb = mg & (mscore <= edges[b + 1])
                elif b == n_bins - 1:
                    mb = mg & (mscore > edges[b])
                else:
                    mb = mg & (mscore > edges[b]) & (mscore <= edges[b + 1])
                if int(mb.sum()) >= 100:
                    b_on, b_sv = _fit_monotone_for_slice(mb)
                    # Smooth shrinkage toward carrier curve
                    w_b = float(mb.sum()) / (float(mb.sum()) + 200.0)
                    b_on = (w_b * np.asarray(b_on) + (1.0 - w_b) * np.asarray(c_on)).tolist()
                    b_sv = (w_b * np.asarray(b_sv) + (1.0 - w_b) * np.asarray(c_sv)).tolist()
                    bin_curves.append({"p_ontime": b_on, "p_severe_ok": b_sv, "n": int(mb.sum())})
                else:
                    bin_curves.append({"p_ontime": list(c_on), "p_severe_ok": list(c_sv), "n": int(mb.sum())})
        carriers_cfg[str(g)] = {
            "n": int(mg.sum()),
            "p_ontime": c_on,
            "p_severe_ok": c_sv,
            "margin_edges": edges,
            "bins": bin_curves,
        }

    return {
        "deltas": delta_arr.tolist(),
        "severe_hours": float(severe_hours),
        "n_fit": int(len(y)),
        "n_pay_days": int(len(unique_days)),
        "forward_payday_brier_ontime": round(float(np.mean(forward_brier_on)), 6) if forward_brier_on else None,
        "forward_payday_brier_severe_ok": round(float(np.mean(forward_brier_sv)), 6) if forward_brier_sv else None,
        "global_fallback": {"p_ontime": global_on, "p_severe_ok": global_sv},
        "carriers": carriers_cfg,
    }


def eval_anchored_isotonic(
    df: pl.DataFrame,
    t0: np.ndarray,
    model: dict[str, Any],
    delta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate monotone (P(Y <= T0 + delta), P(Y <= T0 + delta + 24)) from anchored model."""
    deltas = np.asarray(model["deltas"], dtype=np.float64)
    lgs = df["lgs_company_nm"].to_numpy()
    mscore = _margin_score(df, np.asarray(t0, dtype=np.float64))

    p_on = np.empty(len(lgs), dtype=np.float64)
    p_sv = np.empty(len(lgs), dtype=np.float64)
    g_fb = model["global_fallback"]
    fb_on = float(np.interp(delta, deltas, g_fb["p_ontime"]))
    fb_sv = float(np.interp(delta, deltas, g_fb["p_severe_ok"]))
    p_on.fill(fb_on)
    p_sv.fill(fb_sv)

    for g, cfg in model["carriers"].items():
        mg = lgs == g
        if not np.any(mg):
            continue
        edges = cfg.get("margin_edges") or []
        bins = cfg.get("bins") or []
        if edges and len(bins) == len(edges) - 1:
            ms_g = mscore[mg]
            on_g = np.empty(len(ms_g), dtype=np.float64)
            sv_g = np.empty(len(ms_g), dtype=np.float64)
            for b, binfo in enumerate(bins):
                if b == 0:
                    mb = ms_g <= edges[b + 1]
                elif b == len(bins) - 1:
                    mb = ms_g > edges[b]
                else:
                    mb = (ms_g > edges[b]) & (ms_g <= edges[b + 1])
                if np.any(mb):
                    on_g[mb] = float(np.interp(delta, deltas, binfo["p_ontime"]))
                    sv_g[mb] = float(np.interp(delta, deltas, binfo["p_severe_ok"]))
            p_on[mg] = on_g
            p_sv[mg] = sv_g
        else:
            p_on[mg] = float(np.interp(delta, deltas, cfg["p_ontime"]))
            p_sv[mg] = float(np.interp(delta, deltas, cfg["p_severe_ok"]))

    p_on = np.clip(p_on, 0.0, 1.0)
    p_sv = np.clip(np.maximum(p_sv, p_on), 0.0, 1.0)
    return p_on, p_sv


def compute_brier_and_ece(
    y_ind: np.ndarray,
    prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier Score and quantile-binned ECE (10 equal-count bins)."""
    y = np.asarray(y_ind, dtype=np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return {"brier": 0.0, "ece": 0.0, "actual_rate": 0.0, "pred_rate": 0.0}
    brier = float(np.mean((p - y) ** 2))
    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]
    bins = np.array_split(np.arange(len(y_s)), min(n_bins, len(y_s)))
    ece = 0.0
    n = float(len(y_s))
    for idx_b in bins:
        if len(idx_b) == 0:
            continue
        ece += (len(idx_b) / n) * abs(float(np.mean(y_s[idx_b])) - float(np.mean(p_s[idx_b])))
    return {
        "brier": round(brier, 6),
        "ece": round(ece, 6),
        "actual_rate": round(float(np.mean(y)), 5),
        "pred_rate": round(float(np.mean(p)), 5),
    }
