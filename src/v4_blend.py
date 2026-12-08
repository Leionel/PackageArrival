"""Stage V4-2a: Carrier-regularized hierarchical blend weights on simplex.

Strictly zero-leakage:
  - Fitting and gamma selection use only rows with `train_mask == True` and
    internal temporal splits by `pay_times` within the fitting window.
  - Loss-normalized quadratic shrinkage pulls small-sample carriers toward `w_global`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize

FAMILIES: tuple[str, ...] = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
TAUS: dict[str, float] = {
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


def _common_quantile_cols(frames: dict[str, pl.DataFrame], families: tuple[str, ...]) -> list[str]:
    return [c for c in TAUS if all(c in frames[f].columns for f in families)]


def _head_loss(
    y: np.ndarray,
    pred: np.ndarray,
    tau: float | None,
    sample_weights: np.ndarray | None = None,
) -> float:
    res = y - pred
    loss_vec = (res * res) if tau is None else np.maximum(tau * res, (tau - 1.0) * res)
    if sample_weights is None:
        return float(np.mean(loss_vec))
    sw = np.asarray(sample_weights, dtype=np.float64)
    return float(np.sum(sw * loss_vec) / max(float(np.sum(sw)), 1e-12))


def _project_bounded_simplex(w: np.ndarray, max_weights: np.ndarray) -> np.ndarray:
    """Project non-negative vector onto {sum(w)=1, 0 <= w_j <= max_weights[j]}."""
    m = len(w)
    mw = np.clip(np.asarray(max_weights, dtype=np.float64), 0.0, 1.0)
    if float(np.sum(mw)) < 1.0 - 1e-9:
        raise ValueError(f"Infeasible max_weights sum={float(np.sum(mw)):.6f} < 1.0")
    out = np.clip(np.asarray(w, dtype=np.float64), 0.0, mw)
    for _ in range(25):
        diff = 1.0 - float(np.sum(out))
        if abs(diff) <= 1e-12:
            break
        if diff > 0.0:
            headroom = mw - out
            h_sum = float(np.sum(headroom))
            if h_sum <= 1e-12:
                break
            out = np.minimum(mw, out + diff * (headroom / h_sum))
        else:
            o_sum = float(np.sum(out))
            if o_sum <= 1e-12:
                out = mw / max(float(np.sum(mw)), 1e-12)
                break
            out = np.maximum(0.0, out + diff * (out / o_sum))
    out = np.clip(out, 0.0, mw)
    s = float(np.sum(out))
    return (out / s) if s > 1e-12 else (mw / max(float(np.sum(mw)), 1e-12))


def _resolve_max_weights(
    families: tuple[str, ...],
    max_family_weights: dict[str, float] | None,
) -> np.ndarray | None:
    if not max_family_weights:
        return None
    mw = np.array([float(max_family_weights.get(f, 1.0)) for f in families], dtype=np.float64)
    if float(np.sum(mw)) < 1.0 - 1e-9:
        raise ValueError(f"Infeasible max_family_weights for {families}: sum={float(np.sum(mw)):.6f} < 1.0")
    return mw


def _solve_simplex_weights(
    y: np.ndarray,
    p: np.ndarray,
    tau: float | None,
    w_prior: np.ndarray | None = None,
    reg_coeff: float = 0.0,
    max_weights: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    n, m = p.shape
    mw = np.ones(m, dtype=np.float64) if max_weights is None else np.clip(np.asarray(max_weights, dtype=np.float64), 0.0, 1.0)
    x0 = np.full(m, 1.0 / m, dtype=np.float64) if w_prior is None else np.asarray(w_prior, dtype=np.float64).copy()
    x0 = _project_bounded_simplex(x0, mw)

    if sample_weights is None:
        sw = np.full(n, 1.0 / max(float(n), 1.0), dtype=np.float64)
    else:
        sw_raw = np.maximum(np.asarray(sample_weights, dtype=np.float64), 0.0)
        sw_sum = float(np.sum(sw_raw))
        sw = (sw_raw / sw_sum) if sw_sum > 1e-12 else np.full(n, 1.0 / max(float(n), 1.0), dtype=np.float64)

    use_reg = (w_prior is not None) and (reg_coeff > 0.0)
    w_prior_proj = _project_bounded_simplex(np.asarray(w_prior, dtype=np.float64), mw) if w_prior is not None else x0
    base_loss = max(_head_loss(y, p @ x0, tau, sample_weights=sw), 1e-6) if use_reg else 1.0

    if tau is None:
        # O(m^2) weighted Gram form makes MSE optimization instantaneous regardless of sample count n
        gram = (p.T * sw) @ p
        proj = p.T @ (sw * y)
        y2 = float(np.dot(sw, y * y))

        def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            gw = gram @ w
            loss = max(0.0, y2 - 2.0 * float(np.dot(proj, w)) + float(np.dot(w, gw)))
            grad = 2.0 * (gw - proj)
            if use_reg:
                diff = w - w_prior_proj
                return (loss / base_loss) + reg_coeff * float(np.dot(diff, diff)), (grad / base_loss) + 2.0 * reg_coeff * diff
            return loss, grad
    else:
        t_val = float(tau)

        def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            res = y - (p @ w)
            neg = res < 0.0
            loss = float(np.sum(sw * np.where(neg, (t_val - 1.0) * res, t_val * res)))
            coeff = sw * np.where(neg, 1.0 - t_val, -t_val)
            grad = coeff @ p
            if use_reg:
                diff = w - w_prior_proj
                return (loss / base_loss) + reg_coeff * float(np.dot(diff, diff)), (grad / base_loss) + 2.0 * reg_coeff * diff
            return loss, grad

    bounds = [(0.0, float(mw[j])) for j in range(m)]
    res = minimize(
        obj_and_grad,
        x0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda _w: np.ones(m, dtype=np.float64)},
        options={"maxiter": 60, "ftol": 1e-6},
    )
    if res.success and np.isfinite(res.x).all():
        return _project_bounded_simplex(res.x, mw)
    return x0


def fit_global_blend_weights(
    frames: dict[str, pl.DataFrame],
    mask: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    max_family_weights: dict[str, float] | None = None,
) -> dict[str, list[float]]:
    """Fit global simplex blend weights per head via SLSQP (compatible with score_v4_s0)."""
    families = tuple(frames.keys())
    base = frames[families[0]]
    cols = _common_quantile_cols(frames, families)
    idx = np.ones(base.height, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if int(idx.sum()) < 10:
        raise ValueError(f"Too few fit rows for global blend: {int(idx.sum())}")

    mw = _resolve_max_weights(families, max_family_weights)
    sw = None if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)[idx]
    y = base["y_total_hours"].to_numpy().astype(np.float64)[idx]
    weights: dict[str, list[float]] = {}
    for col in ["pred_mean", *cols]:
        p = np.column_stack([frames[f][col].to_numpy().astype(np.float64)[idx] for f in families])
        w = _solve_simplex_weights(y, p, TAUS.get(col), max_weights=mw, sample_weights=sw)
        weights[col] = w.tolist()
    return weights


def _fit_per_carrier_given_gamma(
    cols: list[str],
    carrier_slices: dict[str, tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None]],
    carrier_counts: dict[str, int],
    n_bar: float,
    w_global: dict[str, list[float]],
    gamma: float,
    min_carrier_samples: int,
    max_weights: np.ndarray | None = None,
) -> dict[str, dict[str, list[float]]]:
    per_carrier: dict[str, dict[str, list[float]]] = {}
    for g, ng in carrier_counts.items():
        if ng < min_carrier_samples:
            per_carrier[g] = {col: list(w_global[col]) for col in ["pred_mean", *cols]}
            continue
        reg_coeff = float(gamma) * (n_bar / max(float(ng), 1.0))
        yg, p_g, sw_g = carrier_slices[g]
        cg_weights: dict[str, list[float]] = {}
        for col in ["pred_mean", *cols]:
            w_g = np.asarray(w_global[col], dtype=np.float64)
            w = _solve_simplex_weights(
                yg, p_g[col], TAUS.get(col), w_prior=w_g, reg_coeff=reg_coeff,
                max_weights=max_weights, sample_weights=sw_g,
            )
            cg_weights[col] = w.tolist()
        per_carrier[g] = cg_weights
    return per_carrier


def _temporal_split_masks(
    train_mask: np.ndarray,
    pay_times: np.ndarray | pl.Series,
    val_days_ratio: float = 4.0 / 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(pay_times, pl.Series):
        pt = pay_times.to_numpy()
    else:
        pt = np.asarray(pay_times)
    if len(pt) != len(train_mask):
        raise ValueError(f"pay_times length {len(pt)} != train_mask length {len(train_mask)}")

    fit_idx = np.flatnonzero(train_mask)
    ts = pt[fit_idx].astype("datetime64[s]").astype(np.int64)
    t_min = int(ts.min())
    t_max = int(ts.max())
    if t_max <= t_min:
        raise ValueError("Cannot perform temporal sub-split on constant pay_times")

    # Prefer calendar span split (e.g. first 5d fit / last 4d sub-val on 9d val_clean);
    # fall back to 55/45 quantile if span split leaves too few rows on either side.
    cutoff_sec = t_min + int(round((1.0 - val_days_ratio) * (t_max - t_min)))
    is_sub_tr = ts < cutoff_sec
    if int(is_sub_tr.sum()) < max(100, int(0.15 * len(ts))) or int((~is_sub_tr).sum()) < max(100, int(0.15 * len(ts))):
        cutoff_sec = int(np.quantile(ts, 1.0 - val_days_ratio))
        is_sub_tr = ts <= cutoff_sec

    sub_tr_mask = np.zeros_like(train_mask, dtype=bool)
    sub_va_mask = np.zeros_like(train_mask, dtype=bool)
    sub_tr_mask[fit_idx[is_sub_tr]] = True
    sub_va_mask[fit_idx[~is_sub_tr]] = True
    if not sub_tr_mask.any() or not sub_va_mask.any():
        raise ValueError("Temporal sub-split produced empty train or validation partition")
    return sub_tr_mask, sub_va_mask


def _prepare_carrier_slices(
    y: np.ndarray,
    lgs: np.ndarray,
    p_mats: dict[str, np.ndarray],
    cols: list[str],
    sample_weights: np.ndarray | None = None,
) -> tuple[dict[str, tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None]], dict[str, int], float]:
    carriers = sorted(set(lgs.tolist()))
    carrier_counts = {str(g): int((lgs == g).sum()) for g in carriers}
    n_bar = float(len(y)) / max(len(carriers), 1)
    slices: dict[str, tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None]] = {}
    for g in carriers:
        mg = lgs == g
        sw_g = None if sample_weights is None else sample_weights[mg]
        slices[str(g)] = (y[mg], {col: p_mats[col][mg] for col in ["pred_mean", *cols]}, sw_g)
    return slices, carrier_counts, n_bar


def fit_carrier_shrinkage_blend_weights(
    frames: dict[str, pl.DataFrame],
    train_mask: np.ndarray | None,
    pay_times: np.ndarray | pl.Series,
    gammas: tuple[float, ...] = (0.05, 0.2, 0.5, 1.5, 5.0),
    min_carrier_samples: int = 500,
) -> dict[str, Any]:
    """Select gamma via internal pay_time split within train_mask, then refit on all train_mask."""
    families = tuple(frames.keys())
    base = frames[families[0]]
    cols = _common_quantile_cols(frames, families)
    tr_mask = np.ones(base.height, dtype=bool) if train_mask is None else np.asarray(train_mask, dtype=bool)
    if int(tr_mask.sum()) < 200:
        raise ValueError(f"Too few fit rows for hierarchical blend: {int(tr_mask.sum())}")

    sub_tr_mask, sub_va_mask = _temporal_split_masks(tr_mask, pay_times)

    y_all = base["y_total_hours"].to_numpy().astype(np.float64)
    lgs_all = base["lgs_company_nm"].to_numpy()
    p_mats_sub_tr = {
        col: np.column_stack([frames[f][col].to_numpy().astype(np.float64)[sub_tr_mask] for f in families])
        for col in ["pred_mean", *cols]
    }
    w_global_sub = fit_global_blend_weights(frames, sub_tr_mask)
    slices_sub_tr, counts_sub_tr, n_bar_sub = _prepare_carrier_slices(
        y_all[sub_tr_mask], lgs_all[sub_tr_mask], p_mats_sub_tr, cols
    )

    # Precompute sub_va matrices once for fast CV across gammas
    y_sub_va = y_all[sub_va_mask]
    lgs_sub_va = lgs_all[sub_va_mask]
    pre_sub_va = base["pre_issue_hours"].to_numpy().astype(np.float64)[sub_va_mask]
    p_mats_sub_va = {
        col: np.column_stack([frames[f][col].to_numpy().astype(np.float64)[sub_va_mask] for f in families])
        for col in ["pred_mean", *cols]
    }
    va_carrier_masks = {str(g): (lgs_sub_va == g) for g in set(lgs_sub_va.tolist())}

    def eval_on_sub_va(per_carrier_w: dict[str, dict[str, list[float]]]) -> dict[str, float]:
        preds: dict[str, np.ndarray] = {}
        for col in ["pred_mean", *cols]:
            p_mat = p_mats_sub_va[col]
            out_c = p_mat @ np.asarray(w_global_sub[col], dtype=np.float64)
            for g, mg in va_carrier_masks.items():
                cw = per_carrier_w.get(g)
                if cw is not None and col in cw:
                    out_c[mg] = p_mat[mg] @ np.asarray(cw[col], dtype=np.float64)
            preds[col] = out_c
        floor = pre_sub_va + 1.0
        preds["pred_mean"] = np.maximum(preds["pred_mean"], floor)
        prev = floor
        for col in cols:
            prev = np.maximum(preds[col], prev)
            preds[col] = prev
        if "pred_q90" in cols:
            i90 = cols.index("pred_q90")
            prev = preds["pred_mean"] + 0.1
            for col in cols[i90:]:
                prev = np.maximum(preds[col], prev)
                preds[col] = prev
        return {col: _head_loss(y_sub_va, preds[col], TAUS.get(col)) for col in ["pred_mean", *cols]}

    base_va_losses = {col: max(v, 1e-6) for col, v in eval_on_sub_va({}).items()}
    gamma_cv_scores: dict[str, float] = {}
    best_gamma = float(gammas[0])
    best_score = float("inf")
    for g_val in gammas:
        pc_sub = _fit_per_carrier_given_gamma(
            cols, slices_sub_tr, counts_sub_tr, n_bar_sub, w_global_sub, float(g_val), min_carrier_samples
        )
        losses = eval_on_sub_va(pc_sub)
        score = float(np.mean([losses[col] / base_va_losses[col] for col in ["pred_mean", *cols]]))
        gamma_cv_scores[str(g_val)] = round(score, 6)
        if score < best_score - 1e-12:
            best_score = score
            best_gamma = float(g_val)

    w_global = fit_global_blend_weights(frames, tr_mask)
    p_mats_tr = {
        col: np.column_stack([frames[f][col].to_numpy().astype(np.float64)[tr_mask] for f in families])
        for col in ["pred_mean", *cols]
    }
    slices_tr, carrier_counts, n_bar = _prepare_carrier_slices(
        y_all[tr_mask], lgs_all[tr_mask], p_mats_tr, cols
    )
    per_carrier = _fit_per_carrier_given_gamma(
        cols, slices_tr, carrier_counts, n_bar, w_global, best_gamma, min_carrier_samples
    )

    return {
        "families": list(families),
        "cols": cols,
        "w_global": w_global,
        "per_carrier_weights": per_carrier,
        "chosen_gamma": best_gamma,
        "gamma_cv_scores": gamma_cv_scores,
        "n_fit": int(tr_mask.sum()),
        "n_sub_train": int(sub_tr_mask.sum()),
        "n_sub_val": int(sub_va_mask.sum()),
        "n_bar": round(n_bar, 2),
        "min_carrier_samples": int(min_carrier_samples),
        "carrier_counts": carrier_counts,
    }


def fit_multi_window_carrier_blend_weights(
    window_frames: list[dict[str, pl.DataFrame]],
    window_pay_times: list[np.ndarray | pl.Series],
    window_weights: tuple[float, ...] | list[float] | None = None,
    train_masks: list[np.ndarray | None] | None = None,
    gammas: tuple[float, ...] = (0.05, 0.2, 0.5, 1.5, 5.0),
    min_carrier_samples: int = 500,
    max_family_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Fit carrier-regularized blend across multiple windows with optional per-family weight caps."""
    if not window_frames or len(window_frames) != len(window_pay_times):
        raise ValueError("window_frames and window_pay_times must be non-empty and of equal length")
    k_win = len(window_frames)
    if window_weights is None:
        w_wins = [1.0 / k_win] * k_win
    else:
        if len(window_weights) != k_win:
            raise ValueError(f"window_weights length {len(window_weights)} != {k_win}")
        w_sum = max(float(sum(window_weights)), 1e-12)
        w_wins = [float(x) / w_sum for x in window_weights]

    families = tuple(window_frames[0].keys())
    cols = _common_quantile_cols(window_frames[0], families)
    mw = _resolve_max_weights(families, max_family_weights)

    keep_cols = ["pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours", "pred_mean", *cols]
    cat_frames: dict[str, list[pl.DataFrame]] = {f: [] for f in families}
    tr_masks_list: list[np.ndarray] = []
    sw_list: list[np.ndarray] = []
    pt_list: list[np.ndarray] = []
    win_idx_list: list[np.ndarray] = []

    for idx_w, (fr_dict, pt_in) in enumerate(zip(window_frames, window_pay_times)):
        base_w = fr_dict[families[0]]
        n_w = base_w.height
        m_w = np.ones(n_w, dtype=bool) if (train_masks is None or train_masks[idx_w] is None) else np.asarray(train_masks[idx_w], dtype=bool)
        n_eff = max(int(m_w.sum()), 1)
        per_row_w = w_wins[idx_w] / float(n_eff)
        sw_w = np.where(m_w, per_row_w, 0.0).astype(np.float64)

        pt_arr = pt_in.to_numpy() if isinstance(pt_in, pl.Series) else np.asarray(pt_in)
        if len(pt_arr) != n_w:
            raise ValueError(f"Window {idx_w} pay_times length {len(pt_arr)} != {n_w}")

        for f in families:
            cat_frames[f].append(fr_dict[f].select([c for c in keep_cols if c in fr_dict[f].columns]))
        tr_masks_list.append(m_w)
        sw_list.append(sw_w)
        pt_list.append(pt_arr)
        win_idx_list.append(np.full(n_w, idx_w, dtype=np.int32))

    merged_frames = {f: pl.concat(cat_frames[f], how="vertical_relaxed") for f in families}
    tr_mask = np.concatenate(tr_masks_list)
    sw_all = np.concatenate(sw_list)
    pt_all = np.concatenate(pt_list)
    win_idx_all = np.concatenate(win_idx_list)
    if int(tr_mask.sum()) < 200:
        raise ValueError(f"Too few fit rows for multi-window blend: {int(tr_mask.sum())}")

    # Internal temporal CV on the latest window (with earlier windows included in sub_tr)
    latest_mask = tr_mask & (win_idx_all == (k_win - 1))
    latest_sub_tr, sub_va_mask = _temporal_split_masks(latest_mask, pt_all)
    sub_tr_mask = (tr_mask & (win_idx_all < (k_win - 1))) | latest_sub_tr

    base = merged_frames[families[0]]
    y_all = base["y_total_hours"].to_numpy().astype(np.float64)
    lgs_all = base["lgs_company_nm"].to_numpy()
    p_mats_sub_tr = {
        col: np.column_stack([merged_frames[f][col].to_numpy().astype(np.float64)[sub_tr_mask] for f in families])
        for col in ["pred_mean", *cols]
    }
    w_global_sub = fit_global_blend_weights(
        merged_frames, sub_tr_mask, sample_weights=sw_all, max_family_weights=max_family_weights
    )
    slices_sub_tr, counts_sub_tr, n_bar_sub = _prepare_carrier_slices(
        y_all[sub_tr_mask], lgs_all[sub_tr_mask], p_mats_sub_tr, cols, sample_weights=sw_all[sub_tr_mask]
    )

    y_sub_va = y_all[sub_va_mask]
    lgs_sub_va = lgs_all[sub_va_mask]
    pre_sub_va = base["pre_issue_hours"].to_numpy().astype(np.float64)[sub_va_mask]
    p_mats_sub_va = {
        col: np.column_stack([merged_frames[f][col].to_numpy().astype(np.float64)[sub_va_mask] for f in families])
        for col in ["pred_mean", *cols]
    }
    va_carrier_masks = {str(g): (lgs_sub_va == g) for g in set(lgs_sub_va.tolist())}

    def eval_on_sub_va(per_carrier_w: dict[str, dict[str, list[float]]]) -> dict[str, float]:
        preds: dict[str, np.ndarray] = {}
        for col in ["pred_mean", *cols]:
            p_mat = p_mats_sub_va[col]
            out_c = p_mat @ np.asarray(w_global_sub[col], dtype=np.float64)
            for g, mg in va_carrier_masks.items():
                cw = per_carrier_w.get(g)
                if cw is not None and col in cw:
                    out_c[mg] = p_mat[mg] @ np.asarray(cw[col], dtype=np.float64)
            preds[col] = out_c
        floor = pre_sub_va + 1.0
        preds["pred_mean"] = np.maximum(preds["pred_mean"], floor)
        prev = floor
        for col in cols:
            prev = np.maximum(preds[col], prev)
            preds[col] = prev
        if "pred_q90" in cols:
            i90 = cols.index("pred_q90")
            prev = preds["pred_mean"] + 0.1
            for col in cols[i90:]:
                prev = np.maximum(preds[col], prev)
                preds[col] = prev
        return {col: _head_loss(y_sub_va, preds[col], TAUS.get(col)) for col in ["pred_mean", *cols]}

    base_va_losses = {col: max(v, 1e-6) for col, v in eval_on_sub_va({}).items()}
    gamma_cv_scores: dict[str, float] = {}
    best_gamma = float(gammas[0])
    best_score = float("inf")
    for g_val in gammas:
        pc_sub = _fit_per_carrier_given_gamma(
            cols, slices_sub_tr, counts_sub_tr, n_bar_sub, w_global_sub,
            float(g_val), min_carrier_samples, max_weights=mw,
        )
        losses = eval_on_sub_va(pc_sub)
        score = float(np.mean([losses[col] / base_va_losses[col] for col in ["pred_mean", *cols]]))
        gamma_cv_scores[str(g_val)] = round(score, 6)
        if score < best_score - 1e-12:
            best_score = score
            best_gamma = float(g_val)

    w_global = fit_global_blend_weights(
        merged_frames, tr_mask, sample_weights=sw_all, max_family_weights=max_family_weights
    )
    p_mats_tr = {
        col: np.column_stack([merged_frames[f][col].to_numpy().astype(np.float64)[tr_mask] for f in families])
        for col in ["pred_mean", *cols]
    }
    slices_tr, carrier_counts, n_bar = _prepare_carrier_slices(
        y_all[tr_mask], lgs_all[tr_mask], p_mats_tr, cols, sample_weights=sw_all[tr_mask]
    )
    per_carrier = _fit_per_carrier_given_gamma(
        cols, slices_tr, carrier_counts, n_bar, w_global, best_gamma, min_carrier_samples, max_weights=mw
    )

    return {
        "families": list(families),
        "cols": cols,
        "w_global": w_global,
        "per_carrier_weights": per_carrier,
        "chosen_gamma": best_gamma,
        "gamma_cv_scores": gamma_cv_scores,
        "window_weights": [round(x, 6) for x in w_wins],
        "max_family_weights": max_family_weights or {},
        "n_fit": int(tr_mask.sum()),
        "n_sub_train": int(sub_tr_mask.sum()),
        "n_sub_val": int(sub_va_mask.sum()),
        "n_bar": round(n_bar, 2),
        "min_carrier_samples": int(min_carrier_samples),
        "carrier_counts": carrier_counts,
    }


def apply_carrier_blend_weights(
    frames: dict[str, pl.DataFrame],
    spec: dict[str, Any],
) -> pl.DataFrame:
    """Apply global or per-carrier blend weights with vectorized monotonicity & floor."""
    if "w_global" in spec:
        families = tuple(spec.get("families", frames.keys()))
        w_global = spec["w_global"]
        per_carrier = spec.get("per_carrier_weights", {}) or {}
        cols = list(spec.get("cols") or _common_quantile_cols(frames, families))
    else:
        families = tuple(frames.keys())
        w_global = spec
        per_carrier = {}
        cols = _common_quantile_cols(frames, families)

    base = frames[families[0]]
    lgs = base["lgs_company_nm"].to_numpy()
    pre = base["pre_issue_hours"].to_numpy().astype(np.float64)

    result: dict[str, np.ndarray] = {}
    for col in ["pred_mean", *cols]:
        p_mat = np.column_stack([frames[f][col].to_numpy().astype(np.float64) for f in families])
        wg = np.asarray(w_global[col], dtype=np.float64)
        pred_col = p_mat @ wg
        for g, cw in per_carrier.items():
            if col not in cw:
                continue
            mg = lgs == g
            if np.any(mg):
                pred_col[mg] = p_mat[mg] @ np.asarray(cw[col], dtype=np.float64)
        result[col] = pred_col

    floor = pre + 1.0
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

    meta_cols = [c for c in ("pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours") if c in base.columns]
    return base.select(meta_cols).with_columns(
        [pl.Series(col, vals) for col, vals in result.items()]
    )
