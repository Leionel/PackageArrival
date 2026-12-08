"""Stage V5-0c: 直接双边界二分类风险对数重塑引擎 (Direct Dual-Boundary Risk-Logit Reshaping).

严格遵守红线 3（零特征穿越）与防过拟合原则：
  - 直接针对官方唯一计罚的两条边界 z_late = I(y > T) 与 z_sev = I(y - T > 24h) 训练 LogLoss 概率模型；
  - 拟合窗上的概率 (p_late, p_sev) 严格通过时序 2 折 OOF（可选历史前置窗增强）产生，确保 (gamma_r, gamma_s) 零过拟合；
  - 对无真实改善 (< gain_req_hours) 的服务商自动回退至 (0.0, 0.0) 零扰动。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from src.v5_decision import _weighted_mean, weighted_dual_shift


OPTIONAL_V5_RISK_COLS: tuple[str, ...] = (
    "sp_lstart_rec14_p90",
    "sp_lstart_drift_ratio",
    "sp_lc_rec14_p90",
    "sp_lwm_mhub90",
    "pre_issue_rel_ratio",
    "post_hist_prior_cnt_log1p",
    "aux_w_p90",
    "aux_l_p90",
    "aux_mhub_p90",
    "aux_mlm_p90",
    "aux_stage_sum_p90",
    "aux_m_share_ratio",
)


def resolve_optional_v5_risk_cols(
    meta_df: pl.DataFrame,
    aux_meta_df: pl.DataFrame | None = None,
) -> tuple[str, ...]:
    """Return ordered subset of optional V5 risk columns available in meta_df (and aux_meta_df)."""
    cols = set(meta_df.columns)
    if aux_meta_df is not None:
        cols &= set(aux_meta_df.columns)
    return tuple(c for c in OPTIONAL_V5_RISK_COLS if c in cols)


def build_risk_features(
    df_blend: pl.DataFrame,
    frames: dict[str, pl.DataFrame],
    meta_df: pl.DataFrame,
    t0: np.ndarray,
    carrier_list: list[str],
    optional_risk_cols: tuple[str, ...] | list[str] | None = None,
) -> np.ndarray:
    """Construct zero-leakage feature matrix for dual-boundary risk classifiers."""
    families = tuple(frames.keys())
    t0_arr = np.asarray(t0, dtype=np.float64)
    q97_mat = np.column_stack([frames[f]["pred_q97"].to_numpy().astype(np.float64) for f in families])
    q90_mat = np.column_stack([frames[f]["pred_q90"].to_numpy().astype(np.float64) for f in families])
    mu_mat = np.column_stack([frames[f]["pred_mean"].to_numpy().astype(np.float64) for f in families])

    q50 = df_blend["pred_q50"].to_numpy().astype(np.float64)
    q90 = df_blend["pred_q90"].to_numpy().astype(np.float64)
    q97 = df_blend["pred_q97"].to_numpy().astype(np.float64)
    q98 = df_blend["pred_q98"].to_numpy().astype(np.float64)
    q994 = df_blend["pred_q994"].to_numpy().astype(np.float64) if "pred_q994" in df_blend.columns else q98
    mu = df_blend["pred_mean"].to_numpy().astype(np.float64)
    pre = df_blend["pre_issue_hours"].to_numpy().astype(np.float64)

    lgs_id = pd.Categorical(
        df_blend["lgs_company_nm"].to_numpy(), categories=carrier_list
    ).codes.astype(np.float32)

    def _meta_num(col: str, default_val: float = 0.0) -> np.ndarray:
        if col in meta_df.columns:
            return meta_df[col].cast(pl.Float64).to_numpy()
        return np.full(df_blend.height, default_val, dtype=np.float64)

    if "issue_time" in meta_df.columns:
        issue_dow = meta_df["issue_time"].dt.weekday().to_numpy().astype(np.float64)
        issue_hour = meta_df["issue_time"].dt.hour().to_numpy().astype(np.float64)
    else:
        issue_dow = _meta_num("issue_dow", 1.0)
        issue_hour = _meta_num("issue_hour", 12.0)

    cols_list: list[np.ndarray] = [
        t0_arr,
        mu,
        q50,
        q90,
        q97,
        q98,
        q994,
        q97 - t0_arr,
        q90 - t0_arr,
        q994 - t0_arr,
        q97 - q50,
        q98 - q90,
        q90 - mu,
        np.std(q97_mat, axis=1),
        np.std(q90_mat, axis=1),
        np.std(mu_mat, axis=1),
    ]
    for j in range(len(families)):
        cols_list.append(q97_mat[:, j] - q97)

    cols_list.extend([
        pre,
        np.log1p(np.maximum(pre, 0.0)),
        _meta_num("weight", 500.0),
        _meta_num("pkg_goods_cnt", 1.0),
        issue_dow,
        issue_hour,
        _meta_num("business_tp", 2.0),
        _meta_num("route_cat", 1.0),
        _meta_num("mode_category", 3.0),
        _meta_num("combine_flag", 2.0),
        _meta_num("is_send_country_null", 1.0),
        _meta_num("stk_cate_tp_nm", 1.0),
        _meta_num("start_airport_cd", 1.0),
        _meta_num("end_airport_cd", 1.0),
        _meta_num("shpp_prvn_nm", 1.0),
        _meta_num("shpp_chnl", 1.0),
        lgs_id,
    ])
    opt_cols = resolve_optional_v5_risk_cols(meta_df) if optional_risk_cols is None else tuple(optional_risk_cols)
    for opt_c in opt_cols:
        cols_list.append(_meta_num(opt_c, np.nan))
    return np.column_stack(cols_list).astype(np.float32)


class _ConstantProbModel:
    def __init__(self, p: float) -> None:
        self.p = float(np.clip(p, 1e-6, 1.0 - 1e-6))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = np.full(len(X), self.p, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


def _fit_binary_clf(X: np.ndarray, y_bin: np.ndarray, clf_kw: dict[str, Any]) -> Any:
    uniq = np.unique(y_bin)
    if len(uniq) < 2:
        return _ConstantProbModel(float(np.mean(y_bin)))
    clf = HistGradientBoostingClassifier(**clf_kw)
    clf.fit(X, y_bin)
    return clf


def _temporal_two_fold_masks(meta_fit: pl.DataFrame, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    if "pay_time" in meta_fit.columns and n_rows >= 4:
        ts = meta_fit["pay_time"].to_numpy().astype("datetime64[s]").astype(np.int64)
        med = float(np.median(ts))
        m1 = ts <= med
        m2 = ~m1
        if np.any(m1) and np.any(m2):
            return m1, m2
    idx = np.arange(n_rows)
    m1 = (idx % 2) == 0
    return m1, ~m1


def _fit_oof_probs(
    X_fit: np.ndarray,
    z_fit: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    clf_kw: dict[str, Any],
    X_aux: np.ndarray | None = None,
    z_aux: np.ndarray | None = None,
) -> tuple[np.ndarray, Any]:
    oof = np.zeros(len(z_fit), dtype=np.float64)

    def _stack(X_part: np.ndarray, z_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if X_aux is not None and z_aux is not None and len(z_aux) > 0:
            return np.vstack([X_aux, X_part]), np.concatenate([z_aux, z_part])
        return X_part, z_part

    X_tr1, z_tr1 = _stack(X_fit[m2], z_fit[m2])
    c1 = _fit_binary_clf(X_tr1, z_tr1, clf_kw)
    oof[m1] = c1.predict_proba(X_fit[m1])[:, 1]

    X_tr2, z_tr2 = _stack(X_fit[m1], z_fit[m1])
    c2 = _fit_binary_clf(X_tr2, z_tr2, clf_kw)
    oof[m2] = c2.predict_proba(X_fit[m2])[:, 1]

    X_full, z_full = _stack(X_fit, z_fit)
    c_full = _fit_binary_clf(X_full, z_full, clf_kw)
    return oof, c_full


def _fit_one_round(
    df_fit: pl.DataFrame,
    frames_fit: dict[str, pl.DataFrame],
    meta_fit: pl.DataFrame,
    t_cur_fit: np.ndarray,
    targets: dict[str, dict[str, float]],
    carrier_list: list[str],
    v5_risk_cfg: dict[str, Any],
    aux_hist: dict[str, Any] | None,
    fit_weights: np.ndarray | None,
    severe_hours: float,
    min_rem_hours: float,
    max_pred_hours: float,
    round_idx: int,
    optional_risk_cols: tuple[str, ...] = (),
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None]:
    clf_kw = dict(
        max_iter=int(v5_risk_cfg.get("max_iter", 150)),
        max_depth=int(v5_risk_cfg.get("max_depth", 5)),
        learning_rate=float(v5_risk_cfg.get("learning_rate", 0.05)),
        min_samples_leaf=int(v5_risk_cfg.get("min_samples_leaf", 300)),
        l2_regularization=float(v5_risk_cfg.get("l2_regularization", 30.0)),
        random_state=int(v5_risk_cfg.get("seed", 2026)) + round_idx * 13,
    )
    logit_clip = float(v5_risk_cfg.get("logit_clip", 2.0))
    gr_grid = tuple(float(x) for x in v5_risk_cfg.get("gamma_r_grid", (0.0, 4.0, 8.0, 12.0, 18.0)))
    gs_grid = tuple(float(x) for x in v5_risk_cfg.get("gamma_s_grid", (0.0, 4.0, 8.0, 12.0, 18.0, 25.0)))
    gain_req = float(v5_risk_cfg.get("gain_req_hours", 0.15))

    y_fit = df_fit["y_total_hours"].to_numpy().astype(np.float64)
    lgs_fit = df_fit["lgs_company_nm"].to_numpy()
    pre_fit = df_fit["pre_issue_hours"].to_numpy().astype(np.float64)
    floor_fit = np.maximum(pre_fit + min_rem_hours, 0.5)
    w_all = np.ones(len(y_fit), dtype=np.float64) if fit_weights is None else np.asarray(fit_weights, dtype=np.float64)

    X_fit = build_risk_features(
        df_fit,
        frames_fit,
        meta_fit,
        t_cur_fit,
        carrier_list,
        optional_risk_cols=optional_risk_cols,
    )
    z_late_fit = (y_fit > t_cur_fit).astype(np.int32)
    z_sev_fit = ((y_fit - t_cur_fit) > severe_hours).astype(np.int32)

    X_aux = None
    z_late_aux = None
    z_sev_aux = None
    if aux_hist is not None:
        t_aux = np.asarray(aux_hist["t0"], dtype=np.float64)
        y_aux = aux_hist["df"]["y_total_hours"].to_numpy().astype(np.float64)
        X_aux = build_risk_features(
            aux_hist["df"],
            aux_hist["frames"],
            aux_hist["meta"],
            t_aux,
            carrier_list,
            optional_risk_cols=optional_risk_cols,
        )
        z_late_aux = (y_aux > t_aux).astype(np.int32)
        z_sev_aux = ((y_aux - t_aux) > severe_hours).astype(np.int32)

    m1, m2 = _temporal_two_fold_masks(meta_fit, len(y_fit))
    p_late_oof, clf_late = _fit_oof_probs(X_fit, z_late_fit, m1, m2, clf_kw, X_aux=X_aux, z_aux=z_late_aux)
    p_sev_oof, clf_sev = _fit_oof_probs(X_fit, z_sev_fit, m1, m2, clf_kw, X_aux=X_aux, z_aux=z_sev_aux)

    t_out_fit = np.empty_like(t_cur_fit)
    carrier_params: dict[str, dict[str, float]] = {}

    for g in carrier_list:
        mg = lgs_fit == g
        if not np.any(mg):
            continue
        yg = y_fit[mg]
        tg0 = t_cur_fit[mg]
        flg = floor_fit[mg]
        wg = w_all[mg]
        n_g = int(mg.sum())
        tgt = targets.get(g, {})
        r_star = float(tgt.get("r_star", 0.91))
        s_star = float(tgt.get("s_star", 0.023))

        mu_r = max(float(np.mean(p_late_oof[mg])), 1e-4)
        mu_s = max(float(np.mean(p_sev_oof[mg])), 1e-4)
        lr = np.clip(np.log(np.clip(p_late_oof[mg], 1e-4, 0.99) / mu_r), -logit_clip, logit_clip)
        ls = np.clip(np.log(np.clip(p_sev_oof[mg], 1e-4, 0.99) / mu_s), -logit_clip, logit_clip)

        # Baseline (0, 0) under weighted constraints; preserve tg0 anchor via delta_adj = sh - sh_base
        sh_base, _, _ = weighted_dual_shift(yg, tg0, flg, wg, r_star, s_star, severe_hours)
        tc_base = np.clip(np.maximum(flg, tg0 + sh_base), flg, max_pred_hours - 1e-4)
        m_base = _weighted_mean(tc_base, wg)

        reg_w = 0.005 * max(1.0, 15000.0 / float(max(n_g, 1)))
        best_obj = m_base
        best_cfg = (0.0, 0.0, 0.0)
        best_m = m_base

        for gr in gr_grid:
            for gs in gs_grid:
                if gr == 0.0 and gs == 0.0:
                    continue
                sc = tg0 + gr * lr + gs * ls
                sh, _, _ = weighted_dual_shift(yg, sc, flg, wg, r_star, s_star, severe_hours)
                tc = np.clip(np.maximum(flg, sc + sh), flg, max_pred_hours - 1e-4)
                m_val = _weighted_mean(tc, wg)
                obj = m_val + reg_w * (gr * gr + gs * gs)
                if obj < best_obj:
                    best_obj = obj
                    best_cfg = (gr, gs, float(sh - sh_base))
                    best_m = m_val

        # Gain gate: require real reduction of weighted mean promise >= gain_req_hours
        if best_m < m_base - gain_req:
            gr_sel, gs_sel, delta_adj = best_cfg
            t_out_fit[mg] = np.clip(
                np.maximum(flg, tg0 + gr_sel * lr + gs_sel * ls + delta_adj),
                flg,
                max_pred_hours - 1e-4,
            )
        else:
            gr_sel, gs_sel, delta_adj = 0.0, 0.0, 0.0
            t_out_fit[mg] = tg0.copy()

        carrier_params[g] = {
            "gamma_r": float(gr_sel),
            "gamma_s": float(gs_sel),
            "delta": float(delta_adj),
            "sh_base": float(sh_base),
            "mean_p_late": float(mu_r),
            "mean_p_sev": float(mu_s),
            "fit_T_mean_base": round(float(m_base), 4),
            "fit_T_mean_reshaped": round(float(_weighted_mean(t_out_fit[mg], wg)), 4),
        }

    t_out_aux = None
    if aux_hist is not None and X_aux is not None:
        p_la_aux = clf_late.predict_proba(X_aux)[:, 1]
        p_sv_aux = clf_sev.predict_proba(X_aux)[:, 1]
        t_aux0 = np.asarray(aux_hist["t0"], dtype=np.float64)
        lgs_aux = aux_hist["df"]["lgs_company_nm"].to_numpy()
        pre_aux = aux_hist["df"]["pre_issue_hours"].to_numpy().astype(np.float64)
        fl_aux = np.maximum(pre_aux + min_rem_hours, 0.5)
        t_out_aux = t_aux0.copy()
        for g, cp in carrier_params.items():
            ma = lgs_aux == g
            if not np.any(ma):
                continue
            lr_a = np.clip(np.log(np.clip(p_la_aux[ma], 1e-4, 0.99) / cp["mean_p_late"]), -logit_clip, logit_clip)
            ls_a = np.clip(np.log(np.clip(p_sv_aux[ma], 1e-4, 0.99) / cp["mean_p_sev"]), -logit_clip, logit_clip)
            t_out_aux[ma] = np.clip(
                np.maximum(fl_aux[ma], t_aux0[ma] + cp["gamma_r"] * lr_a + cp["gamma_s"] * ls_a + cp["delta"]),
                fl_aux[ma],
                max_pred_hours - 1e-4,
            )

    round_artifact = {
        "round": round_idx,
        "clf_late": clf_late,
        "clf_sev": clf_sev,
        "logit_clip": logit_clip,
        "carrier_params": carrier_params,
    }
    return round_artifact, t_out_fit, t_out_aux


def fit_dual_boundary_risk_reshaper(
    df_fit: pl.DataFrame,
    frames_fit: dict[str, pl.DataFrame],
    meta_fit: pl.DataFrame,
    t0_fit: np.ndarray,
    targets: dict[str, dict[str, float]],
    v5_risk_cfg: dict[str, Any] | None = None,
    aux_hist: dict[str, Any] | None = None,
    fit_weights: np.ndarray | None = None,
    severe_hours: float = 24.0,
    min_rem_hours: float = 1.0,
    max_pred_hours: float = 2160.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit 1-round or 2-round dual-boundary binary risk reshaper strictly OOF on df_fit."""
    rcfg = v5_risk_cfg or {}
    n_rounds = max(1, int(rcfg.get("n_rounds", 1)))
    carrier_list = sorted(set(df_fit["lgs_company_nm"].to_numpy().tolist()))
    opt_cols = resolve_optional_v5_risk_cols(
        meta_fit,
        aux_hist["meta"] if aux_hist is not None and "meta" in aux_hist else None,
    )

    t_cur = np.asarray(t0_fit, dtype=np.float64).copy()
    aux_cur = dict(aux_hist) if aux_hist is not None else None
    rounds_out: list[dict[str, Any]] = []

    for r_idx in range(1, n_rounds + 1):
        art_r, t_next, t_aux_next = _fit_one_round(
            df_fit=df_fit,
            frames_fit=frames_fit,
            meta_fit=meta_fit,
            t_cur_fit=t_cur,
            targets=targets,
            carrier_list=carrier_list,
            v5_risk_cfg=rcfg,
            aux_hist=aux_cur,
            fit_weights=fit_weights,
            severe_hours=severe_hours,
            min_rem_hours=min_rem_hours,
            max_pred_hours=max_pred_hours,
            round_idx=r_idx,
            optional_risk_cols=opt_cols,
        )
        rounds_out.append(art_r)
        t_cur = t_next
        if aux_cur is not None and t_aux_next is not None:
            aux_cur = {**aux_cur, "t0": t_aux_next}

    reshaper = {
        "method": "dual_boundary_risk_logit",
        "n_rounds": n_rounds,
        "carrier_list": carrier_list,
        "optional_risk_cols": list(opt_cols),
        "min_rem_hours": float(min_rem_hours),
        "max_pred_hours": float(max_pred_hours),
        "rounds": rounds_out,
    }
    return reshaper, t_cur


def apply_dual_boundary_risk_reshaper(
    df_target: pl.DataFrame,
    frames_target: dict[str, pl.DataFrame],
    meta_target: pl.DataFrame,
    t0_target: np.ndarray,
    reshaper: dict[str, Any],
) -> np.ndarray:
    """Apply frozen dual-boundary risk reshaper sequentially across rounds."""
    min_rem = float(reshaper.get("min_rem_hours", 1.0))
    max_h = float(reshaper.get("max_pred_hours", 2160.0))
    carrier_list = list(reshaper["carrier_list"])

    pre = df_target["pre_issue_hours"].to_numpy().astype(np.float64)
    floor = np.maximum(pre + min_rem, 0.5)
    lgs = df_target["lgs_company_nm"].to_numpy()
    t_cur = np.asarray(t0_target, dtype=np.float64).copy()
    opt_cols = tuple(reshaper.get("optional_risk_cols", ()))

    for art_r in reshaper["rounds"]:
        X_tg = build_risk_features(
            df_target,
            frames_target,
            meta_target,
            t_cur,
            carrier_list,
            optional_risk_cols=opt_cols,
        )
        p_late = art_r["clf_late"].predict_proba(X_tg)[:, 1]
        p_sev = art_r["clf_sev"].predict_proba(X_tg)[:, 1]
        logit_clip = float(art_r.get("logit_clip", 2.0))
        c_params = art_r["carrier_params"]

        t_next = t_cur.copy()
        for g, cp in c_params.items():
            mg = lgs == g
            if not np.any(mg):
                continue
            lr = np.clip(np.log(np.clip(p_late[mg], 1e-4, 0.99) / cp["mean_p_late"]), -logit_clip, logit_clip)
            ls = np.clip(np.log(np.clip(p_sev[mg], 1e-4, 0.99) / cp["mean_p_sev"]), -logit_clip, logit_clip)
            t_next[mg] = np.clip(
                np.maximum(floor[mg], t_cur[mg] + cp["gamma_r"] * lr + cp["gamma_s"] * ls + cp["delta"]),
                floor[mg],
                max_h - 1e-4,
            )
        t_cur = t_next

    return np.clip(t_cur, floor, max_h - 1e-4)
