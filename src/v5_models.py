"""Stage V5-2: Six specialized heterogeneous model families + Per-Carrier Residual Experts.

Families:
  1. xgb_spec         : 3+1 decoupled XGBoost CUDA heads (body / mid / q97_solo / ext)
  2. xgb_log_spec     : log1p(y_rem) lossguide leaf-wise XGBoost CUDA decoupled heads
  3. cat_gpu_full     : 100% full-row CatBoost CUDA GPU RMSE + 7 single Quantile heads + log1p interp
  4. lgb_spec         : LightGBM multi-core leaf-wise (num_leaves=127) Huber + 7 anchors + log1p interp
  5. xgb_aft_carrier  : Separate-scale survival:aft (LSP_0004 vs rest) + KM-IPCW LogRes calibration
  6. res_carrier_spec : Per-carrier 2-fold OOF CV residual trees on val_mask base_margin (5 major carriers)
"""

from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError:
    lgb = None  # type: ignore[assignment]

try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]

try:
    from catboost import CatBoostRegressor, Pool
except ImportError:
    CatBoostRegressor = None  # type: ignore[assignment]
    Pool = None  # type: ignore[assignment]

from src.sync_checkpoint import probe_hardware
from src.train_opt_suite import (
    QUANTILE_COL_NAMES_V3,
    QUANTILE_GRID_V3,
    _build_or_load_aft_matrix,
    _make_cat_dataframe,
    _make_tree_dataframe,
    apply_km_ipcw_logres_table,
    enforce_monotonic_grid,
    fit_km_ipcw_logres_table,
    pinball_loss,
)

ANCHOR_TAUS_V5 = (0.50, 0.85, 0.90, 0.95, 0.97, 0.98, 0.994)


def _interp_anchors_log1p_to_v3(raw_anchor_space: np.ndarray, anchor_taus: tuple[float, ...], in_log_space: bool) -> np.ndarray:
    """Monotonically interpolate anchor quantiles in log1p space to full 11-quantile QUANTILE_GRID_V3."""
    if in_log_space:
        anc = np.maximum.accumulate(raw_anchor_space, axis=1)
    else:
        anc = np.maximum.accumulate(np.log1p(np.maximum(raw_anchor_space, 0.05)), axis=1)

    a_arr = np.array(anchor_taus, dtype=np.float64)
    q_log = np.empty((len(anc), len(QUANTILE_GRID_V3)), dtype=np.float64)
    for j, t_val in enumerate(QUANTILE_GRID_V3):
        if t_val in anchor_taus:
            q_log[:, j] = anc[:, anchor_taus.index(t_val)]
        else:
            k = int(np.searchsorted(a_arr, t_val)) - 1
            k = max(0, min(k, len(a_arr) - 2))
            w_lin = (t_val - a_arr[k]) / (a_arr[k + 1] - a_arr[k])
            q_log[:, j] = (1.0 - w_lin) * anc[:, k] + w_lin * anc[:, k + 1]
    return np.clip(np.expm1(q_log), 0.5, 2000.0)


def get_early_stop_mask(bundle: dict[str, Any], seed: int, frac: float = 0.10, salt: int = 0) -> np.ndarray:
    """Return temporal last-`frac` holdout mask when enabled & timestamps exist, else deterministic random mask."""
    n = len(bundle["y_tr_rem"])
    use_temp = bool(bundle.get("recipe", {}).get("temporal_early_stop", True))
    pay_ts = bundle.get("tr_pay_ts")
    if use_temp and pay_ts is not None and len(pay_ts) == n:
        q_cut = np.quantile(pay_ts, 1.0 - frac)
        m = pay_ts >= q_cut
        if 0.04 <= float(np.mean(m)) <= 0.25:
            return m
    rng = np.random.default_rng(seed + salt)
    return rng.random(n) < 0.08


def _assemble_v5_output(
    pre: np.ndarray,
    pred_mu: np.ndarray,
    pred_qs: np.ndarray,
) -> dict[str, Any]:
    mu_clean = np.clip(np.nan_to_num(pred_mu, nan=120.0, posinf=2000.0, neginf=0.5), 0.5, 2000.0)
    qs_clean = np.clip(np.nan_to_num(pred_qs, nan=150.0, posinf=2000.0, neginf=0.5), 0.5, 2000.0)
    mu, q_mat, cross = enforce_monotonic_grid(pre + mu_clean, pre[:, None] + qs_clean, QUANTILE_GRID_V3, pre + 1.0)
    out: dict[str, Any] = {"pred_mean": mu, "raw_cross": cross}
    for j, cname in enumerate(QUANTILE_COL_NAMES_V3):
        out[cname] = q_mat[:, j]
    return out


def _fit_xgb_group(
    X_tr_fit: pd.DataFrame,
    X_va_fit: pd.DataFrame,
    y_tr_sl: np.ndarray,
    y_va_sl: np.ndarray,
    w_tr_fit: np.ndarray | None,
    w_va_fit: np.ndarray | None,
    obj: str,
    common_params: dict[str, Any],
    n_estimators: int,
    extra_kw: dict[str, Any],
    tag: str,
) -> Any:
    fit_kw: dict[str, Any] = {"eval_set": [(X_va_fit, y_va_sl)], "verbose": 300}
    if w_tr_fit is not None:
        fit_kw["sample_weight"] = w_tr_fit
        fit_kw["sample_weight_eval_set"] = [w_va_fit]
    try:
        m = xgb.XGBRegressor(objective=obj, n_estimators=n_estimators, **common_params, **extra_kw)
        m.fit(X_tr_fit, y_tr_sl, **fit_kw)
        return m
    except Exception as exc:
        if common_params["device"] == "cuda":
            print(f"[{tag} WARN] CUDA {obj} failed ({exc}), fallback to CPU...", flush=True)
            common_params["device"] = "cpu"
            m = xgb.XGBRegressor(objective=obj, n_estimators=n_estimators, **common_params, **extra_kw)
            m.fit(X_tr_fit, y_tr_sl, **fit_kw)
            return m
        raise


def _run_xgb_spec_core(
    bundle: dict[str, Any],
    seed: int = 2026,
    n_estimators: int = 1800,
    max_depth: int = 7,
    log_target: bool = False,
    lossguide: bool = False,
    max_leaves: int = 95,
    min_child_weight: int = 150,
    colsample_bytree: float = 0.70,
    learning_rate: float = 0.035,
    reg_lambda: float = 25.0,
    return_val_preds: bool = False,
    free_bundle_inputs: bool = False,
) -> dict[str, Any]:
    """V5-2 decoupled 3+1 XGBoost trainer (body / mid / solo q97 / ext)."""
    if xgb is None:
        raise ImportError("xgboost is required for xgb_spec / xgb_log_spec")
    t0 = time.time()
    tag = "V5-XGB-LOG-SPEC" if log_target else "V5-XGB-SPEC"
    hw = probe_hardware()
    device = "cuda" if hw["gpu_available"] else "cpu"
    n_jobs = int(hw["cpu_count"])

    y_tr = bundle["y_tr_rem"]
    w_tr = bundle["w_tr"]
    val_mask = get_early_stop_mask(bundle, seed, frac=0.10, salt=(101 if log_target else 0))
    tr_mask = ~val_mask
    use_w = not np.allclose(w_tr, 1.0)
    w_tr_fit = w_tr[tr_mask] if use_w else None
    w_va_fit = w_tr[val_mask] if use_w else None

    X_va_fit = _make_tree_dataframe(
        bundle["X_tr_num"][val_mask], bundle["X_tr_cat"][val_mask],
        bundle["num_cols"], bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"],
        as_pandas_cat=True, copy=False,
    )
    X_tr_num_sl = bundle["X_tr_num"][tr_mask]
    X_tr_cat_sl = bundle["X_tr_cat"][tr_mask]
    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
        gc.collect()
    X_tr_fit = _make_tree_dataframe(
        X_tr_num_sl, X_tr_cat_sl,
        bundle["num_cols"], bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"],
        as_pandas_cat=True, copy=False,
    )
    del X_tr_num_sl, X_tr_cat_sl
    X_tg = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"],
        bundle["num_cols"], bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"],
        as_pandas_cat=True, copy=False,
    )
    if free_bundle_inputs:
        bundle.pop("X_tg_num", None)
        bundle.pop("X_tg_cat", None)
        gc.collect()

    common_params: dict[str, Any] = dict(
        tree_method="hist",
        device=device,
        n_jobs=n_jobs,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        learning_rate=learning_rate,
        subsample=0.80,
        colsample_bytree=colsample_bytree,
        reg_alpha=5.0,
        reg_lambda=reg_lambda,
        max_bin=256,
        enable_categorical=True,
        max_cat_to_onehot=8,
        random_state=seed,
        early_stopping_rounds=50,
    )
    if lossguide:
        common_params["grow_policy"] = "lossguide"
        common_params["max_leaves"] = int(max_leaves)

    print(f"[{tag}] Start ({device}, depth={max_depth}, lossguide={lossguide}, n_tr={int(tr_mask.sum()):,})...", flush=True)
    m_mean = _fit_xgb_group(
        X_tr_fit, X_va_fit, y_tr[tr_mask], y_tr[val_mask], w_tr_fit, w_va_fit,
        "reg:squarederror", common_params, n_estimators, {}, tag,
    )
    pred_mu = m_mean.predict(X_tg).astype(np.float64)
    val_mu = m_mean.predict(X_va_fit).astype(np.float64) if return_val_preds else None
    del m_mean
    gc.collect()

    y_q_src = np.log1p(np.maximum(y_tr, 0.5)).astype(np.float32) if log_target else y_tr
    head_groups: list[tuple[str, tuple[float, ...]]] = [
        ("body", (0.50, 0.75, 0.85)),
        ("mid", (0.90, 0.93, 0.95)),
        ("q97_solo", (0.97,)),
        ("ext", (0.98, 0.988, 0.994)),
    ]

    pred_qs = np.empty((len(X_tg), len(QUANTILE_GRID_V3)), dtype=np.float64)
    val_qs = np.empty((len(X_va_fit), len(QUANTILE_GRID_V3)), dtype=np.float64) if return_val_preds else None
    idx_map = {t: j for j, t in enumerate(QUANTILE_GRID_V3)}

    for g_name, taus_g in head_groups:
        tg_start = time.time()
        q_extra: dict[str, Any] = {"quantile_alpha": np.array(taus_g, dtype=np.float32)}
        if log_target:
            # Cap single-tree log-space step only on quantile heads (never on raw-hour MSE mean head)
            q_extra["max_delta_step"] = 0.5
        mq = _fit_xgb_group(
            X_tr_fit, X_va_fit, y_q_src[tr_mask], y_q_src[val_mask], w_tr_fit, w_va_fit,
            "reg:quantileerror", common_params, n_estimators,
            q_extra, tag,
        )
        p_g = mq.predict(X_tg).astype(np.float64)
        if p_g.ndim == 1:
            p_g = p_g[:, None]
        for k, t_val in enumerate(taus_g):
            pred_qs[:, idx_map[t_val]] = p_g[:, k]
        if return_val_preds and val_qs is not None:
            v_g = mq.predict(X_va_fit).astype(np.float64)
            if v_g.ndim == 1:
                v_g = v_g[:, None]
            for k, t_val in enumerate(taus_g):
                val_qs[:, idx_map[t_val]] = v_g[:, k]
        print(f"[{tag}] group={g_name} {list(taus_g)} best_iter={getattr(mq, 'best_iteration', -1)} ({time.time()-tg_start:.1f}s)", flush=True)
        del mq
        gc.collect()

    del X_tr_fit, X_va_fit, X_tg
    gc.collect()

    if log_target:
        def _safe_expm1(arr: np.ndarray) -> np.ndarray:
            safe_log = np.clip(np.nan_to_num(arr, nan=np.log1p(150.0), posinf=8.0, neginf=0.0), 0.0, 8.0)
            return np.clip(np.expm1(safe_log), 0.5, 2000.0)

        pred_qs = _safe_expm1(pred_qs)
        if val_qs is not None:
            val_qs = _safe_expm1(val_qs)

    out = _assemble_v5_output(bundle["pre_tg"], pred_mu, pred_qs)
    print(f"[{tag} DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={out['raw_cross']*100:.2f}%", flush=True)
    if return_val_preds and val_qs is not None and val_mu is not None:
        out["val_mask"] = val_mask
        out["val_rem_mean"] = val_mu.astype(np.float32)
        out["val_rem_q90"] = val_qs[:, idx_map[0.90]].astype(np.float32)
        out["val_rem_q97"] = val_qs[:, idx_map[0.97]].astype(np.float32)
        out["val_rem_q98"] = val_qs[:, idx_map[0.98]].astype(np.float32)
    return out


def train_family_xgb_spec(
    bundle: dict[str, Any], seed: int = 2026, n_estimators: int = 1800, max_depth: int = 7,
    return_val_preds: bool = False, free_bundle_inputs: bool = False,
) -> dict[str, Any]:
    return _run_xgb_spec_core(
        bundle, seed=seed, n_estimators=n_estimators, max_depth=max_depth,
        log_target=False, lossguide=False, min_child_weight=150, colsample_bytree=0.70,
        return_val_preds=return_val_preds, free_bundle_inputs=free_bundle_inputs,
    )


def train_family_xgb_log_spec(
    bundle: dict[str, Any], seed: int = 2026, n_estimators: int = 1800, max_depth: int = 10,
    max_leaves: int = 95, return_val_preds: bool = False, free_bundle_inputs: bool = False,
) -> dict[str, Any]:
    return _run_xgb_spec_core(
        bundle, seed=seed, n_estimators=n_estimators, max_depth=max_depth,
        log_target=True, lossguide=True, max_leaves=max_leaves, min_child_weight=180, colsample_bytree=0.65,
        return_val_preds=return_val_preds, free_bundle_inputs=free_bundle_inputs,
    )


def train_family_cat_gpu_full(
    bundle: dict[str, Any],
    seed: int = 2026,
    iterations: int = 1800,
    depth: int = 7,
    learning_rate: float = 0.05,
    l2_leaf_reg: float = 12.0,
    border_count: int = 254,
    od_wait: int = 60,
    return_val_preds: bool = False,
    free_bundle_inputs: bool = False,
) -> dict[str, Any]:
    """V5-2: 100% full-row CatBoost CUDA GPU RMSE + 7 single Quantile anchors + log1p interp."""
    if CatBoostRegressor is None or Pool is None:
        raise ImportError("catboost is required for cat_gpu_full")
    t0 = time.time()
    hw = probe_hardware()
    use_gpu = bool(hw["gpu_available"])
    task_type = "GPU" if use_gpu else "cpu"
    if not use_gpu:
        task_type = "CPU"
    n_jobs = int(hw["cpu_count"])
    low_ram = (hw.get("ram_total_gb") is not None) and (float(hw["ram_total_gb"]) <= 20.0)
    is_t4_vram = use_gpu and (hw.get("gpu_vram_gb") is not None) and (float(hw["gpu_vram_gb"]) <= 18.0)
    if low_ram or is_t4_vram:
        border_count = min(border_count, 128)

    num_cols: list[str] = bundle["num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    low_set = set(bundle["low_card_cats"])
    cat_indices: list[int] = [len(num_cols) + j for j, c in enumerate(cat_cols) if c in low_set]

    y_tr = bundle["y_tr_rem"]
    w_tr = bundle["w_tr"]
    val_mask = get_early_stop_mask(bundle, seed, frac=0.10, salt=23)
    tr_mask = ~val_mask
    use_w = not np.allclose(w_tr, 1.0)

    X_va_df = _make_cat_dataframe(bundle["X_tr_num"][val_mask], bundle["X_tr_cat"][val_mask], num_cols, cat_cols, low_set, copy=False)
    va_pool = Pool(X_va_df, label=y_tr[val_mask], weight=(w_tr[val_mask] if use_w else None), cat_features=cat_indices)
    y_q_all = np.log1p(np.maximum(y_tr, 0.5)).astype(np.float32)
    va_q_pool = Pool(X_va_df, label=y_q_all[val_mask], weight=(w_tr[val_mask] if use_w else None), cat_features=cat_indices)
    del X_va_df

    tr_idx = np.where(tr_mask)[0]
    if low_ram and len(tr_idx) > 2_400_000:
        from src.train_opt_suite import stratified_floor_subsample_indices
        lgs_idx_cat = cat_cols.index("lgs_company_nm")
        tr_idx = stratified_floor_subsample_indices(tr_idx, bundle["X_tr_cat"][:, lgs_idx_cat], 2_400_000, floor_carrier_max_n=250_000, seed=seed + 29)
        print(f"[V5-CAT LOW-RAM ADAPT] stratified subsample -> {len(tr_idx):,} rows (border_count={border_count})", flush=True)

    X_tr_num_sl = bundle["X_tr_num"][tr_idx]
    X_tr_cat_sl = bundle["X_tr_cat"][tr_idx]
    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
        gc.collect()
    X_tr_df = _make_cat_dataframe(X_tr_num_sl, X_tr_cat_sl, num_cols, cat_cols, low_set, copy=False)
    del X_tr_num_sl, X_tr_cat_sl
    w_tr_q = w_tr[tr_idx] if use_w else None
    tr_pool = Pool(X_tr_df, label=y_tr[tr_idx], weight=w_tr_q, cat_features=cat_indices)
    tr_q_pool = Pool(X_tr_df, label=y_q_all[tr_idx], weight=w_tr_q, cat_features=cat_indices)
    del X_tr_df

    X_tg_df = _make_cat_dataframe(bundle["X_tg_num"], bundle["X_tg_cat"], num_cols, cat_cols, low_set, copy=False)
    tg_pool = Pool(X_tg_df, cat_features=cat_indices)
    del X_tg_df
    if free_bundle_inputs:
        bundle.pop("X_tg_num", None)
        bundle.pop("X_tg_cat", None)
    gc.collect()

    print(
        f"[V5-CAT-GPU-FULL] Start ({task_type}, depth={depth}, iters={iterations}, n_tr={tr_pool.num_row():,}, full_rows=100%, log_q=True)...",
        flush=True,
    )

    def _fit_cat(loss_fn: str, r_seed: int, fit_pool: Pool, eval_pool: Pool, lr_use: float) -> CatBoostRegressor:
        kw = dict(
            loss_function=loss_fn,
            iterations=iterations,
            learning_rate=lr_use,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            border_count=border_count if use_gpu else 128,
            one_hot_max_size=32,
            max_ctr_complexity=1,
            bootstrap_type="Bernoulli",
            subsample=0.80,
            random_seed=r_seed,
            thread_count=n_jobs,
            od_type="Iter",
            od_wait=od_wait,
            verbose=300,
        )
        try:
            extra_gpu_kw = {"gpu_ram_part": 0.85} if use_gpu else {"rsm": 0.80}
            m = CatBoostRegressor(task_type=task_type, **extra_gpu_kw, **kw)
            m.fit(fit_pool, eval_set=eval_pool, use_best_model=True)
            return m
        except Exception as exc:
            if use_gpu:
                print(f"[V5-CAT WARN] GPU {loss_fn} failed ({exc}), fallback to CPU...", flush=True)
                kw["border_count"] = 128
                m = CatBoostRegressor(task_type="CPU", rsm=0.80, **kw)
                m.fit(fit_pool, eval_set=eval_pool, use_best_model=True)
                return m
            raise

    m_mu = _fit_cat("RMSE", seed, tr_pool, va_pool, learning_rate)
    pred_mu = np.asarray(m_mu.predict(tg_pool), dtype=np.float64)
    val_mu = np.asarray(m_mu.predict(va_pool), dtype=np.float64) if return_val_preds else None
    del m_mu, tr_pool, va_pool
    gc.collect()

    anc_tg = np.empty((tg_pool.num_row(), len(ANCHOR_TAUS_V5)), dtype=np.float64)
    anc_va = np.empty((va_q_pool.num_row(), len(ANCHOR_TAUS_V5)), dtype=np.float64) if return_val_preds else None

    lr_q = max(float(learning_rate), 0.06)
    for j, alpha in enumerate(ANCHOR_TAUS_V5):
        th = time.time()
        loss_str = f"Quantile:alpha={alpha:g}"
        mq = _fit_cat(loss_str, seed + 10 + j, tr_q_pool, va_q_pool, lr_q)
        anc_tg[:, j] = np.clip(np.asarray(mq.predict(tg_pool), dtype=np.float64), 0.0, 8.0)
        if return_val_preds and anc_va is not None:
            anc_va[:, j] = np.clip(np.asarray(mq.predict(va_q_pool), dtype=np.float64), 0.0, 8.0)
        print(f"[V5-CAT-GPU-FULL] head=q{alpha:g} best_iter={mq.get_best_iteration()} ({time.time()-th:.1f}s)", flush=True)
        del mq
        gc.collect()

    del tr_q_pool, va_q_pool, tg_pool
    gc.collect()

    pred_qs = _interp_anchors_log1p_to_v3(anc_tg, ANCHOR_TAUS_V5, in_log_space=True)
    out = _assemble_v5_output(bundle["pre_tg"], pred_mu, pred_qs)
    print(f"[V5-CAT-GPU-FULL DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={out['raw_cross']*100:.2f}%", flush=True)
    if return_val_preds and anc_va is not None and val_mu is not None:
        anc_va_h = np.clip(np.expm1(anc_va), 0.5, 2000.0)
        out["val_mask"] = val_mask
        out["val_rem_mean"] = np.clip(np.nan_to_num(val_mu, nan=120.0), 0.5, 2000.0).astype(np.float32)
        out["val_rem_q90"] = anc_va_h[:, ANCHOR_TAUS_V5.index(0.90)].astype(np.float32)
        out["val_rem_q97"] = anc_va_h[:, ANCHOR_TAUS_V5.index(0.97)].astype(np.float32)
        out["val_rem_q98"] = anc_va_h[:, ANCHOR_TAUS_V5.index(0.98)].astype(np.float32)
    return out


def train_family_lgb_spec(
    bundle: dict[str, Any],
    seed: int = 2026,
    n_estimators: int = 1500,
    num_leaves: int = 127,
    learning_rate: float = 0.04,
    min_child_samples: int = 250,
    max_train_rows: int | None = None,
    return_val_preds: bool = False,
    free_bundle_inputs: bool = False,
) -> dict[str, Any]:
    """V5-2 LightGBM Leaf-Wise (num_leaves=127) Huber + 7 anchors + log1p interp."""
    if lgb is None:
        raise ImportError("lightgbm is required for lgb_spec")
    t0 = time.time()
    hw = probe_hardware()
    n_jobs = int(hw["cpu_count"])
    low_res = ((hw.get("ram_total_gb") is not None) and (float(hw["ram_total_gb"]) <= 20.0)) or (n_jobs <= 4)
    is_t4_host = bool(hw.get("gpu_available")) and (hw.get("gpu_vram_gb") is not None) and (float(hw["gpu_vram_gb"]) <= 18.0)
    max_bin = 127
    if low_res:
        if max_train_rows is None:
            max_train_rows = 1_600_000
        num_leaves = min(num_leaves, 95)
        n_estimators = min(n_estimators, 900)
        learning_rate = max(learning_rate, 0.05)
    elif is_t4_host:
        if max_train_rows is None:
            max_train_rows = 2_000_000
        num_leaves = min(num_leaves, 95)
        n_estimators = min(n_estimators, 1100)
        learning_rate = max(learning_rate, 0.045)
    else:
        # Cap CPU LightGBM at 2.2M stratified rows (keeps 100% small carriers) so L4/full_test stays ~25m
        if max_train_rows is None:
            max_train_rows = 2_200_000
        n_estimators = min(n_estimators, 1200)
        learning_rate = max(learning_rate, 0.045)

    train_num, train_cat = bundle["X_tr_num"], bundle["X_tr_cat"]
    y_tr, w_tr = bundle["y_tr_rem"], bundle["w_tr"]
    val_mask = get_early_stop_mask(bundle, seed, frac=0.10, salt=11)
    tr_mask = ~val_mask

    tr_idx = np.where(tr_mask)[0]
    if max_train_rows is not None and len(tr_idx) > int(max_train_rows):
        from src.train_opt_suite import stratified_floor_subsample_indices
        lgs_idx_cat = bundle["cat_cols"].index("lgs_company_nm")
        tr_idx = stratified_floor_subsample_indices(tr_idx, train_cat[:, lgs_idx_cat], int(max_train_rows), floor_carrier_max_n=200_000, seed=seed)

    X_va_fit = _make_tree_dataframe(
        train_num[val_mask], train_cat[val_mask], bundle["num_cols"], bundle["cat_cols"],
        bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    X_tr_num_sl = train_num[tr_idx]
    X_tr_cat_sl = train_cat[tr_idx]
    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
        train_num = None
        train_cat = None
        gc.collect()
    X_tr_fit = _make_tree_dataframe(
        X_tr_num_sl, X_tr_cat_sl, bundle["num_cols"], bundle["cat_cols"],
        bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    del X_tr_num_sl, X_tr_cat_sl
    X_tg = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"], bundle["num_cols"], bundle["cat_cols"],
        bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    if free_bundle_inputs:
        bundle.pop("X_tg_num", None)
        bundle.pop("X_tg_cat", None)
        gc.collect()
    use_w = not np.allclose(w_tr, 1.0)
    ds_tr = lgb.Dataset(
        X_tr_fit, label=y_tr[tr_idx], weight=(w_tr[tr_idx] if use_w else None),
        categorical_feature=bundle["low_card_cats"], free_raw_data=True,
    )
    ds_va = lgb.Dataset(
        X_va_fit, label=y_tr[val_mask], weight=(w_tr[val_mask] if use_w else None),
        reference=ds_tr, categorical_feature=bundle["low_card_cats"], free_raw_data=True,
    )

    base_params = {
        "boosting_type": "gbdt",
        "force_col_wise": True,
        "num_leaves": num_leaves,
        "min_child_samples": min_child_samples,
        "learning_rate": learning_rate,
        "feature_fraction": 0.70,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 5.0,
        "lambda_l2": 20.0,
        "max_bin": max_bin,
        "n_jobs": n_jobs,
        "verbose": -1,
        "seed": seed,
    }
    print(f"[V5-LGB-SPEC] train_rows={len(tr_idx):,}, leaves={num_leaves}, rounds={n_estimators}, threads={n_jobs}...", flush=True)
    b_mu = lgb.train(
        {**base_params, "objective": "huber", "alpha": 24.0, "metric": "huber"},
        ds_tr, num_boost_round=n_estimators, valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    pred_mu = b_mu.predict(X_tg, num_iteration=b_mu.best_iteration).astype(np.float64)
    val_mu = b_mu.predict(X_va_fit, num_iteration=b_mu.best_iteration).astype(np.float64) if return_val_preds else None
    print(f"[V5-LGB-SPEC] head=mean best_iter={b_mu.best_iteration:4d}", flush=True)
    del b_mu

    anc_tg = np.empty((len(X_tg), len(ANCHOR_TAUS_V5)), dtype=np.float64)
    anc_va = np.empty((len(X_va_fit), len(ANCHOR_TAUS_V5)), dtype=np.float64) if return_val_preds else None

    for j, alpha in enumerate(ANCHOR_TAUS_V5):
        th = time.time()
        bq = lgb.train(
            {**base_params, "objective": "quantile", "alpha": alpha, "metric": "quantile"},
            ds_tr, num_boost_round=n_estimators, valid_sets=[ds_va],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        anc_tg[:, j] = bq.predict(X_tg, num_iteration=bq.best_iteration).astype(np.float64)
        if return_val_preds and anc_va is not None:
            anc_va[:, j] = bq.predict(X_va_fit, num_iteration=bq.best_iteration).astype(np.float64)
        print(f"[V5-LGB-SPEC] head=q{alpha:g} best_iter={bq.best_iteration:4d} ({time.time()-th:.1f}s)", flush=True)
        del bq
        gc.collect()

    del ds_tr, ds_va, X_tr_fit, X_va_fit, X_tg
    gc.collect()

    pred_qs = _interp_anchors_log1p_to_v3(anc_tg, ANCHOR_TAUS_V5, in_log_space=False)
    out = _assemble_v5_output(bundle["pre_tg"], pred_mu, pred_qs)
    print(f"[V5-LGB-SPEC DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={out['raw_cross']*100:.2f}%", flush=True)
    if return_val_preds and anc_va is not None and val_mu is not None:
        out["val_mask"] = val_mask
        out["val_rem_mean"] = val_mu.astype(np.float32)
        out["val_rem_q90"] = anc_va[:, ANCHOR_TAUS_V5.index(0.90)].astype(np.float32)
        out["val_rem_q97"] = anc_va[:, ANCHOR_TAUS_V5.index(0.97)].astype(np.float32)
        out["val_rem_q98"] = anc_va[:, ANCHOR_TAUS_V5.index(0.98)].astype(np.float32)
    return out


def train_family_xgb_aft_carrier(
    bundle: dict[str, Any],
    seed: int = 2026,
    n_estimators: int = 900,
    max_depth: int = 6,
    free_bundle_inputs: bool = False,
) -> dict[str, Any]:
    """V5-2 separate-scale XGB survival:aft (LSP_0004 vs regular carriers) + KM-IPCW LogRes calibration."""
    if xgb is None:
        raise ImportError("xgboost is required for xgb_aft_carrier")
    t0 = time.time()
    hw = probe_hardware()
    device = "cuda" if hw["gpu_available"] else "cpu"
    n_jobs = int(hw["cpu_count"])

    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
        gc.collect()

    num_cols: list[str] = bundle["num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    X_num_all, X_cat_all, y_lo, y_hi, is_obs, _, lgs_ids = _build_or_load_aft_matrix(bundle)

    X_cat_clamped = X_cat_all.copy()
    del X_cat_all
    for j, cname in enumerate(cat_cols):
        card = int(bundle["cat_card"][cname])
        bad_mask = (X_cat_clamped[:, j] < 0) | (X_cat_clamped[:, j] >= card)
        if np.any(bad_mask):
            X_cat_clamped[bad_mask, j] = 0

    # Resolve LSP_0004 integer ID cleanly via category_maps.json
    import json
    cat_maps_raw = json.loads((bundle["artifacts_dir"] / "category_maps.json").read_text(encoding="utf-8"))
    cat_maps = cat_maps_raw.get("maps", cat_maps_raw)
    lsp4_id = int(cat_maps.get("lgs_company_nm", {}).get("LSP_0004", -999))

    rng = np.random.default_rng(seed + 307)
    val_mask = rng.random(len(y_lo)) < 0.08
    tr_mask = ~val_mask

    lgs_idx = cat_cols.index("lgs_company_nm")
    lgs_tg_id = bundle["X_tg_cat"][:, lgs_idx].astype(np.int32)
    X_tg_df = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"], num_cols, cat_cols,
        bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    dtg_all = xgb.DMatrix(X_tg_df, enable_categorical=True, nthread=n_jobs)
    del X_tg_df

    # Train 2 separate-scale models: group A = LSP_0004 (if enough obs), group B = rest (or global fallback if <50k)
    grp_masks_tr = {
        "lsp4": (lgs_ids == lsp4_id),
        "reg": (lgs_ids != lsp4_id),
    }
    use_split_lsp4 = int((grp_masks_tr["lsp4"] & tr_mask).sum()) >= 30_000

    loc_va = np.zeros(int(val_mask.sum()), dtype=np.float64)
    loc_tg = np.zeros(len(lgs_tg_id), dtype=np.float64)

    groups_to_run = [("lsp4", grp_masks_tr["lsp4"], lgs_tg_id == lsp4_id), ("reg", grp_masks_tr["reg"], lgs_tg_id != lsp4_id)] if use_split_lsp4 else [("all", np.ones(len(y_lo), dtype=bool), np.ones(len(lgs_tg_id), dtype=bool))]

    for g_name, g_mask, g_tg_mask in groups_to_run:
        m_tr = tr_mask & g_mask
        m_va = val_mask & g_mask
        X_va_df = _make_tree_dataframe(
            X_num_all[m_va], X_cat_clamped[m_va], num_cols, cat_cols,
            bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
        )
        dva = xgb.DMatrix(X_va_df, enable_categorical=True, nthread=n_jobs)
        dva.set_float_info("label_lower_bound", y_lo[m_va])
        dva.set_float_info("label_upper_bound", y_hi[m_va])
        del X_va_df

        X_tr_df = _make_tree_dataframe(
            X_num_all[m_tr], X_cat_clamped[m_tr], num_cols, cat_cols,
            bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
        )
        dtr = xgb.DMatrix(X_tr_df, enable_categorical=True, nthread=n_jobs)
        dtr.set_float_info("label_lower_bound", y_lo[m_tr])
        dtr.set_float_info("label_upper_bound", y_hi[m_tr])
        del X_tr_df
        gc.collect()

        init_bs = float(np.clip(np.median(y_lo[m_tr & is_obs]), 10.0, 500.0))
        aft_scale = 0.75 if g_name == "lsp4" else 0.60

        # Select between normal and logistic on validation aft-nloglik
        best_bst = None
        best_score = float("inf")
        best_dist = "normal"
        for dist_name in ("normal", "logistic"):
            params = {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": dist_name,
                "aft_loss_distribution_scale": aft_scale,
                "base_score": init_bs,
                "tree_method": "hist",
                "device": device,
                "nthread": n_jobs,
                "max_depth": max_depth,
                "min_child_weight": 200,
                "learning_rate": 0.06,
                "subsample": 0.80,
                "colsample_bytree": 0.75,
                "reg_alpha": 5.0,
                "reg_lambda": 20.0,
                "max_bin": 256,
                "max_cat_to_onehot": 8,
                "seed": seed,
            }
            try:
                bst = xgb.train(params, dtr, num_boost_round=n_estimators, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
            except Exception:
                params["device"] = "cpu"
                bst = xgb.train(params, dtr, num_boost_round=n_estimators, evals=[(dva, "val")], early_stopping_rounds=40, verbose_eval=False)
            if float(bst.best_score) < best_score:
                best_score = float(bst.best_score)
                best_bst = bst
                best_dist = dist_name
            else:
                del bst

        assert best_bst is not None
        print(f"[V5-XGB-AFT-{g_name.upper()}] dist={best_dist} n_tr={int(m_tr.sum()):,} best_val={best_score:.4f}", flush=True)

        # Predict on val subset and full target subset
        va_pos = g_mask[val_mask]
        loc_va[va_pos] = np.clip(best_bst.predict(dva, iteration_range=(0, best_bst.best_iteration + 1)).astype(np.float64), 0.5, 2000.0)
        if np.any(g_tg_mask):
            all_tg_pred = np.clip(best_bst.predict(dtg_all, iteration_range=(0, best_bst.best_iteration + 1)).astype(np.float64), 0.5, 2000.0)
            loc_tg[g_tg_mask] = all_tg_pred[g_tg_mask]
        del best_bst, dtr, dva
        gc.collect()

    del dtg_all, X_num_all, X_cat_clamped
    gc.collect()

    km_table = fit_km_ipcw_logres_table(
        y_lo_va=y_lo[val_mask],
        is_obs_va=is_obs[val_mask],
        loc_va=loc_va,
        lgs_va=lgs_ids[val_mask],
        taus=QUANTILE_GRID_V3,
        res_cap=2.2,
        r_floor=-2.5,
    )
    q_mults, mean_mults = apply_km_ipcw_logres_table(loc_tg, lgs_tg_id, km_table)
    pre = bundle["pre_tg"]
    pred_mu = np.clip(loc_tg * mean_mults, 0.5, 2000.0)
    pred_qs = np.clip(loc_tg[:, None] * q_mults, 0.5, 2000.0)
    out = _assemble_v5_output(pre, pred_mu, pred_qs)
    print(f"[V5-XGB-AFT-CARRIER DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | xi={km_table['xi_global']:.3f}", flush=True)
    return out


def train_res_carrier_spec(
    bundle: dict[str, Any],
    base_val_preds: dict[str, np.ndarray],
    base_tg_preds: dict[str, np.ndarray],
    val_mask: np.ndarray,
    target_carriers: tuple[str, ...] = ("LSP_0006", "LSP_0002", "LSP_0007", "LSP_0003", "LSP_0004"),
    min_val_carrier_rows: int = 8000,
    min_cv_gain: float = 0.002,
    seed: int = 2026,
) -> dict[str, Any]:
    """G6: Per-carrier 2-fold CV residual expert trees fit strictly on val_mask OOS base_margin residuals."""
    if xgb is None:
        raise ImportError("xgboost is required for res_carrier_spec")
    t0 = time.time()
    hw = probe_hardware()
    device = "cuda" if hw["gpu_available"] else "cpu"
    n_jobs = int(hw["cpu_count"])

    y_val = bundle["y_tr_rem"][val_mask].astype(np.float64)
    lgs_idx = bundle["cat_cols"].index("lgs_company_nm")
    lgs_val_ids = bundle["X_tr_cat"][val_mask, lgs_idx].astype(np.int32)
    lgs_tg_str = bundle["lgs_tg"]

    import json
    cat_maps_raw = json.loads((bundle["artifacts_dir"] / "category_maps.json").read_text(encoding="utf-8"))
    lgs_map = cat_maps_raw.get("maps", cat_maps_raw).get("lgs_company_nm", {})

    X_val_df = _make_tree_dataframe(
        bundle["X_tr_num"][val_mask], bundle["X_tr_cat"][val_mask],
        bundle["num_cols"], bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"],
        as_pandas_cat=True, copy=False,
    )
    X_tg_df = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"],
        bundle["num_cols"], bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"],
        as_pandas_cat=True, copy=False,
    )

    pre_tg = bundle["pre_tg"]
    out_q_rem = np.empty((len(pre_tg), len(QUANTILE_GRID_V3)), dtype=np.float64)
    for j, cname in enumerate(QUANTILE_COL_NAMES_V3):
        out_q_rem[:, j] = np.maximum(base_tg_preds[cname] - pre_tg, 0.5)
    out_mu_rem = np.maximum(base_tg_preds["pred_mean"] - pre_tg, 0.5)

    idx90 = QUANTILE_GRID_V3.index(0.90)
    idx97 = QUANTILE_GRID_V3.index(0.97)
    idx98 = QUANTILE_GRID_V3.index(0.98)

    diag: dict[str, Any] = {}
    for g_name in target_carriers:
        gid = lgs_map.get(g_name)
        if gid is None:
            continue
        m_val_g = lgs_val_ids == int(gid)
        m_tg_g = lgs_tg_str == g_name
        n_val_g = int(m_val_g.sum())
        if n_val_g < min_val_carrier_rows or not np.any(m_tg_g):
            diag[g_name] = {"kept": False, "n_val": n_val_g, "reason": "small_n"}
            continue

        Xg_val = X_val_df.iloc[m_val_g].reset_index(drop=True)
        Xg_tg = X_tg_df.iloc[m_tg_g].reset_index(drop=True)
        yg = y_val[m_val_g]
        b90 = base_val_preds["q90"][m_val_g].astype(np.float64)
        b97 = base_val_preds["q97"][m_val_g].astype(np.float64)
        b98 = base_val_preds["q98"][m_val_g].astype(np.float64)

        r90 = yg - b90
        r97 = yg - b97
        r98 = yg - b98

        # Temporal 2-fold split on val_mask order (already ordered by pkg/pay_time or row index)
        half = n_val_g // 2
        f1 = np.arange(n_val_g) < half
        f2 = ~f1

        oof_adj90 = np.zeros(n_val_g, dtype=np.float64)
        oof_adj97 = np.zeros(n_val_g, dtype=np.float64)
        kw = dict(
            tree_method="hist", device=device, n_jobs=n_jobs,
            max_depth=4, n_estimators=300, learning_rate=0.03,
            min_child_weight=200, subsample=0.80, colsample_bytree=0.70,
            reg_alpha=5.0, reg_lambda=40.0, max_bin=256,
            enable_categorical=True, max_cat_to_onehot=8, random_state=seed,
        )

        def _fit_pred_res_1d(X_f: pd.DataFrame, y_f: np.ndarray, X_p: pd.DataFrame, alpha: float) -> np.ndarray:
            try:
                m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=float(alpha), **kw)
                m.fit(X_f, y_f.astype(np.float32), verbose=False)
            except Exception:
                kw["device"] = "cpu"
                m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=float(alpha), **kw)
                m.fit(X_f, y_f.astype(np.float32), verbose=False)
            out_p = m.predict(X_p).astype(np.float64)
            del m
            return out_p

        for tr_f, va_f in ((f1, f2), (f2, f1)):
            oof_adj90[va_f] = _fit_pred_res_1d(Xg_val.iloc[tr_f], r90[tr_f], Xg_val.iloc[va_f], 0.90)
            oof_adj97[va_f] = _fit_pred_res_1d(Xg_val.iloc[tr_f], r97[tr_f], Xg_val.iloc[va_f], 0.97)

        # Gain check with conservative 0.5x shrinkage
        loss_base = pinball_loss(yg, b90, 0.90) + pinball_loss(yg, b97, 0.97)
        loss_adj = pinball_loss(yg, np.maximum(b90 + 0.5 * oof_adj90, 0.5), 0.90) + pinball_loss(yg, np.maximum(b97 + 0.5 * oof_adj97, 0.5), 0.97)
        gain = loss_base - loss_adj
        if gain < min_cv_gain:
            diag[g_name] = {"kept": False, "n_val": n_val_g, "gain": round(gain, 5)}
            continue

        d90 = np.clip(0.5 * _fit_pred_res_1d(Xg_val, r90, Xg_tg, 0.90), -48.0, 72.0)
        d97 = np.clip(0.5 * _fit_pred_res_1d(Xg_val, r97, Xg_tg, 0.97), -48.0, 96.0)
        d98 = np.clip(0.5 * _fit_pred_res_1d(Xg_val, r98, Xg_tg, 0.98), -48.0, 120.0)
        # Apply smooth shifts across quantile grid anchored at q90, q97, q98
        out_q_rem[m_tg_g, idx90] = np.maximum(out_q_rem[m_tg_g, idx90] + d90, 0.5)
        out_q_rem[m_tg_g, idx97] = np.maximum(out_q_rem[m_tg_g, idx97] + d97, 0.5)
        out_q_rem[m_tg_g, idx98] = np.maximum(out_q_rem[m_tg_g, idx98] + d98, 0.5)
        # Propagate proportional shifts to intermediate heads (q93, q95) and extreme tail (q988, q994)
        for j_mid, t_val in enumerate(QUANTILE_GRID_V3):
            if 0.90 < t_val < 0.97:
                w_m = (t_val - 0.90) / 0.07
                out_q_rem[m_tg_g, j_mid] = np.maximum(out_q_rem[m_tg_g, j_mid] + (1.0 - w_m) * d90 + w_m * d97, 0.5)
            elif t_val > 0.98:
                out_q_rem[m_tg_g, j_mid] = np.maximum(out_q_rem[m_tg_g, j_mid] + d98, 0.5)

        diag[g_name] = {"kept": True, "n_val": n_val_g, "gain": round(gain, 5)}

    del X_val_df, X_tg_df
    gc.collect()
    out = _assemble_v5_output(pre_tg, out_mu_rem, out_q_rem)
    out["diag"] = diag
    print(f"[V5-RES-CARRIER-SPEC DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | diag={diag}", flush=True)
    return out
