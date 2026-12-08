"""连续优化模块 B (V2)：全量成熟池 + V2 零日期指纹空间与因果多包特征 + 多异构模型族 (XGB/LGB/CAT/NN + log1p 重尾/非对称族)。

核心升级（全部严格受控消融，无样本外净增益绝不保留）：
  1. 样本量与质量升级：使用 100% p_obs >= 0.96 成熟训练池，full_test 恢复完整 526.7 万条已签收样本（修复 71 万慢件截尾 Bug）；
     支持受控消融剔除异常日 (2026-08-31)、时间衰减权重 (half_life) 与训练极端丢件温和降权；
  2. 特征升级 (V2)：物理路由父先验 sp_lwm（修复 CH_0051 等未见渠道回退错配）、地理三层嵌套平滑、43 列路径拓扑、因果拆单多包裹与滞后倍率；
  3. 模型族升级：
     - xgb / lgb / cat / nn：修复 XGB 均值头为 reg:pseudohubererror(24) 抗极端件，全面支持 sample_weight；
     - lgb_log / xgb_log：在严格单调 log1p(y_rem) 空间训练 [q90, q97, q98] 吸收乘性重尾异方差；
     - nn_asym：DoorDash/美团启发式平滑非对称 24h 严重超时感知损失；
  4. 融合升级：val_clean 拟合时对比 Pinball 与 Score A 解析代理 weighted_tail_excess，按 val_main OOT 严格择优。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

try:
    import lightgbm as lgb
except ImportError:
    lgb = None  # type: ignore[assignment]
import numpy as np
import pandas as pd
import polars as pl
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]
try:
    from catboost import CatBoostRegressor, Pool
except ImportError:
    CatBoostRegressor = None  # type: ignore[assignment]
    Pool = None  # type: ignore[assignment]
from scipy.optimize import minimize

from src.evaluate_detail import evaluate_and_log
from src.features import (
    FORBIDDEN_FEATURE_NAMES,
    _add_deterministic_features,
    _asof_join,
    _build_hourly_inflow_features,
)
from src.live_state import (
    LIVE_STATE_STAGE_SRC_COLS,
    build_or_load_live_state_features,
    compute_live_state_from_frames,
    extract_stationary_stage_ratios,
)
from src.spatial_oof import (
    ALL_CAT_COLS,
    CAUSAL_PROFILE_VERSION,
    CLEAN_BASE_NUM_COLS,
    SPATIAL_STAGE_VALUES,
    SPATIAL_STAGE_VALUES_V5,
    attach_forward_spatial_profiles,
    build_or_load_spatial_oof,
    compute_causal_pkg_features,
)
from src.stage_agg import STAGE_VISIBLE_COLS
from src.sync_checkpoint import compute_sha256, load_config, probe_hardware, resolve_runtime_paths


MODEL_ENABLE_KEYS = {
    "xgb": "enable_xgboost", "xgb_log": "enable_xgboost", "xgb_aft": "enable_xgboost",
    "xgb_spec": "enable_xgboost", "xgb_log_spec": "enable_xgboost", "xgb_aft_carrier": "enable_xgboost",
    "lgb": "enable_lgb", "lgb_log": "enable_lgb", "lgb_spec": "enable_lgb",
    "cat": "enable_catboost", "cat_gpu_full": "enable_catboost",
    "nn": "enable_nn_plr", "nn_asym": "enable_nn_plr",
    "hazard": "enable_nn_plr",
}


def pinball_loss(y: np.ndarray, p: np.ndarray, alpha: float) -> float:
    d = y - p
    return float(np.mean(np.maximum(alpha * d, (alpha - 1.0) * d)))


def weighted_tail_excess(lgs: np.ndarray, y: np.ndarray, s: np.ndarray, q: float = 0.980) -> float:
    """按服务商计算精确尾部超额均值 E[T] - E[y] = sum_g w_g * (Q_q(y_g - s_g) - 24 - E[y_g - s_g])。"""
    n = len(y)
    acc = 0.0
    for g in np.unique(lgs):
        m = lgs == g
        r = y[m] - s[m]
        acc += float(np.quantile(r, q) - 24.0 - np.mean(r)) * int(m.sum())
    return acc / max(n, 1)


QUANTILE_GRID_V3: tuple[float, ...] = (
    0.50, 0.75, 0.85, 0.90, 0.93, 0.95, 0.965, 0.97, 0.98, 0.988, 0.994
)
QUANTILE_COL_NAMES_V3: tuple[str, ...] = (
    "pred_q50", "pred_q75", "pred_q85", "pred_q90", "pred_q93",
    "pred_q95", "pred_q965", "pred_q97", "pred_q98", "pred_q988", "pred_q994",
)
QUANTILE_COL_ALPHAS_V3: dict[str, float] = dict(zip(QUANTILE_COL_NAMES_V3, QUANTILE_GRID_V3))
LEGACY_QUANTILE_COLS: tuple[str, ...] = ("pred_q90", "pred_q97", "pred_q98")


def enforce_monotonic4(
    mu: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    q98: np.ndarray,
    floor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    cross = float(np.mean((q97 < q90) | (q98 < q97)))
    m = np.maximum(mu, floor)
    p90 = np.maximum(q90, m + 0.1)
    p97 = np.maximum(q97, p90 + 0.1)
    p98 = np.maximum(q98, p97 + 0.1)
    return m, p90, p97, p98, cross


def enforce_monotonic_grid(
    mu: np.ndarray,
    q_mat: np.ndarray,
    taus: tuple[float, ...] | list[float],
    floor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """对任意有序分位数网格进行行内非交叉保序投影，保留主体右偏分布的同时保证 q90 >= mu + 0.1。"""
    taus_list = [float(t) for t in taus]
    m = np.maximum(mu, floor)
    q = np.maximum(q_mat.astype(np.float64, copy=True), floor[:, None])

    if 0.90 in taus_list and 0.97 in taus_list and 0.98 in taus_list:
        i90, i97, i98 = taus_list.index(0.90), taus_list.index(0.97), taus_list.index(0.98)
        cross = float(np.mean((q_mat[:, i97] < q_mat[:, i90]) | (q_mat[:, i98] < q_mat[:, i97])))
    else:
        cross = float(np.mean(np.any(np.diff(q_mat, axis=1) < 0.0, axis=1)))

    q = np.maximum.accumulate(q, axis=1)
    if 0.90 in taus_list:
        i90 = taus_list.index(0.90)
        q[:, i90:] = np.maximum(q[:, i90:], (m + 0.1)[:, None])
        q[:, i90:] = np.maximum.accumulate(q[:, i90:], axis=1)
    return m, q, cross


def resolve_recipe_from_cfg_or_overrides(
    cfg: dict[str, Any],
    drop_dates_str: str | None = None,
    time_decay_hl: float | None = None,
    outlier_cap_hours: float | None = None,
    include_post_oof: bool | None = None,
    cache_subdir: str | None = None,
    burnin_days: int | None = None,
    use_v3_grid: bool | None = None,
    live_state_mode: str | None = None,
    xgb_aft_km_cal: bool | None = None,
    cat_stratified_floor: bool | None = None,
    nn_ckpt_avg_k: int | None = None,
    nn_hetero_adaqr: bool | None = None,
    spatial_feature_version: str | None = None,
    drop_high_card_raw_int_for_trees: bool | None = None,
    use_v5_stage_aux: bool | None = None,
    temporal_early_stop: bool | None = None,
) -> dict[str, Any]:
    """合并 configs/default.yaml opt_v2 / opt_v2_recipe.json 与命令行覆盖参数。"""
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    recipe_path = art / "opt_v2_recipe.json"
    recipe_disk = json.loads(recipe_path.read_text(encoding="utf-8")) if recipe_path.is_file() else {}
    opt_cfg = cfg.get("opt_v2", {})

    drop_dates = opt_cfg.get("drop_anomalous_dates", recipe_disk.get("drop_anomalous_dates", []))
    if drop_dates_str is not None:
        drop_dates = [x.strip() for x in drop_dates_str.split(",") if x.strip() and x.strip().lower() != "none"]

    hl = opt_cfg.get("time_decay_half_life_days", recipe_disk.get("time_decay_half_life_days"))
    if time_decay_hl is not None:
        hl = None if time_decay_hl <= 0 else float(time_decay_hl)

    cap = opt_cfg.get("train_outlier_cap_hours", recipe_disk.get("train_outlier_cap_hours"))
    if outlier_cap_hours is not None:
        cap = None if outlier_cap_hours <= 0 else float(outlier_cap_hours)

    inc_post = bool(opt_cfg.get("include_post_oof", recipe_disk.get("include_post_oof", True)))
    if include_post_oof is not None:
        inc_post = bool(include_post_oof)

    burn = int(opt_cfg.get("min_history_burnin_days", recipe_disk.get("burnin_days", 0)) or 0)
    if burnin_days is not None:
        burn = max(0, int(burnin_days))

    v3_grid = bool(opt_cfg.get("use_v3_quantile_grid", recipe_disk.get("use_v3_quantile_grid", False)))
    if use_v3_grid is not None:
        v3_grid = bool(use_v3_grid)

    ls_mode = str(live_state_mode or opt_cfg.get("live_state_mode", recipe_disk.get("live_state_mode", "none"))).strip().lower()
    if ls_mode not in ("none", "core6", "full18"):
        raise ValueError(f"Unsupported live_state_mode: {ls_mode}")

    subdir = str(cache_subdir or opt_cfg.get("spatial_cache_subdir") or recipe_disk.get("spatial_cache_subdir") or "spatial_oof_v2")
    out: dict[str, Any] = {
        "drop_anomalous_dates": list(drop_dates),
        "time_decay_half_life_days": hl,
        "train_outlier_cap_hours": cap,
        "include_post_oof": inc_post,
        "burnin_days": burn,
        "use_v3_quantile_grid": v3_grid,
        "live_state_mode": ls_mode,
        "spatial_cache_subdir": subdir,
    }
    # Preserve exact V4-0 recipe dict unless V4-3 switches are explicitly enabled
    km_flag = bool(opt_cfg.get("xgb_aft_km_cal", recipe_disk.get("xgb_aft_km_cal", False))) if xgb_aft_km_cal is None else bool(xgb_aft_km_cal)
    cat_flag = bool(opt_cfg.get("cat_stratified_floor", recipe_disk.get("cat_stratified_floor", False))) if cat_stratified_floor is None else bool(cat_stratified_floor)
    ckpt_k = int(opt_cfg.get("nn_ckpt_avg_k", recipe_disk.get("nn_ckpt_avg_k", 1)) or 1) if nn_ckpt_avg_k is None else max(1, int(nn_ckpt_avg_k))
    ada_flag = bool(opt_cfg.get("nn_hetero_adaqr", recipe_disk.get("nn_hetero_adaqr", False))) if nn_hetero_adaqr is None else bool(nn_hetero_adaqr)
    if km_flag:
        out["xgb_aft_km_cal"] = True
    if cat_flag:
        out["cat_stratified_floor"] = True
    if ckpt_k > 1:
        out["nn_ckpt_avg_k"] = ckpt_k
    if ada_flag:
        out["nn_hetero_adaqr"] = True
    sp_ver = str(spatial_feature_version or opt_cfg.get("spatial_feature_version") or recipe_disk.get("spatial_feature_version") or "v2")
    if sp_ver != "v2":
        out["spatial_feature_version"] = sp_ver
    drop_hc = bool(opt_cfg.get("drop_high_card_raw_int_for_trees", recipe_disk.get("drop_high_card_raw_int_for_trees", False))) if drop_high_card_raw_int_for_trees is None else bool(drop_high_card_raw_int_for_trees)
    if drop_hc:
        out["drop_high_card_raw_int_for_trees"] = True
    use_aux = bool(opt_cfg.get("use_v5_stage_aux", recipe_disk.get("use_v5_stage_aux", False))) if use_v5_stage_aux is None else bool(use_v5_stage_aux)
    if use_aux:
        out["use_v5_stage_aux"] = True
    temp_es = bool(opt_cfg.get("temporal_early_stop", recipe_disk.get("temporal_early_stop", False))) if temporal_early_stop is None else bool(temporal_early_stop)
    if temp_es:
        out["temporal_early_stop"] = True
    return out


def _polars_to_matrices_inplace(
    df: pl.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (X_num, X_cat) via column-wise drop_in_place to avoid 3x full-matrix peak RAM."""
    n = df.height
    X_cat = np.empty((n, len(cat_cols)), dtype=np.int32)
    for j, c in enumerate(cat_cols):
        s = df.drop_in_place(c)
        X_cat[:, j] = s.to_numpy().astype(np.int32, copy=False)
        del s
    X_num = np.empty((n, len(num_cols)), dtype=np.float32)
    for i, c in enumerate(num_cols):
        s = df.drop_in_place(c)
        X_num[:, i] = s.to_numpy().astype(np.float32, copy=False)
        np.nan_to_num(X_num[:, i], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        del s
    return X_num, X_cat


def _resolve_split_window(cfg: dict[str, Any], split_name: str) -> tuple[datetime, datetime | None, str]:
    """Return (cutoff_dt, split_end_dt, base_split) supporting *_uncens G1 isomorphic splits."""
    splits = cfg["splits"]
    if split_name == "full_test":
        return datetime.fromisoformat(splits["full_train_cutoff"]), None, "full_test"
    base_split = split_name[:-7] if split_name.endswith("_uncens") else split_name
    return (
        datetime.fromisoformat(splits[base_split]["cutoff"]),
        datetime.fromisoformat(splits[base_split]["val_end"]),
        base_split,
    )


def load_opt_split_data(
    split_name: str,
    cfg: dict[str, Any],
    p_obs_min: float | None = None,
    force_spatial: bool = False,
    recipe: dict[str, Any] | None = None,
    load_train_matrices: bool = True,
) -> dict[str, Any]:
    """加载全量成熟训练矩阵、目标矩阵与训练样本权重（严格零泄漏 + V2 空间 OOF 画像）。"""
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    feat_dir = art / "features"
    rec = recipe if recipe is not None else resolve_recipe_from_cfg_or_overrides(cfg)

    opt = cfg.get("opt_v2", {})
    p_obs_min = float(opt.get("min_obs_prob", 0.96) if p_obs_min is None else p_obs_min)
    cutoff_dt, split_end_dt, _ = _resolve_split_window(cfg, split_name)
    sp_ver = str(rec.get("spatial_feature_version", "v2"))
    df_sp_tr, df_sp_tg, sp_cols = build_or_load_spatial_oof(
        split_name=split_name,
        artifacts_dir=art,
        cutoff_dt=cutoff_dt,
        p_obs_min=p_obs_min,
        force=force_spatial,
        cache_subdir=rec["spatial_cache_subdir"],
        drop_anomalous_dates=rec["drop_anomalous_dates"],
        include_post_oof=rec["include_post_oof"],
        split_end_dt=split_end_dt,
        snapshot_every=str(opt.get("causal_snapshot_every", "1w")),
        burnin_days=int(rec.get("burnin_days", 0)),
        load_train_df=load_train_matrices,
        feature_version=sp_ver,
    )

    base_categories = json.loads((art / "category_maps.json").read_text(encoding="utf-8"))["cat_cols"]
    cat_cols = list(dict.fromkeys([*base_categories, *ALL_CAT_COLS]))
    tr_req = ["pkg_no", "lgs_company_nm_str", "y_total_hours", "y_rem_hours", "p_obs", "ipcw_weight"] + CLEAN_BASE_NUM_COLS + cat_cols
    tg_req = ["pkg_no", "lgs_company_nm_str"] + CLEAN_BASE_NUM_COLS + cat_cols
    if split_name != "full_test":
        tg_req.extend(["y_total_hours", "y_rem_hours"])

    tr_schema = pl.scan_parquet(feat_dir / f"feat_{split_name}_train.parquet").collect_schema().names()
    has_lgs_str = "lgs_company_nm_str" in tr_schema
    ls_mode = str(rec.get("live_state_mode", "none"))
    extra_stage_src = LIVE_STATE_STAGE_SRC_COLS if ls_mode == "full18" else []
    tg_schema = pl.scan_parquet(feat_dir / f"feat_{split_name}_target.parquet").collect_schema().names()
    tg_sel = [c for c in list(dict.fromkeys(tg_req + extra_stage_src)) if c in tg_schema]

    if load_train_matrices:
        tr_sel = [c for c in list(dict.fromkeys(tr_req + extra_stage_src)) if c in tr_schema]
        df_tr_raw = (
            pl.scan_parquet(feat_dir / f"feat_{split_name}_train.parquet")
            .filter(pl.col("p_obs") >= p_obs_min)
            .select(tr_sel)
            .collect()
        )
        # 严格按 df_sp_tr 的 pkg_no 对齐（已同步剔除异常日且保持确定性顺序）
        df_tr = df_sp_tr.select("pkg_no").join(df_tr_raw, on="pkg_no", how="left", validate="1:1", maintain_order="left").join(df_sp_tr, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        del df_tr_raw
    else:
        tr_cat_sel = [c for c in ["pkg_no", *cat_cols] if c in tr_schema]
        df_tr_raw = (
            pl.scan_parquet(feat_dir / f"feat_{split_name}_train.parquet")
            .filter(pl.col("p_obs") >= p_obs_min)
            .select(tr_cat_sel)
            .collect()
        )
        df_tr = df_sp_tr.select("pkg_no").join(df_tr_raw, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        del df_tr_raw

    df_tg = pl.scan_parquet(feat_dir / f"feat_{split_name}_target.parquet").select(tg_sel).collect()
    df_tg = df_tg.join(df_sp_tg, on="pkg_no", how="left", validate="1:1", maintain_order="left")
    if (load_train_matrices and df_tr["y_rem_hours"].null_count()) or any(df_tg[c].null_count() for c in sp_cols):
        raise ValueError(f"{split_name} 特征、监督标签与因果画像的包裹键未对齐")

    ls_cols: list[str] = []
    if ls_mode in ("core6", "full18"):
        df_ls_tr, df_ls_tg, core6_cols = build_or_load_live_state_features(
            split_name=split_name,
            artifacts_dir=art,
            cutoff_dt=cutoff_dt,
            split_end_dt=split_end_dt,
            df_tr_keys=df_tr.select("pkg_no"),
            df_tg_keys=df_tg.select("pkg_no"),
        )
        if load_train_matrices:
            df_tr = df_tr.join(df_ls_tr, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        df_tg = df_tg.join(df_ls_tg, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        ls_cols.extend(core6_cols)
        del df_ls_tr, df_ls_tg
        if ls_mode == "full18":
            if load_train_matrices:
                df_st_tr, st12_cols = extract_stationary_stage_ratios(df_tr)
                df_tr = df_tr.join(df_st_tr, on="pkg_no", how="left", validate="1:1", maintain_order="left")
                del df_st_tr
            else:
                st12_cols = []
            df_st_tg, st12_tg_cols = extract_stationary_stage_ratios(df_tg)
            if not st12_cols:
                st12_cols = st12_tg_cols
            df_tg = df_tg.join(df_st_tg, on="pkg_no", how="left", validate="1:1", maintain_order="left")
            ls_cols.extend(st12_cols)
            del df_st_tg
        drop_src_tr = [c for c in extra_stage_src if c in df_tr.columns]
        drop_src_tg = [c for c in extra_stage_src if c in df_tg.columns]
        if drop_src_tr:
            df_tr = df_tr.drop(drop_src_tr)
        if drop_src_tg:
            df_tg = df_tg.drop(drop_src_tg)

    if not has_lgs_str:
        cat_maps_raw = json.loads((art / "category_maps.json").read_text(encoding="utf-8"))
        cat_maps = cat_maps_raw.get("maps", cat_maps_raw)
        id_to_lgs = {int(v): str(k) for k, v in cat_maps["lgs_company_nm"].items()}
        tg_lgs_str = np.array([id_to_lgs.get(int(v), "UNKNOWN") for v in df_tg["lgs_company_nm"].to_numpy()])
    else:
        tg_lgs_str = df_tg["lgs_company_nm_str"].to_numpy()

    tr_pay_ts: np.ndarray | None = None
    hl = rec.get("time_decay_half_life_days")
    cap_h = rec.get("train_outlier_cap_hours")
    if load_train_matrices:
        use_temp_es = bool(rec.get("temporal_early_stop", False))
        # 计算训练样本权重 w_tr（时间衰减 + 训练端极端噪声温和降权；仅限训练集，绝不碰验证/测试集！）
        w_tr = (
            df_tr["ipcw_weight"].to_numpy().astype(np.float32)
            if opt.get("use_ipcw", False) and cfg["ipcw"]["enabled"]
            else np.ones(len(df_tr), dtype=np.float32)
        )
        if (hl is not None and float(hl) > 0) or use_temp_es:
            pay_df = pl.scan_parquet(art / "train_core.parquet").select(["pkg_no", "pay_time"]).collect()
            tr_pay_aligned = df_tr.select("pkg_no").join(pay_df, on="pkg_no", how="left", maintain_order="left")
            if use_temp_es:
                tr_pay_ts = tr_pay_aligned["pay_time"].dt.epoch("s").fill_null(0).to_numpy().astype(np.int64)
            if hl is not None and float(hl) > 0:
                age_days = (
                    tr_pay_aligned.select(
                        ((pl.col("pay_time").max() - pl.col("pay_time")).dt.total_seconds() / 86400.0)
                        .fill_null(0.0)
                        .clip(lower_bound=0.0)
                        .alias("_age")
                    )["_age"]
                    .to_numpy()
                    .astype(np.float64)
                )
                w_tr = (w_tr * np.exp(-math.log(2.0) * age_days / float(hl))).astype(np.float32)
            del pay_df, tr_pay_aligned

        y_tr_rem: np.ndarray | None = df_tr["y_rem_hours"].to_numpy().astype(np.float32)
        if cap_h is not None and float(cap_h) > 0:
            w_tr[y_tr_rem > float(cap_h)] *= 0.25

        w_tr = (w_tr / max(float(np.mean(w_tr)), 1e-6)).astype(np.float32)
    else:
        y_tr_rem = None
        w_tr = None

    # V5-1d: optionally drop high-cardinality raw integer IDs (shpp_city_nm) from tree splits after spatial lookups
    if bool(rec.get("drop_high_card_raw_int_for_trees", False)):
        cat_cols = [c for c in cat_cols if c != "shpp_city_nm"]

    cat_card: dict[str, int] = {}
    low_card_cats: list[str] = []
    for c in cat_cols:
        known = df_tr[c].unique().implode()
        df_tg = df_tg.with_columns(pl.when(pl.col(c).is_in(known)).then(pl.col(c)).otherwise(0).alias(c))
        mx = int(df_tr[c].max() or 0) + 1
        cat_card[c] = max(mx, 2)
        if cat_card[c] <= 250:
            low_card_cats.append(c)

    aux_cols: list[str] = []
    if bool(rec.get("use_v5_stage_aux", False)):
        from src.v5_stage_aux import build_or_load_v5_stage_aux
        df_aux_tr, df_aux_tg, aux_cols = build_or_load_v5_stage_aux(
            split_name=split_name,
            artifacts_dir=art,
            cutoff_dt=cutoff_dt,
            df_sp_tr=df_sp_tr,
            df_sp_tg=df_sp_tg,
            sp_cols=sp_cols,
            num_base_cols=CLEAN_BASE_NUM_COLS,
            cat_cols=cat_cols,
            cat_card=cat_card,
            p_obs_min=p_obs_min,
            seed=int(cfg["project"]["seed"]),
        )
        if load_train_matrices:
            df_tr = df_tr.join(df_aux_tr, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        df_tg = df_tg.join(df_aux_tg, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        del df_aux_tr, df_aux_tg

    num_cols = CLEAN_BASE_NUM_COLS + sp_cols + ls_cols + aux_cols
    feat_cols = num_cols + cat_cols
    forbidden = set(feat_cols) & FORBIDDEN_FEATURE_NAMES
    if forbidden:
        raise ValueError(f"优化模型包含被禁用的单包裹字段：{sorted(forbidden)}")

    pre_tg = df_tg["pre_issue_hours"].to_numpy().astype(np.float64)
    pkg_tg = df_tg["pkg_no"].to_numpy()
    y_tg_total = df_tg["y_total_hours"].to_numpy().astype(np.float64) if "y_total_hours" in df_tg.columns else None
    n_tr_rows = len(df_tr)
    del df_sp_tr, df_sp_tg
    gc.collect()

    if load_train_matrices:
        X_tr_num, X_tr_cat = _polars_to_matrices_inplace(df_tr, num_cols, cat_cols)
    else:
        X_tr_num = None
        X_tr_cat = None
    del df_tr
    gc.collect()

    X_tg_num, X_tg_cat = _polars_to_matrices_inplace(df_tg, num_cols, cat_cols)
    del df_tg
    gc.collect()

    print(
        f"[OPT DATA READY] {split_name}: train={n_tr_rows:,} × {len(feat_cols)} "
        f"(num={len(num_cols)}, cat={len(cat_cols)}, aux={len(aux_cols)}, load_tr={load_train_matrices}) | target={len(pkg_tg):,} | "
        f"drop={rec['drop_anomalous_dates']}, hl={hl}, cap={cap_h}",
        flush=True,
    )
    return {
        "split_name": split_name,
        "recipe": rec,
        "artifacts_dir": art,
        "cutoff_dt": cutoff_dt,
        "split_end_dt": split_end_dt,
        "snapshot_every": str(opt.get("causal_snapshot_every", "1w")),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feat_cols": feat_cols,
        "low_card_cats": low_card_cats,
        "cat_card": cat_card,
        "X_tr_num": X_tr_num,
        "X_tr_cat": X_tr_cat,
        "X_tg_num": X_tg_num,
        "X_tg_cat": X_tg_cat,
        "y_tr_rem": y_tr_rem,
        "w_tr": w_tr,
        "tr_pay_ts": tr_pay_ts,
        "pre_tg": pre_tg,
        "pkg_tg": pkg_tg,
        "lgs_tg": tg_lgs_str,
        "y_tg_total": y_tg_total,
    }


def _make_tree_dataframe(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    low_card_cats: list[str],
    cat_card: dict[str, int],
    as_pandas_cat: bool = True,
    copy: bool = False,
) -> pd.DataFrame:
    data: dict[str, Any] = {c: X_num[:, i] for i, c in enumerate(num_cols)}
    low_set = set(low_card_cats)
    for j, c in enumerate(cat_cols):
        if as_pandas_cat and c in low_set:
            dtype = pd.CategoricalDtype(categories=list(range(cat_card[c])))
            data[c] = pd.Categorical.from_codes(np.clip(X_cat[:, j], 0, cat_card[c] - 1), dtype=dtype)
        else:
            data[c] = X_cat[:, j].astype(np.float32) if not as_pandas_cat else X_cat[:, j].astype(np.int32)
    return pd.DataFrame(data, copy=copy)


def _run_xgb_family(
    bundle: dict[str, Any],
    seed: int = 2026,
    n_estimators: int = 550,
    max_depth: int = 6,
    log_target: bool = False,
    free_bundle_inputs: bool = False,
) -> dict[str, np.ndarray]:
    """共享 XGBoost Hist Depth-wise 训练核心（支持线性目标与 log1p 乘性重尾目标，均配 PseudoHuber 均值头）。"""
    t0 = time.time()
    tag = "OPT-XGB-LOG" if log_target else "OPT-XGB"
    hw = probe_hardware()
    device = "cuda" if hw["gpu_available"] else "cpu"
    n_jobs = int(hw["cpu_count"])

    y_tr = bundle["y_tr_rem"]
    w_tr = bundle["w_tr"]
    rng = np.random.default_rng(seed + (101 if log_target else 0))
    val_mask = rng.random(len(y_tr)) < 0.08
    tr_mask = ~val_mask

    X_num_va = bundle["X_tr_num"][val_mask]
    X_cat_va = bundle["X_tr_cat"][val_mask]
    X_va_fit = _make_tree_dataframe(
        X_num_va, X_cat_va, bundle["num_cols"],
        bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    X_num_tr = bundle["X_tr_num"][tr_mask]
    X_cat_tr = bundle["X_tr_cat"][tr_mask]
    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
        gc.collect()
    X_tr_fit = _make_tree_dataframe(
        X_num_tr, X_cat_tr, bundle["num_cols"],
        bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )

    common_params = dict(
        tree_method="hist",
        device=device,
        n_jobs=n_jobs,
        max_depth=max_depth,
        min_child_weight=250,
        learning_rate=0.065,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_alpha=5.0,
        reg_lambda=20.0,
        max_bin=256,
        enable_categorical=True,
        max_cat_to_onehot=8,
        random_state=seed,
        early_stopping_rounds=35,
    )

    use_w = not np.allclose(w_tr, 1.0)
    y_va_fit = y_tr[val_mask]
    w_tr_fit = w_tr[tr_mask] if use_w else None
    w_va_fit = w_tr[val_mask] if use_w else None

    def _fit_with_fallback(obj: str, y_tr_slice: np.ndarray, y_va_slice: np.ndarray, extra_kw: dict[str, Any]) -> xgb.XGBRegressor:
        fit_kw: dict[str, Any] = {
            "eval_set": [(X_va_fit, y_va_slice)],
            "verbose": 200,
        }
        if use_w:
            fit_kw["sample_weight"] = w_tr_fit
            fit_kw["sample_weight_eval_set"] = [w_va_fit]
        try:
            m = xgb.XGBRegressor(objective=obj, n_estimators=n_estimators, **common_params, **extra_kw)
            m.fit(X_tr_fit, y_tr_slice, **fit_kw)
            return m
        except Exception as e:
            if common_params["device"] == "cuda":
                print(f"[{tag} WARN] CUDA {obj} failed ({e}), fallback to CPU...", flush=True)
                common_params["device"] = "cpu"
                m = xgb.XGBRegressor(objective=obj, n_estimators=n_estimators, **common_params, **extra_kw)
                m.fit(X_tr_fit, y_tr_slice, **fit_kw)
                return m
            raise

    print(f"[{tag}] Training RMSE (squarederror) mean head ({common_params['device']}, n_tr={int(tr_mask.sum()):,})...", flush=True)
    m_mean = _fit_with_fallback("reg:squarederror", y_tr[tr_mask], y_va_fit, {})

    use_v3_grid = bool(bundle.get("recipe", {}).get("use_v3_quantile_grid", False))
    taus = QUANTILE_GRID_V3 if use_v3_grid else (0.90, 0.97, 0.98)
    col_names = QUANTILE_COL_NAMES_V3 if use_v3_grid else LEGACY_QUANTILE_COLS

    y_q_target = np.log1p(np.maximum(y_tr, 0.5)).astype(np.float32) if log_target else y_tr
    print(f"[{tag}] Training MultiQuantile {list(taus)} ({common_params['device']}, log={log_target})...", flush=True)
    m_q = _fit_with_fallback(
        "reg:quantileerror",
        y_q_target[tr_mask],
        y_q_target[val_mask],
        {"quantile_alpha": np.array(taus, dtype=np.float32)},
    )
    del X_tr_fit, X_va_fit, X_num_tr, X_cat_tr, X_num_va, X_cat_va
    gc.collect()

    X_tg = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"], bundle["num_cols"],
        bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    pred_mu = m_mean.predict(X_tg).astype(np.float64)
    pred_qs = m_q.predict(X_tg).astype(np.float64)
    del m_mean, m_q, X_tg
    if free_bundle_inputs:
        bundle["X_tg_num"] = None
        bundle["X_tg_cat"] = None
    gc.collect()

    if log_target:
        pred_qs = np.clip(np.expm1(pred_qs), 0.5, 2000.0)

    pre = bundle["pre_tg"]
    mu, q_mat, cross = enforce_monotonic_grid(pre + pred_mu, pre[:, None] + pred_qs, taus, pre + 1.0)
    print(f"[{tag} DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={cross*100:.2f}%", flush=True)
    out: dict[str, Any] = {"pred_mean": mu, "raw_cross": cross}
    for j, cname in enumerate(col_names):
        out[cname] = q_mat[:, j]
    return out


def train_family_xgb(
    bundle: dict[str, Any], seed: int = 2026, n_estimators: int = 550, max_depth: int = 6,
    free_bundle_inputs: bool = False,
) -> dict[str, np.ndarray]:
    return _run_xgb_family(
        bundle, seed=seed, n_estimators=n_estimators, max_depth=max_depth,
        log_target=False, free_bundle_inputs=free_bundle_inputs,
    )


def train_family_xgb_log(
    bundle: dict[str, Any], seed: int = 2026, n_estimators: int = 550, max_depth: int = 6,
    free_bundle_inputs: bool = False,
) -> dict[str, np.ndarray]:
    return _run_xgb_family(
        bundle, seed=seed, n_estimators=n_estimators, max_depth=max_depth,
        log_target=True, free_bundle_inputs=free_bundle_inputs,
    )


def build_aft_bounds(
    df_pre_cutoff: pl.DataFrame,
    cutoff_dt: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """根据严禁跨越 cutoff_dt 的观测时刻构造零泄漏 AFT 左右边界与成熟小时数。"""
    signed_pre = (pl.col("sign_time").is_not_null() & (pl.col("sign_time") < cutoff_dt)).fill_null(False)
    elapsed_h = ((pl.lit(cutoff_dt).cast(pl.Datetime("ms")) - pl.col("issue_time")).dt.total_seconds() / 3600.0).cast(pl.Float64)
    y_obs_clip = pl.col("y_rem_hours").cast(pl.Float64).clip(0.5, 2000.0)
    cens_low = elapsed_h.clip(0.5, 2000.0)
    tmp = df_pre_cutoff.select(
        signed_pre.alias("_is_obs"),
        pl.when(signed_pre).then(y_obs_clip).otherwise(cens_low).cast(pl.Float32).alias("_y_lo"),
        pl.when(signed_pre).then(y_obs_clip).otherwise(pl.lit(float("inf"))).cast(pl.Float32).alias("_y_hi"),
        elapsed_h.cast(pl.Float32).alias("_elapsed_h"),
    )
    return (
        tmp["_y_lo"].to_numpy(),
        tmp["_y_hi"].to_numpy(),
        tmp["_is_obs"].to_numpy(),
        tmp["_elapsed_h"].to_numpy(),
    )


def _resolve_aft_cache_path(
    split_name: str,
    art: Path,
    rec: dict[str, Any],
    cutoff_dt: datetime,
    snapshot_every: str,
) -> Path:
    ls_mode = str(rec.get("live_state_mode", "none"))
    sp_ver = str(rec.get("spatial_feature_version", "v2"))
    use_aux = bool(rec.get("use_v5_stage_aux", False))
    drop_list = sorted(set(str(x).strip() for x in (rec.get("drop_anomalous_dates") or []) if str(x).strip()))
    drop_tag = "nodrop" if not drop_list else ("drop_" + "_".join(d.replace("-", "") for d in drop_list))
    post_tag = "post1" if rec.get("include_post_oof", True) else "post0"
    burnin = max(0, int(rec.get("burnin_days", 0)))
    req_files = [art / "train_core.parquet", art / "stage_events_clean.parquet"]
    if split_name == "full_test":
        req_files.append(art / "test_core.parquet")
    f_sig = hashlib.sha256(repr([(p.stat().st_size, p.stat().st_mtime_ns) for p in req_files]).encode()).hexdigest()[:12]
    v5_sfx = f"_sp{sp_ver}_aux{int(use_aux)}" if (sp_ver != "v2" or use_aux) else ""
    cache_key = f"aft_v1_{split_name}_{f_sig}_{cutoff_dt:%Y%m%d}_{snapshot_every}_{drop_tag}_{post_tag}_ls{ls_mode}_burn{burnin}{v5_sfx}"
    cache_dir = art / "aft_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{cache_key}.parquet"


def _get_aft_cache_path(bundle: dict[str, Any]) -> Path:
    return _resolve_aft_cache_path(
        split_name=str(bundle["split_name"]),
        art=Path(bundle["artifacts_dir"]),
        rec=bundle["recipe"],
        cutoff_dt=bundle["cutoff_dt"],
        snapshot_every=str(bundle["snapshot_every"]),
    )


def _build_or_load_aft_matrix(bundle: dict[str, Any], build_only: bool = False) -> tuple[np.ndarray, ...]:
    """为 xgb_aft 构造并缓存全量 pre-cutoff (含未签收右截尾) 的严格对齐特征与 AFT 边界。"""
    split_name = str(bundle["split_name"])
    art = Path(bundle["artifacts_dir"])
    rec = bundle["recipe"]
    cutoff_dt: datetime = bundle["cutoff_dt"]
    split_end_dt: datetime | None = bundle["split_end_dt"]
    ls_mode = str(rec.get("live_state_mode", "none"))
    drop_list = sorted(set(str(x).strip() for x in (rec.get("drop_anomalous_dates") or []) if str(x).strip()))
    burnin = max(0, int(rec.get("burnin_days", 0)))
    cache_pq = _get_aft_cache_path(bundle)
    cache_key = cache_pq.stem

    num_cols: list[str] = bundle["num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    if cache_pq.exists():
        if build_only:
            avail = set(pl.scan_parquet(cache_pq).collect_schema().names())
            if all(c in avail for c in num_cols + cat_cols):
                print(f"[OPT-XGB-AFT CACHE HIT (BUILD_ONLY)] {split_name} ({cache_key})", flush=True)
                return ()
        df_c = pl.read_parquet(cache_pq)
        if all(c in df_c.columns for c in num_cols + cat_cols):
            print(f"[OPT-XGB-AFT CACHE HIT] {split_name} ({cache_key}): rows={len(df_c):,}", flush=True)
            y_lo = df_c["y_lo"].to_numpy().astype(np.float32)
            y_hi = df_c["y_hi"].to_numpy().astype(np.float32)
            is_obs = df_c["is_obs"].to_numpy().astype(bool)
            elapsed_h = df_c["elapsed_h"].to_numpy().astype(np.float32)
            lgs_arr = df_c["lgs_company_nm"].to_numpy().astype(np.int32)
            X_aft_num, X_aft_cat = _polars_to_matrices_inplace(df_c, num_cols, cat_cols)
            del df_c
            gc.collect()
            return X_aft_num, X_aft_cat, y_lo, y_hi, is_obs, elapsed_h, lgs_arr

    t0 = time.time()
    tr_core = pl.read_parquet(art / "train_core.parquet").with_columns(
        pl.col("shpp_post_no").fill_null(0).cast(pl.Int32)
    )
    df_aft = tr_core.filter((pl.col("pay_time") < cutoff_dt) & (pl.col("issue_time") < cutoff_dt))
    if drop_list:
        df_aft = df_aft.filter(~pl.col("pay_time").dt.strftime("%Y-%m-%d").is_in(drop_list))
    if burnin > 0:
        min_iss = df_aft["issue_time"].min()
        if min_iss is not None:
            df_aft = df_aft.filter(pl.col("issue_time") >= min_iss + timedelta(days=burnin))

    df_aft = _add_deterministic_features(df_aft, cutoff_dt)

    # 使用 feat_{split}_train 中的交叉类别编码表确保 1:1 ID 一致
    feat_tr_path = art / f"features/feat_{split_name}_train.parquet"
    cross_specs = [
        ("x_lgs_chnl", "lgs_company_nm", "shpp_chnl"),
        ("x_stk_sair", "stk_cate_tp_nm", "start_airport_cd"),
        ("x_eair_prvn", "end_airport_cd", "shpp_prvn_nm"),
        ("x_lgs_prvn", "lgs_company_nm", "shpp_prvn_nm"),
    ]
    feat_tr_cols = pl.scan_parquet(feat_tr_path).collect_schema().names()
    for cname, c1, c2 in cross_specs:
        if cname in cat_cols:
            if cname in feat_tr_cols:
                cmap = (
                    pl.scan_parquet(feat_tr_path)
                    .select([c1, c2, cname])
                    .unique(subset=[c1, c2])
                    .collect()
                )
                df_aft = df_aft.join(cmap, on=[c1, c2], how="left").with_columns(pl.col(cname).fill_null(0).cast(pl.Int32))
            else:
                df_aft = df_aft.with_columns(pl.lit(0, dtype=pl.Int32).alias(cname))

    cat_maps_raw = json.loads((art / "category_maps.json").read_text(encoding="utf-8"))
    cat_maps = cat_maps_raw.get("maps", cat_maps_raw)
    missing_start_id = int(cat_maps.get("start_airport_cd", {}).get("MISSING", 1))
    missing_end_id = int(cat_maps.get("end_airport_cd", {}).get("MISSING", 8))
    combined_flag_id = int(cat_maps.get("combine_flag", {}).get("CF_0001", 1))

    sp_ver = str(rec.get("spatial_feature_version", "v2"))
    use_aux = bool(rec.get("use_v5_stage_aux", False))
    is_v5_sp = sp_ver == "v5"
    pool_cols = ["pkg_no", "shpp_post_no", "pay_time", "issue_time", "weight", "stk_cate_tp_nm", "start_airport_cd", "end_airport_cd", "combine_flag"]
    if is_v5_sp and "post_raw_hash" in tr_core.columns:
        pool_cols.append("post_raw_hash")
    if split_name == "full_test":
        te_schema = set(pl.scan_parquet(art / "test_core.parquet").collect_schema().names())
        te_take = [c for c in pool_cols if c in te_schema]
        te_pool = pl.scan_parquet(art / "test_core.parquet").select(te_take).collect()
        if "post_raw_hash" in pool_cols and "post_raw_hash" not in te_pool.columns:
            te_pool = te_pool.with_columns(pl.lit(0, dtype=pl.Int64).alias("post_raw_hash"))
        df_pool = pl.concat([tr_core.select(pool_cols), te_pool.select(pool_cols)], how="vertical")
        del te_pool
    else:
        df_pool = tr_core.filter(pl.col("pay_time") <= pl.lit(split_end_dt)).select(pool_cols) if split_end_dt is not None else tr_core.select(pool_cols)

    df_causal, causal_cols = compute_causal_pkg_features(
        df_pool=df_pool,
        target_pkgs=df_aft.select("pkg_no"),
        missing_start_air_id=missing_start_id,
        missing_end_air_id=missing_end_id,
        combined_flag_id=combined_flag_id,
        include_repeat_v5=is_v5_sp,
    )
    del df_pool

    req_sp_cols = [
        "pkg_no", "pre_issue_hours", "lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm",
        "mode_category", "operation_type", "shpp_prvn_nm", "shpp_city_nm",
        "start_airport_cd", "end_airport_cd", "shpp_post_no", "issue_time",
    ]
    if is_v5_sp:
        req_sp_cols.extend(["business_tp", "route_cat", "weight"])
    stage_vals = SPATIAL_STAGE_VALUES_V5 if is_v5_sp else SPATIAL_STAGE_VALUES
    ev_schema_names = set(pl.scan_parquet(art / "stage_events_clean.parquet").collect_schema().names())
    stage_vals_avail = tuple(v for v in stage_vals if v in ev_schema_names)
    stage_cols_avail = list(dict.fromkeys(STAGE_VISIBLE_COLS[v] for v in stage_vals_avail if STAGE_VISIBLE_COLS[v] in ev_schema_names))
    history = (
        tr_core.filter((pl.col("sign_time") < cutoff_dt) & (pl.col("pay_time") < cutoff_dt))
        .select(req_sp_cols + ["sign_time", "y_rem_hours"])
        .join(
            pl.scan_parquet(art / "stage_events_clean.parquet").select(["pkg_no", *stage_vals_avail, *stage_cols_avail]).collect(),
            on="pkg_no", how="left",
        )
    )
    dst_sp_cols = req_sp_cols + (["pay_time"] if is_v5_sp else [])
    profiles, sp_prof_cols = attach_forward_spatial_profiles(
        df_aft.select(dst_sp_cols), history, cutoff_dt, str(bundle["snapshot_every"]), bool(rec.get("include_post_oof", True)),
        feature_version=sp_ver,
    )
    del history
    df_aft = df_aft.join(profiles, on="pkg_no", how="left", validate="1:1", maintain_order="left").join(
        df_causal, on="pkg_no", how="left", validate="1:1", maintain_order="left"
    )
    del profiles, df_causal

    if ls_mode in ("core6", "full18"):
        te_core_ls = (
            pl.scan_parquet(art / "test_core.parquet").select(["pkg_no", "pay_time", "issue_time", "lgs_company_nm", "shpp_chnl"]).collect()
            if split_name == "full_test" else None
        )
        ls_df, _ = compute_live_state_from_frames(
            df_tr_core=tr_core.select(["pkg_no", "pay_time", "issue_time", "sign_time", "lgs_company_nm", "shpp_chnl"]),
            df_targets=df_aft.select(["pkg_no", "issue_time", "lgs_company_nm", "shpp_chnl"]),
            cutoff_dt=cutoff_dt,
            split_end_dt=split_end_dt,
            df_te_core=te_core_ls,
        )
        df_aft = df_aft.join(ls_df, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        del ls_df, te_core_ls

        if ls_mode == "full18":
            man = json.loads((art / "hist_stage_stats_manifest.json").read_text(encoding="utf-8"))
            _, _, base_split = _resolve_split_window(bundle.get("cfg_raw", {"splits": {}}), split_name) if "cfg_raw" in bundle else (cutoff_dt, split_end_dt, split_name[:-7] if split_name.endswith("_uncens") else split_name)
            snaps = {k: pl.read_parquet(v) for k, v in man[base_split].items()}
            inflow_cols = ["stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "issue_time", "weight", "pay_time"]
            if split_name == "full_test":
                inflow_df = pl.concat([tr_core.select(inflow_cols), pl.scan_parquet(art / "test_core.parquet").select(inflow_cols).collect()], how="vertical")
            else:
                inflow_df = tr_core.filter(pl.col("pay_time") <= split_end_dt).select(inflow_cols) if split_end_dt is not None else tr_core.select(inflow_cols)

            st_work = df_aft.select(["pkg_no", "issue_time", "stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "start_airport_cd", "end_airport_cd", "shpp_prvn_nm"])
            st_work = _asof_join(st_work, _build_hourly_inflow_features(inflow_df, "stk_cate_tp_nm", "wh"), ["stk_cate_tp_nm"])
            st_work = _asof_join(st_work, _build_hourly_inflow_features(inflow_df, "lgs_company_nm", "lgs"), ["lgs_company_nm"])
            st_work = _asof_join(st_work, _build_hourly_inflow_features(inflow_df, "shpp_chnl", "ch"), ["shpp_chnl"])
            st_work = _asof_join(st_work, snaps["stage_w_wh"], ["stk_cate_tp_nm"])
            st_work = _asof_join(st_work, snaps["stage_w_chnl"], ["lgs_company_nm", "shpp_chnl"])
            st_work = _asof_join(st_work, snaps["stage_l_air"], ["start_airport_cd"])
            st_work = _asof_join(st_work, snaps["stage_c_air"], ["end_airport_cd"])
            st_work = _asof_join(st_work, snaps["stage_m_lgs_prvn"], ["lgs_company_nm", "shpp_prvn_nm"])
            st_work = _asof_join(st_work, snaps["stage_m_lgs"], ["lgs_company_nm"])
            st_ratios, _ = extract_stationary_stage_ratios(st_work)
            df_aft = df_aft.join(st_ratios, on="pkg_no", how="left", validate="1:1", maintain_order="left")
            del st_work, st_ratios, inflow_df, snaps

    y_lo, y_hi, is_obs, elapsed_h = build_aft_bounds(df_aft, cutoff_dt)
    del tr_core
    gc.collect()

    if use_aux:
        from src.v5_stage_aux import compute_stage_aux_causal_features

        ev_needed = [
            "pkg_no",
            "w_send_h", STAGE_VISIBLE_COLS["w_send_h"],
            "l_linehaul_h", "l_delay_h", STAGE_VISIBLE_COLS["l_linehaul_h"],
            "m_hub_h", STAGE_VISIBLE_COLS["m_hub_h"],
            "m_outsend_h", STAGE_VISIBLE_COLS["m_outsend_h"],
        ]
        df_hist_stages = pl.scan_parquet(art / "stage_events_clean.parquet").select(ev_needed).collect()
        aux_num_cols = list(dict.fromkeys(CLEAN_BASE_NUM_COLS + sp_prof_cols + causal_cols))
        dtr_aux, _ = compute_stage_aux_causal_features(
            df_tr_feats=df_aft,
            df_tg_feats=df_aft.head(1),
            df_hist_stages=df_hist_stages,
            cutoff_dt=cutoff_dt,
            num_cols=aux_num_cols,
            cat_cols=cat_cols,
            cat_card=bundle["cat_card"],
            seed=2026,
        )
        del df_hist_stages
        df_aft = df_aft.join(dtr_aux, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        del dtr_aux
        gc.collect()

    df_aft = df_aft.select(num_cols + cat_cols).with_columns(
        pl.Series("y_lo", y_lo),
        pl.Series("y_hi", y_hi),
        pl.Series("is_obs", is_obs),
        pl.Series("elapsed_h", elapsed_h),
    )
    gc.collect()
    df_aft.write_parquet(cache_pq, compression="zstd")
    print(
        f"[OPT-XGB-AFT CACHE SAVED] {split_name}: rows={len(df_aft):,} "
        f"(obs={int(is_obs.sum()):,}, censored={int((~is_obs).sum()):,}), elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    if build_only:
        del df_aft
        gc.collect()
        return ()
    lgs_arr = df_aft["lgs_company_nm"].to_numpy().astype(np.int32)
    X_aft_num, X_aft_cat = _polars_to_matrices_inplace(df_aft, num_cols, cat_cols)
    del df_aft
    gc.collect()
    return X_aft_num, X_aft_cat, y_lo, y_hi, is_obs, elapsed_h, lgs_arr


def check_aft_cache_ready(
    split_name: str, cfg: dict[str, Any], recipe: dict[str, Any] | None = None
) -> tuple[Path | None, bool]:
    """Return (cache_pq, is_ready) without loading any data matrices."""
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    rec = recipe if recipe is not None else resolve_recipe_from_cfg_or_overrides(cfg)
    opt = cfg.get("opt_v2", {})
    cutoff_dt, _, _ = _resolve_split_window(cfg, split_name)
    snapshot_every = str(opt.get("causal_snapshot_every", "1w"))
    req_files = [art / "train_core.parquet", art / "stage_events_clean.parquet"]
    if split_name == "full_test":
        req_files.append(art / "test_core.parquet")
    if not all(p.is_file() for p in req_files):
        return None, False
    fast_pq = _resolve_aft_cache_path(split_name, art, rec, cutoff_dt, snapshot_every)
    if not fast_pq.is_file():
        return fast_pq, False
    avail = set(pl.scan_parquet(fast_pq).collect_schema().names())
    req_min = {"y_lo", "y_hi", "is_obs", "elapsed_h", "lgs_company_nm", *CLEAN_BASE_NUM_COLS}
    return fast_pq, req_min.issubset(avail)


def ensure_aft_cache(split_name: str, cfg: dict[str, Any], recipe: dict[str, Any] | None = None) -> Path:
    """Lightweight helper to build/verify aft_cache parquet without loading 3.8GB X_tr_num."""
    rec = recipe if recipe is not None else resolve_recipe_from_cfg_or_overrides(cfg)
    fast_pq, is_ready = check_aft_cache_ready(split_name, cfg, recipe=rec)
    if is_ready and fast_pq is not None:
        print(f"[OPT-XGB-AFT CACHE HIT (FAST)] {split_name} ({fast_pq.stem})", flush=True)
        return fast_pq

    bundle = load_opt_split_data(split_name, cfg, recipe=rec, load_train_matrices=False)
    _build_or_load_aft_matrix(bundle, build_only=True)
    cache_pq = _get_aft_cache_path(bundle)
    del bundle
    gc.collect()
    return cache_pq


def _kaplan_meier_survival(
    t_vals: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute step-wise Kaplan-Meier survival S(t) at unique observed event times."""
    t = np.asarray(t_vals, dtype=np.float64)
    ev = np.asarray(events, dtype=bool)
    if len(t) == 0 or not np.any(ev):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    t_sorted = np.sort(t)
    t_ev_all = t[ev]
    uniq_ev, d_counts = np.unique(t_ev_all, return_counts=True)
    n_at_risk = len(t_sorted) - np.searchsorted(t_sorted, uniq_ev, side="left")
    haz = d_counts.astype(np.float64) / np.maximum(n_at_risk.astype(np.float64), 1.0)
    s_ev = np.cumprod(np.clip(1.0 - haz, 0.0, 1.0))
    return uniq_ev.astype(np.float64), np.clip(s_ev, 0.0, 1.0)


def _fit_logres_gpd_tail(
    t_vals: np.ndarray,
    events: np.ndarray,
    xi_max: float = 0.40,
) -> tuple[float, float, int]:
    """Fit bounded GPD (xi in [0, xi_max], sigma > 0.05) on right tail of observed residuals."""
    t_ev = np.asarray(t_vals, dtype=np.float64)[np.asarray(events, dtype=bool)]
    if len(t_ev) < 30:
        return 0.0, 0.15, 0
    u_tail = float(np.quantile(t_ev, 0.85))
    z = t_ev[t_ev > u_tail] - u_tail
    if len(z) < 10:
        return 0.0, max(float(np.std(t_ev)), 0.10), 0
    z_mean = max(float(np.mean(z)), 0.05)
    log_s0 = math.log(z_mean)

    def nll(params: np.ndarray) -> float:
        xi = float(params[0])
        sig = math.exp(float(params[1]))
        if xi <= 1e-6:
            return float(len(z) * math.log(sig) + np.sum(z) / sig)
        arg = 1.0 + xi * z / sig
        if np.any(arg <= 1e-12):
            return 1e18
        return float(len(z) * math.log(sig) + (1.0 + 1.0 / xi) * np.sum(np.log(arg)))

    best_xi, best_sig = 0.0, z_mean
    best_val = nll(np.array([0.0, log_s0]))
    for xi0 in (0.05, 0.15, 0.30):
        res = minimize(
            nll,
            np.array([xi0, log_s0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.0, float(xi_max)), (math.log(0.05), math.log(2.0))],
        )
        if np.isfinite(res.fun) and res.fun < best_val:
            best_val = float(res.fun)
            best_xi = float(np.clip(res.x[0], 0.0, float(xi_max)))
            best_sig = float(math.exp(res.x[1]))
    return best_xi, best_sig, int(len(z))


def _km_gpd_quantiles_and_mean(
    t_vals: np.ndarray,
    events: np.ndarray,
    taus: tuple[float, ...],
    xi_g: float,
    sigma_g: float,
    res_cap: float = 2.2,
    r_floor: float = -2.5,
) -> tuple[np.ndarray, float]:
    """Invert KM survival curve (+ GPD tail beyond max observed event) and integrate E[exp(R)]."""
    uniq_ev, s_ev = _kaplan_meier_survival(t_vals, events)
    if len(uniq_ev) == 0:
        return np.zeros(len(taus), dtype=np.float64), 1.0

    t_anchor = min(float(uniq_ev[-1]), float(res_cap))
    s_anchor = float(s_ev[-1])
    sig = max(float(sigma_g), 0.05)
    xi = float(np.clip(xi_g, 0.0, 0.40))

    q_out = np.empty(len(taus), dtype=np.float64)
    for j, tau in enumerate(taus):
        target_s = 1.0 - float(tau)
        if target_s >= s_anchor:
            idx = int(np.searchsorted(-s_ev, -target_s, side="left"))
            idx = min(idx, len(uniq_ev) - 1)
            q_out[j] = float(np.clip(uniq_ev[idx], r_floor, res_cap))
        else:
            sa = max(s_anchor, 1e-6)
            ratio = max(sa / max(target_s, 1e-6), 1.0)
            if xi <= 1e-6:
                q_t = t_anchor + sig * math.log(ratio)
            else:
                q_t = t_anchor + (sig / xi) * (ratio ** xi - 1.0)
            q_out[j] = float(np.clip(q_t, r_floor, res_cap))

    # Conservative integral: E[exp(min(R, res_cap))] = exp(r0) + int_{r0}^{res_cap} exp(r) S(r) dr
    r0 = min(float(r_floor), float(uniq_ev[0]))
    ev_clip = np.minimum(uniq_ev, float(res_cap))
    left_pts = np.concatenate([[r0], ev_clip[:-1]])
    right_pts = ev_clip
    s_left = np.concatenate([[1.0], s_ev[:-1]])
    int_body = float(np.sum(s_left * (np.exp(right_pts) - np.exp(left_pts))))

    int_tail = 0.0
    if s_anchor > 1e-9 and float(res_cap) > t_anchor + 1e-9:
        nodes_01 = 0.5 * (1.0 + np.polynomial.legendre.leggauss(16)[0])
        weights_01 = 0.5 * np.polynomial.legendre.leggauss(16)[1]
        r_pts = t_anchor + (float(res_cap) - t_anchor) * nodes_01
        u_pts = r_pts - t_anchor
        if xi <= 1e-6:
            s_pts = s_anchor * np.exp(-u_pts / sig)
        else:
            s_pts = s_anchor * np.power(1.0 + xi * u_pts / sig, -1.0 / xi)
        int_tail = float((float(res_cap) - t_anchor) * np.sum(weights_01 * np.exp(r_pts) * s_pts))

    mean_mult = float(np.clip(math.exp(r0) + int_body + int_tail, math.exp(r_floor), math.exp(res_cap)))
    return q_out, mean_mult


def fit_km_ipcw_logres_table(
    y_lo_va: np.ndarray,
    is_obs_va: np.ndarray,
    loc_va: np.ndarray,
    lgs_va: np.ndarray,
    taus: tuple[float, ...],
    res_cap: float = 2.2,
    r_floor: float = -2.5,
    min_bin_events: int = 30,
    min_carrier_events: int = 50,
    shrink_m0: float = 500.0,
) -> dict[str, Any]:
    """Fit 3-level hierarchical KM+GPD log-residual multipliers on all val samples (incl. censored)."""
    y_arr = np.asarray(y_lo_va, dtype=np.float64)
    ev_arr = np.asarray(is_obs_va, dtype=bool)
    loc_arr = np.maximum(np.asarray(loc_va, dtype=np.float64), 0.5)
    lgs_arr = np.asarray(lgs_va, dtype=np.int64)
    t_res = np.clip(np.log(np.maximum(y_arr, 0.5)) - np.log(loc_arr), float(r_floor), float(res_cap))

    xi_global, sig_global, _ = _fit_logres_gpd_tail(t_res, ev_arr, xi_max=0.40)
    g_q_shifts, g_mean_mult = _km_gpd_quantiles_and_mean(
        t_res, ev_arr, taus, xi_global, sig_global, res_cap=res_cap, r_floor=r_floor
    )

    carrier_table: dict[int, dict[str, Any]] = {}
    for gid in sorted(set(lgs_arr.tolist())):
        mg = lgs_arr == gid
        n_g = int(mg.sum())
        tr_g = t_res[mg]
        ev_g = ev_arr[mg]
        loc_g = loc_arr[mg]
        n_ev_g = int(ev_g.sum())

        xi_mle, sig_mle, n_tail_g = _fit_logres_gpd_tail(tr_g, ev_g, xi_max=0.40)
        wt_tail = float(n_tail_g) / (float(n_tail_g) + 100.0) if n_tail_g > 0 else 0.0
        xi_g = float(np.clip(wt_tail * xi_mle + (1.0 - wt_tail) * xi_global, 0.0, 0.40))
        sig_g = wt_tail * sig_mle + (1.0 - wt_tail) * sig_global

        if n_ev_g >= min_carrier_events and n_g >= 50:
            cq_raw, cm_raw = _km_gpd_quantiles_and_mean(
                tr_g, ev_g, taus, xi_g, sig_g, res_cap=res_cap, r_floor=r_floor
            )
            w_c = float(n_g) / (float(n_g) + float(shrink_m0))
            c_q = w_c * cq_raw + (1.0 - w_c) * g_q_shifts
            c_m = w_c * cm_raw + (1.0 - w_c) * g_mean_mult
        else:
            c_q = g_q_shifts.copy()
            c_m = g_mean_mult

        # Split carrier into loc_va tertile bins
        if n_g >= 150:
            edges = [float(x) for x in np.quantile(loc_g, [1.0 / 3.0, 2.0 / 3.0])]
            b_ids = np.searchsorted(np.asarray(edges, dtype=np.float64), loc_g, side="right")
            bin_q: list[np.ndarray] = []
            bin_m: list[float] = []
            for b in range(3):
                mb = b_ids == b
                nb = int(mb.sum())
                neb = int(ev_g[mb].sum())
                if neb >= min_bin_events and nb >= 50:
                    bq_raw, bm_raw = _km_gpd_quantiles_and_mean(
                        tr_g[mb], ev_g[mb], taus, xi_g, sig_g, res_cap=res_cap, r_floor=r_floor
                    )
                    w_b = float(nb) / (float(nb) + float(shrink_m0))
                    bin_q.append(w_b * bq_raw + (1.0 - w_b) * c_q)
                    bin_m.append(w_b * bm_raw + (1.0 - w_b) * c_m)
                else:
                    bin_q.append(c_q.copy())
                    bin_m.append(float(c_m))
        else:
            edges = []
            bin_q = [c_q.copy()]
            bin_m = [float(c_m)]

        carrier_table[int(gid)] = {
            "n_val": n_g,
            "n_events": n_ev_g,
            "xi": round(xi_g, 5),
            "sigma": round(sig_g, 5),
            "loc_edges": edges,
            "carrier_q_shifts": c_q,
            "carrier_mean_mult": float(c_m),
            "bin_q_shifts": bin_q,
            "bin_mean_mult": bin_m,
        }

    return {
        "taus": tuple(float(t) for t in taus),
        "res_cap": float(res_cap),
        "r_floor": float(r_floor),
        "xi_global": round(xi_global, 5),
        "sigma_global": round(sig_global, 5),
        "global_q_shifts": g_q_shifts,
        "global_mean_mult": float(g_mean_mult),
        "carriers": carrier_table,
    }


def apply_km_ipcw_logres_table(
    loc_tg: np.ndarray,
    lgs_tg_id: np.ndarray,
    km_table: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply hierarchical KM+GPD log-residual multipliers to target loc predictions."""
    loc_arr = np.asarray(loc_tg, dtype=np.float64)
    lgs_arr = np.asarray(lgs_tg_id, dtype=np.int64)
    g_q = np.asarray(km_table["global_q_shifts"], dtype=np.float64)
    g_m = float(km_table["global_mean_mult"])
    q_mults = np.tile(np.exp(g_q), (len(loc_arr), 1))
    mean_mults = np.full(len(loc_arr), g_m, dtype=np.float64)

    carriers = km_table["carriers"]
    for gid in np.unique(lgs_arr):
        info = carriers.get(int(gid))
        if info is None:
            continue
        mg = lgs_arr == gid
        edges = info["loc_edges"]
        if not edges:
            q_mults[mg] = np.exp(np.asarray(info["bin_q_shifts"][0], dtype=np.float64))[None, :]
            mean_mults[mg] = float(info["bin_mean_mult"][0])
        else:
            b_ids = np.searchsorted(np.asarray(edges, dtype=np.float64), loc_arr[mg], side="right")
            idx_g = np.flatnonzero(mg)
            for b in range(len(info["bin_q_shifts"])):
                mb = b_ids == b
                if np.any(mb):
                    q_mults[idx_g[mb]] = np.exp(np.asarray(info["bin_q_shifts"][b], dtype=np.float64))[None, :]
                    mean_mults[idx_g[mb]] = float(info["bin_mean_mult"][b])
    return q_mults, mean_mults


def _df_slice_to_xgb_tree(
    df_slice: pl.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    low_card_cats: list[str],
    cat_card: dict[str, int],
) -> pd.DataFrame:
    """Convert a Polars slice into a Pandas DataFrame via drop_in_place to avoid doubling peak RAM."""
    data: dict[str, Any] = {}
    for c in num_cols:
        s = df_slice.drop_in_place(c)
        data[c] = np.nan_to_num(s.to_numpy().astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        del s
    low_set = set(low_card_cats)
    for c in cat_cols:
        s = df_slice.drop_in_place(c)
        arr = s.to_numpy().astype(np.int32, copy=False).copy()
        del s
        card = int(cat_card[c])
        bad_mask = (arr < 0) | (arr >= card)
        if np.any(bad_mask):
            arr[bad_mask] = 0
        if c in low_set:
            dtype = pd.CategoricalDtype(categories=list(range(card)))
            data[c] = pd.Categorical.from_codes(arr, dtype=dtype)
        else:
            data[c] = arr
    return pd.DataFrame(data, copy=False)


def train_family_xgb_aft(
    bundle: dict[str, Any],
    seed: int = 2026,
    n_estimators: int = 750,
    max_depth: int = 6,
    aft_scale: float = 0.60,
    free_bundle_inputs: bool = False,
) -> dict[str, np.ndarray]:
    """Family V3: XGBoost GPU survival:aft 全量含右截尾生存分析族 + 分服务商成熟残差标定 11 分位数。"""
    t0 = time.time()
    tag = "OPT-XGB-AFT"
    hw = probe_hardware()
    device = "cuda" if hw["gpu_available"] else "cpu"
    n_jobs = int(hw["cpu_count"])

    if free_bundle_inputs:
        bundle["X_tr_num"] = None
        bundle["X_tr_cat"] = None
        gc.collect()

    num_cols: list[str] = bundle["num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    cache_pq = _get_aft_cache_path(bundle)
    use_streaming_cache = bool(free_bundle_inputs and cache_pq.exists())
    if use_streaming_cache:
        avail_cols = set(pl.scan_parquet(cache_pq).collect_schema().names())
        use_streaming_cache = all(c in avail_cols for c in num_cols + cat_cols)

    if use_streaming_cache:
        df_meta = pl.read_parquet(cache_pq, columns=["y_lo", "y_hi", "is_obs", "elapsed_h", "lgs_company_nm"])
        y_lo = df_meta["y_lo"].to_numpy().astype(np.float32)
        y_hi = df_meta["y_hi"].to_numpy().astype(np.float32)
        is_obs = df_meta["is_obs"].to_numpy().astype(bool)
        elapsed_h = df_meta["elapsed_h"].to_numpy().astype(np.float32)
        lgs_ids = df_meta["lgs_company_nm"].to_numpy().astype(np.int32)
        del df_meta

        rng = np.random.default_rng(seed + 303)
        val_mask = rng.random(len(y_lo)) < 0.08
        tr_mask = ~val_mask
        val_idx = np.where(val_mask)[0].tolist()

        feat_cols_sel = num_cols + cat_cols
        df_va = (
            pl.scan_parquet(cache_pq)
            .select(feat_cols_sel)
            .with_row_index("_ri")
            .filter(pl.col("_ri").is_in(val_idx))
            .drop("_ri")
            .collect()
        )
        X_va_df = _df_slice_to_xgb_tree(df_va, num_cols, cat_cols, bundle["low_card_cats"], bundle["cat_card"])
        del df_va
        dva = xgb.DMatrix(X_va_df, enable_categorical=True, nthread=n_jobs)
        dva.set_float_info("label_lower_bound", y_lo[val_mask])
        dva.set_float_info("label_upper_bound", y_hi[val_mask])
        del X_va_df
        gc.collect()

        df_tr = (
            pl.scan_parquet(cache_pq)
            .select(feat_cols_sel)
            .with_row_index("_ri")
            .filter(~pl.col("_ri").is_in(val_idx))
            .drop("_ri")
            .collect()
        )
        X_tr_df = _df_slice_to_xgb_tree(df_tr, num_cols, cat_cols, bundle["low_card_cats"], bundle["cat_card"])
        del df_tr
        gc.collect()
        dtr = xgb.DMatrix(X_tr_df, enable_categorical=True, nthread=n_jobs)
        dtr.set_float_info("label_lower_bound", y_lo[tr_mask])
        dtr.set_float_info("label_upper_bound", y_hi[tr_mask])
        del X_tr_df
        gc.collect()
    else:
        X_num_all, X_cat_all, y_lo, y_hi, is_obs, elapsed_h, lgs_ids = _build_or_load_aft_matrix(bundle)
        X_cat_clamped = X_cat_all.copy()
        del X_cat_all
        for j, cname in enumerate(cat_cols):
            card = int(bundle["cat_card"][cname])
            bad_mask = (X_cat_clamped[:, j] < 0) | (X_cat_clamped[:, j] >= card)
            if np.any(bad_mask):
                X_cat_clamped[bad_mask, j] = 0

        rng = np.random.default_rng(seed + 303)
        val_mask = rng.random(len(y_lo)) < 0.08
        tr_mask = ~val_mask

        X_num_va = X_num_all[val_mask]
        X_cat_va = X_cat_clamped[val_mask]
        X_va_df = _make_tree_dataframe(
            X_num_va, X_cat_va, num_cols, cat_cols, bundle["low_card_cats"], bundle["cat_card"],
            as_pandas_cat=True, copy=False,
        )
        dva = xgb.DMatrix(X_va_df, enable_categorical=True, nthread=n_jobs)
        dva.set_float_info("label_lower_bound", y_lo[val_mask])
        dva.set_float_info("label_upper_bound", y_hi[val_mask])
        del X_va_df, X_num_va, X_cat_va

        X_num_tr = X_num_all[tr_mask]
        X_cat_tr = X_cat_clamped[tr_mask]
        del X_num_all, X_cat_clamped
        gc.collect()
        X_tr_df = _make_tree_dataframe(
            X_num_tr, X_cat_tr, num_cols, cat_cols, bundle["low_card_cats"], bundle["cat_card"],
            as_pandas_cat=True, copy=False,
        )
        dtr = xgb.DMatrix(X_tr_df, enable_categorical=True, nthread=n_jobs)
        dtr.set_float_info("label_lower_bound", y_lo[tr_mask])
        dtr.set_float_info("label_upper_bound", y_hi[tr_mask])
        del X_tr_df, X_num_tr, X_cat_tr
        gc.collect()

    init_base_score = float(np.clip(np.median(y_lo[tr_mask & is_obs]), 10.0, 500.0))
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": float(aft_scale),
        "base_score": init_base_score,
        "tree_method": "hist",
        "device": device,
        "nthread": n_jobs,
        "max_depth": max_depth,
        "min_child_weight": 250,
        "learning_rate": 0.08,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "reg_alpha": 5.0,
        "reg_lambda": 20.0,
        "max_bin": 256,
        "max_cat_to_onehot": 8,
        "seed": seed,
    }
    print(
        f"[{tag}] Training survival:aft ({device}, dist=normal, scale={aft_scale}, base_score={init_base_score:.1f}, "
        f"n_tr={int(tr_mask.sum()):,}, obs={int(is_obs[tr_mask].sum()):,}, cens={int((~is_obs[tr_mask]).sum()):,})...",
        flush=True,
    )
    try:
        bst = xgb.train(
            params, dtr, num_boost_round=n_estimators, evals=[(dva, "val")],
            early_stopping_rounds=40, verbose_eval=200,
        )
    except Exception as e:
        if params["device"] == "cuda":
            print(f"[{tag} WARN] CUDA AFT failed ({e}), fallback to CPU...", flush=True)
            params["device"] = "cpu"
            bst = xgb.train(
                params, dtr, num_boost_round=n_estimators, evals=[(dva, "val")],
                early_stopping_rounds=40, verbose_eval=200,
            )
        else:
            raise

    loc_va = np.clip(bst.predict(dva, iteration_range=(0, bst.best_iteration + 1)).astype(np.float64), 0.5, 2000.0)
    del dtr, dva
    gc.collect()

    X_tg = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"], num_cols,
        cat_cols, bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True, copy=False,
    )
    dtg = xgb.DMatrix(X_tg, enable_categorical=True, nthread=n_jobs)
    del X_tg
    loc_tg = np.clip(bst.predict(dtg, iteration_range=(0, bst.best_iteration + 1)).astype(np.float64), 0.5, 2000.0)
    del dtg, bst
    gc.collect()

    use_v3_grid = bool(bundle.get("recipe", {}).get("use_v3_quantile_grid", False))
    use_km_cal = bool(bundle.get("recipe", {}).get("xgb_aft_km_cal", False))
    taus = QUANTILE_GRID_V3 if use_v3_grid else (0.90, 0.97, 0.98)
    col_names = QUANTILE_COL_NAMES_V3 if use_v3_grid else LEGACY_QUANTILE_COLS
    lgs_idx = bundle["cat_cols"].index("lgs_company_nm")
    lgs_tg_id = bundle["X_tg_cat"][:, lgs_idx].astype(np.int32)

    if use_km_cal:
        km_table = fit_km_ipcw_logres_table(
            y_lo_va=y_lo[val_mask],
            is_obs_va=is_obs[val_mask],
            loc_va=loc_va,
            lgs_va=lgs_ids[val_mask],
            taus=taus,
            res_cap=2.2,
            r_floor=-2.5,
        )
        q_mults, mean_mults = apply_km_ipcw_logres_table(loc_tg, lgs_tg_id, km_table)
        p10_l, p50_l, p90_l = np.quantile(loc_tg, [0.10, 0.50, 0.90])
        print(
            f"[{tag} KM-CAL] xi_global={km_table['xi_global']:.3f} g_mean_mult={km_table['global_mean_mult']:.3f} | "
            f"loc_tg[p10/p50/p90]=[{p10_l:.1f}, {p50_l:.1f}, {p90_l:.1f}]",
            flush=True,
        )
    else:
        # 严格仅使用验证折中“已签收且满足 >= 168h 观测成熟度”的样本标定分服务商对数残差乘子
        mature_obs_va = is_obs[val_mask] & (elapsed_h[val_mask] >= 168.0)
        if int(mature_obs_va.sum()) < 500:
            mature_obs_va = is_obs[val_mask]

        y_va_m = y_lo[val_mask][mature_obs_va].astype(np.float64)
        loc_va_m = loc_va[mature_obs_va]
        lgs_va_m = lgs_ids[val_mask][mature_obs_va]
        log_res = np.clip(np.log(np.maximum(y_va_m, 0.5)) - np.log(loc_va_m), -2.5, 2.0)

        p10_l, p50_l, p90_l = np.quantile(loc_tg, [0.10, 0.50, 0.90])
        r_std, rq90, rq97 = float(np.std(log_res)), float(np.quantile(log_res, 0.90)), float(np.quantile(log_res, 0.97))
        print(
            f"[{tag} DIAG] loc_tg[p10/p50/p90]=[{p10_l:.1f}, {p50_l:.1f}, {p90_l:.1f}] | "
            f"log_res[std/q90/q97]=[{r_std:.3f}, {rq90:.3f}, {rq97:.3f}]",
            flush=True,
        )

        g_q_shifts = np.quantile(log_res, taus)
        g_mean_mult = float(np.mean(np.exp(log_res)))

        q_mults = np.tile(np.exp(g_q_shifts), (len(loc_tg), 1))
        mean_mults = np.full(len(loc_tg), g_mean_mult, dtype=np.float64)

        for gid in np.unique(lgs_tg_id):
            mg_va = lgs_va_m == gid
            n_g = int(mg_va.sum())
            if n_g >= 50:
                w_g = float(n_g) / (float(n_g) + 500.0)
                z_g = w_g * np.quantile(log_res[mg_va], taus) + (1.0 - w_g) * g_q_shifts
                mm_g = w_g * float(np.mean(np.exp(log_res[mg_va]))) + (1.0 - w_g) * g_mean_mult
                mg_tg = lgs_tg_id == gid
                q_mults[mg_tg] = np.exp(z_g)[None, :]
                mean_mults[mg_tg] = mm_g

    pre = bundle["pre_tg"]
    pred_mu = np.clip(loc_tg * mean_mults, 0.5, 2000.0)
    pred_qs = np.clip(loc_tg[:, None] * q_mults, 0.5, 2000.0)
    mu, q_mat, cross = enforce_monotonic_grid(pre + pred_mu, pre[:, None] + pred_qs, taus, pre + 1.0)
    print(f"[{tag} DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={cross*100:.2f}%", flush=True)
    out: dict[str, Any] = {"pred_mean": mu, "raw_cross": cross}
    for j, cname in enumerate(col_names):
        out[cname] = q_mat[:, j]
    return out


def _run_lgb_family(
    bundle: dict[str, Any],
    seed: int = 2026,
    n_estimators: int | None = None,
    num_leaves: int = 95,
    log_target: bool = False,
    max_train_rows: int | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """共享 LightGBM 训练核心（支持线性目标与 log1p 乘性重尾目标，V3 11分位通过 7锚点+log1p插值提速）。"""
    t0 = time.time()
    tag = "OPT-LGB-LOG" if log_target else "OPT-LGB"
    hw = probe_hardware()
    n_jobs = int(hw["cpu_count"]) if num_threads is None else int(num_threads)
    use_v3_grid = bool(bundle.get("recipe", {}).get("use_v3_quantile_grid", False))
    eff_rounds = int(n_estimators if n_estimators is not None else (550 if use_v3_grid else 650))
    eff_max_rows = max_train_rows if max_train_rows is not None else (1_400_000 if use_v3_grid else None)

    train_num, train_cat = bundle["X_tr_num"], bundle["X_tr_cat"]
    y_tr, w_tr = bundle["y_tr_rem"], bundle["w_tr"]
    if eff_max_rows is not None and len(y_tr) > eff_max_rows:
        indices = np.sort(np.random.default_rng(seed).choice(len(y_tr), size=eff_max_rows, replace=False))
        train_num, train_cat = train_num[indices], train_cat[indices]
        y_tr, w_tr = y_tr[indices], w_tr[indices]
    print(f"[{tag}] train_rows={len(y_tr):,}, max_rounds={eff_rounds}, threads={n_jobs}, v3_grid={use_v3_grid}", flush=True)

    X_tr = _make_tree_dataframe(
        train_num, train_cat, bundle["num_cols"],
        bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True,
    )
    X_tg = _make_tree_dataframe(
        bundle["X_tg_num"], bundle["X_tg_cat"], bundle["num_cols"],
        bundle["cat_cols"], bundle["low_card_cats"], bundle["cat_card"], as_pandas_cat=True,
    )
    rng = np.random.default_rng(seed + (113 if log_target else 11))
    val_mask = rng.random(len(y_tr)) < 0.08
    tr_mask = ~val_mask

    use_w = not np.allclose(w_tr, 1.0)
    ds_tr = lgb.Dataset(
        X_tr.iloc[tr_mask], label=y_tr[tr_mask], weight=(w_tr[tr_mask] if use_w else None),
        categorical_feature=bundle["low_card_cats"], free_raw_data=False,
    )
    ds_va = lgb.Dataset(
        X_tr.iloc[val_mask], label=y_tr[val_mask], weight=(w_tr[val_mask] if use_w else None),
        reference=ds_tr, categorical_feature=bundle["low_card_cats"], free_raw_data=False,
    )

    base_params = {
        "boosting_type": "gbdt",
        "num_leaves": num_leaves,
        "min_child_samples": 300,
        "learning_rate": 0.06,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 5.0,
        "lambda_l2": 15.0,
        "max_bin": 127 if use_v3_grid else 255,
        "n_jobs": n_jobs,
        "verbose": -1,
        "seed": seed,
    }

    preds: dict[str, np.ndarray] = {}
    th = time.time()
    b_mu = lgb.train(
        {**base_params, "objective": "huber", "alpha": 24.0, "metric": "huber"},
        ds_tr, num_boost_round=eff_rounds, valid_sets=[ds_va],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    preds["mean"] = b_mu.predict(X_tg, num_iteration=b_mu.best_iteration).astype(np.float64)
    print(f"[{tag}] head=mean best_iter={b_mu.best_iteration:4d} elapsed={time.time()-th:.1f}s", flush=True)
    del b_mu, ds_tr, ds_va
    gc.collect()

    y_q = np.log1p(np.maximum(y_tr, 0.5)).astype(np.float32) if log_target else y_tr
    ds_tr_q = lgb.Dataset(
        X_tr.iloc[tr_mask], label=y_q[tr_mask], weight=(w_tr[tr_mask] if use_w else None),
        categorical_feature=bundle["low_card_cats"], free_raw_data=False,
    )
    ds_va_q = lgb.Dataset(
        X_tr.iloc[val_mask], label=y_q[val_mask], weight=(w_tr[val_mask] if use_w else None),
        reference=ds_tr_q, categorical_feature=bundle["low_card_cats"], free_raw_data=False,
    )

    anchor_taus = (0.50, 0.85, 0.90, 0.95, 0.97, 0.98, 0.994) if use_v3_grid else (0.90, 0.97, 0.98)
    raw_anchor_space = np.empty((len(X_tg), len(anchor_taus)), dtype=np.float64)
    for j, alpha in enumerate(anchor_taus):
        th = time.time()
        b_q = lgb.train(
            {**base_params, "objective": "quantile", "alpha": alpha, "metric": "quantile"},
            ds_tr_q, num_boost_round=eff_rounds, valid_sets=[ds_va_q],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        raw_anchor_space[:, j] = b_q.predict(X_tg, num_iteration=b_q.best_iteration).astype(np.float64)
        print(f"[{tag}] head=q{alpha:g} best_iter={b_q.best_iteration:4d} elapsed={time.time()-th:.1f}s", flush=True)
        del b_q
        gc.collect()

    del ds_tr_q, ds_va_q, X_tr, X_tg
    gc.collect()

    if use_v3_grid:
        # 在模型原始目标空间（如 log1p）按分位点保序线性插值到完整 11 分位数网格
        anchor_mono = np.maximum.accumulate(raw_anchor_space, axis=1)
        a_arr = np.array(anchor_taus, dtype=np.float64)
        q_space = np.empty((len(anchor_mono), len(QUANTILE_GRID_V3)), dtype=np.float64)
        for j, t_val in enumerate(QUANTILE_GRID_V3):
            if t_val in anchor_taus:
                q_space[:, j] = anchor_mono[:, anchor_taus.index(t_val)]
            else:
                k = int(np.searchsorted(a_arr, t_val)) - 1
                k = max(0, min(k, len(a_arr) - 2))
                w_lin = (t_val - a_arr[k]) / (a_arr[k + 1] - a_arr[k])
                q_space[:, j] = (1.0 - w_lin) * anchor_mono[:, k] + w_lin * anchor_mono[:, k + 1]
        pred_qs = np.clip(np.expm1(q_space), 0.5, 2000.0) if log_target else q_space
        taus = QUANTILE_GRID_V3
        col_names = QUANTILE_COL_NAMES_V3
    else:
        pred_qs = np.clip(np.expm1(raw_anchor_space), 0.5, 2000.0) if log_target else raw_anchor_space
        taus = anchor_taus
        col_names = LEGACY_QUANTILE_COLS

    pre = bundle["pre_tg"]
    mu, q_mat, cross = enforce_monotonic_grid(pre + preds["mean"], pre[:, None] + pred_qs, taus, pre + 1.0)
    print(f"[{tag} DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={cross*100:.2f}%", flush=True)
    out: dict[str, Any] = {"pred_mean": mu, "raw_cross": cross}
    for j, cname in enumerate(col_names):
        out[cname] = q_mat[:, j]
    return out


def train_family_lgb(
    bundle: dict[str, Any], seed: int = 2026, n_estimators: int | None = None, num_leaves: int = 95,
    max_train_rows: int | None = None, num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    return _run_lgb_family(bundle, seed=seed, n_estimators=n_estimators, num_leaves=num_leaves, log_target=False,
                           max_train_rows=max_train_rows, num_threads=num_threads)


def train_family_lgb_log(bundle: dict[str, Any], seed: int = 2026, n_estimators: int | None = None, num_leaves: int = 95) -> dict[str, np.ndarray]:
    return _run_lgb_family(bundle, seed=seed, n_estimators=n_estimators, num_leaves=num_leaves, log_target=True)


def stratified_floor_subsample_indices(
    tr_idx_all: np.ndarray,
    lgs_ids: np.ndarray,
    max_train_rows: int,
    floor_carrier_max_n: int = 120_000,
    seed: int = 2026,
) -> np.ndarray:
    """Retain 100% of carriers with n_g <= floor_carrier_max_n; subsample large carriers proportionally."""
    tr_idx = np.asarray(tr_idx_all, dtype=np.int64)
    if len(tr_idx) <= int(max_train_rows):
        return np.sort(tr_idx)

    lgs = np.asarray(lgs_ids, dtype=np.int64)[tr_idx]
    rng = np.random.default_rng(seed)

    small_parts: list[np.ndarray] = []
    large_groups: list[np.ndarray] = []
    for gid in np.unique(lgs):
        grp = tr_idx[lgs == gid]
        if len(grp) <= int(floor_carrier_max_n):
            small_parts.append(grp)
        else:
            large_groups.append(grp)

    kept_small = np.concatenate(small_parts) if small_parts else np.empty(0, dtype=np.int64)
    rem_quota = int(max_train_rows) - len(kept_small)
    if rem_quota <= 0 or not large_groups:
        if len(kept_small) >= int(max_train_rows):
            pick = rng.choice(kept_small, size=int(max_train_rows), replace=False)
            return np.sort(pick)
        return np.sort(kept_small)

    large_sizes = np.array([len(g) for g in large_groups], dtype=np.float64)
    raw_alloc = rem_quota * (large_sizes / max(float(large_sizes.sum()), 1.0))
    alloc = np.floor(raw_alloc).astype(np.int64)
    alloc = np.minimum(alloc, large_sizes.astype(np.int64))
    leftover = rem_quota - int(alloc.sum())
    if leftover > 0:
        frac_order = np.argsort(-(raw_alloc - alloc))
        for j in frac_order:
            if leftover <= 0:
                break
            cap_j = int(large_sizes[j]) - int(alloc[j])
            if cap_j > 0:
                take = min(leftover, cap_j)
                alloc[j] += take
                leftover -= take

    picked = [kept_small] if len(kept_small) > 0 else []
    for grp, k_take in zip(large_groups, alloc):
        if k_take >= len(grp):
            picked.append(grp)
        elif k_take > 0:
            picked.append(rng.choice(grp, size=int(k_take), replace=False))
    return np.sort(np.concatenate(picked))


def _make_cat_dataframe(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    low_set: set[str],
    copy: bool = False,
) -> pd.DataFrame:
    data: dict[str, Any] = {c: X_num[:, i] for i, c in enumerate(num_cols)}
    for j, c in enumerate(cat_cols):
        if c in low_set:
            data[c] = X_cat[:, j].astype(np.int32)
        else:
            data[c] = X_cat[:, j].astype(np.float32)
    return pd.DataFrame(data, copy=copy)


def train_family_cat(
    bundle: dict[str, Any],
    seed: int = 2026,
    iterations: int = 500,
    depth: int = 6,
    max_train_rows: int = 800_000,
    free_bundle_inputs: bool = False,
) -> dict[str, np.ndarray]:
    """Family 2: CatBoost 全量 GPU RMSE + 5锚点加速 MultiQuantile 对称树 (支持 V3 11分位数与样本权重)。"""
    t0 = time.time()
    hw = probe_hardware()
    use_gpu = bool(hw["gpu_available"])
    task_type = "GPU" if use_gpu else "CPU"
    n_jobs = int(hw["cpu_count"])
    use_v3_grid = bool(bundle.get("recipe", {}).get("use_v3_quantile_grid", False))

    num_cols: list[str] = bundle["num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    low_set = set(bundle["low_card_cats"])
    cat_indices: list[int] = [len(num_cols) + j for j, c in enumerate(cat_cols) if c in low_set]

    y_tr = bundle["y_tr_rem"]
    w_tr = bundle["w_tr"]
    rng = np.random.default_rng(seed + 23)
    val_mask = rng.random(len(y_tr)) < 0.08
    tr_mask = ~val_mask
    use_w = not np.allclose(w_tr, 1.0)

    tr_idx_all = np.where(tr_mask)[0]
    sub_idx: np.ndarray | None = None
    if len(tr_idx_all) > max_train_rows:
        use_strat_floor = bool(bundle.get("recipe", {}).get("cat_stratified_floor", False))
        if use_strat_floor:
            lgs_col_idx = cat_cols.index("lgs_company_nm")
            sub_idx = stratified_floor_subsample_indices(
                tr_idx_all=tr_idx_all,
                lgs_ids=bundle["X_tr_cat"][:, lgs_col_idx],
                max_train_rows=max_train_rows,
                floor_carrier_max_n=120_000,
                seed=seed + 29,
            )
            print(f"[OPT-CAT STRAT-FLOOR] subsampled {len(tr_idx_all):,} -> {len(sub_idx):,} (floor<=120k retained 100%)", flush=True)
        else:
            sub_idx = np.sort(np.random.default_rng(seed + 29).choice(tr_idx_all, size=max_train_rows, replace=False))

    X_va_num = bundle["X_tr_num"][val_mask]
    X_va_cat = bundle["X_tr_cat"][val_mask]
    X_va_df = _make_cat_dataframe(X_va_num, X_va_cat, num_cols, cat_cols, low_set, copy=False)
    va_pool = Pool(
        X_va_df, label=y_tr[val_mask],
        weight=(w_tr[val_mask] if use_w else None), cat_features=cat_indices,
    )
    del X_va_df, X_va_num, X_va_cat

    X_tr_num_fit = bundle["X_tr_num"][tr_mask]
    X_tr_cat_fit = bundle["X_tr_cat"][tr_mask]
    y_tr_fit = y_tr[tr_mask]
    w_tr_fit = w_tr[tr_mask] if use_w else None
    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
        gc.collect()

    X_q_df: pd.DataFrame | None = None
    y_q: np.ndarray | None = None
    w_q: np.ndarray | None = None
    if sub_idx is not None:
        sub_pos = np.searchsorted(tr_idx_all, sub_idx)
        X_q_num = X_tr_num_fit[sub_pos]
        X_q_cat = X_tr_cat_fit[sub_pos]
        X_q_df = _make_cat_dataframe(X_q_num, X_q_cat, num_cols, cat_cols, low_set, copy=False)
        del X_q_num, X_q_cat
        y_q = y_tr_fit[sub_pos]
        w_q = w_tr_fit[sub_pos] if use_w else None

    X_tr_df = _make_cat_dataframe(X_tr_num_fit, X_tr_cat_fit, num_cols, cat_cols, low_set, copy=False)
    tr_pool = Pool(
        X_tr_df, label=y_tr_fit,
        weight=(w_tr_fit if use_w else None), cat_features=cat_indices,
    )
    del X_tr_df, X_tr_num_fit, X_tr_cat_fit
    gc.collect()

    print(f"[OPT-CAT] Training RMSE mean head ({task_type}, depth={depth}, n_tr={int(tr_mask.sum()):,})...", flush=True)
    cat_mean_kw = dict(
        loss_function="RMSE",
        iterations=iterations,
        learning_rate=0.075,
        depth=depth,
        l2_leaf_reg=10.0,
        border_count=128,
        one_hot_max_size=32,
        max_ctr_complexity=1,
        bootstrap_type="Bernoulli",
        subsample=0.80,
        random_seed=seed,
        thread_count=n_jobs,
        od_type="Iter",
        od_wait=35,
        verbose=200,
    )
    try:
        m_mean = CatBoostRegressor(task_type=task_type, rsm=None if use_gpu else 0.80, **cat_mean_kw)
        m_mean.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    except Exception as e:
        if use_gpu:
            print(f"[OPT-CAT WARN] GPU RMSE failed ({e}), fallback to CPU...", flush=True)
            m_mean = CatBoostRegressor(task_type="CPU", rsm=0.80, **cat_mean_kw)
            m_mean.fit(tr_pool, eval_set=va_pool, use_best_model=True)
        else:
            raise

    if X_q_df is not None:
        del tr_pool
        gc.collect()

    X_tg_df = _make_cat_dataframe(bundle["X_tg_num"], bundle["X_tg_cat"], num_cols, cat_cols, low_set, copy=False)
    tg_pool = Pool(X_tg_df, cat_features=cat_indices)
    del X_tg_df
    if free_bundle_inputs:
        bundle["X_tg_num"] = None
        bundle["X_tg_cat"] = None

    pred_mu = m_mean.predict(tg_pool).astype(np.float64)
    del m_mean
    gc.collect()

    if X_q_df is not None:
        tr_pool_q = Pool(X_q_df, label=y_q, weight=w_q, cat_features=cat_indices)
        del X_q_df
        gc.collect()
    else:
        tr_pool_q = tr_pool

    anchor_taus = (0.50, 0.90, 0.95, 0.97, 0.98) if use_v3_grid else (0.90, 0.97, 0.98)
    alpha_str = ",".join(f"{t:.3f}".rstrip("0").rstrip(".") for t in anchor_taus)
    print(f"[OPT-CAT] Training MultiQuantile({alpha_str}) head (CPU, depth={depth}, iters={iterations}, n_tr_q={tr_pool_q.num_row():,})...", flush=True)
    m_mq = CatBoostRegressor(
        loss_function=f"MultiQuantile:alpha={alpha_str}",
        iterations=iterations,
        learning_rate=0.08,
        depth=depth,
        l2_leaf_reg=10.0,
        border_count=128,
        one_hot_max_size=32,
        max_ctr_complexity=1,
        bootstrap_type="Bernoulli",
        subsample=0.80,
        rsm=0.80,
        random_seed=seed + 1,
        task_type="CPU",
        thread_count=n_jobs,
        od_type="Iter",
        od_wait=35,
        verbose=200,
    )
    m_mq.fit(tr_pool_q, eval_set=va_pool, use_best_model=True)
    pred_anchor = np.asarray(m_mq.predict(tg_pool), dtype=np.float64)
    del m_mq, tr_pool_q, va_pool, tg_pool
    if "tr_pool" in locals():
        del tr_pool
    gc.collect()

    if use_v3_grid:
        # 5 锚点 (0.50, 0.90, 0.95, 0.97, 0.98) 单调线性插值/外推至完整 11 分位数网格
        anc = np.maximum.accumulate(pred_anchor, axis=1)
        a_arr = np.array(anchor_taus, dtype=np.float64)
        pred_qs = np.empty((len(anc), len(QUANTILE_GRID_V3)), dtype=np.float64)
        tail_step = np.maximum(anc[:, 4] - anc[:, 3], 0.5)
        for j, t_val in enumerate(QUANTILE_GRID_V3):
            if t_val in anchor_taus:
                pred_qs[:, j] = anc[:, anchor_taus.index(t_val)]
            elif abs(t_val - 0.988) < 1e-6:
                pred_qs[:, j] = anc[:, 4] + 0.8 * tail_step
            elif abs(t_val - 0.994) < 1e-6:
                pred_qs[:, j] = anc[:, 4] + 1.4 * tail_step
            else:
                k = int(np.searchsorted(a_arr, t_val)) - 1
                k = max(0, min(k, len(a_arr) - 2))
                w_lin = (t_val - a_arr[k]) / (a_arr[k + 1] - a_arr[k])
                pred_qs[:, j] = (1.0 - w_lin) * anc[:, k] + w_lin * anc[:, k + 1]
        taus = QUANTILE_GRID_V3
        col_names = QUANTILE_COL_NAMES_V3
    else:
        pred_qs = pred_anchor
        taus = anchor_taus
        col_names = LEGACY_QUANTILE_COLS

    pre = bundle["pre_tg"]
    mu, q_mat, cross = enforce_monotonic_grid(pre + pred_mu, pre[:, None] + pred_qs, taus, pre + 1.0)
    print(f"[OPT-CAT DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={cross*100:.2f}%", flush=True)
    out: dict[str, Any] = {"pred_mean": mu, "raw_cross": cross}
    for j, cname in enumerate(col_names):
        out[cname] = q_mat[:, j]
    return out


_NNBase = nn.Module if nn is not None else object


class PLRResNet4Head(_NNBase):
    """升级版 PLR + CatDropout + 3-Block ResNet + Softplus 绝对保序四头网络 (mean, q90, q97, q98)。"""

    def __init__(self, n_num: int, cat_cards: list[int], n_freq: int = 8, d_plr: int = 16, hidden: int = 256) -> None:
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_num, n_freq) * 0.25)
        self.plr_proj = nn.Linear(n_num * (1 + 2 * n_freq), d_plr * 8)
        self.embs = nn.ModuleList()
        emb_tot = 0
        for card in cat_cards:
            dim = min(32, max(4, int(round(card ** 0.28 * 4))))
            self.embs.append(nn.Embedding(card + 1, dim))
            emb_tot += dim
        self.cat_dropout_p = 0.02

        in_dim = d_plr * 8 + emb_tot
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            for _ in range(3)
        ])
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 4)
        self.sp = nn.Softplus()

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        ang = x_num.unsqueeze(-1) * self.freq.unsqueeze(0)
        plr = torch.cat([x_num, torch.sin(ang).flatten(1), torch.cos(ang).flatten(1)], dim=1)
        h_num = self.act(self.plr_proj(plr))

        emb_list = []
        for i, emb in enumerate(self.embs):
            idx = x_cat[:, i].clamp(0, emb.num_embeddings - 1)
            if self.training and self.cat_dropout_p > 0:
                mask = torch.rand_like(idx.float()) < self.cat_dropout_p
                idx = torch.where(mask, torch.zeros_like(idx), idx)
            emb_list.append(emb(idx))
        h = self.in_proj(torch.cat([h_num] + emb_list, dim=1))
        for blk in self.blocks:
            h = self.act(h + blk(h))
        raw = self.head(h)
        mu = raw[:, 0]
        q90 = mu + self.sp(raw[:, 1]) + 0.1
        q97 = q90 + self.sp(raw[:, 2]) + 0.1
        q98 = q97 + self.sp(raw[:, 3]) + 0.1
        return torch.stack([mu, q90, q97, q98], dim=1)


def _nn_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor | None = None,
    asym_penalty: float = 0.0,
) -> torch.Tensor:
    err_m = y - pred[:, 0]
    abs_m = err_m.abs()
    huber_i = torch.where(abs_m <= 24.0, 0.5 * err_m * err_m / 24.0, abs_m - 12.0)

    def pb_i(p: torch.Tensor, a: float) -> torch.Tensor:
        d = y - p
        return torch.maximum(a * d, (a - 1.0) * d)

    loss_i = 0.25 * huber_i + 1.0 * pb_i(pred[:, 1], 0.90) + 1.5 * pb_i(pred[:, 2], 0.97) + 1.5 * pb_i(pred[:, 3], 0.98)
    if asym_penalty > 0.0:
        sev_exc = torch.relu(y - pred[:, 1] - 24.0)
        loss_i = loss_i + asym_penalty * (sev_exc + 0.02 * sev_exc * sev_exc)
    if w is not None:
        return (loss_i * w).sum() / torch.clamp(w.sum(), min=1e-6)
    return loss_i.mean()


class PLRResNetV3(_NNBase):
    """V3 TabM 风格 k=8 BatchEnsemble + PLR + CatDropout + 3-Block ResNet + Softplus 12 头绝对保序网络。"""

    def __init__(
        self,
        n_num: int,
        cat_cards: list[int],
        n_quantiles: int = 11,
        k_ens: int = 8,
        n_freq: int = 8,
        d_plr: int = 16,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.k_ens = int(k_ens)
        self.n_quantiles = int(n_quantiles)
        self.freq = nn.Parameter(torch.randn(n_num, n_freq) * 0.25)
        self.plr_proj = nn.Linear(n_num * (1 + 2 * n_freq), d_plr * 8)
        self.embs = nn.ModuleList()
        emb_tot = 0
        for card in cat_cards:
            dim = min(32, max(4, int(round(card ** 0.28 * 4))))
            self.embs.append(nn.Embedding(card + 1, dim))
            emb_tot += dim
        self.cat_dropout_p = 0.02

        in_dim = d_plr * 8 + emb_tot
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            for _ in range(3)
        ])
        self.act = nn.SiLU()
        # TabM Rank-1 BatchEnsemble adapters
        self.r_in = nn.Parameter(torch.ones(self.k_ens, hidden) + torch.randn(self.k_ens, hidden) * 0.05)
        self.s_out = nn.Parameter(torch.ones(self.k_ens, hidden) + torch.randn(self.k_ens, hidden) * 0.05)
        self.ens_linear = nn.Linear(hidden, hidden)
        self.ens_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1 + self.n_quantiles)
        self.sp = nn.Softplus()

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        ang = x_num.unsqueeze(-1) * self.freq.unsqueeze(0)
        plr = torch.cat([x_num, torch.sin(ang).flatten(1), torch.cos(ang).flatten(1)], dim=1)
        h_num = self.act(self.plr_proj(plr))

        emb_list = []
        for i, emb in enumerate(self.embs):
            idx = x_cat[:, i].clamp(0, emb.num_embeddings - 1)
            if self.training and self.cat_dropout_p > 0:
                mask = torch.rand_like(idx.float()) < self.cat_dropout_p
                idx = torch.where(mask, torch.zeros_like(idx), idx)
            emb_list.append(emb(idx))
        h = self.in_proj(torch.cat([h_num] + emb_list, dim=1))
        for blk in self.blocks:
            h = self.act(h + blk(h))

        # [B, K, H]
        hk = h.unsqueeze(1) * self.r_in.unsqueeze(0)
        hk = self.act(self.ens_norm(self.ens_linear(hk) * self.s_out.unsqueeze(0)))
        raw = self.head(hk)  # [B, K, 1 + Q]

        mu = raw[..., 0]
        q_list = [raw[..., 1]]
        for j in range(2, 1 + self.n_quantiles):
            q_list.append(q_list[-1] + self.sp(raw[..., j]) + 0.05)
        qs = torch.stack(q_list, dim=-1)
        return torch.cat([mu.unsqueeze(-1), qs], dim=-1)


def _nn_loss_v3(
    pred_bkq: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor | None = None,
    taus: tuple[float, ...] = QUANTILE_GRID_V3,
    asym_penalty: float = 0.0,
    hetero_adaqr: bool = False,
) -> torch.Tensor:
    pred_f = pred_bkq.float()
    yf = y.float().unsqueeze(1)  # [B, 1]
    err_m = yf - pred_f[..., 0]
    abs_m = err_m.abs()
    huber_bk = torch.where(abs_m <= 24.0, 0.5 * err_m * err_m / 24.0, abs_m - 12.0)

    q_weights = (0.35, 0.35, 0.45, 1.0, 0.60, 0.75, 0.85, 1.50, 1.50, 1.00, 0.80)
    loss_bk = 0.25 * huber_bk
    for j, (alpha, qw) in enumerate(zip(taus, q_weights)):
        d = yf - pred_f[..., 1 + j]
        loss_bk = loss_bk + qw * torch.maximum(alpha * d, (alpha - 1.0) * d)

    if asym_penalty > 0.0 and 0.90 in taus:
        i90 = taus.index(0.90)
        sev_exc = torch.relu(yf - pred_f[..., 1 + i90] - 24.0)
        loss_bk = loss_bk + asym_penalty * (sev_exc + 0.02 * sev_exc * sev_exc)

    loss_i = loss_bk.mean(dim=1)  # 平均 K 个 TabM adapter
    if hetero_adaqr and len(taus) >= 2:
        # Rudenko-inspired local tail-scale adaptive quantile weighting & spread consistency
        with torch.no_grad():
            iqr_tail = (pred_f[..., -1].mean(dim=1) - pred_f[..., 1].mean(dim=1)).clamp(min=5.0)
            ada_w = (iqr_tail / torch.clamp(iqr_tail.mean(), min=5.0)).pow(0.35).clamp(0.75, 1.40)
        loss_i = loss_i * ada_w

    if w is not None:
        wf = w.float()
        return (loss_i * wf).sum() / torch.clamp(wf.sum(), min=1e-6)
    return loss_i.mean()


def _standardize_clip_chunked(
    X: np.ndarray,
    mu_x: np.ndarray,
    sd_x: np.ndarray,
    inplace: bool = False,
    chunk_rows: int = 500_000,
) -> np.ndarray:
    """Chunked (X - mu_x) / sd_x clipped to [-8, 8], reusing X memory when inplace=True."""
    out = X if inplace else np.empty_like(X, dtype=np.float32)
    for s_c in range(0, len(X), chunk_rows):
        e_c = min(len(X), s_c + chunk_rows)
        if inplace:
            out[s_c:e_c] -= mu_x
            out[s_c:e_c] /= sd_x
            np.clip(out[s_c:e_c], -8.0, 8.0, out=out[s_c:e_c])
        else:
            out[s_c:e_c] = np.clip((X[s_c:e_c] - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)
    return out


def train_family_nn(
    bundle: dict[str, Any],
    seed: int = 2026,
    epochs: int | None = None,
    max_train_rows: int = 1_800_000,
    batch_size: int = 4096,
    asym_penalty: float = 0.0,
    nn_ckpt_avg_k: int | None = None,
    nn_hetero_adaqr: bool | None = None,
    free_bundle_inputs: bool = False,
) -> dict[str, np.ndarray]:
    """Family 4: PyTorch PLR-ResNet (V3 TabM 12-head / V2 4-head) 绝对保序神经网络。"""
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to run train_family_nn")
    t0 = time.time()
    rec = bundle.get("recipe", {})
    use_v3_grid = bool(rec.get("use_v3_quantile_grid", False))
    ckpt_avg_k = max(1, int(rec.get("nn_ckpt_avg_k", 1) if nn_ckpt_avg_k is None else nn_ckpt_avg_k))
    use_adaqr = bool(rec.get("nn_hetero_adaqr", False) if nn_hetero_adaqr is None else nn_hetero_adaqr)
    eff_epochs = int(epochs if epochs is not None else (18 if use_v3_grid else 12))
    tag = "OPT-NN-ASYM" if asym_penalty > 0 else "OPT-NN"
    torch.manual_seed(seed + (17 if asym_penalty > 0 else 0))
    np.random.seed(seed)
    hw = probe_hardware()
    use_gpu = bool(hw["gpu_available"])
    device = torch.device("cuda" if use_gpu else "cpu")
    if not use_gpu:
        torch.set_num_threads(min(8, int(hw["cpu_count"])))

    X_tr_num = bundle["X_tr_num"]
    X_tr_cat = bundle["X_tr_cat"]
    y_tr = bundle["y_tr_rem"]
    w_tr = bundle["w_tr"]

    n_all = len(y_tr)
    if (not use_gpu) and n_all > max_train_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_all, size=max_train_rows, replace=False)
        X_tr_num = X_tr_num[idx]
        X_tr_cat = X_tr_cat[idx]
        y_tr = y_tr[idx]
        w_tr = w_tr[idx]

    mu_x = X_tr_num.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr_num.std(axis=0, keepdims=True), 1e-4)
    if free_bundle_inputs:
        bundle.pop("X_tr_num", None)
        bundle.pop("X_tr_cat", None)
    X_tr_s = _standardize_clip_chunked(X_tr_num, mu_x, sd_x, inplace=bool(free_bundle_inputs), chunk_rows=500_000)
    del X_tr_num
    gc.collect()

    y_med = float(np.median(y_tr))
    y_tr_c = (y_tr - y_med).astype(np.float32)

    rng = np.random.default_rng(seed + 7)
    va_mask = rng.random(len(y_tr_c)) < 0.05
    tr_idx = np.where(~va_mask)[0]
    va_idx = np.where(va_mask)[0]

    cat_cards = [bundle["cat_card"][c] for c in bundle["cat_cols"]]
    if use_v3_grid:
        model: nn.Module = PLRResNetV3(n_num=X_tr_s.shape[1], cat_cards=cat_cards, n_quantiles=len(QUANTILE_GRID_V3), k_ens=8, hidden=256).to(device)
        q_emp = np.quantile(y_tr_c, QUANTILE_GRID_V3)
        with torch.no_grad():
            model.head.bias[0] = float(np.mean(y_tr_c))
            model.head.bias[1] = float(q_emp[0])
            for j in range(2, 1 + len(QUANTILE_GRID_V3)):
                gap = max(float(q_emp[j - 1] - q_emp[j - 2]) - 0.05, 0.5)
                model.head.bias[j] = gap if gap > 20.0 else float(math.log(math.expm1(gap)))
        out_cols = 1 + len(QUANTILE_GRID_V3)
        arch_name = "PLRResNetV3(TabM-k8,12head)"
    else:
        model = PLRResNet4Head(n_num=X_tr_s.shape[1], cat_cards=cat_cards, hidden=256).to(device)
        out_cols = 4
        arch_name = "PLRResNet4Head"

    opt = torch.optim.AdamW(model.parameters(), lr=(3.5e-3 if use_v3_grid else 2.5e-3), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_epochs, eta_min=2e-4)

    best_va = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    top_k_states: list[tuple[float, dict[str, torch.Tensor]]] = []
    eff_bs = batch_size * 2 if use_gpu else batch_size
    print(
        f"[{tag}] Training {arch_name} ({device}, n_tr={len(tr_idx):,}, epochs={eff_epochs}, "
        f"asym={asym_penalty}, ckpt_avg_k={ckpt_avg_k}, adaqr={use_adaqr})...",
        flush=True,
    )

    def _compute_loss(out_t: torch.Tensor, yb_t: torch.Tensor, wb_t: torch.Tensor | None) -> torch.Tensor:
        if use_v3_grid:
            return _nn_loss_v3(out_t, yb_t, wb_t, taus=QUANTILE_GRID_V3, asym_penalty=asym_penalty, hetero_adaqr=use_adaqr)
        return _nn_loss(out_t, yb_t, wb_t, asym_penalty=asym_penalty)

    gpu_cached = False
    if use_gpu:
        try:
            X_tr_num_g = torch.from_numpy(X_tr_s).to(device)
            X_tr_cat_g = torch.from_numpy(X_tr_cat).to(device)
            y_tr_g = torch.from_numpy(y_tr_c).to(device)
            w_tr_g = torch.from_numpy(w_tr).to(device)
            gpu_cached = True
            if free_bundle_inputs:
                del X_tr_s, X_tr_cat
                X_tr_s = np.empty(0, dtype=np.float32)
                X_tr_cat = np.empty(0, dtype=np.int32)
                gc.collect()
        except Exception as e:
            print(f"[{tag} INFO] GPU tensor preload skipped ({e}), using host slicing.", flush=True)

    for ep in range(1, eff_epochs + 1):
        model.train()
        if gpu_cached:
            tr_t = torch.from_numpy(tr_idx).to(device)
            perm_g = tr_t[torch.randperm(len(tr_t), device=device)]
            for s in range(0, len(perm_g), eff_bs):
                b = perm_g[s : s + eff_bs]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(X_tr_num_g[b], X_tr_cat_g[b].long())
                loss = _compute_loss(out, y_tr_g[b], w_tr_g[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        else:
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), eff_bs):
                b = perm[s : s + eff_bs]
                xn = torch.from_numpy(X_tr_s[b]).to(device)
                xc = torch.from_numpy(X_tr_cat[b]).long().to(device)
                yb = torch.from_numpy(y_tr_c[b]).to(device)
                wb = torch.from_numpy(w_tr[b]).to(device)
                opt.zero_grad(set_to_none=True)
                out = model(xn, xc)
                loss = _compute_loss(out, yb, wb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            if gpu_cached:
                va_t = torch.from_numpy(va_idx).to(device)
                for s in range(0, len(va_t), eff_bs * 2):
                    b = va_t[s : s + eff_bs * 2]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_va = model(X_tr_num_g[b], X_tr_cat_g[b].long())
                    va_losses.append(float(_compute_loss(out_va, y_tr_g[b], None).item()) * len(b))
            else:
                for s in range(0, len(va_idx), eff_bs * 2):
                    b = va_idx[s : s + eff_bs * 2]
                    xn = torch.from_numpy(X_tr_s[b]).to(device)
                    xc = torch.from_numpy(X_tr_cat[b]).long().to(device)
                    yb = torch.from_numpy(y_tr_c[b]).to(device)
                    va_losses.append(float(_compute_loss(model(xn, xc), yb, None).item()) * len(b))
        va_loss = sum(va_losses) / max(len(va_idx), 1)
        if va_loss < best_va:
            best_va = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ckpt_avg_k > 1:
            snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            top_k_states.append((float(va_loss), snap))
            top_k_states.sort(key=lambda x: x[0])
            if len(top_k_states) > ckpt_avg_k:
                top_k_states.pop()
        if ep in (1, 4, 8, eff_epochs):
            print(f"  [{tag} ep={ep:02d}/{eff_epochs}] va_loss={va_loss:.4f} best={best_va:.4f} ({time.time()-t0:.1f}s)", flush=True)

    if gpu_cached:
        del X_tr_num_g, X_tr_cat_g, y_tr_g, w_tr_g
        torch.cuda.empty_cache()
    if free_bundle_inputs and not gpu_cached:
        del X_tr_s, X_tr_cat
        gc.collect()

    X_tg_s = np.clip((bundle["X_tg_num"] - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)
    n_tg = len(X_tg_s)
    X_tg_cat = bundle["X_tg_cat"]
    if ckpt_avg_k > 1 and top_k_states:
        preds_all = np.zeros((n_tg, out_cols), dtype=np.float64)
        for _loss_k, st_k in top_k_states:
            model.load_state_dict({k: v.to(device) for k, v in st_k.items()})
            model.eval()
            with torch.no_grad():
                for s in range(0, n_tg, batch_size * 2):
                    e = min(n_tg, s + batch_size * 2)
                    xn = torch.from_numpy(X_tg_s[s:e]).to(device)
                    xc = torch.from_numpy(X_tg_cat[s:e]).long().to(device)
                    out_tg = model(xn, xc)
                    if use_v3_grid:
                        out_tg = out_tg.mean(dim=1)
                    preds_all[s:e] += (out_tg.cpu().numpy().astype(np.float64) + y_med) / float(len(top_k_states))
    else:
        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        preds_all = np.empty((n_tg, out_cols), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, n_tg, batch_size * 2):
                e = min(n_tg, s + batch_size * 2)
                xn = torch.from_numpy(X_tg_s[s:e]).to(device)
                xc = torch.from_numpy(X_tg_cat[s:e]).long().to(device)
                out_tg = model(xn, xc)
                if use_v3_grid:
                    out_tg = out_tg.mean(dim=1)
                preds_all[s:e] = out_tg.cpu().numpy().astype(np.float64) + y_med

    pre = bundle["pre_tg"]
    taus = QUANTILE_GRID_V3 if use_v3_grid else (0.90, 0.97, 0.98)
    col_names = QUANTILE_COL_NAMES_V3 if use_v3_grid else LEGACY_QUANTILE_COLS
    mu, q_mat, cross = enforce_monotonic_grid(pre + preds_all[:, 0], pre[:, None] + preds_all[:, 1:], taus, pre + 1.0)
    del model, X_tr_s, X_tg_s
    gc.collect()
    print(f"[{tag} DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={cross*100:.2f}%", flush=True)
    res: dict[str, Any] = {"pred_mean": mu, "raw_cross": cross}
    for j, cname in enumerate(col_names):
        res[cname] = q_mat[:, j]
    return res


def train_family_nn_asym(
    bundle: dict[str, Any],
    seed: int = 2026,
    epochs: int = 12,
    max_train_rows: int = 1_800_000,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    return train_family_nn(bundle, seed=seed, epochs=epochs, max_train_rows=max_train_rows, batch_size=batch_size, asym_penalty=0.15)


def train_family_hazard(bundle: dict[str, Any], seed: int = 2026, **kwargs: Any) -> dict[str, Any]:
    from src.train_hazard import train_family_hazard as _impl
    return _impl(bundle, seed=seed, **kwargs)


def train_family_xgb_spec(bundle: dict[str, Any], seed: int = 2026, **kwargs: Any) -> dict[str, Any]:
    from src.v5_models import train_family_xgb_spec as _impl
    return _impl(bundle, seed=seed, **kwargs)


def train_family_xgb_log_spec(bundle: dict[str, Any], seed: int = 2026, **kwargs: Any) -> dict[str, Any]:
    from src.v5_models import train_family_xgb_log_spec as _impl
    return _impl(bundle, seed=seed, **kwargs)


def train_family_cat_gpu_full(bundle: dict[str, Any], seed: int = 2026, **kwargs: Any) -> dict[str, Any]:
    from src.v5_models import train_family_cat_gpu_full as _impl
    return _impl(bundle, seed=seed, **kwargs)


def train_family_lgb_spec(bundle: dict[str, Any], seed: int = 2026, **kwargs: Any) -> dict[str, Any]:
    from src.v5_models import train_family_lgb_spec as _impl
    return _impl(bundle, seed=seed, **kwargs)


def train_family_xgb_aft_carrier(bundle: dict[str, Any], seed: int = 2026, **kwargs: Any) -> dict[str, Any]:
    from src.v5_models import train_family_xgb_aft_carrier as _impl
    return _impl(bundle, seed=seed, **kwargs)


TRAINERS = {
    "xgb": train_family_xgb,
    "xgb_log": train_family_xgb_log,
    "xgb_aft": train_family_xgb_aft,
    "xgb_spec": train_family_xgb_spec,
    "xgb_log_spec": train_family_xgb_log_spec,
    "xgb_aft_carrier": train_family_xgb_aft_carrier,
    "lgb": train_family_lgb,
    "lgb_log": train_family_lgb_log,
    "lgb_spec": train_family_lgb_spec,
    "cat": train_family_cat,
    "cat_gpu_full": train_family_cat_gpu_full,
    "nn": train_family_nn,
    "nn_asym": train_family_nn_asym,
    "hazard": train_family_hazard,
}

def resolve_model_seeds(cfg: dict[str, Any], override: str | None) -> list[int]:
    raw = override.split(",") if override else cfg.get("opt_v2", {}).get("seeds", [cfg["project"]["seed"]])
    seeds = [int(seed) for seed in raw]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("训练与生产需要同一组互不重复的随机种子")
    return seeds


def model_data_signature(cfg: dict[str, Any], split: str, recipe: dict[str, Any], seeds: list[int]) -> str:
    art = resolve_runtime_paths(cfg)["artifacts_dir"]
    files = [art / f"features/feat_{split}_{side}.parquet" for side in ("train", "target")]
    payload = {
        "causal_profile": CAUSAL_PROFILE_VERSION,
        "splits": cfg["splits"],
        "opt": cfg.get("opt_v2", {}),
        "ipcw": cfg["ipcw"],
        "recipe": recipe,
        "seeds": seeds,
        "model_source": compute_sha256(Path(__file__)),
        "features": [[f.stat().st_size, f.stat().st_mtime_ns] for f in files],
        "gpu": probe_hardware()["gpu_name"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def model_feature_recipe(cfg: dict[str, Any], recipe: dict[str, Any]) -> dict[str, Any]:
    opt = cfg.get("opt_v2", {})
    return {
        "min_obs_prob": float(opt.get("min_obs_prob", 0.96)),
        "use_ipcw": bool(opt.get("use_ipcw", False) and cfg["ipcw"]["enabled"]),
        "causal_snapshot_every": str(opt.get("causal_snapshot_every", "1w")),
        "family_train_parameters": opt.get("family_train_parameters", {}),
        **{key: val for key, val in recipe.items() if key != "spatial_cache_subdir"},
    }


def train_seeded_heads(
    family: str, bundle: dict[str, Any], seeds: list[int], *,
    on_seed: Callable[[int, dict[str, Any]], None] | None = None,
    **parameters: Any,
) -> dict[str, Any]:
    if parameters.get("free_bundle_inputs") and len(seeds) > 1:
        raise ValueError("free_bundle_inputs=True is only allowed for single-seed runs")
    first, *remaining = seeds
    out = TRAINERS[family](bundle, seed=first, **parameters)
    if on_seed is not None:
        on_seed(first, out)
    heads = [k for k in out.keys() if k == "raw_cross" or k.startswith("pred_")]
    for seed in remaining:
        prediction = TRAINERS[family](bundle, seed=seed, **parameters)
        if on_seed is not None:
            on_seed(seed, prediction)
        for head in heads:
            out[head] = out[head] + prediction[head]
    res = {head: out[head] / len(seeds) for head in heads}
    if not remaining:
        for extra_k in ("val_mask", "val_rem_mean", "val_rem_q90", "val_rem_q97", "val_rem_q98", "diag"):
            if extra_k in out:
                res[extra_k] = out[extra_k]
    return res


def write_family_oof(path: Path, bundle: dict[str, Any], preds: dict[str, Any]) -> None:
    quantiles = QUANTILE_COL_NAMES_V3 if all(name in preds for name in QUANTILE_COL_NAMES_V3) else LEGACY_QUANTILE_COLS
    heads = {name: preds[name] for name in quantiles if name in preds}
    pl.DataFrame({
        "pkg_no": bundle["pkg_tg"],
        "lgs_company_nm": bundle["lgs_tg"],
        "pre_issue_hours": bundle["pre_tg"],
        "y_total_hours": bundle["y_tg_total"],
        "pred_mean": preds["pred_mean"],
        **heads,
    }).write_parquet(path, compression="zstd")


def save_and_eval_oof(
    family: str,
    bundle: dict[str, Any],
    preds: dict[str, np.ndarray],
    cfg: dict[str, Any],
    elapsed_sec: float,
    exp_tag: str = "",
    write_oof_parquet: bool = True,
) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    sp = bundle["split_name"]
    ver = f"OPT_{family}_{exp_tag}" if exp_tag else f"OPT_{family}_v2"
    if write_oof_parquet:
        out_pq = art / f"opt_{family}_oof_{sp}.parquet"
        write_family_oof(out_pq, bundle, preds)

    y = bundle["y_tg_total"]
    lgs = bundle["lgs_tg"]
    pb90 = pinball_loss(y, preds["pred_q90"], 0.90)
    pb97 = pinball_loss(y, preds["pred_q97"], 0.97)
    pb98 = pinball_loss(y, preds["pred_q98"], 0.98)
    te975_90 = weighted_tail_excess(lgs, y, preds["pred_q90"], 0.975)
    te980_97 = weighted_tail_excess(lgs, y, preds["pred_q97"], 0.980)
    te980_98 = weighted_tail_excess(lgs, y, preds["pred_q98"], 0.980)

    pred_csv = art / f"pred_{ver}_{sp}.csv"
    pd.DataFrame({"pkg_no": bundle["pkg_tg"], "pred_hours": preds["pred_q90"]}).to_csv(pred_csv, index=False)
    rec = bundle["recipe"]
    ev = evaluate_and_log(
        cfg=cfg,
        version=ver,
        split_name=sp,
        truth_csv=art / f"{sp}_truth.csv",
        pred_csv=pred_csv,
        feature_set=f"spV2_drop={rec['drop_anomalous_dates']}_hl={rec['time_decay_half_life_days']}_cap={rec['train_outlier_cap_hours']}",
        elapsed_sec=elapsed_sec,
        decision="opt_v2_candidate",
        notes=(
            f"pb90={pb90:.4f}; pb97={pb97:.4f}; pb98={pb98:.4f}; "
            f"te975_90={te975_90:.2f}; te980_97={te980_97:.2f}; te980_98={te980_98:.2f}"
        ),
    )
    print(
        f"[OPT METRICS {ver} | {sp}] pb90={pb90:.4f} | pb97={pb97:.4f} | pb98={pb98:.4f} | "
        f"sum_pb90_97={pb90+pb97:.4f} | TE980(q98)={te980_98:.2f}h | raw_A={ev['metrics']['A']:.2f}",
        flush=True,
    )
    return {
        "version": ver,
        "family": family,
        "split": sp,
        "pb90": round(pb90, 5),
        "pb97": round(pb97, 5),
        "pb98": round(pb98, 5),
        "sum_pb90_97": round(pb90 + pb97, 5),
        "te975_q90": round(te975_90, 3),
        "te980_q97": round(te980_97, 3),
        "te980_q98": round(te980_98, 3),
        "raw_A": ev["metrics"]["A"],
    }


def blend_opt_families(
    families: list[str],
    cfg: dict[str, Any],
    oof_prefix: str = "opt_blend_oof",
    seeds: list[int] | None = None,
    recipe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """严格跨窗融合：在 val_clean 上拟合 Pinball 与 TE-Aligned 两组权重 -> 零修改迁移至 val_main 择优！"""
    t0 = time.time()
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]

    def read_families(split: str) -> dict[str, pl.DataFrame]:
        frames = {f: pl.read_parquet(art / f"opt_{f}_oof_{split}.parquet").sort("pkg_no") for f in families}
        keys = ["pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours"]
        reference = frames[families[0]].select(keys)
        if reference["pkg_no"].n_unique() != reference.height:
            raise ValueError(f"{split} OOF 含重复 pkg_no")
        for family, frame in frames.items():
            if not frame.select(keys).equals(reference):
                raise ValueError(f"{split} {family} OOF 与基准的包裹或真值不一致")
        return frames

    clean_dfs = read_families("val_clean")
    main_dfs = read_families("val_main")

    ref_c = clean_dfs[families[0]]
    ref_m = main_dfs[families[0]]
    yc = ref_c["y_total_hours"].to_numpy().astype(np.float64)
    ym = ref_m["y_total_hours"].to_numpy().astype(np.float64)
    prec = ref_c["pre_issue_hours"].to_numpy().astype(np.float64)
    prem = ref_m["pre_issue_hours"].to_numpy().astype(np.float64)
    lgsc = ref_c["lgs_company_nm"].to_numpy()
    lgsm = ref_m["lgs_company_nm"].to_numpy()

    def fit_simplex_weights(P: np.ndarray, y: np.ndarray, lgs: np.ndarray, mode: str, alpha: float = 0.90) -> np.ndarray:
        k = P.shape[1]
        x0 = np.ones(k, dtype=np.float64) / k
        if k == 1:
            return x0

        def obj(w: np.ndarray) -> float:
            pred = P @ w
            if mode == "rmse":
                return float(np.mean((y - pred) ** 2))
            if mode == "te_aligned":
                return weighted_tail_excess(lgs, y, pred, q=0.980) + 0.25 * pinball_loss(y, pred, alpha)
            return pinball_loss(y, pred, alpha)

        res = minimize(
            obj, x0, method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = np.clip(res.x, 0.0, 1.0) if res.success and np.isfinite(res.x).all() else x0
        return w / np.sum(w)

    common_q_cols = [c for c in QUANTILE_COL_NAMES_V3 if all(c in clean_dfs[f].columns and c in main_dfs[f].columns for f in families)]
    if not all(c in common_q_cols for c in LEGACY_QUANTILE_COLS):
        common_q_cols = list(LEGACY_QUANTILE_COLS)
    taus = tuple(QUANTILE_COL_ALPHAS_V3[c] for c in common_q_cols)

    candidates: dict[str, dict[str, Any]] = {}
    for strategy in ("pinball", "te_aligned"):
        weights: dict[str, dict[str, float]] = {}
        blended_c: dict[str, np.ndarray] = {}
        blended_m: dict[str, np.ndarray] = {}
        specs: list[tuple[str, str, float]] = [("pred_mean", "rmse", 0.50)]
        for col, alpha in zip(common_q_cols, taus):
            ltype = "te_aligned" if (strategy == "te_aligned" and col in ("pred_q97", "pred_q98")) else "pinball"
            specs.append((col, ltype, alpha))

        for col, ltype, alpha in specs:
            Pc = np.column_stack([clean_dfs[f][col].to_numpy().astype(np.float64) for f in families])
            Pm = np.column_stack([main_dfs[f][col].to_numpy().astype(np.float64) for f in families])
            w = fit_simplex_weights(Pc, yc, lgsc, ltype, alpha)
            weights[col] = {f: float(wi) for f, wi in zip(families, w)}
            blended_c[col] = Pc @ w
            blended_m[col] = Pm @ w

        mc, qmat_c, _ = enforce_monotonic_grid(
            blended_c["pred_mean"], np.column_stack([blended_c[c] for c in common_q_cols]), taus, prec + 1.0
        )
        mm, qmat_m, _ = enforce_monotonic_grid(
            blended_m["pred_mean"], np.column_stack([blended_m[c] for c in common_q_cols]), taus, prem + 1.0
        )
        out_c = {"pred_mean": mc, **{c: qmat_c[:, j] for j, c in enumerate(common_q_cols)}}
        out_m = {"pred_mean": mm, **{c: qmat_m[:, j] for j, c in enumerate(common_q_cols)}}
        q90m, q97m, q98m = out_m["pred_q90"], out_m["pred_q97"], out_m["pred_q98"]

        pb90_m = pinball_loss(ym, q90m, 0.90)
        pb97_m = pinball_loss(ym, q97m, 0.97)
        pb98_m = pinball_loss(ym, q98m, 0.98)
        te980_97_m = weighted_tail_excess(lgsm, ym, q97m, 0.980)
        te980_98_m = weighted_tail_excess(lgsm, ym, q98m, 0.980)
        te975_97_m = weighted_tail_excess(lgsm, ym, q97m, 0.975)

        candidates[strategy] = {
            "weights": weights,
            "c": out_c,
            "m": out_m,
            "metrics_val_main": {
                "pb90": round(pb90_m, 5),
                "pb97": round(pb97_m, 5),
                "pb98": round(pb98_m, 5),
                "sum_pb90_97": round(pb90_m + pb97_m, 5),
                "te975_q97": round(te975_97_m, 3),
                "te980_q97": round(te980_97_m, 3),
                "te980_q98": round(te980_98_m, 3),
            },
        }
        print(
            f"[BLEND CANDIDATE {strategy}] val_main OOT: pb90={pb90_m:.4f}, pb97={pb97_m:.4f} (sum={pb90_m+pb97_m:.4f}), "
            f"TE980_q98={te980_98_m:.2f}h",
            flush=True,
        )

    best_strat = str(cfg.get("opt_v2", {}).get("blend_strategy", "pinball"))
    win = candidates[best_strat]
    out_c = win["c"]
    out_m = win["m"]
    q90m = out_m["pred_q90"]

    for sp, ref, out_dict in [
        ("val_clean", ref_c, out_c),
        ("val_main", ref_m, out_m),
    ]:
        pl.DataFrame({
            "pkg_no": ref["pkg_no"],
            "lgs_company_nm": ref["lgs_company_nm"],
            "pre_issue_hours": ref["pre_issue_hours"],
            "y_total_hours": ref["y_total_hours"],
            **out_dict,
        }).write_parquet(art / f"{oof_prefix}_{sp}.parquet", compression="zstd")

    p_csv = art / "pred_V5c_opt_v2_blend_val_main.csv"
    pd.DataFrame({"pkg_no": ref_m["pkg_no"].to_numpy(), "pred_hours": q90m}).to_csv(p_csv, index=False)
    ev_m = evaluate_and_log(
        cfg=cfg, version=f"V5c_blend_{best_strat}", split_name="val_main",
        truth_csv=art / "val_main_truth.csv", pred_csv=p_csv,
        feature_set=f"opt_v2_blend({','.join(families)})", elapsed_sec=time.time() - t0,
        decision="opt_blend_oot",
        notes=(
            f"strategy={best_strat}; pb90={win['metrics_val_main']['pb90']:.4f}; "
            f"pb97={win['metrics_val_main']['pb97']:.4f}; TE980_q98={win['metrics_val_main']['te980_q98']:.2f}"
        ),
    )

    report = {
        "families": families,
        "profile_version": CAUSAL_PROFILE_VERSION,
        "training_seeds": seeds if seeds is not None else resolve_model_seeds(cfg, None),
        "training_recipe": model_feature_recipe(cfg, recipe if recipe is not None else resolve_recipe_from_cfg_or_overrides(cfg)),
        "oof_sha256": {sp: compute_sha256(art / f"{oof_prefix}_{sp}.parquet") for sp in ("val_clean", "val_main")},
        "selected_strategy": best_strat,
        "weights_fit_on_val_clean": win["weights"],
        "val_main_oot": {**win["metrics_val_main"], "raw_A": ev_m["metrics"]["A"]},
        "all_strategies_val_main": {k: v["metrics_val_main"] for k, v in candidates.items()},
        "all_strategy_weights": {k: v["weights"] for k, v in candidates.items()},
    }
    (art / "opt_blend_weights.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 78)
    print(f"[OPT V2 BLEND WINNER: {best_strat}] families={families}")
    print(f"  weights={json.dumps(win['weights'], ensure_ascii=False)}")
    print(f"  val_main OOT={report['val_main_oot']}")
    print("=" * 78, flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--families", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--splits", default="val_clean,val_main")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--save-per-seed", action="store_true", help="另存各随机种子预测，供同配方比较")
    ap.add_argument("--do-blend", action="store_true")
    ap.add_argument("--drop-dates", default=None, help="覆盖异常日剔除，如 '2026-08-31' 或 'none'")
    ap.add_argument("--time-decay-hl", type=float, default=None, help="覆盖时间衰减半衰期天数，<=0 表示关闭")
    ap.add_argument("--outlier-downweight", type=float, default=None, help="覆盖极端长尾降权阈值小时，<=0 表示关闭")
    ap.add_argument("--no-post-oof", action="store_true", help="关闭 sp_lpo 邮编 OOF 特征做消融对比")
    ap.add_argument("--burnin-days", type=int, default=None, help="剔除训练集前 N 天冷启动窗口（不影响 history 与目标窗）")
    ap.add_argument("--v3-grid", action="store_true", help="启用 V3 11 分位数右尾网格输出")
    ap.add_argument("--live-state-mode", choices=["none", "core6", "full18"], default=None, help="因果实时在途与流量状态特征模式")
    ap.add_argument("--cache-subdir", default=None)
    ap.add_argument("--exp-tag", default="", help="受控消融探测标签（启用时仅登记日志，不覆盖 opt_*_oof_*.parquet）")
    ap.add_argument("--save-recipe", action="store_true", help="将当前超参配方持久化为 artifacts/opt_v2_recipe.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    seeds = resolve_model_seeds(cfg, args.seeds)
    opt = cfg.get("opt_v2", {})
    families = args.families.split(",") if args.families else opt.get("families", ["xgb", "lgb", "cat", "nn", "lgb_log", "xgb_log"])
    families = [f.strip() for f in families if cfg["models"].get(MODEL_ENABLE_KEYS[f.strip()], True)]
    if not families:
        ap.error("没有启用任何模型族")
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]

    rec = resolve_recipe_from_cfg_or_overrides(
        cfg=cfg,
        drop_dates_str=args.drop_dates,
        time_decay_hl=args.time_decay_hl,
        outlier_cap_hours=args.outlier_downweight,
        include_post_oof=(False if args.no_post_oof else None),
        cache_subdir=args.cache_subdir,
        burnin_days=args.burnin_days,
        use_v3_grid=(True if args.v3_grid else None),
        live_state_mode=args.live_state_mode,
    )
    if args.save_recipe:
        (art / "opt_v2_recipe.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[RECIPE SAVED] {art / 'opt_v2_recipe.json'}: {rec}", flush=True)

    write_oof = not bool(args.exp_tag)
    if args.save_per_seed and not write_oof:
        ap.error("--save-per-seed 仅用于写入正式 OOF 的隔离运行")
    summary: list[dict[str, Any]] = []
    for sp in splits:
        sig = model_data_signature(cfg, sp, rec, seeds)
        def current_oof(family: str) -> bool:
            path = art / f"opt_{family}_oof_{sp}.parquet"
            stamp = path.with_suffix(".signature")
            return (
                path.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == sig
                and (not args.save_per_seed or all(
                    (art / f"opt_{family}_oof_{sp}_seed{seed}.parquet").is_file() for seed in seeds
                ))
            )

        need_fams = [
            f for f in families
            if not (args.skip_existing and write_oof and current_oof(f))
        ]
        if not need_fams:
            print(f"[SKIP] {sp}: all requested families {families} already cached.", flush=True)
            continue
        bundle = load_opt_split_data(sp, cfg, recipe=rec)
        for f in need_fams:
            t0 = time.time()
            def save_seed(seed: int, predictions: dict[str, Any]) -> None:
                write_family_oof(art / f"opt_{f}_oof_{sp}_seed{seed}.parquet", bundle, predictions)

            preds = train_seeded_heads(
                f, bundle, seeds, on_seed=save_seed if args.save_per_seed else None,
                **opt.get("family_train_parameters", {}).get(f, {}),
            )
            res = save_and_eval_oof(
                f, bundle, preds, cfg, elapsed_sec=time.time() - t0,
                exp_tag=args.exp_tag, write_oof_parquet=write_oof,
            )
            if write_oof:
                (art / f"opt_{f}_oof_{sp}.signature").write_text(sig, encoding="utf-8")
            summary.append(res)
        del bundle
        gc.collect()

    if args.do_blend:
        avail = [
            f for f in families
            if (art / f"opt_{f}_oof_val_clean.parquet").exists() and (art / f"opt_{f}_oof_val_main.parquet").exists()
        ]
        if avail == families:
            blend_opt_families(avail, cfg, seeds=seeds, recipe=rec)
        else:
            raise FileNotFoundError(f"双窗 OOF 不完整，已有 {avail}，需要 {families}")


if __name__ == "__main__":
    main()
