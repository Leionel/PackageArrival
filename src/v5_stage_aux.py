"""V5-1e (G9): Four-stage strictly causal auxiliary predictors (w, l, mhub, mlm -> mean & q90).

Zero-leakage contract:
  1. Auxiliary models take ONLY decision-time legal features (23-col base + spatial_oof_v5).
  2. For training rows in weekly block [b_k, b_{k+1}), predictions come ONLY from models fit on
     historical rows with stage completion clock `known_at < b_k`.
  3. For target rows (validation/test), predictions come ONLY from models fit on rows with
     `known_at < cutoff_dt`.
"""

from __future__ import annotations

import gc
import hashlib
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    import xgboost as xgb
except ImportError:
    xgb = None  # type: ignore[assignment]

from src.stage_agg import STAGE_VISIBLE_COLS
from src.sync_checkpoint import probe_hardware

AUX_COLS = [
    "aux_w_mean",
    "aux_w_p90",
    "aux_l_mean",
    "aux_l_p90",
    "aux_mhub_mean",
    "aux_mhub_p90",
    "aux_mlm_mean",
    "aux_mlm_p90",
    "aux_stage_sum_p90",
    "aux_m_share_ratio",
]

AUX_DEFAULT_PRIORS: dict[str, tuple[float, float]] = {
    "w": (18.0, 48.0),
    "l": (36.0, 78.0),
    "mhub": (24.0, 48.0),
    "mlm": (28.0, 56.0),
}


def _to_xgb_pandas(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    cat_card: dict[str, int],
) -> pd.DataFrame:
    data: dict[str, Any] = {c: X_num[:, i] for i, c in enumerate(num_cols)}
    for j, c in enumerate(cat_cols):
        card = max(2, int(cat_card.get(c, 250)))
        vals = np.clip(X_cat[:, j].astype(np.int32, copy=False), 0, card - 1)
        data[c] = pd.Categorical.from_codes(vals, categories=np.arange(card, dtype=np.int32))
    return pd.DataFrame(data, copy=False)


def _fit_predict_stage_pair(
    X_fit_num: np.ndarray,
    X_fit_cat: np.ndarray,
    y_fit: np.ndarray,
    X_pred_num: np.ndarray,
    X_pred_cat: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    cat_card: dict[str, int],
    device: str,
    n_jobs: int,
    seed: int,
    n_estimators: int = 350,
    max_depth: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    if xgb is not None:
        X_tr_df = _to_xgb_pandas(X_fit_num, X_fit_cat, num_cols, cat_cols, cat_card)
        X_te_df = _to_xgb_pandas(X_pred_num, X_pred_cat, num_cols, cat_cols, cat_card)
        common_kw = dict(
            tree_method="hist",
            device=device,
            n_jobs=n_jobs,
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=0.05,
            min_child_weight=200,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_alpha=3.0,
            reg_lambda=20.0,
            max_bin=256,
            enable_categorical=True,
            max_cat_to_onehot=8,
            random_state=seed,
        )
        try:
            m_mu = xgb.XGBRegressor(objective="reg:squarederror", **common_kw)
            m_mu.fit(X_tr_df, y_fit, verbose=False)
            p_mu = m_mu.predict(X_te_df).astype(np.float32)

            m_q = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=np.array([0.90], dtype=np.float32),
                **common_kw,
            )
            m_q.fit(X_tr_df, y_fit, verbose=False)
            p_q = m_q.predict(X_te_df).astype(np.float32)
            if p_q.ndim == 2:
                p_q = p_q[:, 0]
        except Exception:
            if common_kw["device"] == "cuda":
                common_kw["device"] = "cpu"
                m_mu = xgb.XGBRegressor(objective="reg:squarederror", **common_kw)
                m_mu.fit(X_tr_df, y_fit, verbose=False)
                p_mu = m_mu.predict(X_te_df).astype(np.float32)
                m_q = xgb.XGBRegressor(
                    objective="reg:quantileerror",
                    quantile_alpha=np.array([0.90], dtype=np.float32),
                    **common_kw,
                )
                m_q.fit(X_tr_df, y_fit, verbose=False)
                p_q = m_q.predict(X_te_df).astype(np.float32)
                if p_q.ndim == 2:
                    p_q = p_q[:, 0]
            else:
                raise
    else:
        # Lightweight deterministic fallback for local environments without xgboost
        X_tr = np.hstack([X_fit_num, X_fit_cat.astype(np.float32)])
        X_te = np.hstack([X_pred_num, X_pred_cat.astype(np.float32)])
        m_mu = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=60, max_depth=5, min_samples_leaf=20, random_state=seed,
        )
        m_mu.fit(X_tr, y_fit)
        p_mu = m_mu.predict(X_te).astype(np.float32)

        m_q = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.90, max_iter=60, max_depth=5, min_samples_leaf=20, random_state=seed,
        )
        m_q.fit(X_tr, y_fit)
        p_q = m_q.predict(X_te).astype(np.float32)

    p_mu = np.clip(p_mu, 0.1, 2160.0).astype(np.float32)
    p_q = np.maximum(p_mu, np.clip(p_q, 0.1, 2160.0)).astype(np.float32)
    return p_mu, p_q


def _prior_fill(
    df_sub: pl.DataFrame,
    df_hist: pl.DataFrame,
    target_col: str,
    stage_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    def_mu, def_q90 = AUX_DEFAULT_PRIORS[stage_key]
    if df_hist.height == 0:
        n = df_sub.height
        return np.full(n, def_mu, dtype=np.float32), np.full(n, def_q90, dtype=np.float32)
    g_mu = float(df_hist[target_col].mean() or def_mu)
    g_q90 = float(df_hist[target_col].quantile(0.90) or def_q90)
    pr = df_hist.group_by("lgs_company_nm").agg([
        pl.col(target_col).mean().fill_null(g_mu).alias("_mu"),
        pl.col(target_col).quantile(0.90).fill_null(g_q90).alias("_q90"),
    ])
    joined = df_sub.select(["lgs_company_nm"]).join(pr, on="lgs_company_nm", how="left")
    mu = joined["_mu"].fill_null(g_mu).clip(0.1, 2160.0).to_numpy().astype(np.float32)
    q90 = np.maximum(mu, joined["_q90"].fill_null(g_q90).clip(0.1, 2160.0).to_numpy().astype(np.float32))
    return mu, q90


def compute_stage_aux_causal_features(
    df_tr_feats: pl.DataFrame,
    df_tg_feats: pl.DataFrame,
    df_hist_stages: pl.DataFrame,
    cutoff_dt: datetime,
    num_cols: list[str],
    cat_cols: list[str],
    cat_card: dict[str, int],
    *,
    min_fit_rows: int = 1500,
    max_block_fit_rows: int = 550_000,
    max_tg_fit_rows: int = 900_000,
    n_estimators: int = 350,
    max_depth: int = 6,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute strictly causal 4-stage auxiliary features on aligned feature frames.

    df_tr_feats & df_tg_feats MUST contain pkg_no, issue_time, lgs_company_nm, num_cols, cat_cols.
    df_hist_stages MUST contain pkg_no, issue_time, and for each stage its value & known_at clock.
    """
    t0 = time.time()
    hw = probe_hardware()
    device = "cuda" if hw["gpu_available"] else "cpu"
    n_jobs = int(hw["cpu_count"])
    low_ram = (hw.get("ram_total_gb") is not None) and (float(hw["ram_total_gb"]) <= 20.0)
    if low_ram:
        max_block_fit_rows = min(max_block_fit_rows, 300_000)
        max_tg_fit_rows = min(max_tg_fit_rows, 500_000)
        n_estimators = min(n_estimators, 250)

    # Extract dense numpy matrices once for fast slicing
    def _extract_np(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xn = np.empty((df.height, len(num_cols)), dtype=np.float32)
        for i, c in enumerate(num_cols):
            Xn[:, i] = df[c].to_numpy().astype(np.float32, copy=False)
            np.nan_to_num(Xn[:, i], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        Xc = np.empty((df.height, len(cat_cols)), dtype=np.int32)
        for j, c in enumerate(cat_cols):
            Xc[:, j] = df[c].to_numpy().astype(np.int32, copy=False)
        return Xn, Xc

    X_tr_num, X_tr_cat = _extract_np(df_tr_feats)
    X_tg_num, X_tg_cat = _extract_np(df_tg_feats)

    def _dt_to_us(col_expr: pl.Expr, frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        s = frame.select(col_expr.cast(pl.Datetime("us")).dt.epoch("us").alias("_us"))["_us"]
        ok = s.is_not_null().to_numpy()
        vals = s.fill_null(0).to_numpy().astype(np.int64, copy=False)
        return vals, ok

    tr_blk_us, tr_blk_ok = _dt_to_us(pl.col("issue_time").dt.truncate("1w"), df_tr_feats)
    tr_issue_us, tr_issue_ok = _dt_to_us(pl.col("issue_time"), df_tr_feats)
    uniq_blk_us = sorted(int(x) for x in np.unique(tr_blk_us[tr_blk_ok]))
    cut_us = int(pl.Series([cutoff_dt], dtype=pl.Datetime("us")).dt.epoch("us").item())

    # Align historical stage table to df_tr_feats rows (only rows present in df_tr_feats can serve as features)
    stage_specs = [
        ("w", "w_send_h", STAGE_VISIBLE_COLS["w_send_h"]),
        ("l", "_l_tot_h", STAGE_VISIBLE_COLS["l_linehaul_h"]),
        ("mhub", "m_hub_h", STAGE_VISIBLE_COLS["m_hub_h"]),
        ("mlm", "m_outsend_h", STAGE_VISIBLE_COLS["m_outsend_h"]),
    ]

    # Build _l_tot_h cleanly inside df_hist_stages if not already built
    hist_prep = df_hist_stages
    if "_l_tot_h" not in hist_prep.columns:
        l_expr = (
            pl.when(pl.col("l_linehaul_h").is_not_null())
            .then((pl.col("l_linehaul_h") + pl.col("l_delay_h").fill_null(0.0)).clip(0.0, 2160.0))
            .otherwise(None)
            .cast(pl.Float32)
            .alias("_l_tot_h")
        )
        hist_prep = hist_prep.with_columns(l_expr)

    tr_keys_order = df_tr_feats.select(["pkg_no", "issue_time", "lgs_company_nm"])
    hist_aligned = tr_keys_order.join(
        hist_prep.select([
            "pkg_no",
            "w_send_h", STAGE_VISIBLE_COLS["w_send_h"],
            "_l_tot_h", STAGE_VISIBLE_COLS["l_linehaul_h"],
            "m_hub_h", STAGE_VISIBLE_COLS["m_hub_h"],
            "m_outsend_h", STAGE_VISIBLE_COLS["m_outsend_h"],
        ]),
        on="pkg_no",
        how="left",
        maintain_order="left",
    )

    tr_out: dict[str, np.ndarray] = {"pkg_no": df_tr_feats["pkg_no"].to_numpy()}
    tg_out: dict[str, np.ndarray] = {"pkg_no": df_tg_feats["pkg_no"].to_numpy()}

    rng = np.random.default_rng(seed)

    for s_idx, (s_key, val_col, clock_col) in enumerate(stage_specs):
        mu_tr = np.empty(df_tr_feats.height, dtype=np.float32)
        q90_tr = np.empty(df_tr_feats.height, dtype=np.float32)

        y_stage_tr = hist_aligned[val_col].to_numpy().astype(np.float32)
        clk_us, clk_ok = _dt_to_us(pl.col(clock_col), hist_aligned)
        valid_tr = np.isfinite(y_stage_tr) & clk_ok & tr_issue_ok

        # 1) Weekly expanding OOF predictions for df_tr_feats
        for blk_us in uniq_blk_us:
            blk_mask = tr_blk_ok & (tr_blk_us == blk_us)
            fit_mask = valid_tr & (clk_us < blk_us) & (tr_issue_us < blk_us)
            n_fit = int(fit_mask.sum())
            if n_fit < min_fit_rows:
                hist_sub = hist_aligned.filter(pl.Series(fit_mask)).drop_nulls(subset=[val_col])
                mu_b, q_b = _prior_fill(df_tr_feats.filter(pl.Series(blk_mask)), hist_sub, val_col, s_key)
                mu_tr[blk_mask] = mu_b
                q90_tr[blk_mask] = q_b
                continue

            fit_idx = np.where(fit_mask)[0]
            if len(fit_idx) > max_block_fit_rows:
                fit_idx = np.sort(rng.choice(fit_idx, size=max_block_fit_rows, replace=False))
            pred_idx = np.where(blk_mask)[0]
            mu_b, q_b = _fit_predict_stage_pair(
                X_tr_num[fit_idx], X_tr_cat[fit_idx], y_stage_tr[fit_idx],
                X_tr_num[pred_idx], X_tr_cat[pred_idx],
                num_cols, cat_cols, cat_card, device, n_jobs, seed + s_idx * 17,
                n_estimators=n_estimators, max_depth=max_depth,
            )
            mu_tr[pred_idx] = mu_b
            q90_tr[pred_idx] = q_b

        # 2) Target predictions using ONLY historical rows with clock < cutoff_dt
        tg_fit_mask = valid_tr & (clk_us < cut_us) & (tr_issue_us < cut_us)
        n_tg_fit = int(tg_fit_mask.sum())
        if n_tg_fit < min_fit_rows:
            hist_sub = hist_aligned.filter(pl.Series(tg_fit_mask)).drop_nulls(subset=[val_col])
            mu_tg, q_tg = _prior_fill(df_tg_feats, hist_sub, val_col, s_key)
        else:
            fit_idx = np.where(tg_fit_mask)[0]
            if len(fit_idx) > max_tg_fit_rows:
                fit_idx = np.sort(rng.choice(fit_idx, size=max_tg_fit_rows, replace=False))
            mu_tg, q_tg = _fit_predict_stage_pair(
                X_tr_num[fit_idx], X_tr_cat[fit_idx], y_stage_tr[fit_idx],
                X_tg_num, X_tg_cat,
                num_cols, cat_cols, cat_card, device, n_jobs, seed + 100 + s_idx * 17,
                n_estimators=n_estimators, max_depth=max_depth,
            )

        tr_out[f"aux_{s_key}_mean"] = mu_tr
        tr_out[f"aux_{s_key}_p90"] = q90_tr
        tg_out[f"aux_{s_key}_mean"] = mu_tg
        tg_out[f"aux_{s_key}_p90"] = q_tg

    for d_out in (tr_out, tg_out):
        s_p90 = d_out["aux_w_p90"] + d_out["aux_l_p90"] + d_out["aux_mhub_p90"] + d_out["aux_mlm_p90"]
        d_out["aux_stage_sum_p90"] = s_p90.astype(np.float32)
        d_out["aux_m_share_ratio"] = np.clip(
            (d_out["aux_mhub_p90"] + d_out["aux_mlm_p90"]) / (s_p90 + 1.0), 0.0, 1.0
        ).astype(np.float32)

    df_aux_tr = pl.DataFrame(tr_out)
    df_aux_tg = pl.DataFrame(tg_out)
    del X_tr_num, X_tr_cat, X_tg_num, X_tg_cat
    gc.collect()
    print(
        f"[V5 STAGE AUX OK] train={df_aux_tr.height:,}, target={df_aux_tg.height:,}, "
        f"device={device}, elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return df_aux_tr, df_aux_tg


def build_or_load_v5_stage_aux(
    split_name: str,
    artifacts_dir: Path,
    cutoff_dt: datetime,
    df_sp_tr: pl.DataFrame,
    df_sp_tg: pl.DataFrame,
    sp_cols: list[str],
    num_base_cols: list[str],
    cat_cols: list[str],
    cat_card: dict[str, int],
    *,
    p_obs_min: float = 0.96,
    cache_subdir: str = "v5_dev/stage_aux_v5",
    force: bool = False,
    seed: int = 2026,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """Build or load cached 4-stage causal auxiliary features for split_name."""
    cache_dir = artifacts_dir / cache_subdir
    cache_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = artifacts_dir / "features"
    files = [
        artifacts_dir / "stage_events_clean.parquet",
        feat_dir / f"feat_{split_name}_train.parquet",
        feat_dir / f"feat_{split_name}_target.parquet",
        Path(__file__),
    ]
    sig = hashlib.sha256(
        repr(
            [(f.stat().st_size, f.stat().st_mtime_ns) for f in files]
            + [cutoff_dt.isoformat(), len(sp_cols), df_sp_tr.height, df_sp_tg.height, seed]
        ).encode()
    ).hexdigest()[:12]
    tr_cache = cache_dir / f"aux_{split_name}_{sig}_train.parquet"
    tg_cache = cache_dir / f"aux_{split_name}_{sig}_target.parquet"
    if (not force) and tr_cache.is_file() and tg_cache.is_file():
        dtr = pl.read_parquet(tr_cache)
        dtg = pl.read_parquet(tg_cache)
        print(f"[V5 STAGE AUX CACHE HIT] {split_name} ({sig}): train={dtr.height:,}, target={dtg.height:,}", flush=True)
        return dtr, dtg, list(AUX_COLS)

    base_sel = list(dict.fromkeys(["pkg_no"] + num_base_cols + cat_cols))
    tr_base = (
        df_sp_tr.select(["pkg_no"] + sp_cols)
        .join(
            pl.scan_parquet(feat_dir / f"feat_{split_name}_train.parquet").filter(pl.col("p_obs") >= p_obs_min).select(base_sel).collect(),
            on="pkg_no",
            how="left",
            maintain_order="left",
        )
        .join(pl.scan_parquet(artifacts_dir / "train_core.parquet").select(["pkg_no", "issue_time"]).collect(), on="pkg_no", how="left")
    )

    if split_name == "full_test":
        tg_time = pl.scan_parquet(artifacts_dir / "test_core.parquet").select(["pkg_no", "issue_time"]).collect()
    else:
        tg_time = pl.scan_parquet(artifacts_dir / "train_core.parquet").select(["pkg_no", "issue_time"]).collect()

    tg_base = (
        pl.scan_parquet(feat_dir / f"feat_{split_name}_target.parquet")
        .select(base_sel)
        .collect()
        .join(df_sp_tg.select(["pkg_no"] + sp_cols), on="pkg_no", how="left", maintain_order="left")
        .join(tg_time, on="pkg_no", how="left")
    )
    del tg_time

    ev_needed = [
        "pkg_no",
        "w_send_h", STAGE_VISIBLE_COLS["w_send_h"],
        "l_linehaul_h", "l_delay_h", STAGE_VISIBLE_COLS["l_linehaul_h"],
        "m_hub_h", STAGE_VISIBLE_COLS["m_hub_h"],
        "m_outsend_h", STAGE_VISIBLE_COLS["m_outsend_h"],
    ]
    df_hist_stages = pl.scan_parquet(artifacts_dir / "stage_events_clean.parquet").select(ev_needed).collect()

    all_num_cols = list(dict.fromkeys(num_base_cols + sp_cols))
    dtr, dtg = compute_stage_aux_causal_features(
        df_tr_feats=tr_base,
        df_tg_feats=tg_base,
        df_hist_stages=df_hist_stages,
        cutoff_dt=cutoff_dt,
        num_cols=all_num_cols,
        cat_cols=cat_cols,
        cat_card=cat_card,
        seed=seed,
    )
    dtr.write_parquet(tr_cache, compression="zstd")
    dtg.write_parquet(tg_cache, compression="zstd")
    return dtr, dtg, list(AUX_COLS)
