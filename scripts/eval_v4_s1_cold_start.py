"""Read-only Stage V4-1 Track A evaluation: cold-start guard & TV exemption replay.

Never modifies root submissions/, artifacts/v4_oof/, raw CSVs, or tools/score.py.
All official metrics are computed by calling tools/score.py in a subprocess.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import apply_calibrator, fit_calibrator, serialize_promises
from src.cold_start_guard import apply_cold_start_guard, fit_cold_start_priors
from src.evaluate_detail import call_official_score_py, compute_carrier_diagnostics
from src.sync_checkpoint import load_config

FAMILIES = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
TAUS = {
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


def _load_oof_bundle(oof_dir: Path, split: str, seed_suffix: str = "_seed2026") -> tuple[pl.DataFrame, dict[str, pl.DataFrame], list[str]]:
    frames = {
        f: pl.read_parquet(oof_dir / f"opt_{f}_oof_{split}{seed_suffix}.parquet").sort("pkg_no")
        for f in FAMILIES
    }
    base = frames[FAMILIES[0]]
    cols = [c for c in TAUS if all(c in frames[f].columns for f in FAMILIES)]
    return base, frames, cols


def _fit_weights(base: pl.DataFrame, frames: dict[str, pl.DataFrame], cols: list[str]) -> dict[str, list[float]]:
    y = base["y_total_hours"].to_numpy().astype(float)
    weights: dict[str, list[float]] = {}
    for col in ["pred_mean", *cols]:
        p = np.column_stack([frames[f][col].to_numpy().astype(float) for f in FAMILIES])
        tau = TAUS.get(col)

        def objective(w: np.ndarray) -> float:
            res = y - p @ w
            return float(np.mean(res ** 2)) if tau is None else float(np.maximum(tau * res, (tau - 1.0) * res).mean())

        x0 = np.full(len(FAMILIES), 1.0 / len(FAMILIES))
        res_opt = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(FAMILIES),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        )
        w = np.clip(res_opt.x, 0.0, 1.0) if res_opt.success and np.isfinite(res_opt.x).all() else x0
        weights[col] = (w / w.sum()).tolist()
    return weights


def _apply_weights(base: pl.DataFrame, frames: dict[str, pl.DataFrame], cols: list[str], weights: dict[str, list[float]]) -> pl.DataFrame:
    result = {
        c: np.column_stack([frames[f][c].to_numpy().astype(float) for f in FAMILIES]) @ np.asarray(weights[c])
        for c in ["pred_mean", *cols]
    }
    floor = base["pre_issue_hours"].to_numpy().astype(float) + 1.0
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
    return base.select(["pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours"]).with_columns(
        [pl.Series(col, vals) for col, vals in result.items()]
    )


def _score_predictions(
    scorer: Path,
    truth_csv: Path,
    pkg_no: np.ndarray,
    y_true: np.ndarray,
    preds: np.ndarray,
    metric_cfg: dict[str, Any],
    max_hours: float,
    mask_subset: np.ndarray | None = None,
) -> dict[str, Any]:
    serialized = serialize_promises(preds, max_hours)
    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = Path(tmp) / "pred.csv"
        pd.DataFrame({"pkg_no": pkg_no, "pred_hours": serialized}).to_csv(pred_csv, index=False)
        metrics = call_official_score_py(scorer, truth_csv, pred_csv)
        _, summary = compute_carrier_diagnostics(truth_csv, pred_csv, metric_cfg)
    res_err = y_true - serialized
    pb97 = float(np.maximum(0.97 * res_err, -0.03 * res_err).mean())
    out: dict[str, Any] = {
        **metrics,
        "promise_pb97": round(pb97, 6),
        "worst_carrier": summary.get("worst_carrier"),
        "worst_r_g": summary.get("worst_r_g"),
        "worst_s_g": summary.get("worst_s_g"),
    }
    if mask_subset is not None and mask_subset.any():
        ym = y_true[mask_subset]
        pm = serialized[mask_subset]
        out["masked_channel"] = {
            "n": int(mask_subset.sum()),
            "T_mean": round(float(pm.mean()), 4),
            "r_g": round(float(np.mean(ym <= pm)), 5),
            "s_g": round(float(np.mean((ym - pm) > float(metric_cfg["severe_hours"]))), 5),
        }
    return out


def _cap_channel_in_train(
    df_tr: pl.DataFrame,
    carrier: str,
    channel: int,
    cap_n: int,
    seed: int = 2026,
) -> pl.DataFrame:
    is_target_cell = (pl.col("lgs_company_nm_str") == carrier) & (pl.col("shpp_chnl") == channel)
    df_other = df_tr.filter(~is_target_cell)
    if cap_n <= 0:
        return df_other
    df_cell = df_tr.filter(is_target_cell)
    if df_cell.height <= cap_n:
        return df_tr
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(df_cell.height, size=cap_n, replace=False))
    return pl.concat([df_other, df_cell[idx]])


def _run_window_eval(
    name: str,
    fit_splits: tuple[str, ...],
    target_split: str,
    oof_dir: Path,
    tr_core: pl.DataFrame,
    signs: pd.Series,
    prior_counts_override: dict[str, int] | None,
    cfg: dict[str, Any],
    scorer: Path,
    mask_carrier: str = "LSP_0006",
    mask_channel: int = 236,
) -> dict[str, Any]:
    cutoff = str(cfg["splits"][target_split]["cutoff"])
    cutoff_dt = datetime.fromisoformat(cutoff)
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}

    loaded = {sp: _load_oof_bundle(oof_dir, sp) for sp in set((*fit_splits, target_split))}
    fit_bases, fit_frames_list = [], []
    cols = loaded[target_split][2]
    for sp in fit_splits:
        b, f_map, _ = loaded[sp]
        if prior_counts_override is None:
            # Causal < cutoff visibility filter
            ids = pd.Index(b["pkg_no"].to_list())
            vis = signs.loc[ids].to_numpy() < np.datetime64(cutoff)
            b = b.filter(pl.Series(vis))
            f_map = {k: v.filter(pl.Series(vis)) for k, v in f_map.items()}
        fit_bases.append(b)
        fit_frames_list.append(f_map)

    comb_base = pl.concat(fit_bases)
    comb_frames = {f: pl.concat([fm[f] for fm in fit_frames_list]) for f in FAMILIES}
    weights = _fit_weights(comb_base, comb_frames, cols)
    fit_blend = _apply_weights(comb_base, comb_frames, cols, weights)
    target_blend = _apply_weights(*loaded[target_split], weights)

    prior_counts = (
        prior_counts_override
        if prior_counts_override is not None
        else dict(fit_blend.group_by("lgs_company_nm").len().iter_rows())
    )
    cal = fit_calibrator(
        fit_blend,
        prior_counts,
        cfg["metric"],
        cal_cfg,
        method="v10_emp",
        kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
        mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
    )
    base_pred = apply_calibrator(target_blend, cal)

    meta_cols = [
        "pkg_no", "lgs_company_nm_str", "shpp_chnl", "mode_category",
        "route_cat", "start_airport_cd", "end_airport_cd", "pre_issue_hours",
    ]
    df_tg_meta = target_blend.select(["pkg_no"]).join(
        tr_core.select(meta_cols), on="pkg_no", how="left"
    )
    truth_csv = oof_dir / f"{target_split}_truth.csv"
    pkg_arr = target_blend["pkg_no"].to_numpy()
    y_arr = target_blend["y_total_hours"].to_numpy().astype(np.float64)
    ch_mask = (
        (df_tg_meta["lgs_company_nm_str"].to_numpy() == mask_carrier)
        & (df_tg_meta["shpp_chnl"].to_numpy() == mask_channel)
    )

    tr_mature_raw = tr_core.filter(
        pl.col("sign_time").is_not_null()
        & (pl.col("sign_time") < cutoff_dt)
        & (pl.col("y_total_hours") > pl.col("pre_issue_hours"))
    )

    out: dict[str, Any] = {
        "name": name,
        "target_split": target_split,
        "cutoff": cutoff,
        "n_fit_visible": fit_blend.height,
        "n_target": target_blend.height,
        "masked_target": f"{mask_carrier}|chnl={mask_channel}",
        "results": {},
    }

    priors_full = fit_cold_start_priors(tr_mature_raw, cutoff_dt)
    guarded_full, diag_full = apply_cold_start_guard(df_tg_meta, base_pred, priors_full, max_pred_hours=max_hours)
    out["results"]["native_base"] = _score_predictions(scorer, truth_csv, pkg_arr, y_arr, base_pred, cfg["metric"], max_hours, ch_mask)
    out["results"]["native_guard"] = {
        **_score_predictions(scorer, truth_csv, pkg_arr, y_arr, guarded_full, cfg["metric"], max_hours, ch_mask),
        "n_cold_eligible": diag_full["n_cold_eligible"],
        "n_lifted": diag_full["n_triggered_lifted"],
    }

    # Simulated channel masking (cap=0 and cap=19) on native predictions & 15% under-predicted cold-start
    under_base = np.where(ch_mask, np.maximum(df_tg_meta["pre_issue_hours"].to_numpy() + 1.0, base_pred * 0.85), base_pred)
    out["results"]["underpred15pct_base"] = _score_predictions(scorer, truth_csv, pkg_arr, y_arr, under_base, cfg["metric"], max_hours, ch_mask)
    for cap_n in (0, 19):
        tr_capped = _cap_channel_in_train(tr_mature_raw, mask_carrier, mask_channel, cap_n, seed=2026)
        priors_cap = fit_cold_start_priors(tr_capped, cutoff_dt)
        g_nat, d_nat = apply_cold_start_guard(df_tg_meta, base_pred, priors_cap, max_pred_hours=max_hours)
        g_und, d_und = apply_cold_start_guard(df_tg_meta, under_base, priors_cap, max_pred_hours=max_hours)
        out["results"][f"masked_cap{cap_n}_native_guard"] = {
            **_score_predictions(scorer, truth_csv, pkg_arr, y_arr, g_nat, cfg["metric"], max_hours, ch_mask),
            "n_cold_eligible": d_nat["n_cold_eligible"],
            "n_lifted": d_nat["n_triggered_lifted"],
        }
        out["results"][f"masked_cap{cap_n}_underpred15pct_guard"] = {
            **_score_predictions(scorer, truth_csv, pkg_arr, y_arr, g_und, cfg["metric"], max_hours, ch_mask),
            "n_cold_eligible": d_und["n_cold_eligible"],
            "n_lifted": d_und["n_triggered_lifted"],
        }
    return out


def _summarize_lsp1_by_channel(df: pl.DataFrame, pred: np.ndarray) -> dict[str, Any]:
    lgs = df["lgs_company_nm_str"].to_numpy()
    chnl = df["shpp_chnl"].to_numpy()
    m1 = lgs == "LSP_0001"
    out: dict[str, Any] = {}
    for label, m in [
        ("ALL_LSP_0001", m1),
        ("chnl_226", m1 & (chnl == 226)),
        ("chnl_51", m1 & (chnl == 51)),
        ("chnl_0", m1 & (chnl == 0)),
    ]:
        vals = pred[m]
        out[label] = {
            "n": int(m.sum()),
            "mean": round(float(np.mean(vals)), 4),
            "p50": round(float(np.quantile(vals, 0.50)), 4),
            "p90": round(float(np.quantile(vals, 0.90)), 4),
            "p97": round(float(np.quantile(vals, 0.97)), 4),
        }
    return out


def main() -> None:
    cfg = load_config(ROOT / "configs/exp_v4_base.yaml")
    scorer = ROOT / "tools/score.py"
    oof_dir = ROOT / "artifacts/v4_oof"
    art_root = ROOT / "artifacts"

    tr_core = pl.read_parquet(
        art_root / "train_core.parquet",
        columns=[
            "pkg_no", "lgs_company_nm_str", "shpp_chnl", "mode_category",
            "route_cat", "start_airport_cd", "end_airport_cd",
            "pre_issue_hours", "y_total_hours", "sign_time",
        ],
    )
    te_core = pl.read_parquet(
        art_root / "test_core.parquet",
        columns=[
            "pkg_no", "lgs_company_nm_str", "shpp_chnl", "mode_category",
            "route_cat", "start_airport_cd", "end_airport_cd", "pre_issue_hours",
        ],
    )
    signs = pd.Series(pd.to_datetime(tr_core["sign_time"].to_numpy()), index=tr_core["pkg_no"].to_list())
    test_counts = dict(te_core.group_by("lgs_company_nm_str").len().iter_rows())

    # Part A: Official-scored window replays
    part_a = [
        _run_window_eval(
            "A_dev_val_clean_to_val_main", ("val_clean",), "val_main",
            oof_dir, tr_core, signs, test_counts, cfg, scorer,
        ),
        _run_window_eval(
            "Causal_val_early_to_val_clean", ("val_early",), "val_clean",
            oof_dir, tr_core, signs, None, cfg, scorer,
        ),
        _run_window_eval(
            "Causal_val_early_clean_to_val_main", ("val_early", "val_clean"), "val_main",
            oof_dir, tr_core, signs, None, cfg, scorer,
        ),
    ]

    # Part B: Read-only counterfactual on submissions/pred_f4.csv (911,415 rows)
    sub = pl.read_csv(ROOT / "submissions/pred_f4.csv", schema={"pkg_no": pl.String, "pred_hours": pl.Float64})
    df_ft = te_core.join(sub, on="pkg_no", how="left")
    if df_ft["pred_hours"].null_count() != 0 or df_ft.height != 911415:
        raise RuntimeError("Submission alignment check failed")

    audit = json.loads((art_root / "submission_audit.json").read_text(encoding="utf-8"))
    lsp1_excess = float(audit["censoring_transfer_adjustments"]["LSP_0001"]["excess"])

    pred_v3 = df_ft["pred_hours"].to_numpy().astype(np.float64)
    is_lsp1 = df_ft["lgs_company_nm_str"].to_numpy() == "LSP_0001"
    pred_undo_tv = np.where(is_lsp1, pred_v3 + lsp1_excess, pred_v3)
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    pred_undo_tv = serialize_promises(pred_undo_tv, max_hours)

    priors_full_test = fit_cold_start_priors(tr_core, "2026-09-21 00:00:00", min_rem_hours=1.0, min_route_samples=30)
    pred_guarded_raw, guard_diag = apply_cold_start_guard(
        df_ft, pred_undo_tv, priors_full_test, max_pred_hours=max_hours
    )
    pred_guarded = serialize_promises(pred_guarded_raw, max_hours)

    me_v3 = float(np.mean(pred_v3))
    me_undo = float(np.mean(pred_undo_tv))
    me_guarded = float(np.mean(pred_guarded))

    part_b = {
        "n_test_total": df_ft.height,
        "lsp1_tv_excess_restored_hours": lsp1_excess,
        "global_me_v3_baseline": round(me_v3, 4),
        "global_me_after_undo_tv": round(me_undo, 4),
        "global_me_after_undo_tv_and_guard": round(me_guarded, 4),
        "global_me_delta_undo_tv_only": round(me_undo - me_v3, 4),
        "global_me_delta_guard_only": round(me_guarded - me_undo, 4),
        "global_me_delta_total": round(me_guarded - me_v3, 4),
        "guard_diag": {
            "n_cold_eligible": guard_diag["n_cold_eligible"],
            "n_triggered_lifted": guard_diag["n_triggered_lifted"],
            "route_fallback_counts": guard_diag["route_fallback_counts"],
            "by_carrier_lifted": {
                g: v["n_lifted"] for g, v in guard_diag["by_carrier"].items() if v["n_cold_eligible"] > 0
            },
        },
        "lsp1_by_channel_before_v3": _summarize_lsp1_by_channel(df_ft, pred_v3),
        "lsp1_by_channel_after_undo_tv": _summarize_lsp1_by_channel(df_ft, pred_undo_tv),
        "lsp1_by_channel_after_undo_tv_plus_guard": _summarize_lsp1_by_channel(df_ft, pred_guarded),
    }

    report = {"part_a_window_replays": part_a, "part_b_test_counterfactual": part_b}
    out_path = art_root / "v4_base/eval_v4_s1_cold_start.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
