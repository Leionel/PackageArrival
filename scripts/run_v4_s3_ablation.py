"""Stage V4-3 model & calibration upgrade ablation orchestrator (Colab L4 train + local/remote offline gate).

Supports variants:
  - v4_3a_xgb_aft_km : xgb_aft with KM/IPCW + GPD log-residual calibration (replaces xgb_aft)
  - v4_3b_hazard     : 6th heterogeneous family DiscreteHazardNet K=24 (added to 5-family stack)
  - v4_3c_cat_strat  : CatBoost with <=120k stratified floor subsampling (replaces cat)
  - v4_3c_nn_ckpt    : TabM-NN with Top-4 validation checkpoint averaging (replaces nn)
  - v4_3c_nn_adaqr   : TabM-NN with AdaQR heteroscedastic quantile weighting (replaces nn)

All candidate OOF parquets are strictly isolated under `artifacts/v4_base/s3_candidates/<variant>/`
and NEVER overwrite V4-0 OOF caches unless promoted after passing all Stage V4-2 locked gates:
  V4-2a (carrier_shrinkage) + V4-2b (pchip_gpd) + v10_emp + V4-2d (b4_slsqp_emp_e050).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibrate import apply_calibrator, serialize_promises
from src.evaluate_detail import call_official_score_py
from src.sync_checkpoint import load_config
from src.v4_blend import (
    FAMILIES as BASE_FAMILIES,
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
)
from src.v4_decision import (
    ISO_GRID_DELTAS,
    apply_iso_density_bucket_calibrator,
    compute_5fam_divergence,
    fit_iso_density_bucket_calibrator,
    fit_v10_emp_calibrator_with_controls,
    precompute_bucket_eval_grid,
)
from src.v4_tail_dist import eval_pchip_gpd, fit_carrier_gpd_params

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "v4_3a_xgb_aft_km": {
        "family": "xgb_aft",
        "mode": "replace",
        "recipe_overrides": {"xgb_aft_km_cal": True},
        "train_kwargs": {},
    },
    "v4_3b_hazard": {
        "family": "hazard",
        "mode": "append",
        "recipe_overrides": {},
        "train_kwargs": {"epochs": 15},
    },
    "v4_3c_cat_strat": {
        "family": "cat",
        "mode": "replace",
        "recipe_overrides": {"cat_stratified_floor": True},
        "train_kwargs": {},
    },
    "v4_3c_nn_ckpt": {
        "family": "nn",
        "mode": "replace",
        "recipe_overrides": {"nn_ckpt_avg_k": 4},
        "train_kwargs": {},
    },
    "v4_3c_nn_adaqr": {
        "family": "nn",
        "mode": "replace",
        "recipe_overrides": {"nn_hetero_adaqr": True},
        "train_kwargs": {},
    },
}

DIAG_CARRIERS: tuple[str, ...] = ("LSP_0004", "LSP_0006", "LSP_0007", "LSP_0008")


def _pinball(y: np.ndarray, p: np.ndarray, tau: float) -> float:
    r = y - p
    return float(np.maximum(tau * r, (tau - 1.0) * r).mean())


def _train_variant_candidates(
    variant: str,
    cfg: dict[str, Any],
    splits: list[str],
    seeds: list[int],
    cand_root: Path,
) -> dict[str, Any]:
    from src.train_opt_suite import (
        load_opt_split_data,
        resolve_recipe_from_cfg_or_overrides,
        train_seeded_heads,
        write_family_oof,
    )

    spec = VARIANT_SPECS[variant]
    family = str(spec["family"])
    ov = dict(spec["recipe_overrides"])
    train_kw = dict(spec["train_kwargs"])
    recipe = resolve_recipe_from_cfg_or_overrides(cfg, **ov)

    out_dir = cand_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    train_log: dict[str, Any] = {}

    for sp in splits:
        t0 = time.monotonic()
        bundle = load_opt_split_data(sp, cfg, recipe=recipe)
        censor_diag: dict[int, Any] = {}

        def _on_seed(sd: int, pred: dict[str, Any]) -> None:
            pq_seed = out_dir / f"opt_{family}_oof_{sp}_seed{sd}.parquet"
            write_family_oof(pq_seed, bundle, pred)
            if "censoring_summary" in pred:
                censor_diag[int(sd)] = pred["censoring_summary"]

        avg_preds = train_seeded_heads(family, bundle, seeds, on_seed=_on_seed, **train_kw)
        pq_avg = out_dir / f"opt_{family}_oof_{sp}.parquet"
        write_family_oof(pq_avg, bundle, avg_preds)

        if censor_diag:
            (out_dir / f"censoring_{family}_{sp}.json").write_text(
                json.dumps(censor_diag, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        train_log[sp] = {
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "n_target": len(bundle["pkg_tg"]),
            "seeds": list(seeds),
            "raw_cross": round(float(avg_preds.get("raw_cross", 0.0)), 6),
        }
        del bundle, avg_preds
        gc.collect()

    return {"variant": variant, "family": family, "splits": train_log}


def _single_model_metrics(df: pl.DataFrame) -> dict[str, Any]:
    y = df["y_total_hours"].to_numpy().astype(np.float64)
    mu = df["pred_mean"].to_numpy().astype(np.float64)
    q90 = df["pred_q90"].to_numpy().astype(np.float64)
    q97 = df["pred_q97"].to_numpy().astype(np.float64)
    q98 = df["pred_q98"].to_numpy().astype(np.float64)
    lgs = df["lgs_company_nm"].to_numpy()

    per_carrier: dict[str, Any] = {}
    for g in ("LSP_0004", "LSP_0007", "LSP_0006"):
        mg = lgs == g
        if np.any(mg):
            per_carrier[g] = {
                "n": int(mg.sum()),
                "y_mean": round(float(np.mean(y[mg])), 4),
                "q97_mean": round(float(np.mean(q97[mg])), 4),
                "pb90": round(_pinball(y[mg], q90[mg], 0.90), 6),
                "pb97": round(_pinball(y[mg], q97[mg], 0.97), 6),
                "pb98": round(_pinball(y[mg], q98[mg], 0.98), 6),
            }
    return {
        "n": int(len(y)),
        "ME_raw": round(float(abs(np.mean(mu) - np.mean(y))), 4),
        "pb90": round(_pinball(y, q90, 0.90), 6),
        "pb97": round(_pinball(y, q97, 0.97), 6),
        "pb98": round(_pinball(y, q98, 0.98), 6),
        "carriers": per_carrier,
    }


def _load_variant_stack(
    oof_dir: Path,
    cand_dir: Path,
    variant: str,
    split: str,
    seed_suffix: str,
) -> tuple[dict[str, pl.DataFrame], tuple[str, ...]]:
    spec = VARIANT_SPECS[variant]
    fam = str(spec["family"])
    mode = str(spec["mode"])

    frames: dict[str, pl.DataFrame] = {}
    if mode == "replace":
        fams = BASE_FAMILIES
        for f in fams:
            p = (cand_dir / variant / f"opt_{f}_oof_{split}{seed_suffix}.parquet") if f == fam else (oof_dir / f"opt_{f}_oof_{split}{seed_suffix}.parquet")
            frames[f] = pl.read_parquet(p).sort("pkg_no")
    else:
        fams = (*BASE_FAMILIES, fam)
        for f in BASE_FAMILIES:
            frames[f] = pl.read_parquet(oof_dir / f"opt_{f}_oof_{split}{seed_suffix}.parquet").sort("pkg_no")
        frames[fam] = pl.read_parquet(cand_dir / variant / f"opt_{fam}_oof_{split}{seed_suffix}.parquet").sort("pkg_no")

    ref_pkg = frames[fams[0]]["pkg_no"]
    for f in fams[1:]:
        if not frames[f]["pkg_no"].equals(ref_pkg):
            raise ValueError(f"OOF pkg_no alignment mismatch in {variant}/{split}{seed_suffix}/{f}")
    return frames, fams


def _score_locked_s2(
    scorer: Path,
    truth_csv: Path,
    df_tg: pl.DataFrame,
    tg_ch: np.ndarray,
    promise: np.ndarray,
    cfg: dict[str, Any],
    ch69_id: int | None = 67,
) -> dict[str, Any]:
    pkg = df_tg["pkg_no"].to_numpy()
    y = df_tg["y_total_hours"].to_numpy().astype(np.float64)
    lgs = df_tg["lgs_company_nm"].to_numpy()

    with tempfile.TemporaryDirectory() as tmp:
        pred_csv = Path(tmp) / "pred.csv"
        pd.DataFrame({"pkg_no": pkg, "pred_hours": promise}).to_csv(pred_csv, index=False)
        official = call_official_score_py(scorer, truth_csv, pred_csv)

    pb97 = _pinball(y, promise, 0.97)
    severe_hours = float(cfg["metric"]["severe_hours"])
    ontime_target = float(cfg["metric"]["ontime_target"])
    severe_limit = float(cfg["metric"]["severe_limit"])
    pw = float(cfg["metric"]["penalty_weight_per_pct"])

    carriers_diag: dict[str, Any] = {}
    all_worst = ("", 1.0, 0.0, -1.0)
    for g in sorted(set(lgs.tolist())):
        mg = lgs == g
        yg, tg = y[mg], promise[mg]
        rg = float(np.mean(yg <= tg))
        sg = float(np.mean((yg - tg) > severe_hours))
        pen_on = pw * max(0.0, (ontime_target - rg) * 100.0)
        pen_sev = pw * max(0.0, (sg - severe_limit) * 100.0)
        if (pen_on + pen_sev) > all_worst[3]:
            all_worst = (str(g), rg, sg, pen_on + pen_sev)
        if g in DIAG_CARRIERS:
            t_mean, y_mean = float(np.mean(tg)), float(np.mean(yg))
            carriers_diag[str(g)] = {
                "n": int(mg.sum()),
                "T_mean": round(t_mean, 4),
                "y_mean": round(y_mean, 4),
                "bias_T_minus_y": round(t_mean - y_mean, 4),
                "r_g": round(rg, 5),
                "s_g": round(sg, 5),
                "pb97_g": round(_pinball(yg, tg, 0.97), 6),
            }

    ch69_diag = None
    if ch69_id is not None:
        mc = tg_ch == ch69_id
        if np.any(mc):
            yc, tc = y[mc], promise[mc]
            ch69_diag = {
                "n": int(mc.sum()),
                "T_mean": round(float(np.mean(tc)), 4),
                "r_g": round(float(np.mean(yc <= tc)), 5),
                "s_g": round(float(np.mean((yc - tc) > severe_hours)), 5),
                "pb97": round(_pinball(yc, tc, 0.97), 6),
            }

    return {
        "official": {
            **official,
            "promise_pb97": round(pb97, 6),
            "worst_carrier": all_worst[0],
            "worst_r_g": round(all_worst[1], 5),
            "worst_s_g": round(all_worst[2], 5),
        },
        "carriers": carriers_diag,
        "CH_0069": ch69_diag,
    }


def evaluate_variant_against_locked_s2(
    variant: str,
    cfg: dict[str, Any],
    oof_dir: Path,
    cand_dir: Path,
    art_root: Path,
    scorer: Path,
    s2_baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0_all = time.monotonic()
    spec = VARIANT_SPECS[variant]
    fam = str(spec["family"])
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    min_rem = float(cfg["calibration"]["min_rem_hours"])
    severe_hours = float(cfg["metric"]["severe_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
    metric_cfg = cfg["metric"]

    tr_meta = pl.read_parquet(art_root / "train_core.parquet", columns=["pkg_no", "pay_time", "sign_time", "shpp_chnl"])
    test_counts = dict(
        pl.read_parquet(art_root / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )
    cm = json.loads((art_root / "category_maps.json").read_text(encoding="utf-8"))
    ch69_id = cm.get("maps", cm).get("shpp_chnl", {}).get("CH_0069", 67)

    def attach_meta(df: pl.DataFrame) -> pl.DataFrame:
        j = df.select("pkg_no").join(tr_meta, on="pkg_no", how="left", validate="1:1", maintain_order="left")
        if j["pay_time"].null_count() or j["sign_time"].null_count():
            raise ValueError("Missing metadata during train_core alignment")
        return j

    # 1) Single-model OOF diagnostics across 3 splits x (seed2026, two_seed)
    single_diag: dict[str, Any] = {}
    ref_fam = "xgb_aft" if fam == "hazard" else fam
    for sp in ("val_early", "val_clean", "val_main"):
        single_diag[sp] = {}
        for var_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
            p_cand = cand_dir / variant / f"opt_{fam}_oof_{sp}{suffix}.parquet"
            p_base = oof_dir / f"opt_{ref_fam}_oof_{sp}{suffix}.parquet"
            if not p_cand.is_file():
                raise FileNotFoundError(f"Missing candidate OOF parquet: {p_cand}")
            m_cand = _single_model_metrics(pl.read_parquet(p_cand).sort("pkg_no"))
            m_base = _single_model_metrics(pl.read_parquet(p_base).sort("pkg_no"))
            single_diag[sp][var_name] = {
                "candidate": m_cand,
                "baseline_ref": m_base,
                "ref_family": ref_fam,
                "d_pb97": round(m_cand["pb97"] - m_base["pb97"], 6),
                "d_pb90": round(m_cand["pb90"] - m_base["pb90"], 6),
                "d_pb98": round(m_cand["pb98"] - m_base["pb98"], 6),
            }

    # 2) Full Stage V4-2 locked pipeline gate across 2 variants x 3 temporal windows
    pipe_evals: dict[str, dict[str, Any]] = {"seed2026": {}, "two_seed": {}}
    for var_name, suffix in [("seed2026", "_seed2026"), ("two_seed", "")]:
        for w_name in ("A_dev", "B_early_to_clean", "B_ec_to_main"):
            if w_name == "A_dev":
                fit_fr, fams = _load_variant_stack(oof_dir, cand_dir, variant, "val_clean", suffix)
                fit_meta_all = attach_meta(fit_fr[fams[0]])
                fit_div_all = compute_5fam_divergence(fit_fr, families=fams)
                fit_mask = np.ones(fit_fr[fams[0]].height, dtype=bool)
                fit_pt = fit_meta_all["pay_time"].to_numpy()
                tg_split, truth_csv, prior_mode = "val_main", oof_dir / "val_main_truth.csv", "test_counts"
            elif w_name == "B_early_to_clean":
                fit_fr, fams = _load_variant_stack(oof_dir, cand_dir, variant, "val_early", suffix)
                fit_meta_all = attach_meta(fit_fr[fams[0]])
                fit_div_all = compute_5fam_divergence(fit_fr, families=fams)
                fit_mask = fit_meta_all["sign_time"].to_numpy() < np.datetime64("2026-09-03T00:00:00")
                fit_pt = fit_meta_all["pay_time"].to_numpy()
                tg_split, truth_csv, prior_mode = "val_clean", oof_dir / "val_clean_truth.csv", "visible_counts"
            else:
                cutoff = np.datetime64("2026-09-12T00:00:00")
                e_fr, fams = _load_variant_stack(oof_dir, cand_dir, variant, "val_early", suffix)
                m_e = attach_meta(e_fr[fams[0]])
                mk_e = m_e["sign_time"].to_numpy() < cutoff
                d_e = compute_5fam_divergence(e_fr, families=fams)[mk_e]
                e_vis = {f: e_fr[f].filter(pl.Series(mk_e)) for f in fams}
                m_e_vis = m_e.filter(pl.Series(mk_e))
                del e_fr, m_e
                gc.collect()

                c_fr, _ = _load_variant_stack(oof_dir, cand_dir, variant, "val_clean", suffix)
                m_c = attach_meta(c_fr[fams[0]])
                mk_c = m_c["sign_time"].to_numpy() < cutoff
                d_c = compute_5fam_divergence(c_fr, families=fams)[mk_c]
                c_vis = {f: c_fr[f].filter(pl.Series(mk_c)) for f in fams}
                m_c_vis = m_c.filter(pl.Series(mk_c))
                del c_fr, m_c
                gc.collect()

                fit_fr = {f: pl.concat([e_vis[f], c_vis[f]]) for f in fams}
                fit_meta_all = pl.concat([m_e_vis, m_c_vis])
                fit_div_all = np.concatenate([d_e, d_c])
                fit_mask = np.ones(fit_fr[fams[0]].height, dtype=bool)
                fit_pt = fit_meta_all["pay_time"].to_numpy()
                del e_vis, c_vis, m_e_vis, m_c_vis, d_e, d_c
                gc.collect()
                tg_split, truth_csv, prior_mode = "val_main", oof_dir / "val_main_truth.csv", "visible_counts"

            # Stage V4-2a: carrier_shrinkage blend
            spec_hier = fit_carrier_shrinkage_blend_weights(
                fit_fr, fit_mask, fit_pt, gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500
            )
            fit_vis = {f: fit_fr[f].filter(pl.Series(fit_mask)) for f in fams}
            del fit_fr
            gc.collect()
            df_fit = apply_carrier_blend_weights(fit_vis, spec_hier)
            del fit_vis
            gc.collect()

            fit_meta = fit_meta_all.filter(pl.Series(fit_mask))
            fit_ch = fit_meta["shpp_chnl"].to_numpy()
            fit_div = fit_div_all[fit_mask]
            del fit_meta_all, fit_meta, fit_div_all, fit_mask, fit_pt

            tg_fr, _ = _load_variant_stack(oof_dir, cand_dir, variant, tg_split, suffix)
            tg_meta = attach_meta(tg_fr[fams[0]])
            tg_div = compute_5fam_divergence(tg_fr, families=fams)
            tg_ch = tg_meta["shpp_chnl"].to_numpy()
            df_tg = apply_carrier_blend_weights(tg_fr, spec_hier)
            del tg_fr, tg_meta
            gc.collect()

            prior_counts = (
                test_counts if prior_mode == "test_counts"
                else dict(df_fit.group_by("lgs_company_nm").len().iter_rows())
            )
            base_cal = fit_v10_emp_calibrator_with_controls(df_fit, prior_counts, metric_cfg, cal_cfg)
            t0_fit = serialize_promises(apply_calibrator(df_fit, base_cal), max_hours)
            t0_tg = serialize_promises(apply_calibrator(df_tg, base_cal), max_hours)
            base_targets = {g: dict(info["target"]) for g, info in base_cal["carriers"].items()}

            # Stage V4-2b + V4-2d locked: pchip_gpd + b4_slsqp_emp_e050
            gpd_params = fit_carrier_gpd_params(df_fit)
            eval_grid = precompute_bucket_eval_grid(
                df_tg, t0_tg, gpd_params, grid_deltas=ISO_GRID_DELTAS,
                severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
            )
            bcal = fit_iso_density_bucket_calibrator(
                df_fit=df_fit, t0_fit=t0_fit, std_5fam_fit=fit_div, fit_ch=fit_ch,
                gpd_params=gpd_params, base_targets=base_targets,
                n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
                penalty_weight=500.0, min_carrier_samples=10000,
                severe_hours=severe_hours, min_rem_hours=min_rem, max_pred_hours=max_hours,
                df_target_cov=df_tg, t0_target=t0_tg, std_5fam_target=tg_div, target_ch=tg_ch,
                precomputed_eval_grid=eval_grid,
            )
            prom = apply_iso_density_bucket_calibrator(df_tg, t0_tg, tg_div, tg_ch, bcal)
            ev = _score_locked_s2(scorer, truth_csv, df_tg, tg_ch, prom, cfg, ch69_id=ch69_id)
            ev["chosen_gamma"] = spec_hier["chosen_gamma"]
            pipe_evals[var_name][w_name] = ev

            base_ref_a = (
                float(s2_baseline[var_name][w_name]["official"]["A"])
                if s2_baseline is not None else float("nan")
            )
            da = ev["official"]["A"] - base_ref_a if np.isfinite(base_ref_a) else float("nan")
            print(
                f"[V4-3 GATE {variant}] {var_name}/{w_name} | A={ev['official']['A']:.4f} (dA_vs_S2={da:+.4f}) | "
                f"ME={ev['official']['ME']:.4f} | PB97={ev['official']['promise_pb97']:.6f}",
                flush=True,
            )
            del df_fit, df_tg, eval_grid, bcal, base_cal, gpd_params
            gc.collect()

    # Gate decision vs locked Stage V4-2 baseline
    decision_info: dict[str, Any] = {"decision": "EVALUATED_NO_BASELINE", "dA_by_eval": {}}
    if s2_baseline is not None:
        dA_map: dict[str, float] = {}
        sum_da = 0.0
        max_reg = -float("inf")
        adev_ok = True
        for var_name in ("seed2026", "two_seed"):
            for w_name in ("A_dev", "B_early_to_clean", "B_ec_to_main"):
                k = f"{var_name}/{w_name}"
                da = float(pipe_evals[var_name][w_name]["official"]["A"]) - float(s2_baseline[var_name][w_name]["official"]["A"])
                dA_map[k] = round(da, 4)
                sum_da += da
                max_reg = max(max_reg, da)
                if w_name == "A_dev" and da >= -0.05:
                    adev_ok = False
        keep = adev_ok and (sum_da < -0.1) and (max_reg <= 1.0)
        decision_info = {
            "decision": "KEEP" if keep else "ROLLBACK",
            "sum_dA_6win": round(sum_da, 4),
            "max_regress_dA": round(max_reg, 4),
            "dA_by_eval": dA_map,
        }

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - t0_all, 2),
        "variant": variant,
        "family": fam,
        "mode": spec["mode"],
        "single_model_diagnostics": single_diag,
        "locked_s2_pipeline_eval": pipe_evals,
        "gate_decision": decision_info,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V4-3 model & calibration upgrade ablation runner")
    ap.add_argument(
        "--variant",
        nargs="+",
        choices=(*VARIANT_SPECS.keys(), "all"),
        required=True,
    )
    ap.add_argument("--splits", nargs="+", default=["val_early", "val_clean", "val_main"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027])
    ap.add_argument("--config", default="configs/exp_v4_base.yaml")
    ap.add_argument("--oof-dir", default="artifacts/v4_oof")
    ap.add_argument("--cand-dir", default="artifacts/v4_base/s3_candidates")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    art_root = ROOT / "artifacts"
    oof_dir = ROOT / args.oof_dir
    cand_dir = ROOT / args.cand_dir
    scorer = ROOT / "tools/score.py"

    variants = list(VARIANT_SPECS.keys()) if "all" in args.variant else list(dict.fromkeys(args.variant))

    s2_path = art_root / "v4_base/v4_s2_ablation_summary.json"
    s2_baseline = None
    if s2_path.is_file():
        s2_data = json.loads(s2_path.read_text(encoding="utf-8"))
        s2_baseline = s2_data.get("v4_2d", {}).get("iso_density_ablation", {}).get("b4_slsqp_emp_e050")

    s3_path = art_root / "v4_base/v4_s3_ablation_summary.json"
    s3_summary = json.loads(s3_path.read_text(encoding="utf-8")) if s3_path.is_file() else {}

    for var in variants:
        entry: dict[str, Any] = s3_summary.get(var, {})
        if not args.eval_only:
            entry["training"] = _train_variant_candidates(var, cfg, list(args.splits), list(args.seeds), cand_dir)
        if set(args.splits) >= {"val_early", "val_clean", "val_main"}:
            entry["evaluation"] = evaluate_variant_against_locked_s2(
                var, cfg, oof_dir, cand_dir, art_root, scorer, s2_baseline=s2_baseline
            )
        s3_summary[var] = entry
        s3_path.parent.mkdir(parents=True, exist_ok=True)
        s3_path.write_text(json.dumps(s3_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {s3_path} ({var})", flush=True)


if __name__ == "__main__":
    main()
