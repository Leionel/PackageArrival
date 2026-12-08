"""V4-0 isolated seed attribution: frozen cross-window and causal replay scores.

Run after all family OOFs exist. An independently trained pre-early anchor is
required for the 08-25 replay; this program never fits on its target window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

from src.calibrate import apply_calibrator, fit_calibrator, serialize_promises
from src.evaluate_detail import append_experiment_log, call_official_score_py, compute_carrier_diagnostics
from src.sync_checkpoint import load_config, resolve_runtime_paths

FAMILIES = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
SPLITS = ("val_early", "val_clean", "val_main")
TAUS = {"pred_q50": .50, "pred_q75": .75, "pred_q85": .85, "pred_q90": .90,
        "pred_q93": .93, "pred_q95": .95, "pred_q965": .965, "pred_q97": .97,
        "pred_q98": .98, "pred_q988": .988, "pred_q994": .994}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_blend(art: Path, split: str, variant: str, truth_path: Path) -> tuple[tuple, dict]:
    suffix = "" if variant == "two_seed" else f"_seed{variant}"
    paths = {f: art / f"opt_{f}_oof_{split}{suffix}.parquet" for f in FAMILIES}
    frames = {f: pl.read_parquet(p).sort("pkg_no") for f, p in paths.items()}
    base = frames[FAMILIES[0]]
    keys = ["pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours"]
    if base["pkg_no"].n_unique() != base.height:
        raise ValueError(f"Duplicate pkg_no: {paths[FAMILIES[0]]}")
    for f, frame in frames.items():
        if not frame.select(keys).equals(base.select(keys)):
            raise ValueError(f"Family OOF misalignment: {split}, {variant}, {f}")
    truth = pl.read_csv(truth_path, schema_overrides={"pkg_no": pl.String}).sort("pkg_no")
    if truth.height != base.height or truth["pkg_no"].n_unique() != truth.height:
        raise ValueError(f"Truth cardinality or duplicate error: {truth_path}")
    # CSV roundtrip may differ at float32 precision; compare labels numerically.
    if not np.array_equal(truth["pkg_no"].to_numpy(), base["pkg_no"].to_numpy()) or not np.array_equal(
        truth["lgs_company_nm"].to_numpy(), base["lgs_company_nm"].to_numpy()
    ) or not np.allclose(truth["y_total_hours"].to_numpy(), base["y_total_hours"].to_numpy(), atol=.00015, rtol=0):
        raise ValueError(f"OOF versus truth mismatch: {split}")
    cols = [c for c in TAUS if all(c in frames[f].columns for f in FAMILIES)]
    if not all(c in cols for c in ("pred_q90", "pred_q97", "pred_q98")):
        raise ValueError(f"Missing required quantile heads: {split}")
    return (base, frames, cols), {str(p): digest(p) for p in paths.values()}


def fit_weights(data: tuple, eligible: np.ndarray) -> dict:
    base, frames, cols = data
    y = base["y_total_hours"].to_numpy().astype(float)[eligible]
    if len(y) < 1000:
        raise ValueError(f"Too few mature calibration labels: {len(y)}")
    weights = {}
    for col in ["pred_mean", *cols]:
        p = np.column_stack([frames[f][col].to_numpy().astype(float)[eligible] for f in FAMILIES])
        tau = TAUS.get(col)
        def objective(w):
            residual = y - p @ w
            return float(np.mean(residual ** 2)) if tau is None else float(np.maximum(tau * residual, (tau - 1) * residual).mean())
        x0 = np.full(len(FAMILIES), 1 / len(FAMILIES))
        result = minimize(objective, x0, method="SLSQP", bounds=[(0., 1.)] * len(FAMILIES),
                          constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        w = np.clip(result.x, 0, 1) if result.success and np.isfinite(result.x).all() else x0
        weights[col] = (w / w.sum()).tolist()
    return weights


def apply_weights(data: tuple, weights: dict) -> pl.DataFrame:
    base, frames, cols = data
    result = {c: np.column_stack([frames[f][c].to_numpy().astype(float) for f in FAMILIES]) @ np.asarray(weights[c])
              for c in ["pred_mean", *cols]}
    floor = base["pre_issue_hours"].to_numpy().astype(float) + 1.0
    result["pred_mean"] = np.maximum(result["pred_mean"], floor)
    previous = floor
    for col in cols:
        previous = np.maximum(result[col], previous)
        result[col] = previous
    if "pred_q90" in cols:
        i90 = cols.index("pred_q90")
        previous = result["pred_mean"] + .1
        for col in cols[i90:]:
            previous = np.maximum(result[col], previous)
            result[col] = previous
    return base.select(["pkg_no", "lgs_company_nm", "pre_issue_hours", "y_total_hours"]).with_columns(
        [pl.Series(col, values) for col, values in result.items()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp_v4_base.yaml")
    ap.add_argument("--mode", choices=("A_dev", "B_replay", "all"), default="A_dev")
    ap.add_argument("--anchor-dir", type=Path,
                    help="Independent pre-early OOF dir; filenames opt_<family>_oof_val_anchor*.parquet")
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    output = art / "v4_s0_scores"
    output.mkdir(parents=True, exist_ok=True)
    anchor_manifest = None
    if args.mode != "A_dev":
        if args.anchor_dir is None:
            raise ValueError("B_replay requires an independent pre-early --anchor-dir")
        anchor_manifest = json.loads((args.anchor_dir / "anchor_manifest.json").read_text(encoding="utf-8"))
        if anchor_manifest.get("target_split") != "val_anchor" or anchor_manifest.get("val_end") >= cfg["splits"]["val_early"]["cutoff"]:
            raise ValueError("Anchor must end strictly before 2026-08-25 cutoff")
        if anchor_manifest.get("cutoff") > anchor_manifest.get("val_start"):
            raise ValueError("Anchor model cutoff must not follow anchor target window")
        if digest(args.anchor_dir / "val_anchor_truth.csv") != anchor_manifest.get("truth_sha256"):
            raise ValueError("Anchor truth digest differs from manifest")
    core = pd.read_parquet(art / "train_core.parquet", columns=["pkg_no", "sign_time"])
    if core["pkg_no"].duplicated().any():
        raise ValueError("train_core contains duplicate pkg_no")
    signs = pd.Series(pd.to_datetime(core["sign_time"]).to_numpy(), index=core["pkg_no"])
    test_counts = dict(pl.read_parquet(art / "test_core.parquet", columns=["lgs_company_nm_str"])
                       .group_by("lgs_company_nm_str").len().iter_rows())
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    rows, provenance = [], {}
    for variant in ("2026", "2027", "two_seed"):
        datasets = {}
        splits_to_load = (*SPLITS, "val_anchor") if args.mode != "A_dev" else ("val_clean", "val_main")
        for split in splits_to_load:
            directory = args.anchor_dir if split == "val_anchor" else art
            truth = directory / f"{split}_truth.csv"
            datasets[split], hashes = load_blend(directory, split, variant, truth)
            provenance[f"{variant}/{split}"] = hashes
        experiments = [
            ("A_dev_fit", "val_clean", ("val_clean",)),
            ("A_dev", "val_main", ("val_clean",)),
            ("B_replay", "val_early", ("val_anchor",)),
            ("B_replay", "val_clean", ("val_anchor", "val_early")),
            ("B_replay", "val_main", ("val_anchor", "val_early", "val_clean")),
        ]
        for mode, target, source_splits in experiments:
            if args.mode != "all" and mode not in (args.mode, "A_dev_fit" if args.mode == "A_dev" else ""):
                continue
            started = time.monotonic()
            cutoff = cfg["splits"][target]["cutoff"]
            sources = []
            for sp in source_splits:
                source = datasets[sp]
                if mode == "B_replay":
                    ids = pd.Index(source[0]["pkg_no"].to_list())
                    if not ids.is_unique or not ids.isin(signs.index).all():
                        raise ValueError(f"Calibration OOF IDs missing or duplicated in train_core: {sp}")
                    mask = signs.loc[ids].to_numpy() < np.datetime64(cutoff)
                    source = (source[0].filter(pl.Series(mask)),
                              {f: source[1][f].filter(pl.Series(mask)) for f in FAMILIES}, source[2])
                sources.append(source)
            combined = (pl.concat([s[0] for s in sources]),
                        {f: pl.concat([s[1][f] for s in sources]) for f in FAMILIES}, sources[0][2])
            if combined[0]["pkg_no"].n_unique() != combined[0].height:
                raise ValueError("Calibration windows overlap")
            weights = fit_weights(combined, np.ones(combined[0].height, dtype=bool))
            fit = apply_weights(combined, weights)
            target_blend = apply_weights(datasets[target], weights)
            cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}
            # Replay cannot inspect future test population size; use only visible
            # calibration-label group counts as the size prior.
            prior_counts = (dict(fit.group_by("lgs_company_nm").len().iter_rows())
                            if mode == "B_replay" else test_counts)
            if mode == "B_replay" and len(prior_counts) != 8:
                raise ValueError(f"Replay lacks visible calibration labels for all 8 carriers: {prior_counts}")
            params = fit_calibrator(fit, prior_counts, cfg["metric"], cal_cfg, method="v10_emp",
                                    kappa=float(cal_cfg.get("carrier_shrinkage", .6)),
                                    mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", .007)))
            promise = serialize_promises(apply_calibrator(target_blend, params), max_hours)
            pred = output / f"pred_{mode}_{variant}_{target}.csv"
            pd.DataFrame({"pkg_no": target_blend["pkg_no"].to_list(), "pred_hours": promise}).to_csv(pred, index=False)
            metrics = call_official_score_py(paths["score_script"], art / f"{target}_truth.csv", pred)
            detail, summary = compute_carrier_diagnostics(art / f"{target}_truth.csv", pred, cfg["metric"])
            detail.to_csv(output / f"carrier_{mode}_{variant}_{target}.csv", index=False)
            y = target_blend["y_total_hours"].to_numpy().astype(float)
            residual = y - promise
            row = {"mode": mode, "variant": variant, "fit_windows": "+".join(source_splits),
                   "target": target, "cutoff": cutoff, "n_fit_visible": fit.height, "n_target": target_blend.height,
                   "carrier_count_prior": "visible_earlier_OOF" if mode == "B_replay" else "unlabeled_test_covariates",
                   **metrics, "promise_pb97": float(np.maximum(.97 * residual, -.03 * residual).mean()),
                   "worst_carrier": summary.get("worst_carrier"), "pred_sha256": digest(pred)}
            rows.append(row)
            append_experiment_log(art / "experiments_log.csv", {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "version": f"v4_s0_{mode}_{variant}", "split": target,
                "hardware": "CPU calibration; fixed family OOF", "feature_set": "V4 base five families",
                "elapsed_sec": time.monotonic() - started, **metrics,
                "worst_carrier": summary["worst_carrier"], "worst_r_g": summary["worst_r_g"],
                "worst_s_g": summary["worst_s_g"], "decision": "diagnostic",
                "notes": f"fit={'+'.join(source_splits)};n_visible={fit.height};pb97={row['promise_pb97']:.8f}",
            })
            print(json.dumps(row, ensure_ascii=False), flush=True)
    pd.DataFrame(rows).to_csv(output / f"seed_comparison_{args.mode}.csv", index=False)
    dev_table = output / "seed_comparison_A_dev.csv"
    replay_table = output / "seed_comparison_B_replay.csv"
    if dev_table.is_file() and replay_table.is_file():
        pd.concat([pd.read_csv(dev_table), pd.read_csv(replay_table)], ignore_index=True).to_csv(
            output / "seed_comparison_combined.csv", index=False)
    (output / f"provenance_{args.mode}.json").write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": provenance, "anchor_manifest": anchor_manifest, "scorer_sha256": digest(paths["score_script"])},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
