"""Stage V5-3 local CPU (0 CU) OOF ensemble, calibration, and risk-reshaping ablation on artifacts/v5_oof/.

Evaluates strictly via `tools/score.py` subprocess:
  1. Family subset selection on new V5-2 OOFs (4-tree vs +aft vs +res_carrier_spec)
  2. Multi-window blend (V5-0a), V5-0b switches (dow/pre/bt/asym), V5-0c (1r/2r anchored), and V4-2d chaining
  3. Dual-seed vs seed2026 comparison + 09-17..09-20 stress slice + causal guardrails (B_ec_to_main, B_early_to_clean)
  4. Writes artifacts/v5_dev/v5_s3_summary.json and appends deduped rows to artifacts/experiments_log.csv.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_s0_ablation import (  # noqa: E402
    META_COLS,
    _append_log_rows_dedup,
    _filter_frames,
    _load_oof_split,
    _pinball,
    _score_and_diag,
)
from src.calibrate import apply_calibrator, compute_carrier_targets_v9, fit_calibrator  # noqa: E402
from src.sync_checkpoint import load_config, probe_hardware  # noqa: E402
from src.v4_blend import (  # noqa: E402
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
    fit_multi_window_carrier_blend_weights,
)
from src.v4_decision import (  # noqa: E402
    apply_iso_density_bucket_calibrator,
    compute_5fam_divergence,
    fit_iso_density_bucket_calibrator,
)
from src.v4_tail_dist import fit_carrier_gpd_params  # noqa: E402
from src.v5_decision import (  # noqa: E402
    apply_v5_calibrator,
    fit_v5_calibrator,
)
from src.v5_risk_reshape import (  # noqa: E402
    OPTIONAL_V5_RISK_COLS,
    apply_dual_boundary_risk_reshaper,
    fit_dual_boundary_risk_reshaper,
)


def _find_latest_matching_parquet(cache_dir: Path, pattern: str) -> Path | None:
    if not cache_dir.is_dir():
        return None
    cands = sorted(cache_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def _attach_optional_v5_risk_meta(
    art_root: Path,
    split: str,
    meta: pl.DataFrame,
    v5_dev_dir: Path,
) -> pl.DataFrame:
    """Attach strictly causal V5 spatial & stage-aux risk columns if cached locally."""
    out = meta
    opt_set = set(OPTIONAL_V5_RISK_COLS)
    sources = [
        (
            _find_latest_matching_parquet(art_root / "spatial_oof_v5", f"*{split}*_target.parquet")
            or _find_latest_matching_parquet(art_root / "spatial_oof_v5", f"*{split}*_tg.parquet")
        ),
        _find_latest_matching_parquet(v5_dev_dir / "stage_aux_v5", f"aux_{split}_*_target.parquet"),
    ]
    for src in sources:
        if src is None or not src.is_file():
            continue
        schema_cols = set(pl.scan_parquet(src).collect_schema().names())
        take = [c for c in OPTIONAL_V5_RISK_COLS if (c in schema_cols) and (c in opt_set) and (c not in out.columns)]
        if not take:
            continue
        df_ext = pl.read_parquet(src, columns=["pkg_no", *take])
        out = out.join(df_ext, on="pkg_no", how="left", maintain_order="left")
    return out


def _load_v5_split(
    oof_dir: Path,
    split: str,
    families: list[str],
    tr_meta: pl.DataFrame,
    suffix: str = "",
    art_root: Path | None = None,
    v5_dev_dir: Path | None = None,
    family_source_map: dict[str, tuple[Path, str]] | None = None,
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    frames: dict[str, pl.DataFrame] = {}
    for fam in families:
        src_dir, orig_fam = (
            family_source_map[fam] if (family_source_map and fam in family_source_map) else (oof_dir, fam)
        )
        p = src_dir / f"opt_{orig_fam}_oof_{split}{suffix}.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Missing V5 OOF parquet: {p}")
        frames[fam] = pl.read_parquet(p)
    base_keys = frames[families[0]].select("pkg_no")
    meta = base_keys.join(tr_meta, on="pkg_no", how="left", maintain_order="left")
    if "lgs_company_nm" not in meta.columns and "lgs_company_nm_str" in meta.columns:
        meta = meta.with_columns(pl.col("lgs_company_nm_str").cast(pl.String).alias("lgs_company_nm"))
    if art_root is not None and v5_dev_dir is not None:
        meta = _attach_optional_v5_risk_meta(art_root, split, meta, v5_dev_dir)
    return frames, meta


def _subset(frames: dict[str, pl.DataFrame], fams: list[str]) -> dict[str, pl.DataFrame]:
    return {f: frames[f] for f in fams if f in frames}


def _run_core_stack(
    *,
    tag_prefix: str,
    fc_win: dict[str, pl.DataFrame],
    fe_win: dict[str, pl.DataFrame],
    fm_win: dict[str, pl.DataFrame],
    mc: pl.DataFrame,
    me: pl.DataFrame,
    mm: pl.DataFrame,
    use_mw: bool,
    cal_flags: dict[str, bool],
    n_rounds: int,
    metric_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    v5_risk_cfg: dict[str, Any],
    truth_m_csv: Path,
    scorer: Path,
    tmp_dir: Path,
    max_hours: float,
    stress_slice: bool = True,
) -> dict[str, Any]:
    lgs_c = mc["lgs_company_nm"].to_numpy()
    lgs_m = mm["lgs_company_nm"].to_numpy()
    c_counts_c = {str(g): int((lgs_c == g).sum()) for g in np.unique(lgs_c)}
    c_counts_m = {str(g): int((lgs_m == g).sum()) for g in np.unique(lgs_m)}
    targets_cm = compute_carrier_targets_v9(c_counts_c, c_counts_m, metric_cfg, cal_cfg)

    if use_mw:
        blend = fit_multi_window_carrier_blend_weights(
            [fe_win, fc_win],
            [me["pay_time"], mc["pay_time"]],
            window_weights=(0.35, 0.65),
            gammas=(0.05, 0.2, 0.5, 1.5, 5.0),
            min_carrier_samples=500,
        )
    else:
        blend = fit_carrier_shrinkage_blend_weights(
            fc_win, None, mc["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500
        )

    dfc = apply_carrier_blend_weights(fc_win, blend)
    dfm = apply_carrier_blend_weights(fm_win, blend)
    dfe = apply_carrier_blend_weights(fe_win, blend)

    if any(cal_flags.values()):
        cal = fit_v5_calibrator(dfc, mc, mm, metric_cfg, cal_cfg, v5_dec_cfg=cal_flags)
        t0_c = apply_v5_calibrator(dfc, mc, cal)
        t0_m = apply_v5_calibrator(dfm, mm, cal)
        t0_e = apply_v5_calibrator(dfe, me, cal)
    else:
        cal = fit_calibrator(dfc, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
        t0_c = apply_calibrator(dfc, cal)
        t0_m = apply_calibrator(dfm, cal)
        t0_e = apply_calibrator(dfe, cal)

    t_c_cur, t_m_cur = t0_c, t0_m
    if n_rounds > 0:
        resh, t_c_cur = fit_dual_boundary_risk_reshaper(
            df_fit=dfc,
            frames_fit=fc_win,
            meta_fit=mc,
            t0_fit=t0_c,
            targets=targets_cm,
            v5_risk_cfg={**v5_risk_cfg, "n_rounds": n_rounds},
            aux_hist={"df": dfe, "frames": fe_win, "meta": me, "t0": t0_e},
        )
        t_m_cur = apply_dual_boundary_risk_reshaper(dfm, fm_win, mm, t0_m, resh)

    std_c = compute_5fam_divergence(fc_win)
    std_m = compute_5fam_divergence(fm_win)
    ch_c = mc["shpp_chnl"].to_numpy()
    ch_m = mm["shpp_chnl"].to_numpy()
    gpd_c = fit_carrier_gpd_params(dfc, xi_min=0.0, xi_max=0.45)
    bcal = fit_iso_density_bucket_calibrator(
        dfc, t_c_cur, std_c, ch_c, gpd_c, targets_cm,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
        penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=dfm, t0_target=t_m_cur, std_5fam_target=std_m, target_ch=ch_m,
    )
    tm_final = apply_iso_density_bucket_calibrator(dfm, t_m_cur, std_m, ch_m, bcal)
    return _score_and_diag(
        tag_prefix, "val_main", dfm, mm, tm_final, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=stress_slice
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V5-3 OOF ensemble, calibration, and risk-reshaping ablation")
    ap.add_argument("--config", default="configs/exp_v5_base.yaml")
    ap.add_argument("--oof-dir", default="artifacts/v5_oof")
    ap.add_argument("--dev-dir", default="artifacts/v5_dev")
    ap.add_argument("--crossgen", action="store_true", help="Run cross-gen V4+V5 ensemble ablation (Stage V5-3b)")
    args = ap.parse_args()
    tag_base = "v5_s3b" if args.crossgen else "v5_s3"

    t0 = time.time()
    cfg = load_config(args.config)
    v5_cfg = cfg["v5_s0"]
    metric_cfg = cfg["metric"]
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_hours}

    art_root = ROOT / "artifacts"
    oof_dir = Path(args.oof_dir) if Path(args.oof_dir).is_absolute() else (ROOT / args.oof_dir)
    v4_oof_dir = art_root / "v4_oof"
    dev_dir = Path(args.dev_dir) if Path(args.dev_dir).is_absolute() else (ROOT / args.dev_dir)
    tmp_dir = dev_dir / "tmp_preds_s3"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    scorer = ROOT / "tools/score.py"

    truth_c_csv = v4_oof_dir / "val_clean_truth.csv"
    truth_m_csv = v4_oof_dir / "val_main_truth.csv"
    if not truth_m_csv.is_file():
        truth_c_csv = art_root / "val_clean_truth.csv"
        truth_m_csv = art_root / "val_main_truth.csv"
    if not truth_c_csv.is_file():
        truth_c_csv = art_root / "val_clean_truth.csv"

    tr_meta = pl.read_parquet(art_root / "train_core.parquet", columns=META_COLS)
    if args.crossgen:
        family_source_map: dict[str, tuple[Path, str]] | None = {
            "v4_xgb": (v4_oof_dir, "xgb"),
            "v4_xgb_log": (v4_oof_dir, "xgb_log"),
            "v4_cat": (v4_oof_dir, "cat"),
            "v4_xgb_aft": (v4_oof_dir, "xgb_aft"),
            "v5_xgb_spec": (oof_dir, "xgb_spec"),
            "v5_xgb_log_spec": (oof_dir, "xgb_log_spec"),
            "v5_cat_gpu_full": (oof_dir, "cat_gpu_full"),
            "v5_lgb_spec": (oof_dir, "lgb_spec"),
            "v5_xgb_aft_carrier": (oof_dir, "xgb_aft_carrier"),
            "v5_res_carrier_spec": (oof_dir, "res_carrier_spec"),
        }
        avail_fams = [
            k for k, (src_d, orig_f) in family_source_map.items()
            if (src_d / f"opt_{orig_f}_oof_val_main.parquet").is_file()
        ]
    else:
        family_source_map = None
        all_fams = ["xgb_spec", "xgb_log_spec", "cat_gpu_full", "lgb_spec", "xgb_aft_carrier", "res_carrier_spec"]
        avail_fams = [f for f in all_fams if (oof_dir / f"opt_{f}_oof_val_main.parquet").is_file()]
    if len(avail_fams) < 2:
        raise FileNotFoundError(f"Insufficient OOF parquets in {oof_dir}: found {avail_fams}")

    fe, me = _load_v5_split(oof_dir, "val_early", avail_fams, tr_meta, suffix="", art_root=art_root, v5_dev_dir=dev_dir, family_source_map=family_source_map)
    fc, mc = _load_v5_split(oof_dir, "val_clean", avail_fams, tr_meta, suffix="", art_root=art_root, v5_dev_dir=dev_dir, family_source_map=family_source_map)
    fm, mm = _load_v5_split(oof_dir, "val_main", avail_fams, tr_meta, suffix="", art_root=art_root, v5_dev_dir=dev_dir, family_source_map=family_source_map)
    opt_risk_loaded = [c for c in OPTIONAL_V5_RISK_COLS if c in mc.columns and c in mm.columns]
    print(f"[{tag_base.upper()} RISK META] attached optional V5 risk cols ({len(opt_risk_loaded)}): {opt_risk_loaded}", flush=True)

    lgs_c = fc[avail_fams[0]]["lgs_company_nm"].to_numpy()
    lgs_m = fm[avail_fams[0]]["lgs_company_nm"].to_numpy()
    c_counts_c = {str(g): int((lgs_c == g).sum()) for g in np.unique(lgs_c)}
    c_counts_m = {str(g): int((lgs_m == g).sum()) for g in np.unique(lgs_m)}
    ym = fm[avail_fams[0]]["y_total_hours"].to_numpy().astype(np.float64)
    targets_v9_cm = compute_carrier_targets_v9(c_counts_c, c_counts_m, metric_cfg, cal_cfg)

    hw = probe_hardware()
    hw_tag = f"CPU-{hw['cpu_count']}c-{hw['ram_total_gb']}G"
    ts_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    all_results: list[dict[str, Any]] = []

    # 1. Family Subset Selection (V4-2a blend + v10_emp)
    print(f"\n=== 1. {tag_base.upper()} FAMILY SUBSET SELECTION (A_dev) ===", flush=True)
    if args.crossgen:
        cg7 = [f for f in ("v4_xgb", "v4_xgb_log", "v4_cat", "v5_xgb_spec", "v5_xgb_log_spec", "v5_cat_gpu_full", "v5_lgb_spec") if f in avail_fams]
        cg8 = cg7 + (["v5_res_carrier_spec"] if "v5_res_carrier_spec" in avail_fams else [])
        subsets: list[tuple[str, list[str]]] = [("v5_s3b_cg_7nores", cg7)]
        if len(cg8) > len(cg7):
            subsets.append(("v5_s3b_cg_8tree", cg8))
        if "v4_xgb_aft" in avail_fams:
            subsets.append(("v5_s3b_cg_9_v4aft", cg8 + ["v4_xgb_aft"]))
        if "v5_xgb_aft_carrier" in avail_fams:
            subsets.append(("v5_s3b_cg_9_v5aft", cg8 + ["v5_xgb_aft_carrier"]))
        best_fams = cg8
    else:
        tree4 = [f for f in ("xgb_spec", "xgb_log_spec", "cat_gpu_full", "lgb_spec") if f in avail_fams]
        subsets = [("v5_s3_tree4", tree4)]
        if "xgb_aft_carrier" in avail_fams:
            subsets.append(("v5_s3_tree4_aft", tree4 + ["xgb_aft_carrier"]))
        if "res_carrier_spec" in avail_fams:
            subsets.append(("v5_s3_tree4_res", tree4 + ["res_carrier_spec"]))
        if "xgb_aft_carrier" in avail_fams and "res_carrier_spec" in avail_fams:
            subsets.append(("v5_s3_all6", tree4 + ["xgb_aft_carrier", "res_carrier_spec"]))
        best_fams = tree4
    best_subset_name = ""
    best_subset_score = float("inf")
    best_subset_pb97 = float("inf")
    best_subset_data: dict[str, Any] = {}

    for sname, fams in subsets:
        fc_s, fm_s = _subset(fc, fams), _subset(fm, fams)
        b_s = fit_carrier_shrinkage_blend_weights(fc_s, None, mc["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500)
        dfc_s = apply_carrier_blend_weights(fc_s, b_s)
        dfm_s = apply_carrier_blend_weights(fm_s, b_s)
        cal_s = fit_calibrator(dfc_s, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
        tm_s = apply_calibrator(dfm_s, cal_s)
        r = _score_and_diag(f"{sname}_v10", "val_main", dfm_s, mm, tm_s, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
        r["raw_pb97"] = round(_pinball(ym, dfm_s["pred_q97"].to_numpy(), 0.97), 6)
        r["families"] = fams
        r["decision"] = "ablation"
        all_results.append(r)
        print(f"  [{sname:18s}] raw_PB97={r['raw_pb97']:.5f} | A={r['official']['A']:.4f} ME={r['official']['ME']:.4f} PB97={r['pb97']:.5f}", flush=True)
        cur_score = float(r["official"]["A"]) if args.crossgen else float(r["raw_pb97"])
        if cur_score < best_subset_score:
            best_subset_score = cur_score
            best_subset_pb97 = r["raw_pb97"]
            best_fams = fams
            best_subset_name = sname
            best_subset_data = {
                "blend": b_s, "dfc": dfc_s, "dfm": dfm_s, "cal": cal_s,
                "t0_c": apply_calibrator(dfc_s, cal_s), "t0_m": tm_s,
                "t0_e": apply_calibrator(apply_carrier_blend_weights(_subset(fe, fams), b_s), cal_s),
                "dfe": apply_carrier_blend_weights(_subset(fe, fams), b_s),
                "res_v10": r,
            }

    print(f"  -> Selected subset: {best_subset_name} ({best_fams}, raw_PB97={best_subset_pb97:.5f}, v10_A={best_subset_data['res_v10']['official']['A']:.4f})", flush=True)

    # 2. Multi-Window Blend (V5-0a) vs Single-Window
    fc_win, fe_win, fm_win = _subset(fc, best_fams), _subset(fe, best_fams), _subset(fm, best_fams)
    b_mw = fit_multi_window_carrier_blend_weights(
        [fe_win, fc_win], [me["pay_time"], mc["pay_time"]], window_weights=(0.35, 0.65),
        gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500,
    )
    dfc_mw = apply_carrier_blend_weights(fc_win, b_mw)
    dfm_mw = apply_carrier_blend_weights(fm_win, b_mw)
    cal_mw = fit_calibrator(dfc_mw, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
    tm_mw = apply_calibrator(dfm_mw, cal_mw)
    r_mw = _score_and_diag(f"{tag_base}_mw035_065_v10", "val_main", dfm_mw, mm, tm_mw, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
    r_mw["raw_pb97"] = round(_pinball(ym, dfm_mw["pred_q97"].to_numpy(), 0.97), 6)
    r_mw["decision"] = "ablation"
    all_results.append(r_mw)
    print(f"  [mw_035_065_v10    ] raw_PB97={r_mw['raw_pb97']:.5f} | A={r_mw['official']['A']:.4f} (vs single {best_subset_data['res_v10']['official']['A']:.4f})", flush=True)

    use_mw = (r_mw["raw_pb97"] < best_subset_pb97) and (r_mw["official"]["A"] <= best_subset_data["res_v10"]["official"]["A"] + 0.3)
    dfc = dfc_mw if use_mw else best_subset_data["dfc"]
    dfm = dfm_mw if use_mw else best_subset_data["dfm"]
    dfe = apply_carrier_blend_weights(fe_win, b_mw if use_mw else best_subset_data["blend"])
    cal_cur = cal_mw if use_mw else best_subset_data["cal"]
    t0_c = apply_calibrator(dfc, cal_cur)
    t0_m = apply_calibrator(dfm, cal_cur)
    t0_e = apply_calibrator(dfe, cal_cur)

    # 2b. Univariate V5-0b Toggles on NEW V5-2 OOFs
    print("\n=== 2b. STAGE V5-3 UNIVARIATE V5-0b ABLATION ON V5 OOF ===", flush=True)
    base_v10_ref = r_mw if use_mw else best_subset_data["res_v10"]
    best_cal_name = "v10_emp"
    best_cal_A = float(base_v10_ref["official"]["A"])
    best_cal_flags = {
        "use_dow_reweight": False,
        "use_pre_issue_term": False,
        "use_bt_split": False,
        "use_asymmetric_tiers": False,
    }
    v50b_variants = [
        (f"{tag_base}_v50b_dow", {"use_dow_reweight": True, "use_pre_issue_term": False, "use_bt_split": False, "use_asymmetric_tiers": False}),
        (f"{tag_base}_v50b_pre", {"use_dow_reweight": False, "use_pre_issue_term": True, "use_bt_split": False, "use_asymmetric_tiers": False}),
        (f"{tag_base}_v50b_bt", {"use_dow_reweight": False, "use_pre_issue_term": False, "use_bt_split": True, "use_asymmetric_tiers": False}),
        (f"{tag_base}_v50b_asym", {"use_dow_reweight": False, "use_pre_issue_term": False, "use_bt_split": False, "use_asymmetric_tiers": True}),
    ]
    for vname, vflags in v50b_variants:
        cal_v = fit_v5_calibrator(dfc, mc, mm, metric_cfg, cal_cfg, v5_dec_cfg=vflags)
        tm_v = apply_v5_calibrator(dfm, mm, cal_v)
        rv = _score_and_diag(vname, "val_main", dfm, mm, tm_v, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours)
        rv["decision"] = "ablation"
        all_results.append(rv)
        print(f"  [{vname:18s}] A={rv['official']['A']:.4f} (vs v10_emp {base_v10_ref['official']['A']:.4f}) ontime={rv['official']['pen_ontime']:.4f} sev={rv['official']['pen_severe']:.4f}", flush=True)
        if (rv["official"]["pen_ontime"] == 0.0) and (rv["official"]["pen_severe"] == 0.0) and (rv["official"]["A"] < best_cal_A - 0.05):
            best_cal_A = float(rv["official"]["A"])
            best_cal_name = vname
            best_cal_flags = dict(vflags)
            cal_cur = cal_v
            t0_c = apply_v5_calibrator(dfc, mc, cal_v)
            t0_m = tm_v
            t0_e = apply_v5_calibrator(dfe, me, cal_v)
    print(f"  -> Selected base calibrator for Stage V5-3 stacking: {best_cal_name} (flags={best_cal_flags})", flush=True)

    # 3. V5-0c (1r / 2r anchored) + V4-2d Pipeline
    print("\n=== 3. STAGE V5-3 RISK RESHAPE (V5-0c) AND V4-2d STACK ===", flush=True)
    std_c = compute_5fam_divergence(fc_win)
    std_m = compute_5fam_divergence(fm_win)
    ch_c = mc["shpp_chnl"].to_numpy()
    ch_m = mm["shpp_chnl"].to_numpy()
    gpd_c = fit_carrier_gpd_params(dfc, xi_min=0.0, xi_max=0.45)

    # 3a) V4-2d baseline on new V5 OOF
    bcal_base = fit_iso_density_bucket_calibrator(
        dfc, t0_c, std_c, ch_c, gpd_c, targets_v9_cm,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
        penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=dfm, t0_target=t0_m, std_5fam_target=std_m, target_ch=ch_m,
    )
    tm_2d_only = apply_iso_density_bucket_calibrator(dfm, t0_m, std_m, ch_m, bcal_base)
    r_2d_only = _score_and_diag(f"{tag_base}_v4_2d_only", "val_main", dfm, mm, tm_2d_only, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
    r_2d_only["decision"] = "ablation"
    all_results.append(r_2d_only)
    print(f"  [{tag_base}_v4_2d_only ] A={r_2d_only['official']['A']:.4f} ME={r_2d_only['official']['ME']:.4f} sev={r_2d_only['official']['pen_severe']:.4f} PB97={r_2d_only['pb97']:.5f}", flush=True)

    # 3b) Test V5-0c (1r & 2r anchored) + chaining with V4-2d
    best_stack_name = f"{tag_base}_v4_2d_only"
    best_stack_A = r_2d_only["official"]["A"]
    best_stack_res = r_2d_only
    best_nr = 0
    for n_r in (1, 2):
        resh_n, tc_rn = fit_dual_boundary_risk_reshaper(
            df_fit=dfc, frames_fit=fc_win, meta_fit=mc, t0_fit=t0_c, targets=targets_v9_cm,
            v5_risk_cfg={**v5_cfg["risk_reshape"], "n_rounds": n_r},
            aux_hist={"df": dfe, "frames": fe_win, "meta": me, "t0": t0_e},
        )
        tm_rn = apply_dual_boundary_risk_reshaper(dfm, fm_win, mm, t0_m, resh_n)
        r_rn = _score_and_diag(f"{tag_base}_risk{n_r}r", "val_main", dfm, mm, tm_rn, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
        r_rn["decision"] = "ablation"
        all_results.append(r_rn)

        bcal_rn = fit_iso_density_bucket_calibrator(
            dfc, tc_rn, std_c, ch_c, gpd_c, targets_v9_cm,
            n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
            penalty_weight=500.0, min_carrier_samples=10000,
            df_target_cov=dfm, t0_target=tm_rn, std_5fam_target=std_m, target_ch=ch_m,
        )
        tm_rn_2d = apply_iso_density_bucket_calibrator(dfm, tm_rn, std_m, ch_m, bcal_rn)
        r_rn_2d = _score_and_diag(f"{tag_base}_risk{n_r}r_v4_2d", "val_main", dfm, mm, tm_rn_2d, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
        r_rn_2d["decision"] = "ablation"
        all_results.append(r_rn_2d)
        print(f"  [risk{n_r}r            ] A={r_rn['official']['A']:.4f} | +V4-2d A={r_rn_2d['official']['A']:.4f} ME={r_rn_2d['official']['ME']:.4f} sev={r_rn_2d['official']['pen_severe']:.4f} PB97={r_rn_2d['pb97']:.5f}", flush=True)
        if r_rn_2d["official"]["A"] < best_stack_A:
            best_stack_A = r_rn_2d["official"]["A"]
            best_stack_name = f"{tag_base}_risk{n_r}r_v4_2d"
            best_stack_res = r_rn_2d
            best_nr = n_r

    # Mark winner keep
    for r in all_results:
        if r["name"] == best_stack_name:
            r["decision"] = "keep"

    # 4. Seed Mode Comparison: two_seed vs seed2026 on winning stack
    print("\n=== 4. STAGE V5-3 SEED MODE COMPARISON (two_seed vs seed2026) ===", flush=True)
    seed_mode = "two_seed"
    has_s2026 = all(
        (
            (family_source_map[f][0] / f"opt_{family_source_map[f][1]}_oof_val_main_seed2026.parquet")
            if (family_source_map and f in family_source_map)
            else (oof_dir / f"opt_{f}_oof_val_main_seed2026.parquet")
        ).is_file()
        for f in best_fams
    )
    if has_s2026:
        fe_s0, me_s0 = _load_v5_split(oof_dir, "val_early", best_fams, tr_meta, suffix="_seed2026", art_root=art_root, v5_dev_dir=dev_dir, family_source_map=family_source_map)
        fc_s0, mc_s0 = _load_v5_split(oof_dir, "val_clean", best_fams, tr_meta, suffix="_seed2026", art_root=art_root, v5_dev_dir=dev_dir, family_source_map=family_source_map)
        fm_s0, mm_s0 = _load_v5_split(oof_dir, "val_main", best_fams, tr_meta, suffix="_seed2026", art_root=art_root, v5_dev_dir=dev_dir, family_source_map=family_source_map)
        r_s2026 = _run_core_stack(
            tag_prefix=f"{best_stack_name}_seed2026",
            fc_win=fc_s0, fe_win=fe_s0, fm_win=fm_s0,
            mc=mc_s0, me=me_s0, mm=mm_s0,
            use_mw=use_mw, cal_flags=best_cal_flags, n_rounds=best_nr,
            metric_cfg=metric_cfg, cal_cfg=cal_cfg, v5_risk_cfg=v5_cfg["risk_reshape"],
            truth_m_csv=truth_m_csv, scorer=scorer, tmp_dir=tmp_dir, max_hours=max_hours, stress_slice=True,
        )
        r_s2026["decision"] = "ablation"
        all_results.append(r_s2026)
        print(
            f"  [two_seed] A={best_stack_A:.4f} vs [seed2026] A={r_s2026['official']['A']:.4f} "
            f"(sev={r_s2026['official']['pen_severe']:.4f}, PB97={r_s2026['pb97']:.5f})",
            flush=True,
        )
        if r_s2026["official"]["pen_ontime"] == 0.0 and r_s2026["official"]["A"] < best_stack_A - 0.05:
            seed_mode = "seed2026"
            r_s2026["decision"] = "keep"
            fe_win, fc_win, fm_win = fe_s0, fc_s0, fm_s0
            me, mc, mm = me_s0, mc_s0, mm_s0
            std_c, std_m = compute_5fam_divergence(fc_win), compute_5fam_divergence(fm_win)
            ch_c, ch_m = mc["shpp_chnl"].to_numpy(), mm["shpp_chnl"].to_numpy()
            best_stack_name = r_s2026["name"]
            best_stack_A = float(r_s2026["official"]["A"])
            best_stack_res = r_s2026
            final_pb97_best = r_s2026["pb97"]
    else:
        print("  [SKIP] _seed2026 OOFs not present; keeping two_seed.", flush=True)

    # 5. Causal Guardrails on winning V5-3 stack (B_ec_to_main <09-12 & B_early_to_clean <09-03)
    print("\n=== 5. CAUSAL REPLAY GUARDRAILS FOR V5-3 WINNER ===", flush=True)
    cutoff_0912 = np.datetime64("2026-09-12T00:00:00")
    m_e_vis = me["sign_time"].to_numpy() < cutoff_0912
    m_c_vis = mc["sign_time"].to_numpy() < cutoff_0912
    fe_vis, me_vis = _filter_frames(fe_win, m_e_vis), me.filter(pl.Series(m_e_vis))
    fc_vis, mc_vis = _filter_frames(fc_win, m_c_vis), mc.filter(pl.Series(m_c_vis))
    fec_vis = {f: pl.concat([fe_vis[f], fc_vis[f]]) for f in best_fams}
    mec_vis = pl.concat([me_vis, mc_vis], how="diagonal_relaxed")
    lgs_ec_vis = fec_vis[best_fams[0]]["lgs_company_nm"].to_numpy()
    c_counts_ec_vis = {str(g): int((lgs_ec_vis == g).sum()) for g in np.unique(lgs_ec_vis)}
    targets_ec_m = compute_carrier_targets_v9(c_counts_ec_vis, c_counts_m, metric_cfg, cal_cfg)

    b_ec = fit_carrier_shrinkage_blend_weights(fec_vis, None, mec_vis["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500)
    df_ec = apply_carrier_blend_weights(fec_vis, b_ec)
    df_m_ec = apply_carrier_blend_weights(fm_win, b_ec)
    if any(best_cal_flags.values()):
        cal_ec = fit_v5_calibrator(df_ec, mec_vis, mm, metric_cfg, cal_cfg, v5_dec_cfg=best_cal_flags)
        t0_ec = apply_v5_calibrator(df_ec, mec_vis, cal_ec)
        t0_m_ec = apply_v5_calibrator(df_m_ec, mm, cal_ec)
    else:
        cal_ec = fit_calibrator(df_ec, c_counts_m, metric_cfg, cal_cfg, method="v10_emp")
        t0_ec = apply_calibrator(df_ec, cal_ec)
        t0_m_ec = apply_calibrator(df_m_ec, cal_ec)
    if best_nr > 0:
        resh_ec, t0_ec = fit_dual_boundary_risk_reshaper(
            df_fit=df_ec, frames_fit=fec_vis, meta_fit=mec_vis, t0_fit=t0_ec,
            targets=targets_ec_m, v5_risk_cfg={**v5_cfg["risk_reshape"], "n_rounds": best_nr},
        )
        t0_m_ec = apply_dual_boundary_risk_reshaper(df_m_ec, fm_win, mm, t0_m_ec, resh_ec)
    bcal_ec = fit_iso_density_bucket_calibrator(
        df_ec, t0_ec, compute_5fam_divergence(fec_vis), mec_vis["shpp_chnl"].to_numpy(),
        fit_carrier_gpd_params(df_ec, xi_min=0.0, xi_max=0.45), targets_ec_m,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05, penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=df_m_ec, t0_target=t0_m_ec, std_5fam_target=std_m, target_ch=ch_m,
    )
    tm_ec_final = apply_iso_density_bucket_calibrator(df_m_ec, t0_m_ec, std_m, ch_m, bcal_ec)
    r_ec = _score_and_diag(f"{tag_base}_win_B_ec_to_main", "val_main", df_m_ec, mm, tm_ec_final, truth_m_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=True)
    r_ec["decision"] = "keep"
    all_results.append(r_ec)
    print(f"  [B_ec_to_main] A={r_ec['official']['A']:.4f} ME={r_ec['official']['ME']:.4f} sev={r_ec['official']['pen_severe']:.4f}", flush=True)

    # Guardrail B_early_to_clean (<09-03) -> val_clean
    r_e2c = None
    if truth_c_csv.is_file():
        cutoff_0903 = np.datetime64("2026-09-03T00:00:00")
        m_e03 = me["sign_time"].to_numpy() < cutoff_0903
        fe03, me03 = _filter_frames(fe_win, m_e03), me.filter(pl.Series(m_e03))
        lgs_e03 = fe03[best_fams[0]]["lgs_company_nm"].to_numpy()
        c_counts_e03 = {str(g): int((lgs_e03 == g).sum()) for g in np.unique(lgs_e03)}
        targets_e2c = compute_carrier_targets_v9(c_counts_e03, c_counts_c, metric_cfg, cal_cfg)
        b_e2c = fit_carrier_shrinkage_blend_weights(fe03, None, me03["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500)
        df_e03 = apply_carrier_blend_weights(fe03, b_e2c)
        df_c_e03 = apply_carrier_blend_weights(fc_win, b_e2c)
        if any(best_cal_flags.values()):
            cal_e2c = fit_v5_calibrator(df_e03, me03, mc, metric_cfg, cal_cfg, v5_dec_cfg=best_cal_flags)
            t0_e03 = apply_v5_calibrator(df_e03, me03, cal_e2c)
            t0_c_e03 = apply_v5_calibrator(df_c_e03, mc, cal_e2c)
        else:
            cal_e2c = fit_calibrator(df_e03, c_counts_c, metric_cfg, cal_cfg, method="v10_emp")
            t0_e03 = apply_calibrator(df_e03, cal_e2c)
            t0_c_e03 = apply_calibrator(df_c_e03, cal_e2c)
        if best_nr > 0:
            resh_e2c, t0_e03 = fit_dual_boundary_risk_reshaper(
                df_fit=df_e03, frames_fit=fe03, meta_fit=me03, t0_fit=t0_e03,
                targets=targets_e2c, v5_risk_cfg={**v5_cfg["risk_reshape"], "n_rounds": best_nr},
            )
            t0_c_e03 = apply_dual_boundary_risk_reshaper(df_c_e03, fc_win, mc, t0_c_e03, resh_e2c)
        bcal_e2c = fit_iso_density_bucket_calibrator(
            df_e03, t0_e03, compute_5fam_divergence(fe03), me03["shpp_chnl"].to_numpy(),
            fit_carrier_gpd_params(df_e03, xi_min=0.0, xi_max=0.45), targets_e2c,
            n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05, penalty_weight=500.0, min_carrier_samples=10000,
            df_target_cov=df_c_e03, t0_target=t0_c_e03, std_5fam_target=std_c, target_ch=ch_c,
        )
        tc_e2c_final = apply_iso_density_bucket_calibrator(df_c_e03, t0_c_e03, std_c, ch_c, bcal_e2c)
        r_e2c = _score_and_diag(f"{tag_base}_win_B_early_to_clean", "val_clean", df_c_e03, mc, tc_e2c_final, truth_c_csv, scorer, metric_cfg, tmp_dir, max_hours, stress_slice=False)
        r_e2c["decision"] = "keep"
        all_results.append(r_e2c)
        print(f"  [B_early_to_clean] A={r_e2c['official']['A']:.4f} ME={r_e2c['official']['ME']:.4f} sev={r_e2c['official']['pen_severe']:.4f}", flush=True)

    # Gate checks
    raw_pb97_best = min(r["raw_pb97"] for r in all_results if "raw_pb97" in r)
    final_pb97_best = best_stack_res["pb97"]
    if args.crossgen:
        gate_pass = (raw_pb97_best < 4.95) and (final_pb97_best < 5.20) and (best_stack_A < 82.0) and (best_stack_res["official"]["pen_ontime"] == 0.0)
        gate_label = "STAGE_V5_3B_PASS" if gate_pass else "STAGE_V5_3B_REVIEW"
        summary_path = dev_dir / "v5_s3b_crossgen_summary.json"
        feat_set_label = "v4_v5_crossgen_s3b"
    else:
        gate_pass = (raw_pb97_best < 4.78) and (final_pb97_best < 4.95) and (best_stack_A < 78.5) and (best_stack_res["official"]["pen_ontime"] == 0.0)
        gate_label = "STAGE_V5_3_PASS" if gate_pass else "STAGE_V5_3_REVIEW"
        summary_path = dev_dir / "v5_s3_summary.json"
        feat_set_label = "v5_oof_s3"

    elapsed_tot = round(time.time() - t0, 2)
    summary = {
        "created_utc": ts_utc,
        "elapsed_sec": elapsed_tot,
        "hardware": hw_tag,
        "crossgen_mode": bool(args.crossgen),
        "selected_families": best_fams,
        "use_multi_window": use_mw,
        "base_calibrator_name": best_cal_name,
        "v5_0b_winner_flags": best_cal_flags,
        "best_risk_n_rounds": best_nr,
        "seed_mode": seed_mode,
        "optional_v5_risk_cols": opt_risk_loaded,
        "winner_name": best_stack_name,
        "winner_A": best_stack_A,
        "winner_pb97": final_pb97_best,
        "raw_pb97_best": raw_pb97_best,
        "guardrail_B_ec_to_main_A": r_ec["official"]["A"],
        "guardrail_B_early_to_clean_A": r_e2c["official"]["A"] if r_e2c is not None else None,
        "gate_status": gate_label,
        "results": all_results,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    log_csv = art_root / "experiments_log.csv"
    log_rows = []
    for r in all_results:
        off = r["official"]
        log_rows.append({
            "timestamp_utc": ts_utc,
            "version": r["name"],
            "split": r["split"],
            "hardware": hw_tag,
            "feature_set": feat_set_label,
            "elapsed_sec": elapsed_tot,
            "ME": off["ME"],
            "pen_ontime": off["pen_ontime"],
            "pen_severe": off["pen_severe"],
            "B": off["B"],
            "A": off["A"],
            "worst_carrier": r["worst_carrier"],
            "worst_r_g": r["worst_r_g"],
            "worst_s_g": r["worst_s_g"],
            "decision": r["decision"],
            "notes": f"pb97={r['pb97']:.6f};oracle_me={r['oracle_me']:.4f}",
        })
    added = _append_log_rows_dedup(log_csv, log_rows)
    print(f"\n[{summary['gate_status']}] winner={best_stack_name} A={best_stack_A:.4f} (raw_PB97={raw_pb97_best:.5f}, final_PB97={final_pb97_best:.5f}) | appended={added} rows", flush=True)


if __name__ == "__main__":
    main()
