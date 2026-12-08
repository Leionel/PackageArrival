"""Colab L4 unattended Stage V5-1 + Stage V5-2 runner (Feature Pack V5, G9 Stage Aux, 6 V5-2 Families).

Runs inside /content/work_f4 via remote_bg.py:
  0. Hydrate NVMe raw_data & prior V4/V5 caches from Google Drive (Red Line 2).
  1. Stage V5-1: preprocess (post_raw_hash), stage_agg (4 new stages), features, spatial_oof_v5,
     v5_stage_aux, zero-leakage assertions, and single-family `xgb` ablation (auto-selecting G9).
  2. Stage V5-2: Layer 1 (xgb_spec, xgb_log_spec, cat_gpu_full, lgb_spec, xgb_aft_carrier,
     res_carrier_spec) on val_clean + val_main, optional hl=28d time-decay check, val_early backfill,
     Top-3 seed=2027 multi-seed, Drive backup, and v5_oof_bundle.tar.gz creation for local pull.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluate_detail import call_official_score_py  # noqa: E402
from src.features import run_features  # noqa: E402
from src.preprocess import run_preprocess  # noqa: E402
from src.schema_guard import run_schema_guard  # noqa: E402
from src.spatial_oof import build_or_load_spatial_oof  # noqa: E402
from src.split_and_ipcw import run_split_and_ipcw  # noqa: E402
from src.stage_agg import run_stage_agg  # noqa: E402
from src.sync_checkpoint import (  # noqa: E402
    _copy_if_needed,
    init_workspace,
    load_config,
    probe_hardware,
    push_checkpoints,
    resolve_runtime_paths,
)
from src.train_opt_suite import (  # noqa: E402
    QUANTILE_COL_NAMES_V3,
    load_opt_split_data,
    pinball_loss,
    resolve_recipe_from_cfg_or_overrides,
    train_seeded_heads,
    weighted_tail_excess,
    write_family_oof,
)
from src.v5_models import get_early_stop_mask, train_res_carrier_spec  # noqa: E402


def _eval_slice_pb97(df_tg: pl.DataFrame, preds_q97: np.ndarray, y: np.ndarray, cat_maps: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    sair = df_tg["start_airport_cd"].to_numpy()
    chnl = df_tg["shpp_chnl"].to_numpy()
    lgs = df_tg["lgs_company_nm_str"].to_numpy() if "lgs_company_nm_str" in df_tg.columns else None
    prvn = df_tg["shpp_prvn_nm"].to_numpy()

    id_sa9 = cat_maps.get("start_airport_cd", {}).get("SA_0009")
    if id_sa9 is not None:
        m_s9 = sair == int(id_sa9)
        if np.any(m_s9):
            out["SA_0009_pb97"] = round(pinball_loss(y[m_s9], preds_q97[m_s9], 0.97), 5)

    id_ch236 = cat_maps.get("shpp_chnl", {}).get("CH_0236")
    if id_ch236 is not None:
        m_c236 = chnl == int(id_ch236)
        if np.any(m_c236):
            out["CH_0236_pb97"] = round(pinball_loss(y[m_c236], preds_q97[m_c236], 0.97), 5)

    pv_ids = [int(v) for k in ("PV_0023", "PV_0088") if (v := cat_maps.get("shpp_prvn_nm", {}).get(k)) is not None]
    if lgs is not None and pv_ids:
        m_lsp7 = (lgs == "LSP_0007") & np.isin(prvn, pv_ids)
        if np.any(m_lsp7):
            out["LSP7_PV23_88_pb97"] = round(pinball_loss(y[m_lsp7], preds_q97[m_lsp7], 0.97), 5)
    return out


def _score_oof_metrics(
    split_name: str,
    bundle: dict[str, Any],
    preds: dict[str, np.ndarray],
    art_dir: Path,
    scorer: Path,
    tmp_dir: Path,
    tag: str,
) -> dict[str, Any]:
    y = bundle["y_tg_total"]
    lgs = bundle["lgs_tg"]
    pb90 = pinball_loss(y, preds["pred_q90"], 0.90)
    pb97 = pinball_loss(y, preds["pred_q97"], 0.97)
    pb98 = pinball_loss(y, preds["pred_q98"], 0.98)
    te98 = weighted_tail_excess(lgs, y, preds["pred_q98"], 0.980)

    tmp_csv = tmp_dir / f"{tag}_{split_name}.csv"
    pl.DataFrame({"pkg_no": bundle["pkg_tg"], "pred_hours": preds["pred_q90"]}).write_csv(tmp_csv)
    off = call_official_score_py(scorer, art_dir / f"{split_name}_truth.csv", tmp_csv)
    tmp_csv.unlink(missing_ok=True)
    return {
        "pb90": round(pb90, 5),
        "pb97": round(pb97, 5),
        "pb98": round(pb98, 5),
        "te980_q98": round(te98, 3),
        "raw_ME": round(float(off["ME"]), 4),
        "raw_A": round(float(off["A"]), 4),
    }


def _restore_v4_or_v5_caches(cfg: dict[str, Any]) -> None:
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    drive_root = paths["drive_mount_root"]
    v5_ckpt = paths["drive_checkpoint_dir"] / "artifacts"
    restore_roots = (
        v5_ckpt,
        drive_root / "v4" / "artifacts",
        drive_root / "shein_f4_checkpoints" / "v4" / "artifacts",
        drive_root / "shein_f4_checkpoints" / "artifacts",
    )

    # Restore V4/V5 core files if not yet on NVMe
    for src_root in restore_roots:
        try:
            if not src_root.exists():
                continue
        except OSError:
            continue
        for fname in (
            "train_core.parquet", "test_core.parquet", "category_maps.json",
            "data_profile.json", "post_no_map.parquet", "stage_events_clean.parquet",
            "stage_events_clean.json", "split_ipcw_val_early.parquet",
            "split_ipcw_val_clean.parquet", "split_ipcw_val_main.parquet",
            "split_ipcw_full.parquet", "val_early_truth.csv", "val_clean_truth.csv",
            "val_main_truth.csv",
        ):
            src = src_root / fname
            dst = art / fname
            try:
                src_ok = src.is_file()
            except OSError:
                src_ok = False
            if src_ok and not dst.is_file():
                _copy_if_needed(src, dst, f"{src_root.parent.name}/{fname}")

    # Restore any pre-built V5 OOF or spatial_oof_v5 or stage_aux_v5 or stage_snaps/features from v5 Drive backup
    for sub in ("stage_snaps", "features", "aft_cache", "v5_oof", "spatial_oof_v5", "v5_dev/stage_aux_v5", "v5_dev/val_tmp"):
        sdir = v5_ckpt / sub
        try:
            sdir_ok = sdir.exists()
        except OSError:
            sdir_ok = False
        if sdir_ok:
            ddir = art / sub
            ddir.mkdir(parents=True, exist_ok=True)
            for p in sdir.rglob("*"):
                if p.is_file():
                    _copy_if_needed(p, ddir / p.relative_to(sdir), f"v5/{sub}/{p.name}")
    for jf in ("hist_stage_stats_manifest.json", "v5_dev/v5_s1_summary.json", "v5_dev/v5_s1_partial.json"):
        sp_j = v5_ckpt / jf
        dp_j = art / jf
        try:
            sp_ok = sp_j.is_file()
        except OSError:
            sp_ok = False
        if sp_ok and not dp_j.is_file():
            dp_j.parent.mkdir(parents=True, exist_ok=True)
            _copy_if_needed(sp_j, dp_j, f"v5/{jf}")


def _backup_v5_to_drive(cfg: dict[str, Any]) -> None:
    paths = resolve_runtime_paths(cfg)
    if not paths["drive_mount_root"].exists():
        return
    for attempt in range(2):
        try:
            push_checkpoints(cfg)
            return
        except Exception as exc:
            if attempt == 0:
                time.sleep(3.0)
            else:
                print(f"[BACKUP WARN] Drive checkpoint push skipped after transient FUSE error: {exc}", flush=True)


def _save_val_npz(path: Path, preds: dict[str, Any]) -> None:
    if "val_mask" not in preds:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        val_mask=preds["val_mask"],
        val_rem_mean=preds["val_rem_mean"],
        val_rem_q90=preds["val_rem_q90"],
        val_rem_q97=preds["val_rem_q97"],
        val_rem_q98=preds["val_rem_q98"],
    )


def _run_subprocess_checked(cmd: list[str], label: str) -> None:
    print(f"[RUN] {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp_v5_train.yaml")
    ap.add_argument("--skip-s1-ablation", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    cfg = load_config(args.config)
    v5_base_cfg = load_config(str(ROOT / "configs/exp_v5_base.yaml"))
    s1_cfg = v5_base_cfg["v5_s1"]
    s2_cfg = v5_base_cfg["v5_s2"]

    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    v5_dev = art / "v5_dev"
    v5_oof = art / "v5_oof"
    val_tmp = v5_dev / "val_tmp"
    tmp_score = v5_dev / "tmp_score"
    for d in (art, v5_dev, v5_oof, val_tmp, tmp_score):
        d.mkdir(parents=True, exist_ok=True)
    scorer = ROOT / "tools/score.py"

    # 0. Hydrate NVMe workspace from Drive
    print("=== 0. HYDRATE NVME WORKSPACE ===", flush=True)
    init_workspace(cfg, skip_sha256=True)
    _restore_v4_or_v5_caches(cfg)
    hw = probe_hardware()
    print(f"[HW] {hw}", flush=True)

    # 1. Stage V5-1 Data Prep & Zero-Leakage Verification
    print("\n=== 1. STAGE V5-1 DATA PREP (post_raw_hash, 4 new stages, spatial_oof_v5, stage_aux_v5) ===", flush=True)
    dp_js = art / "data_profile.json"
    if not dp_js.is_file():
        print("[PREP] data_profile.json 缺失，先执行 schema_guard 生成字段契约与常数列清单...", flush=True)
        run_schema_guard(cfg)
        _backup_v5_to_drive(cfg)

    auto_dropped_consts: set[str] = set()
    if dp_js.is_file():
        try:
            auto_dropped_consts = set(
                json.loads(dp_js.read_text(encoding="utf-8")).get("auto_dropped_constant_cols", [])
            )
        except Exception:
            auto_dropped_consts = set()

    tr_pq = art / "train_core.parquet"
    te_pq = art / "test_core.parquet"
    tr_cols = set(pl.scan_parquet(tr_pq).collect_schema().names()) if tr_pq.is_file() else set()
    te_cols = set(pl.scan_parquet(te_pq).collect_schema().names()) if te_pq.is_file() else set()
    need_pre = (
        (not tr_pq.is_file())
        or (not te_pq.is_file())
        or ("post_raw_hash" not in tr_cols)
        or ("post_raw_hash" not in te_cols)
        or bool(auto_dropped_consts & (tr_cols | te_cols))
    )
    if need_pre:
        run_preprocess(cfg)
        _backup_v5_to_drive(cfg)
    else:
        print("[SKIP] train_core & test_core already contain post_raw_hash and drop constant cols.", flush=True)

    need_ipcw = (
        not all((art / f"split_ipcw_{s}.parquet").is_file() for s in ("val_early", "val_clean", "val_main", "full"))
        or not all((art / f"{s}_truth.csv").is_file() for s in ("val_early", "val_clean", "val_main"))
    )
    if need_ipcw:
        run_split_and_ipcw(cfg)

    se_pq = art / "stage_events_clean.parquet"
    hm_js = art / "hist_stage_stats_manifest.json"
    need_stage_agg = (
        (not se_pq.is_file())
        or (not hm_js.is_file())
        or ("w_fillcar_h" not in pl.scan_parquet(se_pq).collect_schema().names())
    )
    if need_stage_agg:
        run_stage_agg(cfg)
        _backup_v5_to_drive(cfg)
    else:
        print("[SKIP] V5 stage_events_clean & stage_snaps already cached.", flush=True)

    feat_dir = art / "features"
    need_splits = [
        sp for sp in ("val_early", "val_clean", "val_main")
        if need_pre
        or not ((feat_dir / f"feat_{sp}_train.parquet").is_file() and (feat_dir / f"feat_{sp}_target.parquet").is_file())
        or bool(auto_dropped_consts & set(pl.scan_parquet(feat_dir / f"feat_{sp}_target.parquet").collect_schema().names()))
    ]
    if need_splits:
        run_features(cfg, target_splits=need_splits)
        _backup_v5_to_drive(cfg)
    else:
        print("[SKIP] feat_{val_early,val_clean,val_main} already present.", flush=True)

    # Build spatial_oof_v5 + stage_aux_v5 for val_clean & val_main (and verify tests)
    _run_subprocess_checked([sys.executable, "-m", "unittest", "tests.test_v5_features", "tests.test_v5_decision", "-v"], "V5 Unit Tests")
    _run_subprocess_checked([sys.executable, "-m", "tests.test_no_leakage", "--config", args.config], "V4/V5 Full Real-Data Leakage Test")

    # Stage V5-1 single-family xgb ablation (val_clean -> val_main)
    s1_summary_path = v5_dev / "v5_s1_summary.json"
    if args.skip_s1_ablation and s1_summary_path.is_file():
        s1_summary = json.loads(s1_summary_path.read_text(encoding="utf-8"))
        use_g9 = bool(s1_summary.get("selected_use_v5_stage_aux", True))
    else:
        print("\n=== 1B. STAGE V5-1 SINGLE-FAMILY XGB ABLATION (val_clean & val_main, seed=2026) ===", flush=True)
        variants = [
            ("v4_xgb", dict(spatial_feature_version="v2", cache_subdir="spatial_oof_v4", drop_high_card_raw_int_for_trees=False, use_v5_stage_aux=False)),
            ("v5_1_no_g9_xgb", dict(spatial_feature_version="v5", cache_subdir="spatial_oof_v5", drop_high_card_raw_int_for_trees=True, use_v5_stage_aux=False)),
            ("v5_1_with_g9_xgb", dict(spatial_feature_version="v5", cache_subdir="spatial_oof_v5", drop_high_card_raw_int_for_trees=True, use_v5_stage_aux=True)),
        ]
        partial_path = v5_dev / "v5_s1_partial.json"
        ablation_out: dict[str, Any] = json.loads(partial_path.read_text(encoding="utf-8")) if partial_path.is_file() else {}
        cat_maps = json.loads((art / "category_maps.json").read_text(encoding="utf-8")).get("maps", {})
        for v_name, kw in variants:
            if v_name in ablation_out and "val_main" in ablation_out[v_name]:
                print(f"  [RESUME S1 VARIANT] {v_name}: {ablation_out[v_name]}", flush=True)
                continue
            rec_v = resolve_recipe_from_cfg_or_overrides(cfg, **kw)
            v_res: dict[str, Any] = {}
            for sp in ("val_clean", "val_main"):
                t_fit = time.time()
                bundle = load_opt_split_data(sp, cfg, recipe=rec_v)
                preds = train_seeded_heads("xgb", bundle, [2026])
                metrics = _score_oof_metrics(sp, bundle, preds, art, scorer, tmp_score, v_name)
                # Slice PB97 on target slices from feat_<sp>_target
                df_tg_meta = pl.read_parquet(
                    feat_dir / f"feat_{sp}_target.parquet",
                    columns=["pkg_no", "start_airport_cd", "shpp_chnl", "shpp_prvn_nm", "lgs_company_nm_str"]
                    if "lgs_company_nm_str" in pl.scan_parquet(feat_dir / f"feat_{sp}_target.parquet").collect_schema().names()
                    else ["pkg_no", "start_airport_cd", "shpp_chnl", "shpp_prvn_nm"],
                )
                if "lgs_company_nm_str" not in df_tg_meta.columns:
                    df_tg_meta = df_tg_meta.with_columns(pl.Series("lgs_company_nm_str", bundle["lgs_tg"]))
                slices = _eval_slice_pb97(df_tg_meta, preds["pred_q97"], bundle["y_tg_total"], cat_maps)
                v_res[sp] = {**metrics, "elapsed_sec": round(time.time() - t_fit, 1), "slices": slices}
                print(f"  [{v_name} | {sp}] PB97={metrics['pb97']:.5f} raw_A={metrics['raw_A']:.2f} slices={slices}", flush=True)
                del bundle, preds, df_tg_meta
                gc.collect()
            ablation_out[v_name] = v_res
            partial_path.write_text(json.dumps(ablation_out, ensure_ascii=False, indent=2), encoding="utf-8")
            _backup_v5_to_drive(cfg)

        pb97_v4 = ablation_out["v4_xgb"]["val_main"]["pb97"]
        pb97_nog9 = ablation_out["v5_1_no_g9_xgb"]["val_main"]["pb97"]
        pb97_g9 = ablation_out["v5_1_with_g9_xgb"]["val_main"]["pb97"]
        use_g9 = bool(pb97_g9 < pb97_nog9)
        best_v5_pb97 = min(pb97_nog9, pb97_g9)
        gate_pass = bool(best_v5_pb97 <= pb97_v4 + 0.005)
        s1_summary = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hw,
            "variants": ablation_out,
            "selected_use_v5_stage_aux": use_g9,
            "val_main_pb97_v4": pb97_v4,
            "val_main_pb97_best_v5": best_v5_pb97,
            "gate_status": "STAGE_V5_1_PASS" if gate_pass else "STAGE_V5_1_FAIL",
        }
        s1_summary_path.write_text(json.dumps(s1_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[STAGE V5-1 GATE] {s1_summary['gate_status']} | v4={pb97_v4:.5f}, no_g9={pb97_nog9:.5f}, with_g9={pb97_g9:.5f} -> use_g9={use_g9}", flush=True)
        _backup_v5_to_drive(cfg)
        if not gate_pass:
            raise RuntimeError(f"Stage V5-1 Gate failed: best_v5_pb97={best_v5_pb97} > v4={pb97_v4} + 0.005")

    # 2. Stage V5-2 Multi-Family Retraining (isolated in artifacts/v5_oof/)
    print(f"\n=== 2. STAGE V5-2 MODEL SUITE (use_v5_stage_aux={use_g9}) ===", flush=True)
    rec_v5 = resolve_recipe_from_cfg_or_overrides(
        cfg,
        spatial_feature_version=str(s1_cfg.get("spatial_feature_version", "v5")),
        cache_subdir=str(s1_cfg.get("spatial_cache_subdir", "spatial_oof_v5")),
        drop_high_card_raw_int_for_trees=bool(s1_cfg.get("drop_high_card_raw_int_for_trees", True)),
        use_v5_stage_aux=use_g9,
        temporal_early_stop=bool(s1_cfg.get("temporal_early_stop", True)),
        xgb_aft_km_cal=True,
    )

    base_families = [f for f in s2_cfg["families_layer1"]]
    tree_base_for_res = ["xgb_spec", "xgb_log_spec", "cat_gpu_full", "lgb_spec"]
    s2_results: dict[str, Any] = {}

    def _run_family_split_seed(fam: str, sp: str, seed: int, save_val: bool = False) -> dict[str, Any]:
        oof_pq = v5_oof / f"opt_{fam}_oof_{sp}_seed{seed}.parquet"
        val_npz = val_tmp / f"{fam}_{sp}_seed{seed}_val.npz"
        bundle = load_opt_split_data(sp, cfg, recipe=rec_v5)
        t0 = time.time()
        if oof_pq.is_file() and (not save_val or val_npz.is_file()):
            df_oof = pl.read_parquet(oof_pq)
            pred_cols = [c for c in df_oof.columns if c.startswith("pred_")]
            all_finite = bool(pred_cols) and all(bool(df_oof[c].is_finite().fill_null(False).all()) for c in pred_cols)
            if all_finite:
                preds = {c: df_oof[c].to_numpy() for c in pred_cols}
                metrics = _score_oof_metrics(sp, bundle, preds, art, scorer, tmp_score, f"{fam}_s{seed}")
                # Reject unconverged raw-space cat_gpu_full cache if PB97 > 5.8 (replaced by log_q CatBoost)
                if not (fam == "cat_gpu_full" and float(metrics["pb97"]) > 5.8):
                    print(f"[SKIP] {oof_pq.name} already exists (PB97={metrics['pb97']:.5f}).", flush=True)
                    del bundle, df_oof
                    gc.collect()
                    return metrics
                print(f"[REBUILD] {oof_pq.name} stale cat PB97={metrics['pb97']:.5f} > 5.8, retraining in log_q...", flush=True)
            else:
                print(f"[REBUILD] {oof_pq.name} contains NaN/Inf, retraining...", flush=True)
            del df_oof

        kw: dict[str, Any] = {}
        if save_val and fam in tree_base_for_res:
            kw["return_val_preds"] = True
        if fam in ("xgb_spec", "xgb_log_spec", "cat_gpu_full", "lgb_spec", "xgb_aft_carrier"):
            kw["free_bundle_inputs"] = True
        preds = train_seeded_heads(fam, bundle, [seed], **kw)
        write_family_oof(oof_pq, bundle, preds)
        if save_val and "val_mask" in preds:
            _save_val_npz(val_npz, preds)
        metrics = _score_oof_metrics(sp, bundle, preds, art, scorer, tmp_score, f"{fam}_s{seed}")
        metrics["elapsed_sec"] = round(time.time() - t0, 1)
        print(f"  [V5-2 {fam} | {sp} | seed={seed}] PB97={metrics['pb97']:.5f} raw_A={metrics['raw_A']:.2f} ({metrics['elapsed_sec']}s)", flush=True)
        del bundle, preds
        gc.collect()
        return metrics

    def _run_res_expert(sp: str, seed: int = 2026) -> dict[str, Any]:
        oof_pq = v5_oof / f"opt_res_carrier_spec_oof_{sp}_seed{seed}.parquet"
        bundle = load_opt_split_data(sp, cfg, recipe=rec_v5)
        if oof_pq.is_file():
            df_oof = pl.read_parquet(oof_pq)
            preds = {c: df_oof[c].to_numpy() for c in df_oof.columns if c.startswith("pred_")}
            m = _score_oof_metrics(sp, bundle, preds, art, scorer, tmp_score, f"res_s{seed}")
            del bundle, df_oof
            return m

        val_masks = []
        v_parts = []
        tg_parts = []
        for bf in tree_base_for_res:
            npz = np.load(val_tmp / f"{bf}_{sp}_seed{seed}_val.npz")
            val_masks.append(npz["val_mask"])
            v_parts.append(npz)
            tg_parts.append(pl.read_parquet(v5_oof / f"opt_{bf}_oof_{sp}_seed{seed}.parquet"))

        base_mask = val_masks[0]
        for m_other in val_masks[1:]:
            if not np.array_equal(base_mask, m_other):
                raise ValueError(f"val_mask mismatch among base tree families on {sp}")

        base_val = {
            k: np.mean([npz[f"val_rem_{k}"] for npz in v_parts], axis=0)
            for k in ("mean", "q90", "q97", "q98")
        }
        base_tg = {"pred_mean": np.mean([d["pred_mean"].to_numpy() for d in tg_parts], axis=0)}
        for cname in QUANTILE_COL_NAMES_V3:
            base_tg[cname] = np.mean([d[cname].to_numpy() for d in tg_parts], axis=0)

        preds = train_res_carrier_spec(
            bundle=bundle,
            base_val_preds=base_val,
            base_tg_preds=base_tg,
            val_mask=base_mask,
            target_carriers=tuple(s2_cfg["res_carrier_target_carriers"]),
            seed=seed,
        )
        write_family_oof(oof_pq, bundle, preds)
        m = _score_oof_metrics(sp, bundle, preds, art, scorer, tmp_score, f"res_s{seed}")
        m["diag"] = preds.get("diag", {})
        del bundle, v_parts, tg_parts
        gc.collect()
        return m

    # Layer 1: val_clean & val_main with seed=2026
    for sp in ("val_clean", "val_main"):
        s2_results[sp] = {}
        for fam in base_families:
            s2_results[sp][fam] = _run_family_split_seed(fam, sp, 2026, save_val=(fam in tree_base_for_res))
            _backup_v5_to_drive(cfg)
        s2_results[sp]["res_carrier_spec"] = _run_res_expert(sp, 2026)
        _backup_v5_to_drive(cfg)

    # Layer 1 Ranking -> select Top-3 base tree families for seed=2027
    rankable = [(fam, s2_results["val_main"][fam]["pb97"]) for fam in base_families]
    rankable.sort(key=lambda kv: kv[1])
    top3 = [f for f, _ in rankable[: int(s2_cfg.get("top_k_for_seed2027", 3))]]
    print(f"\n[LAYER 1 RANKING (val_main PB97)] {rankable} -> Top3={top3}", flush=True)

    # Backfill val_early (seed=2026) for all 6 families
    s2_results["val_early"] = {}
    for fam in base_families:
        s2_results["val_early"][fam] = _run_family_split_seed(fam, "val_early", 2026, save_val=(fam in tree_base_for_res))
    s2_results["val_early"]["res_carrier_spec"] = _run_res_expert("val_early", 2026)
    _backup_v5_to_drive(cfg)

    # Multi-seed (seed=2027) on Top 3 across all 3 windows + average parquet per family/split
    s2_results["seed2027"] = {}
    for fam in top3:
        s2_results["seed2027"][fam] = {}
        for sp in ("val_clean", "val_main", "val_early"):
            s2_results["seed2027"][fam][sp] = _run_family_split_seed(fam, sp, 2027, save_val=False)
            d1 = pl.read_parquet(v5_oof / f"opt_{fam}_oof_{sp}_seed2026.parquet")
            d2 = pl.read_parquet(v5_oof / f"opt_{fam}_oof_{sp}_seed2027.parquet")
            avg_cols = {c: 0.5 * (d1[c] + d2[c]) for c in d1.columns if c.startswith("pred_")}
            d1.with_columns([avg_cols[c].alias(c) for c in avg_cols]).write_parquet(
                v5_oof / f"opt_{fam}_oof_{sp}.parquet", compression="zstd",
            )
        _backup_v5_to_drive(cfg)

    # For remaining families, also copy seed2026 to canonical opt_<fam>_oof_<sp>.parquet
    for fam in base_families + ["res_carrier_spec"]:
        if fam in top3:
            continue
        for sp in ("val_clean", "val_main", "val_early"):
            src_s = v5_oof / f"opt_{fam}_oof_{sp}_seed2026.parquet"
            dst_s = v5_oof / f"opt_{fam}_oof_{sp}.parquet"
            if src_s.is_file() and not dst_s.is_file():
                shutil.copy2(src_s, dst_s)

    # Save S2 summary and pack v5_oof_bundle.tar.gz for single-shot download
    s2_summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t_all, 1),
        "hardware": hw,
        "recipe_v5": rec_v5,
        "top3_for_seed2027": top3,
        "layer1_ranking_val_main_pb97": rankable,
        "results": s2_results,
        "gate_status": "STAGE_V5_2_PASS",
    }
    (v5_dev / "v5_s2_summary.json").write_text(json.dumps(s2_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_tar = art / "v5_oof_bundle.tar.gz"
    with tarfile.open(bundle_tar, "w:gz") as tf:
        for p in sorted(v5_oof.glob("*.parquet")):
            tf.add(p, arcname=f"v5_oof/{p.name}")
        for js in ("v5_s1_summary.json", "v5_s2_summary.json"):
            jp = v5_dev / js
            if jp.is_file():
                tf.add(jp, arcname=f"v5_dev/{js}")
    print(f"[BUNDLE OK] {bundle_tar} ({bundle_tar.stat().st_size / (1024**2):.1f} MB)", flush=True)
    _backup_v5_to_drive(cfg)
    print(f"\nSTAGE_V5_2_PASS (total elapsed={round(time.time()-t_all, 1)}s)", flush=True)


if __name__ == "__main__":
    main()
