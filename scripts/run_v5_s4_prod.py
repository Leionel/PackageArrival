"""Stage V5-4 full-data production retraining, G1 isomorphic uncensored calibration & 8+1 hard audit.

Supports:
  - Resumable phase execution (`--phase prepare|g1-uncens|train-fam|infer-audit|all`)
  - Hardware adaptive execution (Colab T4 High-RAM / L4 / A100 CUDA, or local CPU fallback)
  - G1 Uncensored Isomorphic A/B pre-validation (`val_clean_uncens -> val_main_uncens` vs `val_clean -> val_main_uncens`)
  - Strict zero-modification isolation under `artifacts/v5_prod/` and `submissions/v5_prod/`
  - 8+1 hard audit including zero `-24h` blind-clip stacking verification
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
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v4_prod_remote import _enforce_grid_np, _link_or_copy, _normalize_guard_cfg  # noqa: E402
from scripts.run_v5_s0_ablation import META_COLS, _filter_frames, _pinball, _score_and_diag  # noqa: E402
from scripts.run_v5_s3_oof_ablation import _attach_optional_v5_risk_meta, _load_v5_split, _subset  # noqa: E402
from src.calibrate import apply_calibrator, compute_carrier_targets_v9, fit_calibrator  # noqa: E402
from src.cold_start_guard import apply_cold_start_guard, fit_cold_start_priors  # noqa: E402
from src.evaluate_detail import call_official_score_py  # noqa: E402
from src.predict_and_check import (  # noqa: E402
    _adjust_calibrator_for_censoring_transfer,
    _audit_repository_privacy,
)
from src.sync_checkpoint import (  # noqa: E402
    _copy_if_needed,
    compute_sha256,
    init_workspace,
    is_colab_env,
    load_config,
    probe_hardware,
    push_checkpoints,
    resolve_runtime_paths,
)
from src.v4_blend import (  # noqa: E402
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
    fit_multi_window_carrier_blend_weights,
)
from src.v4_decision import (  # noqa: E402
    apply_iso_density_bucket_calibrator,
    compute_5fam_divergence,
    enforce_empirical_safety_floor,
    fit_iso_density_bucket_calibrator,
)
from src.v4_tail_dist import fit_carrier_gpd_params  # noqa: E402
from src.v5_decision import apply_v5_calibrator, fit_v5_calibrator  # noqa: E402
from src.v5_risk_reshape import (  # noqa: E402
    OPTIONAL_V5_RISK_COLS,
    apply_dual_boundary_risk_reshaper,
    fit_dual_boundary_risk_reshaper,
)


def _is_res_family(fam: str) -> bool:
    return fam in ("res_carrier_spec", "v5_res_carrier_spec")


def _resolve_family_spec(cfg: dict[str, Any], fam: str) -> tuple[str, dict[str, Any]]:
    """Map cross-gen family name (`v4_*` / `v5_*` / bare V5) to (trainer_family, feature_recipe)."""
    from src.train_opt_suite import resolve_recipe_from_cfg_or_overrides

    if fam.startswith("v4_"):
        rec_v4 = resolve_recipe_from_cfg_or_overrides(
            cfg,
            spatial_feature_version="v2",
            cache_subdir="spatial_oof_v4",
            drop_high_card_raw_int_for_trees=False,
            use_v5_stage_aux=False,
            temporal_early_stop=False,
            xgb_aft_km_cal=False,
        )
        return fam[3:], rec_v4
    trainer_fam = fam[3:] if fam.startswith("v5_") else fam
    return trainer_fam, resolve_recipe_from_cfg_or_overrides(cfg)


def _resolve_two_seed_set(cfg: dict[str, Any], families: list[str], winner_rec: dict[str, Any]) -> set[str]:
    cfg_two = winner_rec.get("two_seed_families") or cfg.get("v5_prod", {}).get("two_seed_families")
    if cfg_two:
        return {str(f) for f in cfg_two if f in families}
    return set(families[:3])


def _resolve_tree_base_for_res(cfg: dict[str, Any], families: list[str]) -> list[str]:
    base_cfg = [str(f) for f in cfg.get("v5_prod", {}).get("tree_base_for_res", ["xgb_spec", "xgb_log_spec", "cat_gpu_full", "lgb_spec"])]
    out: list[str] = []
    for f in base_cfg:
        if f in families:
            out.append(f)
        elif f"v5_{f}" in families:
            out.append(f"v5_{f}")
    return out


def resolve_v5_winner_recipe(cfg: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Load Stage V5-3 winner choices if present, falling back to exp_v5_prod.yaml defaults."""
    s3_rel = str(cfg.get("v5_prod", {}).get("s3_summary_path", "artifacts/v5_dev/v5_s3_summary.json"))
    s3_path = Path(s3_rel) if Path(s3_rel).is_absolute() else (root / s3_rel)
    v5_cfg = cfg["v5_s0"]
    dec_default = dict(v5_cfg.get("decision", {}))
    recipe: dict[str, Any] = {
        "source": "config_default",
        "selected_families": list(cfg.get("opt_v2", {}).get("families", [])),
        "two_seed_families": list(cfg.get("v5_prod", {}).get("two_seed_families", [])),
        "seed_mode": "two_seed" if len(cfg.get("opt_v2", {}).get("seeds", [2026])) >= 2 else "seed2026",
        "use_multi_window": bool(v5_cfg.get("multi_window", {}).get("enabled", False)),
        "v5_0b_winner_flags": {
            "use_dow_reweight": bool(dec_default.get("use_dow_reweight", False)),
            "use_pre_issue_term": bool(dec_default.get("use_pre_issue_term", False)),
            "use_bt_split": bool(dec_default.get("use_bt_split", False)),
            "use_asymmetric_tiers": bool(dec_default.get("use_asymmetric_tiers", False)),
        },
        "best_risk_n_rounds": int(v5_cfg.get("risk_reshape", {}).get("n_rounds", 2))
        if bool(v5_cfg.get("risk_reshape", {}).get("enabled", True))
        else 0,
    }
    if s3_path.is_file():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        if s3.get("selected_families"):
            recipe["selected_families"] = list(s3["selected_families"])
        if s3.get("two_seed_families"):
            recipe["two_seed_families"] = list(s3["two_seed_families"])
        if s3.get("seed_mode"):
            recipe["seed_mode"] = str(s3["seed_mode"])
        if "use_multi_window" in s3:
            recipe["use_multi_window"] = bool(s3["use_multi_window"])
        if isinstance(s3.get("v5_0b_winner_flags"), dict):
            recipe["v5_0b_winner_flags"] = {k: bool(v) for k, v in s3["v5_0b_winner_flags"].items()}
        if "best_risk_n_rounds" in s3:
            recipe["best_risk_n_rounds"] = int(s3["best_risk_n_rounds"])
        recipe["source"] = str(s3_path)
    return recipe


def _restore_prod_caches_from_drive(
    cfg: dict[str, Any],
    base_art: Path,
    v5_oof_dir: Path,
    v4_oof_dir: Path,
    prod_art: Path,
) -> None:
    """Hydrate Colab NVMe prod workspace from MyDrive/{v5_prod, v5, v4} safely."""
    if not is_colab_env():
        return
    paths = resolve_runtime_paths(cfg, ROOT)
    drive_root = paths["drive_mount_root"]
    if not drive_root.exists():
        return

    v5_roots = (paths["drive_checkpoint_dir"] / "artifacts", drive_root / "v5" / "artifacts")
    core_files = (
        "train_core.parquet",
        "test_core.parquet",
        "data_profile.json",
        "post_no_map.parquet",
        "stage_events_clean.parquet",
        "category_maps.json",
        "hist_stage_stats_manifest.json",
        "feature_manifest.json",
        "split_ipcw_full.parquet",
        "split_ipcw_val_early.parquet",
        "split_ipcw_val_clean.parquet",
        "split_ipcw_val_main.parquet",
        "val_early_truth.csv",
        "val_clean_truth.csv",
        "val_main_truth.csv",
    )
    for src_root in v5_roots:
        try:
            if not src_root.exists():
                continue
        except OSError:
            continue
        for fname in core_files:
            src_f = src_root / fname
            dst_f = prod_art / fname
            try:
                ok_f = src_f.is_file()
            except OSError:
                ok_f = False
            if ok_f and not dst_f.is_file():
                _copy_if_needed(src_f, dst_f, f"Drive/{src_root.parent.name}/{fname}")

        for sub in ("stage_snaps", "spatial_oof_v5", "spatial_oof_v4", "v5_dev/stage_aux_v5", "v5_oof_uncens", "full_test_preds_v5"):
            sdir = src_root / sub
            try:
                ok_d = sdir.exists()
            except OSError:
                ok_d = False
            if ok_d:
                ddir = prod_art / sub
                ddir.mkdir(parents=True, exist_ok=True)
                for p in sdir.rglob("*"):
                    if p.is_file():
                        dst_p = ddir / p.relative_to(sdir)
                        if not dst_p.is_file():
                            _copy_if_needed(p, dst_p, f"Drive/{src_root.parent.name}/{sub}/{p.name}")

        src_feat = src_root / "features"
        try:
            ok_feat = src_feat.is_dir()
        except OSError:
            ok_feat = False
        if ok_feat:
            dst_feat = prod_art / "features"
            dst_feat.mkdir(parents=True, exist_ok=True)
            feat_cands = sorted(set(list(src_feat.glob("feat_full_test_*.parquet")) + list(src_feat.glob("feat_*_target.parquet"))))
            for p in feat_cands:
                if p.is_file():
                    dst_p = dst_feat / p.name
                    if not dst_p.is_file():
                        _copy_if_needed(p, dst_p, f"Drive/{src_root.parent.name}/features/{p.name}")

        src_oof_v5 = src_root / "v5_oof"
        try:
            ok_v5_oof = src_oof_v5.is_dir()
        except OSError:
            ok_v5_oof = False
        if ok_v5_oof:
            v5_oof_dir.mkdir(parents=True, exist_ok=True)
            for p in src_oof_v5.glob("opt_*_oof_*.parquet"):
                dst_p = v5_oof_dir / p.name
                if not dst_p.is_file():
                    _copy_if_needed(p, dst_p, f"Drive/v5_oof/{p.name}")

    # Restore V4 canonical OOFs (val_clean & val_main) from MyDrive/v4 if present
    v4_roots = (drive_root / "v4" / "artifacts" / "v4_oof", drive_root / "v4" / "artifacts")
    v4_oof_dir.mkdir(parents=True, exist_ok=True)
    for src_v4 in v4_roots:
        try:
            if not src_v4.is_dir():
                continue
        except OSError:
            continue
        for p in src_v4.glob("opt_*_oof_val_*.parquet"):
            dst_p = v4_oof_dir / p.name
            if not dst_p.is_file():
                _copy_if_needed(p, dst_p, f"Drive/v4_oof/{p.name}")


def prepare_v5_prod_workspace(
    cfg: dict[str, Any],
    base_art_dir: Path,
    v5_oof_dir: Path,
    prod_art_dir: Path,
    prod_sub_dir: Path,
    v4_oof_dir: Path | None = None,
) -> dict[str, str]:
    """Non-destructively map existing artifacts and V4/V5 OOF caches into artifacts/v5_prod."""
    prod_art_dir.mkdir(parents=True, exist_ok=True)
    prod_sub_dir.mkdir(parents=True, exist_ok=True)
    (prod_art_dir / "models").mkdir(parents=True, exist_ok=True)

    search_roots = [base_art_dir, prod_art_dir.parent]
    mapped: dict[str, str] = {}
    for fname in (
        "train_core.parquet",
        "test_core.parquet",
        "data_profile.json",
        "post_no_map.parquet",
        "stage_events_clean.parquet",
        "category_maps.json",
        "hist_stage_stats_manifest.json",
        "feature_manifest.json",
        "split_ipcw_full.parquet",
        "split_ipcw_val_early.parquet",
        "split_ipcw_val_clean.parquet",
        "split_ipcw_val_main.parquet",
        "val_early_truth.csv",
        "val_clean_truth.csv",
        "val_main_truth.csv",
    ):
        dst = prod_art_dir / fname
        if dst.exists() or dst.is_symlink():
            mapped[fname] = "exists"
            continue
        for r_cand in search_roots:
            src = r_cand / fname
            if src.is_file():
                if fname.endswith(".json"):
                    shutil.copy2(src, dst)
                    mapped[fname] = f"copy<-{r_cand}"
                else:
                    mapped[fname] = f"{_link_or_copy(src, dst)}<-{r_cand}"
                break

    dst_snaps = prod_art_dir / "stage_snaps"
    if not (dst_snaps.exists() or dst_snaps.is_symlink()):
        for r_cand in search_roots:
            src_snaps = r_cand / "stage_snaps"
            if src_snaps.is_dir():
                mapped["stage_snaps"] = f"{_link_or_copy(src_snaps, dst_snaps)}<-{r_cand}"
                break

    spatial_sub = str(cfg.get("opt_v2", {}).get("spatial_cache_subdir", "spatial_oof_v5"))
    dir_names = list(dict.fromkeys(["features", "aft_cache", spatial_sub, "spatial_oof_v4"]))
    for dname in dir_names:
        dst_dir = prod_art_dir / dname
        dst_dir.mkdir(parents=True, exist_ok=True)
        linked = 0
        for r_cand in search_roots:
            src_dir = r_cand / dname
            if not src_dir.is_dir():
                continue
            for item in src_dir.iterdir():
                dst_item = dst_dir / item.name
                if not (dst_item.exists() or dst_item.is_symlink()):
                    _link_or_copy(item, dst_item)
                    linked += 1
        mapped[dname] = f"linked_{linked}"

    # Link stage_aux_v5 caches if present
    aux_dst = prod_art_dir / "v5_dev" / "stage_aux_v5"
    aux_dst.mkdir(parents=True, exist_ok=True)
    aux_linked = 0
    for src_aux in (base_art_dir / "v5_dev" / "stage_aux_v5", prod_art_dir.parent / "v5_dev" / "stage_aux_v5"):
        if not src_aux.is_dir():
            continue
        for item in src_aux.iterdir():
            di = aux_dst / item.name
            if not (di.exists() or di.is_symlink()):
                _link_or_copy(item, di)
                aux_linked += 1
    mapped["stage_aux_v5"] = f"linked_{aux_linked}"

    oof_reuse = prod_art_dir / "v5_oof_reuse"
    oof_reuse.mkdir(parents=True, exist_ok=True)
    oof_cnt = 0
    if v5_oof_dir.is_dir():
        for item in v5_oof_dir.glob("opt_*_oof_*.parquet"):
            di = oof_reuse / item.name
            if not (di.exists() or di.is_symlink()):
                _link_or_copy(item, di)
                oof_cnt += 1
            if not item.name.startswith("opt_v5_"):
                di_pref = oof_reuse / f"opt_v5_{item.name[4:]}"
                if not (di_pref.exists() or di_pref.is_symlink()):
                    _link_or_copy(item, di_pref)
                    oof_cnt += 1
    v4_dir_eff = v4_oof_dir if v4_oof_dir is not None else (base_art_dir / "v4_oof")
    v4_cnt = 0
    if v4_dir_eff.is_dir():
        for item in v4_dir_eff.glob("opt_*_oof_*.parquet"):
            if item.name.startswith("opt_v4_"):
                continue
            di_v4 = oof_reuse / f"opt_v4_{item.name[4:]}"
            if not (di_v4.exists() or di_v4.is_symlink()):
                _link_or_copy(item, di_v4)
                v4_cnt += 1
    mapped["v5_oof_reuse"] = f"linked_{oof_cnt}_v4_{v4_cnt}"
    _rebase_prod_manifests(prod_art_dir)
    return mapped


def _write_json_unlinked(path: Path, payload: dict[str, Any]) -> None:
    path.unlink(missing_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _rebase_prod_manifests(prod_art: Path) -> bool:
    """Rebase stale snapshot/feature paths copied from another artifacts_dir into prod_art."""
    changed_any = False

    hm_js = prod_art / "hist_stage_stats_manifest.json"
    snap_dir = prod_art / "stage_snaps"
    if hm_js.is_file():
        try:
            man = json.loads(hm_js.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            man = {}
        if isinstance(man, dict):
            hm_changed = False
            for sp_map in man.values():
                if not isinstance(sp_map, dict):
                    continue
                for k, v in list(sp_map.items()):
                    if not isinstance(v, str):
                        continue
                    fname = v.replace("\\", "/").rsplit("/", 1)[-1]
                    cand = snap_dir / fname
                    if cand.is_file() and v != str(cand):
                        sp_map[k] = str(cand)
                        hm_changed = True
            if hm_changed:
                _write_json_unlinked(hm_js, man)
                changed_any = True

    fm_js = prod_art / "feature_manifest.json"
    feat_dir = prod_art / "features"
    if fm_js.is_file():
        try:
            fm = json.loads(fm_js.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            fm = {}
        splits_map = fm.get("splits") if isinstance(fm, dict) else None
        if isinstance(splits_map, dict):
            fm_changed = False
            for sp_map in splits_map.values():
                if not isinstance(sp_map, dict):
                    continue
                for k in ("train_parquet", "target_parquet"):
                    v = sp_map.get(k)
                    if not isinstance(v, str):
                        continue
                    fname = v.replace("\\", "/").rsplit("/", 1)[-1]
                    cand = feat_dir / fname
                    if cand.is_file() and v != str(cand):
                        sp_map[k] = str(cand)
                        fm_changed = True
            if fm_changed:
                _write_json_unlinked(fm_js, fm)
                changed_any = True

    return changed_any


def _stage_manifest_complete(prod_art: Path, required_splits: list[str]) -> bool:
    hm_js = prod_art / "hist_stage_stats_manifest.json"
    if not hm_js.is_file():
        return False
    try:
        man = json.loads(hm_js.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(man, dict):
        return False
    req_keys = ("stage_w_wh", "stage_w_chnl", "stage_l_air", "stage_c_air", "stage_m_lgs_prvn", "stage_m_lgs")
    for sp in required_splits:
        sp_map = man.get(sp)
        if not isinstance(sp_map, dict):
            return False
        if not all(isinstance(sp_map.get(k), str) and Path(sp_map[k]).is_file() for k in req_keys):
            return False
    return True


def _resolve_seed_list(cfg: dict[str, Any], seed_mode: str) -> list[int]:
    cfg_seeds = [int(s) for s in cfg.get("opt_v2", {}).get("seeds", [2026, 2027])]
    if seed_mode == "seed2026":
        return [cfg_seeds[0]]
    return cfg_seeds[:2] if len(cfg_seeds) >= 2 else [cfg_seeds[0], cfg_seeds[0] + 1]


def _save_val_npz(path: Path, preds: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        val_mask=np.asarray(preds["val_mask"], dtype=bool),
        val_rem_mean=np.asarray(preds["val_rem_mean"], dtype=np.float32),
        val_rem_q90=np.asarray(preds["val_rem_q90"], dtype=np.float32),
        val_rem_q97=np.asarray(preds["val_rem_q97"], dtype=np.float32),
        val_rem_q98=np.asarray(preds["val_rem_q98"], dtype=np.float32),
    )


def _ensure_stage_manifest_for_splits(
    cfg: dict[str, Any],
    prod_art: Path,
    req_stage_splits: list[str],
) -> None:
    from src.stage_agg import run_stage_agg

    _rebase_prod_manifests(prod_art)
    se_pq = prod_art / "stage_events_clean.parquet"
    if (
        (not se_pq.is_file())
        or ("w_fillcar_h" not in pl.scan_parquet(se_pq).collect_schema().names())
        or (not _stage_manifest_complete(prod_art, req_stage_splits))
    ):
        print(f"[V5-4 PREPARE] Rebuilding stage_snaps & manifest (splits={req_stage_splits})...", flush=True)
        run_stage_agg(cfg)
        _rebase_prod_manifests(prod_art)


def _ensure_target_features_for_censoring(
    cfg: dict[str, Any],
    prod_art: Path,
    splits: list[str],
) -> list[str]:
    """Ensure feat_{split}_target.parquet exists for censoring transfer checks."""
    from src.features import run_features

    need = [
        sp for sp in dict.fromkeys(splits)
        if not (prod_art / "features" / f"feat_{sp}_target.parquet").is_file()
    ]
    if not need:
        return []
    req_stage = [sp[:-7] if sp.endswith("_uncens") else sp for sp in need]
    _ensure_stage_manifest_for_splits(cfg, prod_art, req_stage)
    print(f"[V5-4 AUDIT] Building missing target features: {need}...", flush=True)
    for sp in need:
        run_features(cfg, target_splits=[sp])
        gc.collect()
    return need


def _run_prepare_full_and_uncens(
    cfg: dict[str, Any],
    prod_art: Path,
    build_uncens: bool = True,
    build_v4_spatial: bool = False,
) -> None:
    """Build missing core/features/spatial_oof_{v5,v4}/stage_aux_v5 for full_test (+ optional _uncens)."""
    from src.features import run_features
    from src.preprocess import run_preprocess
    from src.schema_guard import run_schema_guard
    from src.split_and_ipcw import run_split_and_ipcw
    from src.train_opt_suite import load_opt_split_data, resolve_recipe_from_cfg_or_overrides

    if not (prod_art / "data_profile.json").is_file():
        run_schema_guard(cfg)
    tr_pq = prod_art / "train_core.parquet"
    te_pq = prod_art / "test_core.parquet"
    if (
        (not tr_pq.is_file())
        or (not te_pq.is_file())
        or ("post_raw_hash" not in pl.scan_parquet(tr_pq).collect_schema().names())
    ):
        run_preprocess(cfg)
    if not all((prod_art / f"split_ipcw_{s}.parquet").is_file() for s in ("val_early", "val_clean", "val_main", "full")):
        run_split_and_ipcw(cfg)
    req_stage_splits = ["val_clean", "val_main", "full_test"]
    if "val_early" in cfg.get("splits", {}):
        req_stage_splits.append("val_early")
    _ensure_stage_manifest_for_splits(cfg, prod_art, req_stage_splits)

    splits_to_build = ["full_test"]
    if build_uncens:
        splits_to_build.extend(["val_clean_uncens", "val_main_uncens"])

    missing_feat = [
        sp for sp in splits_to_build
        if not ((prod_art / "features" / f"feat_{sp}_train.parquet").is_file()
                and (prod_art / "features" / f"feat_{sp}_target.parquet").is_file())
    ]
    if not (prod_art / "features" / "feat_val_main_target.parquet").is_file() and "val_main" not in missing_feat:
        missing_feat.append("val_main")
    if missing_feat:
        print(f"[V5-4 PREPARE] Building features for {missing_feat}...", flush=True)
        run_features(cfg, target_splits=missing_feat)
        gc.collect()
    else:
        print(f"[V5-4 PREPARE] All target features cached: {splits_to_build}", flush=True)

    rec_v5 = resolve_recipe_from_cfg_or_overrides(cfg)
    for sp in splits_to_build:
        _ = load_opt_split_data(sp, cfg, recipe=rec_v5, load_train_matrices=False)
        gc.collect()

    if build_v4_spatial:
        _, rec_v4 = _resolve_family_spec(cfg, "v4_xgb")
        for sp in splits_to_build:
            _ = load_opt_split_data(sp, cfg, recipe=rec_v4, load_train_matrices=False)
            gc.collect()


def _train_split_family_seed(
    cfg: dict[str, Any],
    split_name: str,
    family: str,
    seed: int,
    out_pq: Path,
    val_npz_path: Path | None = None,
    save_val_for_res: bool = False,
    skip_existing: bool = True,
) -> Path:
    """Train or load a single (split, family, seed) prediction parquet cleanly."""
    from src.train_opt_suite import (
        LEGACY_QUANTILE_COLS,
        QUANTILE_COL_ALPHAS_V3,
        QUANTILE_COL_NAMES_V3 as SUITE_Q_COLS,
        enforce_monotonic_grid,
        load_opt_split_data,
        model_data_signature,
        resolve_recipe_from_cfg_or_overrides,
        train_seeded_heads,
    )

    trainer_fam, rec = _resolve_family_spec(cfg, family)
    stamp = out_pq.with_suffix(".signature")
    sig = model_data_signature(cfg, split_name, rec, [seed])
    need_val = save_val_for_res and val_npz_path is not None
    if (
        skip_existing
        and out_pq.is_file()
        and stamp.is_file()
        and stamp.read_text(encoding="utf-8") == sig
        and (not need_val or val_npz_path.is_file())
    ):
        print(f"[V5-4 CACHE HIT] {split_name}/{family}/seed{seed}: {out_pq.name}", flush=True)
        return out_pq

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    bundle = load_opt_split_data(split_name, cfg, recipe=rec, load_train_matrices=True)
    ftp = cfg.get("opt_v2", {}).get("family_train_parameters", {}) or {}
    fam_params = dict(ftp.get(family) or ftp.get(trainer_fam) or {})
    if save_val_for_res:
        fam_params["return_val_preds"] = True
    fam_params["free_bundle_inputs"] = True

    t0 = time.monotonic()
    acc = train_seeded_heads(trainer_fam, bundle, [seed], **fam_params)
    pre = bundle["pre_tg"]
    pkg_tg = bundle["pkg_tg"]
    q_cols = [c for c in SUITE_Q_COLS if c in acc]
    if not all(c in q_cols for c in LEGACY_QUANTILE_COLS):
        q_cols = list(LEGACY_QUANTILE_COLS)
    taus = tuple(QUANTILE_COL_ALPHAS_V3[c] for c in q_cols)
    mu, q_mat, _ = enforce_monotonic_grid(
        acc["pred_mean"], np.column_stack([acc[c] for c in q_cols]), taus, pre + 1.0
    )

    payload: dict[str, Any] = {
        "pkg_no": pkg_tg,
        "lgs_company_nm": bundle["lgs_tg"],
        "pre_issue_hours": pre,
        "pred_mean": mu,
    }
    if bundle.get("y_tg_total") is not None:
        payload["y_total_hours"] = bundle["y_tg_total"]
    for j, c in enumerate(q_cols):
        payload[c] = q_mat[:, j]
    pl.DataFrame(payload).write_parquet(out_pq, compression="zstd")
    if need_val and "val_mask" in acc:
        _save_val_npz(val_npz_path, acc)
    stamp.write_text(sig, encoding="utf-8")
    print(f"[V5-4 TRAINED] {split_name}/{family}/seed{seed} elapsed={time.monotonic()-t0:.1f}s -> {out_pq.name}", flush=True)
    del bundle, acc
    gc.collect()
    return out_pq


def _train_split_res_carrier(
    cfg: dict[str, Any],
    split_name: str,
    tree_base_fams: list[str],
    pred_dir: Path,
    val_tmp_dir: Path,
    seed: int,
    target_carriers: tuple[str, ...],
    skip_existing: bool = True,
    res_family: str = "res_carrier_spec",
) -> Path:
    from src.train_opt_suite import QUANTILE_COL_NAMES_V3 as SUITE_Q_COLS, load_opt_split_data, resolve_recipe_from_cfg_or_overrides
    from src.v5_models import train_res_carrier_spec

    out_pq = pred_dir / f"{split_name}_{res_family}_s{seed}.parquet"
    if skip_existing and out_pq.is_file():
        print(f"[V5-4 CACHE HIT] {split_name}/{res_family}/seed{seed}: {out_pq.name}", flush=True)
        return out_pq

    rec = resolve_recipe_from_cfg_or_overrides(cfg)
    bundle = load_opt_split_data(split_name, cfg, recipe=rec, load_train_matrices=True)

    val_masks, v_parts, tg_parts = [], [], []
    for bf in tree_base_fams:
        npz = np.load(val_tmp_dir / f"{split_name}_{bf}_s{seed}_val.npz")
        val_masks.append(npz["val_mask"])
        v_parts.append(npz)
        tg_parts.append(pl.read_parquet(pred_dir / f"{split_name}_{bf}_s{seed}.parquet").sort("pkg_no"))

    base_mask = val_masks[0]
    for mo in val_masks[1:]:
        if not np.array_equal(base_mask, mo):
            raise ValueError(f"val_mask mismatch among base families on {split_name}")

    # Align tg_parts to bundle['pkg_tg'] order
    order_df = pl.DataFrame({"pkg_no": bundle["pkg_tg"]})
    tg_aligned = [order_df.join(d, on="pkg_no", how="left", maintain_order="left") for d in tg_parts]
    base_val = {
        k: np.mean([npz[f"val_rem_{k}"] for npz in v_parts], axis=0)
        for k in ("mean", "q90", "q97", "q98")
    }
    base_tg = {"pred_mean": np.mean([d["pred_mean"].to_numpy() for d in tg_aligned], axis=0)}
    for cname in SUITE_Q_COLS:
        if all(cname in d.columns for d in tg_aligned):
            base_tg[cname] = np.mean([d[cname].to_numpy() for d in tg_aligned], axis=0)

    preds = train_res_carrier_spec(
        bundle=bundle,
        base_val_preds=base_val,
        base_tg_preds=base_tg,
        val_mask=base_mask,
        target_carriers=target_carriers,
        seed=seed,
    )
    payload: dict[str, Any] = {
        "pkg_no": bundle["pkg_tg"],
        "lgs_company_nm": bundle["lgs_tg"],
        "pre_issue_hours": bundle["pre_tg"],
        "pred_mean": preds["pred_mean"],
    }
    if bundle.get("y_tg_total") is not None:
        payload["y_total_hours"] = bundle["y_tg_total"]
    for c in SUITE_Q_COLS:
        if c in preds:
            payload[c] = preds[c]
    pl.DataFrame(payload).write_parquet(out_pq, compression="zstd")
    del bundle, preds
    gc.collect()
    return out_pq


def _assemble_split_frames(
    pred_dir: Path,
    split_name: str,
    families: list[str],
    seeds: list[int],
    prod_art: Path,
    is_oof_reuse: bool = False,
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    """Assemble sorted per-family prediction DataFrames and metadata for a split."""
    tr_cols = list(dict.fromkeys([*META_COLS]))
    if split_name == "full_test":
        te_meta = pl.read_parquet(prod_art / "features/feat_full_test_target.parquet")
        lgs_col = "lgs_company_nm_str" if "lgs_company_nm_str" in te_meta.columns else "lgs_company_nm"
        te_core_cols = [c for c in ("pkg_no", "pay_time", "issue_time", "weight", "pkg_goods_cnt", "combine_flag", "is_send_country_null", "business_tp", "route_cat", "mode_category", "stk_cate_tp_nm", "start_airport_cd", "end_airport_cd", "shpp_prvn_nm", "shpp_chnl") if c in pl.scan_parquet(prod_art / "test_core.parquet").collect_schema().names()]
        meta_base = pl.read_parquet(prod_art / "test_core.parquet", columns=te_core_cols)
        meta_base = meta_base.join(
            te_meta.select(["pkg_no", pl.col(lgs_col).cast(pl.String).alias("lgs_company_nm"), pl.col("pre_issue_hours").cast(pl.Float64)]),
            on="pkg_no", how="left", maintain_order="left",
        ).sort("pkg_no")
    else:
        tr_meta = pl.read_parquet(prod_art / "train_core.parquet", columns=tr_cols)

    frames: dict[str, pl.DataFrame] = {}
    for fam in families:
        if is_oof_reuse:
            sfx = "" if len(seeds) >= 2 else f"_seed{seeds[0]}"
            p = pred_dir / f"opt_{fam}_oof_{split_name}{sfx}.parquet"
            if not p.is_file():
                p = pred_dir / f"opt_{fam}_oof_{split_name}.parquet"
            frames[fam] = pl.read_parquet(p).sort("pkg_no")
        else:
            d_list = []
            for sd in seeds:
                p = pred_dir / f"{split_name}_{fam}_s{sd}.parquet"
                if p.is_file():
                    d_list.append(pl.read_parquet(p).sort("pkg_no"))
            if not d_list:
                raise FileNotFoundError(f"Missing predictions for {split_name}/{fam} in {pred_dir}")
            if len(d_list) == 1:
                frames[fam] = d_list[0]
            else:
                base_d = d_list[0]
                pre_arr = base_d["pre_issue_hours"].to_numpy().astype(np.float64)
                head_cols = [c for c in base_d.columns if c.startswith("pred_q")]
                avg_mu = np.mean([d["pred_mean"].to_numpy().astype(np.float64) for d in d_list], axis=0)
                avg_q = np.column_stack([np.mean([d[c].to_numpy().astype(np.float64) for d in d_list], axis=0) for c in head_cols])
                q90_idx = head_cols.index("pred_q90") if "pred_q90" in head_cols else -1
                mu_e, q_e = _enforce_grid_np(avg_mu, avg_q, pre_arr, q90_idx=q90_idx)
                upd = [pl.Series("pred_mean", mu_e)] + [pl.Series(c, q_e[:, j]) for j, c in enumerate(head_cols)]
                frames[fam] = base_d.with_columns(upd)

    if split_name != "full_test":
        meta_base = frames[families[0]].select("pkg_no").join(tr_meta, on="pkg_no", how="left", maintain_order="left")
        if "lgs_company_nm" not in meta_base.columns and "lgs_company_nm_str" in meta_base.columns:
            meta_base = meta_base.with_columns(pl.col("lgs_company_nm_str").cast(pl.String).alias("lgs_company_nm"))
    meta_full = _attach_optional_v5_risk_meta(prod_art, split_name, meta_base, prod_art / "v5_dev")
    return frames, meta_full


def _fit_apply_v5_pipeline(
    *,
    fc: dict[str, pl.DataFrame],
    mc: pl.DataFrame,
    ftg: dict[str, pl.DataFrame],
    mtg: pl.DataFrame,
    fe: dict[str, pl.DataFrame] | None = None,
    me: pl.DataFrame | None = None,
    use_mw: bool = False,
    cal_flags: dict[str, bool] | None = None,
    n_risk_rounds: int = 2,
    v5_risk_cfg: dict[str, Any],
    metric_cfg: dict[str, Any],
    cal_cfg: dict[str, Any],
    safety_floor_ontime: float = 0.905,
    safety_floor_severe: float = 0.027,
) -> dict[str, Any]:
    """Fit full V5 blend + base cal + V5-0c risk reshape + V4-2d + empirical safety floor cleanly."""
    flags = cal_flags or {"use_dow_reweight": False, "use_pre_issue_term": False, "use_bt_split": False, "use_asymmetric_tiers": False}
    fams = list(fc.keys())
    lgs_c = mc["lgs_company_nm"].to_numpy() if "lgs_company_nm" in mc.columns else fc[fams[0]]["lgs_company_nm"].to_numpy()
    lgs_tg = mtg["lgs_company_nm"].to_numpy() if "lgs_company_nm" in mtg.columns else ftg[fams[0]]["lgs_company_nm"].to_numpy()
    c_counts_c = {str(g): int((lgs_c == g).sum()) for g in np.unique(lgs_c)}
    c_counts_tg = {str(g): int((lgs_tg == g).sum()) for g in np.unique(lgs_tg)}
    targets = compute_carrier_targets_v9(c_counts_c, c_counts_tg, metric_cfg, cal_cfg)

    if use_mw and fe is not None and me is not None:
        blend_w = fit_multi_window_carrier_blend_weights(
            [fe, fc], [me["pay_time"], mc["pay_time"]], window_weights=(0.35, 0.65),
            gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500,
        )
        dfe = apply_carrier_blend_weights(fe, blend_w)
    else:
        blend_w = fit_carrier_shrinkage_blend_weights(
            fc, None, mc["pay_time"], gammas=(0.05, 0.2, 0.5, 1.5, 5.0), min_carrier_samples=500,
        )
        dfe = None

    dfc = apply_carrier_blend_weights(fc, blend_w)
    dft = apply_carrier_blend_weights(ftg, blend_w)

    if any(flags.values()):
        cal = fit_v5_calibrator(dfc, mc, mtg, metric_cfg, cal_cfg, v5_dec_cfg=flags)
        t0_c = apply_v5_calibrator(dfc, mc, cal)
        t0_t = apply_v5_calibrator(dft, mtg, cal)
        t0_e = apply_v5_calibrator(dfe, me, cal) if dfe is not None and me is not None else None
    else:
        cal = fit_calibrator(dfc, c_counts_tg, metric_cfg, cal_cfg, method="v10_emp")
        t0_c = apply_calibrator(dfc, cal)
        t0_t = apply_calibrator(dft, cal)
        t0_e = apply_calibrator(dfe, cal) if dfe is not None else None

    t_c_cur, t_t_cur = t0_c, t0_t
    resh = None
    if n_risk_rounds > 0:
        aux_h = {"df": dfe, "frames": fe, "meta": me, "t0": t0_e} if (dfe is not None and fe is not None and me is not None and t0_e is not None) else None
        resh, t_c_cur = fit_dual_boundary_risk_reshaper(
            df_fit=dfc, frames_fit=fc, meta_fit=mc, t0_fit=t0_c,
            targets=targets, v5_risk_cfg={**v5_risk_cfg, "n_rounds": n_risk_rounds},
            aux_hist=aux_h,
        )
        t_t_cur = apply_dual_boundary_risk_reshaper(dft, ftg, mtg, t0_t, resh)

    std_c = compute_5fam_divergence(fc)
    std_t = compute_5fam_divergence(ftg)
    ch_c = mc["shpp_chnl"].to_numpy()
    ch_t = mtg["shpp_chnl"].to_numpy()
    gpd_c = fit_carrier_gpd_params(dfc, xi_min=0.0, xi_max=0.45)
    bcal = fit_iso_density_bucket_calibrator(
        dfc, t_c_cur, std_c, ch_c, gpd_c, targets,
        n_buckets=4, solver="slsqp", rate_anchor="cal_emp_anchored", eta=0.05,
        penalty_weight=500.0, min_carrier_samples=10000,
        df_target_cov=dft, t0_target=t_t_cur, std_5fam_target=std_t, target_ch=ch_t,
    )
    bcal_safe = enforce_empirical_safety_floor(
        dfc, t_c_cur, std_c, ch_c, bcal,
        ontime_floor=safety_floor_ontime,
        severe_ceiling=safety_floor_severe,
        severe_hours=float(metric_cfg["severe_hours"]),
    )
    t_c_final = apply_iso_density_bucket_calibrator(dfc, t_c_cur, std_c, ch_c, bcal_safe)
    t_t_final = apply_iso_density_bucket_calibrator(dft, t_t_cur, std_t, ch_t, bcal_safe)
    return {
        "blend": blend_w,
        "cal": cal,
        "reshaper": resh,
        "bcal": bcal_safe,
        "dfc": dfc,
        "dft": dft,
        "t0_t": t0_t,
        "t_c_final": t_c_final,
        "t_t_final": t_t_final,
        "targets": targets,
    }


def audit_v5_prod_submission(
    *,
    sub_csv: Path,
    df_ft: pl.DataFrame,
    meta_ft: pl.DataFrame,
    t_ft_final: np.ndarray,
    df_cal: pl.DataFrame,
    t_cal_final: np.ndarray,
    cold_report: dict[str, Any],
    censor_report: dict[str, Any],
    cfg: dict[str, Any],
    t0_ft: np.ndarray | None = None,
    expected_rows: int | None = 911415,
    strict_privacy: bool = True,
    root_dir: Path = ROOT,
) -> dict[str, Any]:
    """Execute Stage V5-4 8+1 Hard Audit on candidate production submission."""
    audit_cfg = dict(cfg.get("v5_prod", {}).get("audit_gates", {}))
    metric_cfg = cfg["metric"]
    max_hours = float(cfg["data_contract"]["max_pred_hours"])
    min_rem = float(cfg["calibration"]["min_rem_hours"])

    raw_bytes = sub_csv.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    header = raw_bytes.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    df_sub = pl.read_csv(sub_csv, schema={"pkg_no": pl.Utf8, "pred_hours": pl.Float64})

    pkg_sub = df_sub["pkg_no"].to_numpy()
    pkg_ft = df_ft["pkg_no"].to_numpy()
    p_sub = df_sub["pred_hours"].to_numpy().astype(np.float64)
    pre_ft = df_ft["pre_issue_hours"].to_numpy().astype(np.float64)
    q90_ft = df_ft["pred_q90"].to_numpy().astype(np.float64)
    q97_raw_ft = df_ft["pred_q97"].to_numpy().astype(np.float64)

    # Check 1: Row count, uniqueness, exact ID order/set
    c1_rows = (expected_rows is None or df_sub.height == int(expected_rows)) and (df_sub.height == df_ft.height)
    c1_uniq = (df_sub["pkg_no"].n_unique() == df_sub.height) and np.array_equal(pkg_sub, pkg_ft)

    # Check 2: Physical bounds (finite, strictly > pre, > 0, < max_pred_hours)
    c2_finite = bool(np.isfinite(p_sub).all())
    viol_le_pre = int(np.sum((p_sub <= pre_ft) | (p_sub <= 0.0)))
    viol_ge_max = int(np.sum(p_sub >= max_hours))
    viol_floor = int(np.sum(p_sub + 1e-6 < np.maximum(pre_ft + min_rem, 0.5)))

    # Check 3: Format hygiene (UTF-8 without BOM + exact header)
    c3_hygiene = (not has_bom) and (header == "pkg_no,pred_hours")

    # Check 4: Zero violations on empirical calibration source
    y_cal = df_cal["y_total_hours"].to_numpy().astype(np.float64)
    lgs_cal = df_cal["lgs_company_nm"].to_numpy()
    ontime_tgt = float(metric_cfg["ontime_target"])
    sev_h = float(metric_cfg["severe_hours"])
    sev_lim = float(metric_cfg["severe_limit"])
    ontime_viol, severe_viol = 0, 0
    cal_carrier_stats: dict[str, dict[str, Any]] = {}
    for g in sorted(set(lgs_cal.tolist())):
        mg = lgs_cal == g
        yg, tg = y_cal[mg], t_cal_final[mg]
        rg = float(np.mean(yg <= tg))
        sg = float(np.mean((yg - tg) > sev_h))
        if rg < ontime_tgt:
            ontime_viol += 1
        if sg > sev_lim:
            severe_viol += 1
        cal_carrier_stats[str(g)] = {"n": int(mg.sum()), "r_g": round(rg, 5), "s_g": round(sg, 5), "T_mean": round(float(np.mean(tg)), 4)}

    # Check 5: Mean plausibility vs raw Q90 proxy
    mean_margin = float(np.mean(p_sub) - np.mean(q90_ft))
    min_margin = float(audit_cfg.get("min_mean_margin_vs_oracle", 10.0))

    # Check 6: Cold-start & LSP_0001 channel plausibility
    lgs_ft = df_ft["lgs_company_nm"].to_numpy()
    ch_ft = meta_ft["shpp_chnl"].to_numpy()
    lsp1_ok = True
    lsp1_diag: dict[str, Any] = {}
    m_lsp1_226 = (lgs_ft == "LSP_0001") & (ch_ft == 226)
    m_lsp1_51 = (lgs_ft == "LSP_0001") & (ch_ft == 51)
    if np.any(m_lsp1_226):
        p90_226 = float(np.quantile(p_sub[m_lsp1_226], 0.90))
        lsp1_diag["LSP_0001_chnl_226_p90"] = round(p90_226, 3)
        lsp1_ok = lsp1_ok and (p90_226 <= float(audit_cfg.get("max_lsp1_ch226_p90_ceiling", 400.0)))
    if np.any(m_lsp1_51):
        p90_51 = float(np.quantile(p_sub[m_lsp1_51], 0.90))
        lsp1_diag["LSP_0001_chnl_51_p90"] = round(p90_51, 3)
        lsp1_ok = lsp1_ok and (p90_51 >= float(audit_cfg.get("min_lsp1_ch51_p90_floor", 185.0)))

    # Check 7: Carrier drift bound (vs calibration mean, respecting TV exemption)
    max_drift_pct = float(audit_cfg.get("max_drift_pct", 15.0))
    tv_thresh = float(cfg["calibration"].get("tv_exemption_threshold", 0.20))
    tv_map = censor_report.get("tv_by_carrier", {})
    drift_viols: list[str] = []
    ft_carrier_stats: dict[str, dict[str, Any]] = {}
    for g in sorted(set(lgs_ft.tolist())):
        mg = lgs_ft == g
        t_mean_ft = float(np.mean(p_sub[mg]))
        t_mean_cal = float(cal_carrier_stats.get(str(g), {}).get("T_mean", t_mean_ft))
        drift = abs(t_mean_ft - t_mean_cal) / max(t_mean_cal, 1.0) * 100.0
        tv_val = float(tv_map.get(str(g), {}).get("tv_max", censor_report.get(str(g), {}).get("max_tv", 0.0)))
        if drift > max_drift_pct and tv_val <= tv_thresh and str(g) in cal_carrier_stats:
            drift_viols.append(f"{g}:{drift:.2f}%")
        ft_carrier_stats[str(g)] = {"n": int(mg.sum()), "T_mean": round(t_mean_ft, 4), "drift_pct_vs_cal": round(drift, 3), "tv": round(tv_val, 4)}

    # Check 8 (V5 New Hard Gate): Zero -24h blind-clip stacking relative to calibrated t0 + Asymmetric large-carrier margins
    ref_t0 = np.asarray(t0_ft, dtype=np.float64) if t0_ft is not None else q97_raw_ft
    shift_vs_t0 = p_sub - ref_t0
    clip_thresh = float(audit_cfg.get("zero_blind_clip_shift_hours", -24.5))
    frac_deep_neg = float(np.mean(shift_vs_t0 <= clip_thresh))
    zero_blind_clip_ok = frac_deep_neg <= 0.005
    asym_margin_ok = all(
        (st["r_g"] >= 0.903 and st["s_g"] <= 0.028)
        for st in cal_carrier_stats.values()
        if st["n"] >= 15000
    )

    # Check 9 (+1): Repository privacy & isolation
    if strict_privacy:
        privacy_ok, privacy_detail = _audit_repository_privacy(root_dir)
    else:
        privacy_ok, privacy_detail = True, {"skipped": True}

    checks = {
        "check1_rows_and_ids": bool(c1_rows and c1_uniq),
        "check2_physical_bounds": bool(c2_finite and viol_le_pre == 0 and viol_ge_max == 0 and viol_floor == 0),
        "check3_format_hygiene": bool(c3_hygiene),
        "check4_zero_cal_violations": bool(ontime_viol == 0 and severe_viol == 0),
        "check5_mean_plausibility": bool(mean_margin >= min_margin),
        "check6_cold_start_and_lsp1": bool(lsp1_ok),
        "check7_carrier_drift_bound": bool(len(drift_viols) == 0),
        "check8_zero_blind_clip_and_asym_safety": bool(zero_blind_clip_ok and asym_margin_ok),
        "check9_privacy_and_isolation": bool(privacy_ok),
    }
    all_pass = all(checks.values())
    return {
        "audited_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": compute_sha256(sub_csv),
        "all_8plus1_passed": all_pass,
        "checks": checks,
        "details": {
            "n_rows": df_sub.height,
            "viol_le_pre": viol_le_pre,
            "viol_ge_max": viol_ge_max,
            "viol_floor": viol_floor,
            "cal_ontime_violations": ontime_viol,
            "cal_severe_violations": severe_viol,
            "mean_pred_hours": round(float(np.mean(p_sub)), 4),
            "mean_margin_vs_q90": round(mean_margin, 4),
            "min_shift_vs_t0": round(float(np.min(shift_vs_t0)), 4),
            "frac_shift_le_clip_thresh": round(frac_deep_neg, 6),
            "min_shift_vs_raw_q97": round(float(np.min(p_sub - q97_raw_ft)), 4),
            "drift_violations": drift_viols,
            "lsp1_diag": lsp1_diag,
            "cold_start_summary": cold_report.get("summary") or {
                k: cold_report.get(k)
                for k in ("n_total", "n_cold_eligible", "n_triggered_lifted", "global_me_before", "global_me_after", "global_me_delta")
                if k in cold_report
            },
            "censor_report": censor_report,
            "cal_carrier_stats": cal_carrier_stats,
            "ft_carrier_stats": ft_carrier_stats,
            "privacy_detail": privacy_detail,
        },
    }


def _backup_prod_to_drive(cfg: dict[str, Any], prod_art: Path, prod_sub: Path) -> None:
    if not str(cfg.get("paths", {}).get("drive_checkpoint_dir", "")).strip():
        return
    try:
        push_checkpoints(cfg)
    except Exception as exc:
        print(f"[WARN] Drive checkpoint push skipped: {exc}", flush=True)


def run_v5_prod_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    if args.phase == "all" and (not getattr(args, "in_process", False)):
        cfg = load_config(args.config)
        winner_rec = resolve_v5_winner_recipe(cfg, ROOT)
        families = list(winner_rec["selected_families"])
        res_fam = next((f for f in families if _is_res_family(f)), None)
        non_res_fams = [f for f in families if f != res_fam]
        do_g1 = bool(cfg["v5_prod"].get("g1_uncensored_ab_test", True)) and (not args.skip_g1)
        base_cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--config", args.config,
            "--base-art-dir", args.base_art_dir,
            "--v5-oof-dir", args.v5_oof_dir,
            "--v4-oof-dir", args.v4_oof_dir,
            "--in-process",
        ]
        if args.skip_g1:
            base_cmd.append("--skip-g1")
        if not args.skip_existing:
            base_cmd.append("--no-skip-existing")
        phases_seq: list[list[str]] = [[*base_cmd, "--phase", "prepare"]]
        if do_g1:
            phases_seq.append([*base_cmd, "--phase", "g1-uncens"])
        for fam in non_res_fams:
            phases_seq.append([*base_cmd, "--phase", "train-fam", "--family", fam])
        if res_fam is not None:
            phases_seq.append([*base_cmd, "--phase", "train-fam", "--family", res_fam])
        phases_seq.append([*base_cmd, "--phase", "infer-audit"])
        for cmd in phases_seq:
            print(f"[V5-4 ORCHESTRATOR] Running: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
        paths = resolve_runtime_paths(cfg, ROOT)
        sum_json = paths["artifacts_dir"] / "v5_prod_summary.json"
        return json.loads(sum_json.read_text(encoding="utf-8"))

    t0 = time.time()
    cfg = load_config(args.config)
    hw = probe_hardware()
    init_workspace(cfg)
    paths = resolve_runtime_paths(cfg, ROOT)
    prod_art = paths["artifacts_dir"]
    prod_sub = paths["submissions_dir"]
    base_art = ROOT / args.base_art_dir
    v5_oof_dir = ROOT / args.v5_oof_dir
    v4_oof_dir = ROOT / args.v4_oof_dir

    _restore_prod_caches_from_drive(cfg, base_art, v5_oof_dir, v4_oof_dir, prod_art)
    mapped = prepare_v5_prod_workspace(cfg, base_art, v5_oof_dir, prod_art, prod_sub, v4_oof_dir=v4_oof_dir)
    winner_rec = resolve_v5_winner_recipe(cfg, ROOT)
    families = list(winner_rec["selected_families"])
    seeds = _resolve_seed_list(cfg, winner_rec["seed_mode"])
    two_seed_set = _resolve_two_seed_set(cfg, families, winner_rec)
    v5_prod_cfg = cfg["v5_prod"]
    do_g1 = bool(v5_prod_cfg.get("g1_uncensored_ab_test", True)) and not args.skip_g1
    has_v4_fam = any(f.startswith("v4_") for f in families)

    print(f"[V5-4 START] hw={hw} | winner_src={winner_rec['source']} | fams={families} | seeds={seeds} | two_seed_set={sorted(two_seed_set)} | do_g1={do_g1}", flush=True)
    print(f"[V5-4 WORKSPACE] {mapped}", flush=True)

    # 1. Prepare features, spatial_oof_{v5,v4}, and stage_aux_v5 for full_test (+ val_*_uncens if do_g1)
    if args.phase in ("all", "prepare", "g1-uncens"):
        _run_prepare_full_and_uncens(cfg, prod_art, build_uncens=do_g1, build_v4_spatial=has_v4_fam)
        _backup_prod_to_drive(cfg, prod_art, prod_sub)
        if args.phase == "prepare":
            return {"phase": "prepare", "status": "OK"}

    tree_base = _resolve_tree_base_for_res(cfg, families)
    res_fam = next((f for f in families if _is_res_family(f)), None)
    has_res = res_fam is not None
    non_res_fams = [f for f in families if f != res_fam]

    # 2. G1 Uncensored Isomorphic Pre-validation & Selection
    g1_report: dict[str, Any] = {"enabled": do_g1, "selected_cal_split": "val_main", "selected_clean_split": "val_clean"}
    if args.phase in ("all", "g1-uncens") and do_g1:
        print("\n=== G1 ISOMORPHIC UNCENSORED CALIBRATION A/B PRE-TEST ===", flush=True)
        unc_dir = prod_art / "v5_oof_uncens"
        unc_val_tmp = unc_dir / "val_tmp"
        # Use single seed[0] fast isomorphic check on val_clean_uncens & val_main_uncens
        s_g1 = seeds[0]
        for sp_u in ("val_clean_uncens", "val_main_uncens"):
            for fam in non_res_fams:
                _train_split_family_seed(
                    cfg, sp_u, fam, s_g1,
                    unc_dir / f"{sp_u}_{fam}_s{s_g1}.parquet",
                    val_npz_path=unc_val_tmp / f"{sp_u}_{fam}_s{s_g1}_val.npz",
                    save_val_for_res=(has_res and fam in tree_base),
                    skip_existing=True,
                )
            if has_res and res_fam is not None:
                _train_split_res_carrier(
                    cfg, sp_u, tree_base, unc_dir, unc_val_tmp, s_g1,
                    tuple(v5_prod_cfg.get("res_carrier_target_carriers", ())),
                    skip_existing=True,
                    res_family=res_fam,
                )
            _backup_prod_to_drive(cfg, prod_art, prod_sub)

        fc_cens, mc_cens = _assemble_split_frames(prod_art / "v5_oof_reuse", "val_clean", families, [s_g1], prod_art, is_oof_reuse=True)
        fc_unc, mc_unc = _assemble_split_frames(unc_dir, "val_clean_uncens", families, [s_g1], prod_art, is_oof_reuse=False)
        fm_unc, mm_unc = _assemble_split_frames(unc_dir, "val_main_uncens", families, [s_g1], prod_art, is_oof_reuse=False)
        max_h = float(cfg["data_contract"]["max_pred_hours"])
        cal_cfg = {**cfg["calibration"], "max_pred_hours": max_h}
        scorer = ROOT / cfg["paths"]["score_script"]
        truth_m = prod_art / "val_main_truth.csv"
        tmp_sc = prod_art / "tmp_g1"
        tmp_sc.mkdir(parents=True, exist_ok=True)

        pipe_A = _fit_apply_v5_pipeline(
            fc=fc_cens, mc=mc_cens, ftg=fm_unc, mtg=mm_unc,
            use_mw=False, cal_flags=winner_rec["v5_0b_winner_flags"],
            n_risk_rounds=int(winner_rec["best_risk_n_rounds"]),
            v5_risk_cfg=cfg["v5_s0"]["risk_reshape"], metric_cfg=cfg["metric"], cal_cfg=cal_cfg,
            safety_floor_ontime=float(v5_prod_cfg["emp_safety_floor_ontime"]),
            safety_floor_severe=float(v5_prod_cfg["emp_safety_floor_severe"]),
        )
        res_A = _score_and_diag("v5_s4_g1_A_cens_to_uncens", "val_main_uncens", pipe_A["dft"], mm_unc, pipe_A["t_t_final"], truth_m, scorer, cfg["metric"], tmp_sc, max_h)

        pipe_B = _fit_apply_v5_pipeline(
            fc=fc_unc, mc=mc_unc, ftg=fm_unc, mtg=mm_unc,
            use_mw=False, cal_flags=winner_rec["v5_0b_winner_flags"],
            n_risk_rounds=int(winner_rec["best_risk_n_rounds"]),
            v5_risk_cfg=cfg["v5_s0"]["risk_reshape"], metric_cfg=cfg["metric"], cal_cfg=cal_cfg,
            safety_floor_ontime=float(v5_prod_cfg["emp_safety_floor_ontime"]),
            safety_floor_severe=float(v5_prod_cfg["emp_safety_floor_severe"]),
        )
        res_B = _score_and_diag("v5_s4_g1_B_uncens_to_uncens", "val_main_uncens", pipe_B["dft"], mm_unc, pipe_B["t_t_final"], truth_m, scorer, cfg["metric"], tmp_sc, max_h)
        shutil.rmtree(tmp_sc, ignore_errors=True)

        min_gain = float(v5_prod_cfg.get("g1_ab_min_gain_hours", 0.02))
        b_valid = res_B["official"]["pen_ontime"] == 0.0 and res_B["official"]["pen_severe"] == 0.0
        a_valid = res_A["official"]["pen_ontime"] == 0.0 and res_A["official"]["pen_severe"] == 0.0
        use_g1 = bool(b_valid and ((not a_valid) or (res_B["official"]["A"] <= res_A["official"]["A"] - min_gain)))
        g1_report.update({
            "A_cens_fit": res_A,
            "B_uncens_fit": res_B,
            "use_g1_uncensored_calibration": use_g1,
            "selected_cal_split": "val_main_uncens" if use_g1 else "val_main",
            "selected_clean_split": "val_clean_uncens" if use_g1 else "val_clean",
        })
        (prod_art / "g1_ab_report.json").write_text(json.dumps(g1_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[G1 A/B RESULT] A(cens)={res_A['official']['A']:.4f} (sev={res_A['official']['pen_severe']:.4f}) vs "
            f"B(uncens)={res_B['official']['A']:.4f} (sev={res_B['official']['pen_severe']:.4f}) -> use_g1={use_g1}",
            flush=True,
        )
        if args.phase == "g1-uncens":
            return g1_report
    elif (prod_art / "g1_ab_report.json").is_file():
        g1_report = json.loads((prod_art / "g1_ab_report.json").read_text(encoding="utf-8"))

    # 3. Full-data (5.26M) Production Training on full_test
    ft_dir = prod_art / "full_test_preds_v5"
    ft_val_tmp = ft_dir / "val_tmp"
    if args.phase in ("all", "train-fam"):
        print("\n=== FULL 5.26M PRODUCTION MODEL TRAINING (full_test) ===", flush=True)
        train_fams = [args.family] if (args.phase == "train-fam" and args.family and not _is_res_family(args.family)) else non_res_fams
        for fam in train_fams:
            fam_seeds = seeds if (winner_rec["seed_mode"] == "two_seed" and fam in two_seed_set) else [seeds[0]]
            for s_idx, sd in enumerate(fam_seeds):
                _train_split_family_seed(
                    cfg, "full_test", fam, sd,
                    ft_dir / f"full_test_{fam}_s{sd}.parquet",
                    val_npz_path=ft_val_tmp / f"full_test_{fam}_s{sd}_val.npz",
                    save_val_for_res=(has_res and fam in tree_base and s_idx == 0),
                    skip_existing=bool(args.skip_existing),
                )
            _backup_prod_to_drive(cfg, prod_art, prod_sub)
        if has_res and res_fam is not None and (args.phase == "all" or args.family is None or _is_res_family(args.family)):
            _train_split_res_carrier(
                cfg, "full_test", tree_base, ft_dir, ft_val_tmp, seeds[0],
                tuple(v5_prod_cfg.get("res_carrier_target_carriers", ())),
                skip_existing=bool(args.skip_existing),
                res_family=res_fam,
            )
            _backup_prod_to_drive(cfg, prod_art, prod_sub)
        if args.phase == "train-fam":
            return {"phase": "train-fam", "status": "OK"}

    # 4. Production Inference + Calibration + V4-1b + V4-1a + 8+1 Audit
    print("\n=== STAGE V5-4 PRODUCTION CALIBRATION, GUARDS & 8+1 AUDIT ===", flush=True)
    cal_split = str(g1_report.get("selected_cal_split", "val_main"))
    use_unc = cal_split.endswith("_uncens")
    if use_unc and (prod_art / "v5_oof_uncens").is_dir():
        fc_cal, mc_cal = _assemble_split_frames(prod_art / "v5_oof_uncens", cal_split, families, [seeds[0]], prod_art, is_oof_reuse=False)
    else:
        cal_split = "val_main"
        fc_cal, mc_cal = _assemble_split_frames(prod_art / "v5_oof_reuse", "val_main", families, seeds, prod_art, is_oof_reuse=True)

    fe_cal, me_cal = (
        _assemble_split_frames(prod_art / "v5_oof_reuse", "val_clean", families, seeds, prod_art, is_oof_reuse=True)
        if winner_rec["use_multi_window"]
        else (None, None)
    )
    _ensure_target_features_for_censoring(cfg, prod_art, [cal_split, "full_test"])
    ft_frames, meta_ft = _assemble_split_frames(ft_dir, "full_test", families, seeds, prod_art, is_oof_reuse=False)

    max_h = float(cfg["data_contract"]["max_pred_hours"])
    cal_cfg = {**cfg["calibration"], "max_pred_hours": max_h}
    pipe = _fit_apply_v5_pipeline(
        fc=fc_cal, mc=mc_cal, ftg=ft_frames, mtg=meta_ft,
        fe=fe_cal, me=me_cal, use_mw=bool(winner_rec["use_multi_window"]),
        cal_flags=winner_rec["v5_0b_winner_flags"],
        n_risk_rounds=int(winner_rec["best_risk_n_rounds"]),
        v5_risk_cfg=cfg["v5_s0"]["risk_reshape"], metric_cfg=cfg["metric"], cal_cfg=cal_cfg,
        safety_floor_ontime=float(v5_prod_cfg["emp_safety_floor_ontime"]),
        safety_floor_severe=float(v5_prod_cfg["emp_safety_floor_severe"]),
    )
    t_ft = pipe["t_t_final"]

    # V4-1b: censoring transfer report & adjustment (debias_scale=0.0, tv=0.20 -> zero modification + audit TV table)
    _, censor_rep = _adjust_calibrator_for_censoring_transfer(
        calibrator=pipe["cal"],
        df_vm=pipe["dfc"],
        df_blend_test=pipe["dft"],
        art=prod_art,
        tv_exemption_threshold=float(cal_cfg.get("tv_exemption_threshold", 0.20)),
        debias_scale=float(cal_cfg.get("censoring_debias_scale", 0.0)),
        src_split=cal_split,
        dst_split="full_test",
    )

    # V4-1a: cold-start epistemic shield
    guard_cfg = _normalize_guard_cfg(cal_cfg.get("cold_start_guard", {}))
    if bool(guard_cfg.get("enabled", True)):
        tr_meta_cold = pl.read_parquet(
            prod_art / "train_core.parquet",
            columns=["pkg_no", "lgs_company_nm_str", "shpp_chnl", "mode_category", "route_cat", "start_airport_cd", "end_airport_cd", "sign_time", "pre_issue_hours", "y_total_hours"],
        )
        priors = fit_cold_start_priors(
            tr_meta_cold,
            cutoff_dt=datetime.fromisoformat(cfg["splits"]["full_train_cutoff"]),
            min_rem_hours=float(cal_cfg["min_rem_hours"]),
            min_route_samples=int(guard_cfg.get("min_route_samples", 30)),
        )
        t_ft, cold_rep = apply_cold_start_guard(meta_ft, t_ft, priors, guard_cfg=guard_cfg, max_pred_hours=max_h)
    else:
        cold_rep = {"summary": {"enabled": False}}

    floor_ft = np.maximum(pipe["dft"]["pre_issue_hours"].to_numpy().astype(np.float64) + float(cal_cfg["min_rem_hours"]), 0.5)
    t_ft = np.clip(t_ft, floor_ft, max_h - 1e-4)

    sub_csv = prod_sub / "pred_f4.csv"
    df_sub_out = pl.DataFrame({"pkg_no": pipe["dft"]["pkg_no"], "pred_hours": np.round(t_ft, 6)})
    # Write UTF-8 without BOM
    df_sub_out.write_csv(sub_csv)
    sub_sha = compute_sha256(sub_csv)

    applied_json = prod_art / "calibration_params_prod_applied.json"
    applied_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "submission_csv": str(sub_csv),
        "submission_sha256": sub_sha,
        "cal_split": cal_split,
        "winner_recipe": winner_rec,
        "g1_report": g1_report,
        "censor_report": censor_rep,
        "cold_start_summary": cold_rep.get("summary") or {
            k: cold_rep.get(k)
            for k in ("n_total", "n_cold_eligible", "n_triggered_lifted", "global_me_before", "global_me_after", "global_me_delta")
            if k in cold_rep
        },
        "safety_floor": {
            "ontime_floor": float(v5_prod_cfg["emp_safety_floor_ontime"]),
            "severe_ceiling": float(v5_prod_cfg["emp_safety_floor_severe"]),
        },
        "v4_2d_params": pipe["bcal"].get("bucket_spec", {}),
        "v4_2d_carrier_deltas": pipe["bcal"].get("carrier_deltas", {}),
        "v4_2d_carrier_diagnostics": pipe["bcal"].get("carrier_diagnostics", {}),
        "risk_n_rounds": int(winner_rec["best_risk_n_rounds"]),
    }
    applied_json.write_text(json.dumps(applied_payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    audit_rep = audit_v5_prod_submission(
        sub_csv=sub_csv,
        df_ft=pipe["dft"],
        meta_ft=meta_ft,
        t_ft_final=t_ft,
        df_cal=pipe["dfc"],
        t_cal_final=pipe["t_c_final"],
        cold_report=cold_rep,
        censor_report=censor_rep,
        cfg=cfg,
        t0_ft=pipe["t0_t"],
        expected_rows=int(cfg["data_contract"]["expected_test_rows"]),
        strict_privacy=True,
        root_dir=ROOT,
    )
    audit_json = prod_art / "submission_audit.json"
    audit_json.write_text(json.dumps(audit_rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "hardware": hw,
        "cal_split": cal_split,
        "submission_sha256": sub_sha,
        "all_8plus1_passed": bool(audit_rep["all_8plus1_passed"]),
        "checks": audit_rep["checks"],
        "gate_status": "STAGE_V5_4_READY" if audit_rep["all_8plus1_passed"] else "STAGE_V5_4_AUDIT_FAIL",
    }
    sum_json = prod_art / "v5_prod_summary.json"
    sum_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_tar = prod_art / "v5_prod_bundle.tar.gz"
    with tarfile.open(bundle_tar, "w:gz") as tf:
        tf.add(sub_csv, arcname="submissions/v5_prod/pred_f4.csv")
        for fp in (audit_json, applied_json, sum_json):
            tf.add(fp, arcname=f"artifacts/v5_prod/{fp.name}")
        if (prod_art / "g1_ab_report.json").is_file():
            tf.add(prod_art / "g1_ab_report.json", arcname="artifacts/v5_prod/g1_ab_report.json")

    _backup_prod_to_drive(cfg, prod_art, prod_sub)
    print(
        f"\n[{summary['gate_status']}] sha256={sub_sha[:12]} | checks={audit_rep['checks']} | bundle={bundle_tar}",
        flush=True,
    )
    if not audit_rep["all_8plus1_passed"]:
        det = audit_rep.get("details", {})
        diag_brief = {
            k: det.get(k)
            for k in (
                "lsp1_diag",
                "frac_shift_le_clip_thresh",
                "min_shift_vs_t0",
                "min_shift_vs_raw_q97",
                "mean_pred_hours",
                "mean_margin_vs_q90",
                "cal_ontime_violations",
                "cal_severe_violations",
                "drift_violations",
                "cal_carrier_stats",
                "ft_carrier_stats",
            )
            if k in det
        }
        print(f"[AUDIT FAIL DETAILS] {json.dumps(diag_brief, ensure_ascii=False)}", flush=True)
        raise RuntimeError(f"Stage V5-4 8+1 Hard Audit failed: {audit_rep['checks']}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage V5-4 Production Retraining, G1 Isomorphic Calibration & 8+1 Audit")
    ap.add_argument("--config", default="configs/exp_v5_prod.yaml")
    ap.add_argument("--phase", default="all", choices=["all", "prepare", "g1-uncens", "train-fam", "infer-audit"])
    ap.add_argument("--family", default=None)
    ap.add_argument("--base-art-dir", default="artifacts")
    ap.add_argument("--v5-oof-dir", default="artifacts/v5_oof")
    ap.add_argument("--v4-oof-dir", default="artifacts/v4_oof")
    ap.add_argument("--skip-g1", action="store_true")
    ap.add_argument("--in-process", action="store_true", help="Run --phase all in a single process instead of subprocess isolation")
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.set_defaults(skip_existing=True)
    args = ap.parse_args()
    run_v5_prod_pipeline(args)


if __name__ == "__main__":
    main()
