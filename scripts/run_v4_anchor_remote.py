"""Build an isolated 08-16 pre-early OOF anchor on the Colab NVMe workspace.

This never changes v4_base or the active training source. It reuses only the
read-only core Parquets from v4_base and writes every new artifact to v4_anchor.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import yaml

from src.stage_agg import build_all_stage_snapshots_for_cutoff
from src.sync_checkpoint import compute_sha256, load_config

WORK = Path("/content/work_f4")
BASE = WORK / "artifacts/v4_base"
ANCHOR = WORK / "artifacts/v4_anchor"
CUTOFF = "2026-08-16 00:00:00"
END = "2026-08-24 23:59:59"


def run(*args: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK)
    subprocess.run([sys.executable, "-u", *args], cwd=WORK, env=env, check=True)


def main() -> None:
    if not WORK.is_dir() or not BASE.is_dir():
        raise RuntimeError("Expected Colab NVMe work_f4/v4_base workspace")
    os.chdir(WORK)
    cfg = deepcopy(load_config("configs/exp_v4_base.yaml"))
    cfg["project"]["name"] = "shein-f4-v4-anchor-0816"
    cfg["paths"]["artifacts_dir"] = "artifacts/v4_anchor"
    cfg["paths"]["models_dir"] = "artifacts/v4_anchor/models"
    cfg["paths"]["submissions_dir"] = "submissions/v4_anchor"
    cfg["paths"]["figures_dir"] = "report/figures/v4_anchor"
    cfg["opt_v2"]["spatial_cache_subdir"] = "spatial_oof_anchor_0816"
    original_splits = cfg["splits"]
    cfg["splits"] = {
        "mature_cdf_start": "2026-08-01 00:00:00",
        "mature_cdf_end": "2026-08-15 23:59:59",
        "val_early": {"cutoff": CUTOFF, "val_start": CUTOFF, "val_end": END},
        "full_train_cutoff": "2026-09-21 00:00:00",
    }
    ANCHOR.mkdir(parents=True, exist_ok=True)
    for name in ("train_core.parquet", "test_core.parquet", "stage_events_clean.parquet",
                 "category_maps.json", "post_no_map.parquet", "data_profile.json"):
        source = BASE / name
        target = ANCHOR / name
        if not source.is_file():
            raise FileNotFoundError(source)
        if not target.exists():
            target.symlink_to(source)
        if not target.is_symlink() or target.resolve() != source.resolve():
            raise RuntimeError(f"Anchor core asset was not linked to V4 base: {target}")
    config_path = ANCHOR / "anchor_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # Count actual labels visible at anchor issuance; no future labels enter fit.
    core = pl.scan_parquet(BASE / "train_core.parquet").select(
        "pay_time", "sign_time", "lgs_company_nm_str", "pkg_no"
    ).collect()
    t = datetime.fromisoformat(CUTOFF)
    observed = core.filter((pl.col("pay_time") < t) & (pl.col("sign_time") < t))
    counts = observed.group_by("lgs_company_nm_str").len().sort("lgs_company_nm_str")
    counts.write_csv(ANCHOR / "anchor_visible_carriers.csv")
    if observed.height < 1000 or counts.height != 8:
        raise RuntimeError(f"Anchor has inadequate observed-label support: n={observed.height}, groups={counts.height}")
    print(f"[ANCHOR SUPPORT] visible labels={observed.height}; per carrier: {counts.to_dicts()}", flush=True)
    del core, observed

    run("-m", "src.split_and_ipcw", "--config", str(config_path))
    # features.py builds its split-spec list eagerly, even when only early is requested.
    # Restore the original clean/main definitions in this isolated config only.
    cfg["splits"]["val_clean"] = original_splits["val_clean"]
    cfg["splits"]["val_main"] = original_splits["val_main"]
    config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    # Stage events are read only. Compute only the new cutoff's causal snapshots.
    events = pl.read_parquet(BASE / "stage_events_clean.parquet")
    snapshots = build_all_stage_snapshots_for_cutoff(events, t, ANCHOR / "stage_snaps", "val_early")
    (ANCHOR / "hist_stage_stats_manifest.json").write_text(
        json.dumps({"val_early": {k: str(v) for k, v in snapshots.items()}}, indent=2), encoding="utf-8")
    run("-m", "src.features", "--config", str(config_path), "--splits", "val_early")
    run("-m", "src.train_opt_suite", "--config", str(config_path),
        "--families", "xgb,xgb_log,xgb_aft,nn,cat", "--splits", "val_early",
        "--save-per-seed", "--skip-existing")

    # Keep the legacy val_early output as the mapped source and publish anchor aliases.
    for family in ("xgb", "xgb_log", "xgb_aft", "nn", "cat"):
        for suffix in ("", "_seed2026", "_seed2027"):
            source = ANCHOR / f"opt_{family}_oof_val_early{suffix}.parquet"
            target = ANCHOR / f"opt_{family}_oof_val_anchor{suffix}.parquet"
            if not source.is_file():
                raise FileNotFoundError(source)
            if not target.exists():
                target.symlink_to(source)
            if target.resolve() != source.resolve():
                raise RuntimeError(f"Anchor alias mismatch: {target}")
    truth = ANCHOR / "val_early_truth.csv"
    alias = ANCHOR / "val_anchor_truth.csv"
    if not alias.exists():
        alias.symlink_to(truth)
    if alias.resolve() != truth.resolve():
        raise RuntimeError("Anchor truth alias mismatch")
    manifest = {"target_split": "val_anchor", "cutoff": CUTOFF, "val_start": CUTOFF,
                "val_end": END, "visible_labels": int(counts["len"].sum()),
                "truth_sha256": compute_sha256(truth), "config_sha256": compute_sha256(config_path),
                "created_utc": datetime.now(timezone.utc).isoformat()}
    (ANCHOR / "anchor_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    private = Path(cfg["paths"]["drive_checkpoint_dir"]) / "anchor"
    if not os.path.ismount(Path(cfg["paths"]["drive_mount_root"]).parent):
        raise RuntimeError("Private Google Drive is not mounted; anchor has not been backed up")
    private.mkdir(parents=True, exist_ok=True)
    for source in [ANCHOR / "anchor_manifest.json", ANCHOR / "anchor_visible_carriers.csv", truth,
                   *ANCHOR.glob("opt_*_oof_val_early*.parquet")]:
        target = private / source.name
        shutil.copy2(source, target)
        if compute_sha256(target) != compute_sha256(source):
            raise RuntimeError(f"Private anchor backup digest mismatch: {source.name}")
    print(f"[ANCHOR READY] {manifest}", flush=True)


if __name__ == "__main__":
    main()
