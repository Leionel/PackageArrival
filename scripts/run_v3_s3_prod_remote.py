"""Colab 远端 Stage V3-3 生产固化执行脚本（full_test 特征补齐 + 2-seed 5 家族 OOF + v10_emp 校准 + 全量 5.27M 重训与 7 项提交审计）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

UPSTREAM_ITEMS = (
    "train_core.parquet",
    "test_core.parquet",
    "stage_events_clean.parquet",
    "stage_snaps",
    "hist_stage_stats_manifest.json",
    "split_ipcw_val_clean.parquet",
    "split_ipcw_val_main.parquet",
    "split_ipcw_full.parquet",
    "val_clean_truth.csv",
    "val_main_truth.csv",
    "category_maps.json",
    "post_no_map.parquet",
    "data_profile.json",
    "feature_manifest.json",
    "features",
    "spatial_oof_v2",
    "aft_cache",
)


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"Command failed (rc={rc}): {' '.join(cmd)}")


def prepare_symlinks(base_art: Path, target_art: Path) -> None:
    target_art.mkdir(parents=True, exist_ok=True)
    for d in ("live_state_v1", "aft_cache"):
        (base_art / d).mkdir(parents=True, exist_ok=True)
    for name in [*UPSTREAM_ITEMS, "live_state_v1"]:
        src = base_art / name
        dst = target_art / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    base_art = work_dir / "artifacts"
    cfg_path = "configs/exp_v3_prod.yaml"

    # 1. 若 full_test 特征尚未在远端生成，先基于 artifacts/split_ipcw_full.parquet 补齐
    feat_tr = base_art / "features" / "feat_full_test_train.parquet"
    feat_tg = base_art / "features" / "feat_full_test_target.parquet"
    if not (feat_tr.is_file() and feat_tg.is_file()):
        run_cmd(
            [sys.executable, "-u", "-m", "src.features", "--config", "configs/default.yaml", "--splits", "full_test"],
            work_dir,
        )
    else:
        print(f"[CACHE HIT] full_test features already present: {feat_tr}, {feat_tg}", flush=True)

    # 2. 准备隔离产物目录 artifacts/v3_prod 的上游符号链接
    art_prod = base_art / "v3_prod"
    prepare_symlinks(base_art, art_prod)

    # 3. 2-seed 异构 5 家族双窗 OOF 训练与融合 (xgb, xgb_log, xgb_aft, nn, cat)
    run_cmd(
        [
            sys.executable, "-u", "-m", "src.train_opt_suite",
            "--config", cfg_path,
            "--families", "xgb,xgb_log,xgb_aft,nn,cat",
            "--seeds", "2026,2027",
            "--skip-existing",
            "--do-blend",
        ],
        work_dir,
    )

    # 4. v9 vs v10_emp 冻结 OOT 校准与 val_main 生产参数重拟合（若 OOF 指纹未变则复用已验证校准产物）
    from src.calibrate import CALIBRATION_NAMES, calibration_signature
    from src.sync_checkpoint import compute_sha256, load_config, resolve_runtime_paths

    cal_rep_path = art_prod / "phase4_calibration_report.json"
    cal_prod_path = art_prod / "calibration_params_prod.json"
    cfg = load_config(cfg_path)
    oof_digests = {
        split: compute_sha256(art_prod / f"opt_blend_oof_{split}.parquet")
        for split in ("val_clean", "val_main")
    }
    signature = calibration_signature(cfg, oof_digests, resolve_runtime_paths(cfg)["score_script"])
    cal_cached = False
    if cal_rep_path.is_file() and cal_prod_path.is_file():
        cal_prod_tmp = json.loads(cal_prod_path.read_text(encoding="utf-8"))
        cal_rep_tmp = json.loads(cal_rep_path.read_text(encoding="utf-8"))
        if (
            cal_prod_tmp.get("calibration_signature") == signature
            and cal_rep_tmp.get("calibration_signature") == signature
            and not cal_rep_tmp.get("production_blocked", True)
        ):
            cal_cached = True
            print("[CACHE HIT] Reusing calibration verified against both OOF windows and scorer", flush=True)
    if not cal_cached:
        run_cmd(
            [
                sys.executable, "-u", "-m", "src.calibrate",
                "--config", cfg_path,
                "--oof-prefix", "opt_blend_oof",
            ],
            work_dir,
        )

    cal_rep = json.loads(cal_rep_path.read_text(encoding="utf-8"))
    sel = cal_rep["selected_oot_method"]
    sel_row = cal_rep["oot_experiments"][CALIBRATION_NAMES[sel]]
    oot_a = float(sel_row["val_main_oot"]["A"])
    print(f"[CALIBRATION GATE] selected={sel} val_main_oot_A={oot_a:.4f}", flush=True)
    if cal_rep["production_blocked"]:
        raise SystemExit("Calibration did not pass the configured release gate")

    # 5. 全量 526.7 万成熟训练 + full_test 推理 + 7+1 硬审计
    run_cmd(
        [
            sys.executable, "-u", "-m", "src.predict_and_check",
            "--config", cfg_path,
            "--seeds", "2026,2027",
            "--skip-existing-fams",
            "--verify-determinism",
        ],
        work_dir,
    )

    blend_info = json.loads((art_prod / "opt_blend_weights.json").read_text(encoding="utf-8"))
    audit = json.loads((art_prod / "submission_audit.json").read_text(encoding="utf-8"))
    summary = {
        "stage": "V3-3_prod",
        "seeds": blend_info.get("training_seeds"),
        "families": blend_info.get("families"),
        "selected_blend_strategy": blend_info.get("selected_strategy"),
        "selected_oot_calibrator": sel,
        "val_main_oot": sel_row["val_main_oot"],
        "val_main_fit": cal_rep["val_main_in_sample_and_boot"][sel]["metrics"],
        "all_7_checks_passed": audit["all_7_checks_passed"],
        "pred_summary": audit["pred_summary"],
        "submission_sha256": audit.get("sha256"),
    }
    (art_prod / "v3_s3_prod_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 72 + "\nSTAGE_V3_3_REMOTE_PASS\n" + "=" * 72, flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
