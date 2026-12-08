"""Colab 远端 Stage V3-2a 受控消融执行脚本（先过防泄漏单测门禁，再对比 live_state_mode=full18 与 core6）。"""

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
    "val_clean_truth.csv",
    "val_main_truth.csv",
    "category_maps.json",
    "post_no_map.parquet",
    "data_profile.json",
    "feature_manifest.json",
    "features",
    "spatial_oof_v2",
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


def prepare_isolated_art_dir(base_art: Path, target_art: Path) -> None:
    target_art.mkdir(parents=True, exist_ok=True)
    shared_ls = base_art / "live_state_v1"
    shared_ls.mkdir(parents=True, exist_ok=True)
    shared_aft = base_art / "aft_cache"
    shared_aft.mkdir(parents=True, exist_ok=True)

    for name in [*UPSTREAM_ITEMS, "live_state_v1", "aft_cache"]:
        src = base_art / name
        dst = target_art / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)


def _extract_summary(art_dir: Path, label: str) -> dict:
    blend = json.loads((art_dir / "opt_blend_weights.json").read_text(encoding="utf-8"))
    cal = json.loads((art_dir / "phase4_calibration_report.json").read_text(encoding="utf-8"))
    v9 = cal["oot_experiments"]["V9_lagrange_cal"]
    return {
        "label": label,
        "artifacts_dir": str(art_dir),
        "raw_val_main": blend["val_main_oot"],
        "cal_val_clean_fit": v9["val_clean_fit"],
        "cal_val_main_oot": v9["val_main_oot"],
        "promise_pb97": v9["promise_pinball97"],
        "weights": blend["weights_fit_on_val_clean"],
    }


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    base_art = work_dir / "artifacts"

    # 1. 硬前置门禁：V3-2 新模块单元测试 + 经典防泄漏回归门禁
    run_cmd([sys.executable, "-m", "tests.test_v3_s2"], work_dir)
    run_cmd([sys.executable, "-m", "tests.test_no_leakage", "--regression-only"], work_dir)

    # 2. 消融 A：live_state_mode = full18
    art_full18 = base_art / "v3_s2a_full18"
    prepare_isolated_art_dir(base_art, art_full18)
    run_cmd(
        [
            sys.executable, "-m", "src.train_opt_suite",
            "--config", "configs/exp_v3_s2a_full18.yaml",
            "--families", "xgb,xgb_log",
            "--splits", "val_clean,val_main",
            "--skip-existing",
            "--do-blend",
        ],
        work_dir,
    )
    run_cmd(
        [
            sys.executable, "-m", "src.calibrate",
            "--config", "configs/exp_v3_s2a_full18.yaml",
            "--oof-prefix", "opt_blend_oof",
            "--report-only",
        ],
        work_dir,
    )

    # 3. 消融 B：live_state_mode = core6
    art_core6 = base_art / "v3_s2a_core6"
    prepare_isolated_art_dir(base_art, art_core6)
    run_cmd(
        [
            sys.executable, "-m", "src.train_opt_suite",
            "--config", "configs/exp_v3_s2a_core6.yaml",
            "--families", "xgb,xgb_log",
            "--splits", "val_clean,val_main",
            "--skip-existing",
            "--do-blend",
        ],
        work_dir,
    )
    run_cmd(
        [
            sys.executable, "-m", "src.calibrate",
            "--config", "configs/exp_v3_s2a_core6.yaml",
            "--oof-prefix", "opt_blend_oof",
            "--report-only",
        ],
        work_dir,
    )

    # 4. 汇总与决策表对比（严格对标 V3-1）
    s_full = _extract_summary(art_full18, "v3_s2a_full18")
    s_core = _extract_summary(art_core6, "v3_s2a_core6")
    baseline = {
        "label": "v3_s1_none (baseline)",
        "raw_val_main": {"pb90": 9.70264, "pb97": 5.13669, "sum_pb90_97": 14.83933, "te980_q98": 97.472},
        "cal_val_main_oot": {"ME": 84.7690, "pen_ontime": 0.0, "pen_severe": 12.2752, "A": 97.0442},
        "promise_pb97": {"val_main": 5.27503},
    }

    candidates = [("none", baseline), ("full18", s_full), ("core6", s_core)]
    # 胜出判定：严格优于 baseline OOT A (< 97.0442 - 0.01) 或 A 不恶化(< 97.0442)且 pb90+pb97 更优，否则保守留 none
    better = [
        (mode, row)
        for mode, row in [("full18", s_full), ("core6", s_core)]
        if (row["cal_val_main_oot"]["A"] < 97.0442 - 0.01)
        or (
            row["cal_val_main_oot"]["A"] <= 97.0442
            and row["raw_val_main"]["sum_pb90_97"] < 14.83933
        )
    ]
    winner_mode = (
        min(better, key=lambda kv: (kv[1]["cal_val_main_oot"]["A"], kv[1]["raw_val_main"]["sum_pb90_97"]))[0]
        if better else "none"
    )

    summary = {
        "winner_live_state_mode": winner_mode,
        "candidates": {"none": baseline, "full18": s_full, "core6": s_core},
    }
    out_json = base_art / "v3_s2a_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"[STAGE V3-2a SUMMARY] Winner live_state_mode = {winner_mode}")
    for mode, row in candidates:
        oot = row["cal_val_main_oot"]
        raw = row["raw_val_main"]
        pb = row["promise_pb97"]["val_main"]
        print(
            f"  {mode:7s} | cal_A={oot['A']:.4f} (ME={oot['ME']:.4f}, pen_on={oot['pen_ontime']:.4f}, "
            f"pen_sev={oot['pen_severe']:.4f}, prom_pb97={pb:.5f}) | "
            f"raw pb90={raw['pb90']:.5f}, pb97={raw['pb97']:.5f}, TE980={raw['te980_q98']:.3f}h"
        )
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()
