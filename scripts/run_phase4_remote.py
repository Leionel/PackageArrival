"""Colab 远端 Phase 4 一键执行入口（毫秒级闭式包络校准 + 1,000 次 Bootstrap + STAGE_4_PASS）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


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


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    cfg = "configs/default.yaml"

    oof_prefix = os.environ.get("CAL_OOF_PREFIX", "blend_oof")
    tag_suffix = os.environ.get("CAL_TAG_SUFFIX", "")

    run_cmd(
        [
            sys.executable,
            "-m",
            "src.calibrate",
            "--config",
            cfg,
            "--oof-prefix",
            oof_prefix,
            "--tag-suffix",
            tag_suffix,
        ],
        work_dir,
    )

    artifacts = work_dir / "artifacts"
    rep = json.loads((artifacts / f"phase4_calibration_report{tag_suffix}.json").read_text(encoding="utf-8"))
    exp_pen = float(rep["selected_bootstrap_expected_pen"])
    assert exp_pen < 0.1, f"Bootstrap 期望罚分未达标: {exp_pen} >= 0.1"

    status_path = artifacts / "stage_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    status["stage_4"] = {
        "status": "STAGE_4_PASS",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oof_prefix": oof_prefix,
        "selected_calibrator": rep["selected_production_calibrator_key"],
        "bootstrap_1000_expected_pen": exp_pen,
        "oot_A_by_version": {name: row["val_main_oot"]["A"] for name, row in rep["oot_experiments"].items()},
        "selected_oot_A": next(
            row["val_main_oot"]["A"] for row in rep["oot_experiments"].values() if row["calibrator_val_clean"]["method"] == rep["selected_oot_method"]
        ),
    }
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)
    print("\n" + "=" * 72, flush=True)
    print("STAGE_4_PASS", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
