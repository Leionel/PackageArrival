"""Colab 远端 Phase 1 一键执行入口。

流程:
  1. src.preprocess       -> train_core.parquet, test_core.parquet, category_maps.json
  2. src.sync_checkpoint  -> --push（第一时间持久化 Parquet 到私有 Drive！）
  3. src.split_and_ipcw   -> val_clean/main_truth.csv, split_ipcw_*.parquet, ipcw_summary.json
  4. src.baseline         -> V0 五级层次化经验分位数基线 + 官方 score.py 评估写 experiments_log.csv
  5. 更新 stage_status.json (STAGE_1_PASS) + 再次 sync_checkpoint --push
"""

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

    run_cmd([sys.executable, "-m", "src.preprocess", "--config", cfg], work_dir)
    run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)
    run_cmd([sys.executable, "-m", "src.split_and_ipcw", "--config", cfg], work_dir)
    run_cmd([sys.executable, "-m", "src.baseline", "--config", cfg], work_dir)

    # 门禁验证与更新 stage_status.json
    artifacts = work_dir / "artifacts"
    ipcw_summary = json.loads((artifacts / "ipcw_summary.json").read_text(encoding="utf-8"))
    for sp in ("val_clean", "val_main"):
        assert ipcw_summary["splits"][sp]["train_leaked_sign_ge_tc"] == 0, f"{sp} 存在时间泄漏!"
        assert (artifacts / f"{sp}_truth.csv").is_file()
    assert (artifacts / "train_core.parquet").is_file()
    assert (artifacts / "test_core.parquet").is_file()
    assert (artifacts / "experiments_log.csv").is_file()

    status_path = artifacts / "stage_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    status["stage_1"] = {
        "status": "STAGE_1_PASS",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_core_mb": round((artifacts / "train_core.parquet").stat().st_size / (1024**2), 2),
        "test_core_mb": round((artifacts / "test_core.parquet").stat().st_size / (1024**2), 2),
        "val_clean_rows": ipcw_summary["splits"]["val_clean"]["val_total_rows"],
        "val_main_rows": ipcw_summary["splits"]["val_main"]["val_total_rows"],
        "train_leaked_sign_ge_tc": 0,
    }
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)
    print("\n" + "=" * 72, flush=True)
    print("STAGE_1_PASS", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
