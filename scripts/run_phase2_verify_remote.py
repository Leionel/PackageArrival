"""Colab 远端 Phase 2 门禁验收脚本（复用已生成的特征矩阵，运行 3 项防泄漏测试并落盘 STAGE_2_PASS）。"""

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

    artifacts = work_dir / "artifacts"
    assert (artifacts / "feature_manifest.json").is_file(), "feature_manifest.json 不存在，请先运行 features.py"

    run_cmd([sys.executable, "-m", "tests.test_no_leakage"], work_dir)

    feat_man = json.loads((artifacts / "feature_manifest.json").read_text(encoding="utf-8"))
    status_path = artifacts / "stage_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    status["stage_2"] = {
        "status": "STAGE_2_PASS",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_features": len(feat_man["num_cols"]),
        "cat_features": len(feat_man["cat_cols"]),
        "no_leakage_tests": "3/3 PASSED",
    }
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    # 仅备份非 features/ 超大中间文件或由 sync_checkpoint 增量同步
    run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)
    print("\n" + "=" * 72, flush=True)
    print("STAGE_2_PASS", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
