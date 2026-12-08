"""Colab 远端 Phase 3 一键执行入口（支持分家族增量备份，防止长时间运行丢失进度）。

流程:
  1. Family 1: src.train_lgb      (V1 -> V4 受控消融 + 特征重要性 + lgb_oof) -> push
  2. Family 2: src.train_cat_xgb  (CatBoost 对称树三头模型 + cat_oof)         -> push
  3. Family 3: src.train_nn_plr   (PyTorch PLR-ResNet 保序三头 + nn_oof)      -> push
  4. Step 4  : src.blend_oof      (跨窗样本外异构融合 V5 + blend_weights.json) -> 更新 STAGE_3_PASS -> push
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

    # 支持通过环境变量 PHASE3_STEP=lgb|cat|nn|blend|all 分步执行（默认 all）
    only = os.environ.get("PHASE3_STEP", "all").strip().lower()
    print(f"[PHASE3] PHASE3_STEP={only}", flush=True)

    if only in ("all", "lgb"):
        run_cmd([sys.executable, "-m", "src.train_lgb", "--config", cfg], work_dir)
        run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)

    if only in ("all", "cat"):
        run_cmd([sys.executable, "-m", "src.train_cat_xgb", "--config", cfg], work_dir)
        run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)

    if only in ("all", "nn"):
        run_cmd([sys.executable, "-m", "src.train_nn_plr", "--config", cfg], work_dir)
        run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)

    if only in ("all", "blend"):
        run_cmd([sys.executable, "-m", "src.blend_oof", "--config", cfg], work_dir)

        artifacts = work_dir / "artifacts"
        blend_info = json.loads((artifacts / "blend_weights.json").read_text(encoding="utf-8"))
        status_path = artifacts / "stage_status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        status["stage_3"] = {
            "status": "STAGE_3_PASS",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "active_families": blend_info["active_families"],
            "head_weights": blend_info["head_weights"],
            "val_main_blend_pinball90": blend_info["blend_metrics"]["val_main"]["pinball90"],
            "val_main_blend_pinball97": blend_info["blend_metrics"]["val_main"]["pinball97"],
            "val_main_blend_A": blend_info["blend_metrics"]["val_main"]["metrics"]["A"],
            "beats_best_single_on_val_main_pinball": blend_info["beats_best_single_on_val_main_pinball"],
        }
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)

        print("\n" + "=" * 72, flush=True)
        print("STAGE_3_PASS", flush=True)
        print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
