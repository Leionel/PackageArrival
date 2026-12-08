"""Colab 远端 Phase 0 一键执行入口（通过 `colab exec -s shein-f4 -f scripts/run_phase0_remote.py` 运行）。

执行流程:
  1. 切换工作目录至 /content/work_f4（兼容本地 cwd）
  2. 核验核心依赖版本并输出 artifacts/remote_requirements_lock.txt
  3. 执行 src/sync_checkpoint.py --init（Drive -> NVMe 拷贝 + SHA256 校验）
  4. 执行 src/schema_guard.py（全量流式体检 + 打印四张门禁表 + 更新 stage_status.json）
  5. 执行 src/sync_checkpoint.py --push（断点增量回写私有 Drive）
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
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
        raise SystemExit(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def export_locked_versions(artifacts_dir: Path) -> None:
    pkgs = [
        "polars",
        "pyarrow",
        "lightgbm",
        "catboost",
        "xgboost",
        "torch",
        "scikit-learn",
        "scipy",
        "pyyaml",
        "matplotlib",
        "numpy",
        "pandas",
    ]
    lines: list[str] = []
    for p in pkgs:
        try:
            ver = importlib.metadata.version(p)
            lines.append(f"{p}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"# {p} NOT_INSTALLED")
    out = artifacts_dir / "remote_requirements_lock.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[PHASE0] 依赖版本锁定清单已写入:", out)
    print("\n".join(lines))


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    print(f"[PHASE0] Working directory: {work_dir}")

    artifacts_dir = work_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    export_locked_versions(artifacts_dir)

    cfg = "configs/default.yaml"
    run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--init"], work_dir)
    run_cmd([sys.executable, "-m", "src.schema_guard", "--config", cfg], work_dir)
    run_cmd([sys.executable, "-m", "src.sync_checkpoint", "--config", cfg, "--push"], work_dir)


if __name__ == "__main__":
    main()
