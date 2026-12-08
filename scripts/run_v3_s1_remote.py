"""Colab 远端 Stage V3-0 & V3-1 受控消融执行脚本（11 分位数 + V10_KKT + burn-in=0/10 对比）。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


UPSTREAM_ITEMS = (
    "train_core.parquet",
    "test_core.parquet",
    "stage_events_clean.parquet",
    "category_maps.json",
    "val_clean_truth.csv",
    "val_main_truth.csv",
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


def ensure_upstream_from_drive(work_dir: Path) -> None:
    base_art = work_dir / "artifacts"
    base_art.mkdir(parents=True, exist_ok=True)
    ckpt_art = Path("/content/drive/MyDrive/shein_f4_checkpoints/artifacts")
    if not ckpt_art.exists():
        print(f"[WARN] Drive checkpoint 不存在: {ckpt_art}", flush=True)
        return

    copied = 0
    for name in UPSTREAM_ITEMS:
        dst = base_art / name
        src = ckpt_art / name
        if name == "spatial_oof_v2":
            dst.mkdir(parents=True, exist_ok=True)
            if src.exists():
                for f in sorted(src.glob("sp_*_train.parquet")) + sorted(src.glob("sp_*_target.parquet")):
                    dfst = dst / f.name
                    if not (dfst.exists() and dfst.stat().st_size == f.stat().st_size):
                        shutil.copy2(f, dfst)
                        copied += 1
            continue
        if not src.exists():
            continue
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    df = dst / f.relative_to(src)
                    df.parent.mkdir(parents=True, exist_ok=True)
                    if not (df.exists() and df.stat().st_size == f.stat().st_size):
                        shutil.copy2(f, df)
                        copied += 1
        elif src.is_file():
            if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
                shutil.copy2(src, dst)
                copied += 1
    print(f"[RESTORE UPSTREAM] copied={copied} file(s) from {ckpt_art}", flush=True)


def prepare_isolated_art_dir(base_art: Path, target_art: Path) -> None:
    target_art.mkdir(parents=True, exist_ok=True)
    for name in UPSTREAM_ITEMS:
        src = base_art / name
        dst = target_art / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    base_art = work_dir / "artifacts"

    ensure_upstream_from_drive(work_dir)

    # 1. 防泄漏与 V10_KKT 单元测试门禁
    run_cmd([sys.executable, "-m", "tests.test_v10_kkt"], work_dir)
    run_cmd([sys.executable, "-m", "tests.test_no_leakage"], work_dir)

    # 2. 受控消融 1：11 分位数网格 + V10_KKT vs V9（burnin=0，纯决策与网格增益）
    prepare_isolated_art_dir(base_art, base_art / "v3_s1")
    run_cmd(
        [
            sys.executable, "-m", "src.train_opt_suite",
            "--config", "configs/exp_v3_s1.yaml",
            "--families", "xgb,xgb_log",
            "--seeds", "2026",
            "--v3-grid",
            "--burnin-days", "0",
            "--do-blend",
        ],
        work_dir,
    )
    run_cmd(
        [
            sys.executable, "-m", "src.calibrate",
            "--config", "configs/exp_v3_s1.yaml",
            "--oof-prefix", "opt_blend_oof",
            "--tag-suffix", "_v3_s1",
            "--report-only",
        ],
        work_dir,
    )

    # 3. 受控消融 2：叠加 burnin=10 天冷启动剔除
    prepare_isolated_art_dir(base_art, base_art / "v3_s1_burn10")
    run_cmd(
        [
            sys.executable, "-m", "src.train_opt_suite",
            "--config", "configs/exp_v3_s1_burn10.yaml",
            "--families", "xgb,xgb_log",
            "--seeds", "2026",
            "--v3-grid",
            "--burnin-days", "10",
            "--do-blend",
        ],
        work_dir,
    )
    run_cmd(
        [
            sys.executable, "-m", "src.calibrate",
            "--config", "configs/exp_v3_s1_burn10.yaml",
            "--oof-prefix", "opt_blend_oof",
            "--tag-suffix", "_v3_s1_burn10",
            "--report-only",
        ],
        work_dir,
    )

    print("\n" + "=" * 72, flush=True)
    print("STAGE_V3_S1_PASS", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
