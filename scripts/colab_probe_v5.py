"""Probe Colab runtime hardware, packages, NVMe workspace, and Drive checkpoints."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    print("=== GPU & SYSTEM ===")
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            text=True,
        ).strip()
        print("GPU:", gpu)
    except Exception as exc:
        print("GPU check error:", exc)

    du = shutil.disk_usage("/content")
    print(f"/content disk: total={du.total / 1e9:.1f}GB, free={du.free / 1e9:.1f}GB")
    print("CPU count:", os.cpu_count())

    print("\n=== PACKAGES ===")
    for pkg in ("polars", "pyarrow", "lightgbm", "catboost", "xgboost", "torch", "sklearn", "scipy", "yaml"):
        try:
            m = __import__(pkg)
            print(f"  {pkg}: {getattr(m, '__version__', 'ok')}")
        except Exception as exc:
            print(f"  {pkg}: MISSING ({exc})")

    print("\n=== DIRECTORIES ===")
    work = Path("/content/work_f4")
    print("/content/work_f4 exists:", work.exists())
    if work.exists():
        for sub in sorted(work.iterdir()):
            print("  work_f4/", sub.name, "(dir)" if sub.is_dir() else f"({sub.stat().st_size}B)")
        raw_d = work / "raw_data"
        if raw_d.exists():
            print("  work_f4/raw_data:", [p.name for p in sorted(raw_d.iterdir())])
        art_d = work / "artifacts"
        if art_d.exists():
            print("  work_f4/artifacts:", [p.name for p in sorted(art_d.iterdir())][:30])

    drive_root = Path("/content/drive/MyDrive")
    print("\n/content/drive/MyDrive exists:", drive_root.exists())
    if drive_root.exists():
        for p in sorted(drive_root.iterdir()):
            if any(k in p.name.lower() for k in ("shein", "f4", "comp")):
                print("  Drive match:", p)
                if p.is_dir():
                    for c in sorted(p.iterdir())[:25]:
                        print("    -", c.name)


if __name__ == "__main__":
    main()
