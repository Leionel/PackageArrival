"""30 秒极速冷启动恢复：仅从 Drive 恢复紧凑核心 Parquet/JSON/CSV 与 test_202609.csv（跳过 3.1GB train CSV 与大模型权重）。"""

from __future__ import annotations

import pathlib
import shutil
import time


def main() -> None:
    t0 = time.time()
    drive_root = pathlib.Path("/content/drive/MyDrive")
    ckpt_art = drive_root / "shein_f4_checkpoints" / "artifacts"
    work = pathlib.Path("/content/work_f4")
    art = work / "artifacts"
    raw = work / "raw_data"
    art.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    copied = 0
    mb = 0.0
    if ckpt_art.exists():
        for p in sorted(ckpt_art.iterdir()):
            if p.is_file() and p.suffix in (".parquet", ".json", ".csv"):
                if p.name.startswith("opt_") and "_oof_" in p.name:
                    continue
                dst = art / p.name
                if not (dst.exists() and dst.stat().st_size == p.stat().st_size):
                    shutil.copy2(p, dst)
                    copied += 1
                    mb += dst.stat().st_size / (1024**2)
            elif p.is_dir() and ("stage" in p.name or "hist" in p.name):
                dst_d = art / p.name
                dst_d.mkdir(parents=True, exist_ok=True)
                for sp in sorted(p.rglob("*")):
                    if sp.is_file():
                        dst_f = dst_d / sp.relative_to(p)
                        dst_f.parent.mkdir(parents=True, exist_ok=True)
                        if not (dst_f.exists() and dst_f.stat().st_size == sp.stat().st_size):
                            shutil.copy2(sp, dst_f)
                            copied += 1
                            mb += dst_f.stat().st_size / (1024**2)

    for cand in [
        drive_root / "shein/F4_包裹何时到_资料包/data/test_202609.csv",
        drive_root / "F4_包裹何时到_资料包/data/test_202609.csv",
    ]:
        if cand.is_file():
            dst_t = raw / "test_202609.csv"
            if not (dst_t.exists() and dst_t.stat().st_size == cand.stat().st_size):
                shutil.copy2(cand, dst_t)
                copied += 1
                mb += dst_t.stat().st_size / (1024**2)
            break

    print(f"[FAST RESTORE OK] files={copied}, size={mb:.1f}MB, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
