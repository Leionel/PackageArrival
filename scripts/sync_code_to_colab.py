"""将本地工程代码（不含原始数据与大文件）打包上传至 Colab 远端 /content/work_f4/ 并解压。

用法:
  python scripts/sync_code_to_colab.py --session shein-f4
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path


INCLUDE_DIRS = ["configs", "src", "scripts", "tests", "tools"]
INCLUDE_FILES = ["requirements.txt", "AGENTS.md"]
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".parquet", ".csv", ".pkl", ".joblib", ".pt", ".ckpt", ".log"}


def build_bundle(repo_root: Path, zip_path: Path) -> int:
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in INCLUDE_FILES:
            p = repo_root / fname
            if p.is_file():
                zf.write(p, arcname=fname)
                count += 1
        for dname in INCLUDE_DIRS:
            d = repo_root / dname
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts:
                    continue
                if p.suffix.lower() in EXCLUDE_SUFFIXES:
                    continue
                rel = p.relative_to(repo_root)
                zf.write(p, arcname=rel.as_posix())
                count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="打包并同步本地代码至 Colab /content/work_f4/")
    ap.add_argument("--session", "-s", default="shein-f4", help="Colab session 名称")
    ap.add_argument("--remote-dir", default="/content/work_f4", help="远端工作目录")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "work_f4_code.zip"
        n_files = build_bundle(repo_root, zip_path)
        size_kb = zip_path.stat().st_size / 1024.0
        print(f"[SYNC] 已打包 {n_files} 个代码文件 ({size_kb:.1f} KB) -> {zip_path.name}")

        remote_zip = "/content/work_f4_code.zip"
        subprocess.run(
            ["colab", "upload", "-s", args.session, str(zip_path), remote_zip],
            check=True,
        )
        unpack_code = (
            f"import zipfile, pathlib; "
            f"dst = pathlib.Path('{args.remote_dir}'); dst.mkdir(parents=True, exist_ok=True); "
            f"zf = zipfile.ZipFile('{remote_zip}'); zf.extractall(dst); zf.close(); "
            f"print('[SYNC] Unpacked', len(list(dst.rglob('*'))), 'entries into', dst)"
        )
        subprocess.run(
            ["colab", "exec", "-s", args.session, unpack_code],
            check=True,
        )
        print(f"[SYNC] 代码已同步至 {args.session}:{args.remote_dir}")


if __name__ == "__main__":
    main()
