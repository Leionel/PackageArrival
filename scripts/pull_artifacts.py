"""带自动重试的 Colab 产物拉回脚本（克服本地代理偶发 SSL EOF 抖动）。"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import time

from push_code import build_colab_env


def download_retry(session: str, remote_path: str, local_path: pathlib.Path, env: dict[str, str], retries: int = 4) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        proc = subprocess.run(
            ["colab", "download", "-s", session, remote_path, str(local_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and local_path.is_file():
            print(proc.stdout.strip())
            return True
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "File or directory not found" in combined or "404" in combined:
            return False
        if attempt < retries:
            time.sleep(2 * attempt)
    print(f"[PULL WARN] Failed to download {remote_path} after {retries} attempts")
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("files", nargs="+", help="Relative filenames under /content/work_f4/artifacts/")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    local_art = root / "artifacts"

    env = build_colab_env()

    ok = 0
    for f in args.files:
        remote = f"/content/work_f4/artifacts/{f}"
        local = local_art / f
        if download_retry(args.session, remote, local, env):
            ok += 1
    print(f"[PULL] Downloaded {ok}/{len(args.files)} files into {local_art}")


if __name__ == "__main__":
    main()
