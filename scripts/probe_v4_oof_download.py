"""Bounded size probes for private Drive-backed V4 OOF chunks via Colab CLI.

Successful probes land in the existing parts/ resume directory only after
manifest SHA256 and size verification. Never prints file contents or credentials.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

from transfer_v4_oof import DRIVE_PACK, LOCAL_OUT, load_manifest, sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--remote-root", type=Path, default=DRIVE_PACK)
    ap.add_argument("--local-out", type=Path, default=LOCAL_OUT)
    ap.add_argument("--timeout", type=int, default=70)
    args = ap.parse_args()
    if args.timeout < 10:
        ap.error("timeout must be >=10 seconds")
    sessions = subprocess.run(["colab", "sessions"], capture_output=True, text=True,
                              timeout=30, check=False)
    if sessions.returncode or args.session not in sessions.stdout:
        raise RuntimeError("named Colab session is not active; no transfer attempted")
    manifest = load_manifest(args.local_out / "manifest.json")
    chunks = [c for item in manifest["files"] for c in item["chunks"]]
    # Pick one representative full chunk, a 2-3 MiB tail, and a sub-MiB tail.
    selected = [next(c for c in chunks if c["size"] == 18 * 1024 * 1024),
                next(c for c in chunks if 2 * 1024 * 1024 <= c["size"] < 3 * 1024 * 1024),
                next(c for c in chunks if 0 < c["size"] < 1024 * 1024)]
    parts = args.local_out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    for chunk in selected:
        target = parts / chunk["name"]
        if target.is_file() and target.stat().st_size == chunk["size"] and sha(target) == chunk["sha256"]:
            print(f"[ALREADY VERIFIED] {chunk['name']} {chunk['size']} bytes", flush=True)
            continue
        for route in ("default", "direct"):
            env = os.environ.copy()
            if route == "direct":
                for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                    env.pop(key, None)
                env["NO_PROXY"] = "*"
            temp = target.with_name(target.name + f".{route}.probe")
            temp.unlink(missing_ok=True)
            remote = (args.remote_root / chunk["name"]).as_posix()
            started = time.monotonic()
            try:
                proc = subprocess.run(["colab", "download", "-s", args.session, remote, str(temp)],
                                      env=env, capture_output=True, check=False, timeout=args.timeout)
                seconds = round(time.monotonic() - started, 2)
                valid = (proc.returncode == 0 and temp.is_file()
                         and temp.stat().st_size == chunk["size"] and sha(temp) == chunk["sha256"])
                if valid:
                    os.replace(temp, target)
                    print(f"[VERIFIED] {route} {chunk['name']} {chunk['size']} bytes {seconds}s", flush=True)
                    break
                print(f"[FAILED] {route} {chunk['name']} rc={proc.returncode} "
                      f"bytes={temp.stat().st_size if temp.exists() else 0} {seconds}s", flush=True)
            except subprocess.TimeoutExpired:
                print(f"[TIMEOUT] {route} {chunk['name']} after {args.timeout}s", flush=True)
            finally:
                temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
