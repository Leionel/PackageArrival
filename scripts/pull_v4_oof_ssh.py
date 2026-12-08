"""Pull Drive-backed V4 OOF chunks over the official Colab SSH byte stream.

Requires a live Colab CLI session with /colab/ssh enabled and its private
Google Drive mounted. Uses the existing local transfer manifest and parts/
layout. Never changes the remote pack or private Drive files.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from transfer_v4_oof import LOCAL_OUT, DRIVE_PACK, atomic_json, expected_names, load_manifest, sha, validate_files


def fetch(session: str, remote: str, target: Path, expected_size: int, expected_sha: str,
          retries: int, timeout: int) -> None:
    if target.is_file() and target.stat().st_size == expected_size and sha(target) == expected_sha:
        return
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(key, None)
    env["NO_PROXY"] = "*"
    last_error = ""
    for attempt in range(1, retries + 1):
        temporary = target.with_name(target.name + ".sshdownload")
        temporary.unlink(missing_ok=True)
        try:
            with temporary.open("wb") as output:
                proc = subprocess.run(["colab", "ssh", "-s", session, "--", "cat", remote],
                                      stdout=output, stderr=subprocess.PIPE, env=env,
                                      timeout=timeout, check=False)
            if proc.returncode == 0 and temporary.stat().st_size == expected_size and sha(temporary) == expected_sha:
                os.replace(temporary, target)
                return
            last_error = f"rc={proc.returncode}, size={temporary.stat().st_size}, " \
                         f"stderr={proc.stderr.decode('utf-8', 'replace')[-220:]}"
        except subprocess.TimeoutExpired:
            last_error = f"timeout after {timeout}s"
        finally:
            temporary.unlink(missing_ok=True)
        if attempt < retries:
            time.sleep(min(3 * attempt, 12))
    raise RuntimeError(f"SSH chunk failed {target.name}: {last_error}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--local-out", type=Path, default=LOCAL_OUT)
    ap.add_argument("--remote-pack", type=Path, default=DRIVE_PACK)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()
    if not 1 <= args.jobs <= 4 or args.retries < 1 or args.timeout < 10:
        ap.error("jobs must be 1..4, retries positive, timeout >=10")
    sessions = subprocess.run(["colab", "sessions"], capture_output=True, text=True,
                              check=False, timeout=30)
    if sessions.returncode != 0 or args.session not in sessions.stdout:
        raise RuntimeError("named Colab session is not active; refusing SSH auto-provision")
    manifest_path = args.local_out / "manifest.json"
    manifest = load_manifest(manifest_path)
    parts = args.local_out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    requests = [(chunk, parts / chunk["name"]) for item in manifest["files"] for chunk in item["chunks"]]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(fetch, args.session, (args.remote_pack / chunk["name"]).as_posix(),
                               target, chunk["size"], chunk["sha256"], args.retries, args.timeout)
                   for chunk, target in requests]
        for completed in as_completed(futures):
            completed.result()
    for item in manifest["files"]:
        output = args.local_out / item["name"]
        if not (output.is_file() and output.stat().st_size == item["size"] and sha(output) == item["sha256"]):
            temp = output.with_name(output.name + ".assembling")
            with temp.open("wb") as stream:
                for chunk in item["chunks"]:
                    with (parts / chunk["name"]).open("rb") as source:
                        shutil.copyfileobj(source, stream, 8 * 1024 * 1024)
            if temp.stat().st_size != item["size"] or sha(temp) != item["sha256"]:
                raise RuntimeError(f"assembled SHA mismatch: {item['name']}")
            os.replace(temp, output)
        print(f"[SSH VERIFIED] {item['name']} {item['sha256']}", flush=True)
    rows = validate_files(args.local_out, expected_names())
    if rows != manifest["rows_by_split"]:
        raise RuntimeError(f"row counts differ from manifest: {rows}")
    atomic_json(args.local_out / "verified.json", {"manifest_sha256": sha(manifest_path),
                                                     "rows_by_split": rows, "transport": "colab_ssh_drive"})
    print(f"[SSH PULL VERIFIED] files=48 rows={rows}", flush=True)


if __name__ == "__main__":
    main()
