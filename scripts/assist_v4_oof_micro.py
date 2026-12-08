"""Reverse, bounded companion download for an active forward V4 microchunk pull.

Each worker downloads into its own staging path. Only a size/SHA-verified piece
is atomically published to parts_micro_3mib/. The forward process is untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from transfer_v4_oof import LOCAL_OUT, download, load_manifest, sha
from transfer_v4_oof_micro import WORK_ART, checked_micro_manifest, namespace


def good(path: Path, piece: dict) -> bool:
    return path.is_file() and path.stat().st_size == piece["size"] and sha(path) == piece["sha256"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--local-out", type=Path, default=LOCAL_OUT)
    ap.add_argument("--chunk-mib", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--start-index", type=int, default=0, help="inclusive index in the original micro manifest")
    ap.add_argument("--stop-index", type=int, help="exclusive index in the original micro manifest")
    ap.add_argument("--worker-label", default="", help="isolates staging and journal; letters, digits, _ or -")
    args = ap.parse_args()
    if not 1 <= args.jobs <= 6 or not 1 <= args.retries <= 5:
        ap.error("jobs must be 1..6 and retries 1..5")
    if args.worker_label and not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.worker_label):
        ap.error("worker-label must contain 1..32 letters, digits, _ or -")
    name = namespace(args.chunk_mib)
    local = args.local_out
    original_path = local / "manifest.json"
    micro_path = local / f"micro_manifest_{args.chunk_mib}mib.json"
    original = load_manifest(original_path)
    micro = checked_micro_manifest(micro_path, original, sha(original_path), args.chunk_mib)
    pieces = [p for entry in micro["old_chunks"] for p in entry["pieces"]]
    if len({p["name"] for p in pieces}) != len(pieces):
        raise ValueError("duplicate micro piece name")
    stop = len(pieces) if args.stop_index is None else args.stop_index
    if not 0 <= args.start_index < stop <= len(pieces):
        ap.error(f"index range must satisfy 0 <= start < stop <= {len(pieces)}")
    pieces = pieces[args.start_index:stop]
    parts = local / f"parts_micro_{args.chunk_mib}mib"
    suffix = f"_{args.worker_label}" if args.worker_label else ""
    staging = local / f"assist_staging_{args.chunk_mib}mib{suffix}"
    staging.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    journal = local / f"assist_{args.chunk_mib}mib{suffix}.jsonl"
    remote = WORK_ART / name
    verified = skipped = failed = ranges_with_work = consecutive_overlap = 0
    started = time.monotonic()

    def fetch(piece: dict) -> bool:
        target = parts / piece["name"]
        if good(target, piece):
            return False
        staged = staging / piece["name"]
        if not good(staged, piece):
            for attempt in range(args.retries):
                try:
                    download(args.session, (remote / piece["name"]).as_posix(), staged, 1)
                    if good(staged, piece):
                        break
                except Exception:
                    pass
                staged.unlink(missing_ok=True)
                if attempt + 1 < args.retries:
                    time.sleep(min(3 * (attempt + 1), 12))
            if not good(staged, piece):
                raise RuntimeError(piece["name"])
        if not good(target, piece):
            os.replace(staged, target)
        if not good(target, piece):
            raise RuntimeError(piece["name"])
        staged.unlink(missing_ok=True)
        return True

    print(f"[ASSIST START] pieces={len(pieces)} index=[{args.start_index},{stop}) "
          f"jobs={args.jobs} reverse=1 label={args.worker_label or 'default'}", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, journal.open("a", encoding="utf-8") as log:
        reversed_pieces = list(reversed(pieces))
        for offset in range(0, len(reversed_pieces), args.jobs):
            group = reversed_pieces[offset:offset + args.jobs]
            before = [good(parts / p["name"], p) for p in group]
            if all(before):
                skipped += len(group)
                if ranges_with_work:
                    consecutive_overlap += 1
                    if consecutive_overlap >= 3:
                        print("[ASSIST STOP] three consecutive ranges already verified", flush=True)
                        break
                continue
            consecutive_overlap = 0
            ranges_with_work += 1
            futures = {pool.submit(fetch, p): p for p, was_good in zip(group, before) if not was_good}
            skipped += sum(before)
            for future in as_completed(futures):
                piece = futures[future]
                try:
                    if future.result():
                        verified += 1
                        status = "verified"
                    else:
                        skipped += 1
                        status = "already_good"
                except Exception:
                    failed += 1
                    status = "failed"
                log.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                                      "name": piece["name"], "status": status}) + "\n")
                log.flush()
            if ranges_with_work % 5 == 0:
                minutes = max((time.monotonic() - started) / 60, 1e-6)
                print(f"[ASSIST PROGRESS] verified={verified} skipped={skipped} failed={failed} "
                      f"rate={verified/minutes:.1f}/min", flush=True)
    print(f"[ASSIST DONE] verified={verified} skipped={skipped} failed={failed} "
          f"elapsed={time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
