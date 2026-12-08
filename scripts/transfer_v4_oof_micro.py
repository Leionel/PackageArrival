"""Read-only Drive -> Colab NVMe microchunks -> local verified V4 OOF files.

Remote default: colab exec -s shein-f4 -f scripts/transfer_v4_oof_micro.py
Local: C:/ProgramData/anaconda3/python.exe scripts/transfer_v4_oof_micro.py pull --jobs 6
The remote prepare step writes only to /content/work_f4/artifacts/v4_oof_micro_*.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from transfer_v4_oof import DRIVE_PACK, LOCAL_OUT, atomic_json, download, expected_names, load_manifest, sha, validate_files

WORK_ART = Path("/content/work_f4/artifacts")


def namespace(mib: int) -> str:
    if not 1 <= mib <= 6:
        raise ValueError("--chunk-mib must be 1..6")
    return f"v4_oof_micro_{mib}mib"


def micro_name(source_name: str, index: int) -> str:
    return f"{source_name}.micro{index:04d}"


def prepare(mib: int, source: Path, destination: Path) -> None:
    if not os.path.ismount("/content/drive") or not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("private Google Drive is not mounted")
    source_manifest = source / "manifest.json"
    original = load_manifest(source_manifest)
    destination.mkdir(parents=True, exist_ok=True)
    block_size = mib * 1024 * 1024
    entries = []
    for item in original["files"]:
        for chunk in item["chunks"]:
            source_chunk = source / chunk["name"]
            if not source_chunk.is_file() or source_chunk.stat().st_size != chunk["size"]:
                raise RuntimeError(f"source chunk missing/size changed: {source_chunk}")
            old_hash = hashlib.sha256()
            pieces = []
            with source_chunk.open("rb") as stream:
                index = 0
                while block := stream.read(block_size):
                    old_hash.update(block)
                    name = micro_name(chunk["name"], index)
                    digest = hashlib.sha256(block).hexdigest()
                    path = destination / name
                    if not (path.is_file() and path.stat().st_size == len(block) and sha(path) == digest):
                        temp = path.with_name(path.name + ".tmp")
                        with temp.open("wb") as output:
                            output.write(block)
                        os.replace(temp, path)
                    if sha(path) != digest:
                        raise RuntimeError(f"NVMe microchunk changed: {path}")
                    pieces.append({"name": name, "size": len(block), "sha256": digest})
                    index += 1
            if old_hash.hexdigest() != chunk["sha256"] or sum(p["size"] for p in pieces) != chunk["size"]:
                raise RuntimeError(f"private source SHA mismatch: {source_chunk}")
            entries.append({"source": chunk["name"], "size": chunk["size"],
                            "sha256": chunk["sha256"], "pieces": pieces})
            print(f"[MICRO READY] {chunk['name']} -> {len(pieces)} pieces", flush=True)
    micro = {"version": 1, "original_manifest_sha256": sha(source_manifest),
             "chunk_mib": mib, "created_utc": datetime.now(timezone.utc).isoformat(),
             "old_chunks": entries}
    atomic_json(destination / "micro_manifest.json", micro)
    print(f"[MICRO PREPARED] {len(entries)} source chunks, "
          f"{sum(len(e['pieces']) for e in entries)} microchunks; NVMe={destination}", flush=True)


def checked_micro_manifest(path: Path, original: dict, original_sha: str, mib: int) -> dict:
    micro = json.loads(path.read_text(encoding="utf-8"))
    source_chunks = [c for f in original["files"] for c in f["chunks"]]
    entries = micro.get("old_chunks", [])
    if (micro.get("version") != 1 or micro.get("chunk_mib") != mib
            or micro.get("original_manifest_sha256") != original_sha
            or len(entries) != len(source_chunks)):
        raise ValueError("micro manifest source/version mismatch")
    for old, entry in zip(source_chunks, entries):
        if (entry.get("source") != old["name"] or entry.get("size") != old["size"]
                or entry.get("sha256") != old["sha256"]):
            raise ValueError(f"micro source chunk mismatch: {old['name']}")
        pieces = entry.get("pieces", [])
        if not pieces or sum(p["size"] for p in pieces) != old["size"]:
            raise ValueError(f"micro length mismatch: {old['name']}")
        for i, piece in enumerate(pieces):
            if (piece["name"] != micro_name(old["name"], i)
                    or not 0 < piece["size"] <= mib * 1024 * 1024
                    or len(piece["sha256"]) != 64):
                raise ValueError(f"invalid micro piece: {piece}")
    return micro


def pull(session: str, mib: int, jobs: int, retries: int, remote: Path, output: Path) -> None:
    if not 1 <= jobs <= 6 or retries < 1:
        raise ValueError("jobs must be 1..6 and retries positive")
    original_path = output / "manifest.json"
    original = load_manifest(original_path)
    micro_path = output / f"micro_manifest_{mib}mib.json"
    download(session, (remote / "micro_manifest.json").as_posix(), micro_path, retries)
    micro = checked_micro_manifest(micro_path, original, sha(original_path), mib)
    old_by_name = {e["source"]: e for e in micro["old_chunks"]}
    parts = output / f"parts_micro_{mib}mib"
    parts.mkdir(parents=True, exist_ok=True)
    needed = []
    for item in original["files"]:
        target = output / item["name"]
        if target.is_file() and target.stat().st_size == item["size"] and sha(target) == item["sha256"]:
            print(f"[ALREADY VERIFIED] {item['name']}", flush=True)
            continue
        for old in item["chunks"]:
            needed.extend(old_by_name[old["name"]]["pieces"])
    def fetch(piece: dict) -> None:
        target = parts / piece["name"]
        if target.is_file() and target.stat().st_size == piece["size"] and sha(target) == piece["sha256"]:
            return
        error = ""
        for attempt in range(retries):
            try:
                download(session, (remote / piece["name"]).as_posix(), target, 1)
                if target.stat().st_size == piece["size"] and sha(target) == piece["sha256"]:
                    return
                error = "size/SHA mismatch"
            except RuntimeError as exc:
                error = str(exc)
            target.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(min(3 * (attempt + 1), 12))
        raise RuntimeError(f"micro download failed: {piece['name']}: {error}")
    print(f"[MICRO PULL] needed={len(needed)} jobs={jobs}", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(fetch, piece) for piece in needed]
        for future in as_completed(futures):
            future.result()
    for item in original["files"]:
        target = output / item["name"]
        if target.is_file() and target.stat().st_size == item["size"] and sha(target) == item["sha256"]:
            continue
        temp = target.with_name(target.name + ".assembling")
        full_hash = hashlib.sha256()
        with temp.open("wb") as destination:
            for old in item["chunks"]:
                old_hash = hashlib.sha256()
                old_size = 0
                for piece in old_by_name[old["name"]]["pieces"]:
                    path = parts / piece["name"]
                    if path.stat().st_size != piece["size"] or sha(path) != piece["sha256"]:
                        raise RuntimeError(f"micro piece changed: {path}")
                    with path.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            destination.write(block)
                            old_hash.update(block)
                            full_hash.update(block)
                            old_size += len(block)
                if old_size != old["size"] or old_hash.hexdigest() != old["sha256"]:
                    raise RuntimeError(f"original chunk SHA mismatch: {old['name']}")
        if temp.stat().st_size != item["size"] or full_hash.hexdigest() != item["sha256"]:
            raise RuntimeError(f"full OOF SHA mismatch: {item['name']}")
        os.replace(temp, target)
        print(f"[OOF RESTORED] {item['name']}", flush=True)
    rows = validate_files(output, expected_names())
    if rows != original["rows_by_split"]:
        raise RuntimeError(f"row counts differ from original manifest: {rows}")
    atomic_json(output / "verified.json", {"manifest_sha256": sha(original_path),
                                                  "micro_manifest_sha256": sha(micro_path),
                                                  "rows_by_split": rows, "transport": "colab_microchunks"})
    print(f"[MICRO TRANSFER VERIFIED] files=48 rows={rows}", flush=True)


def verify_local(mib: int, output: Path) -> None:
    """Offline acceptance after a completed/partially failed transfer; no CLI calls."""
    original_path = output / "manifest.json"
    micro_path = output / f"micro_manifest_{mib}mib.json"
    original = load_manifest(original_path)
    micro = checked_micro_manifest(micro_path, original, sha(original_path), mib)
    by_old = {entry["source"]: entry for entry in micro["old_chunks"]}
    parts = output / f"parts_micro_{mib}mib"
    count = 0
    for entry in micro["old_chunks"]:
        for piece in entry["pieces"]:
            path = parts / piece["name"]
            if not path.is_file() or path.stat().st_size != piece["size"] or sha(path) != piece["sha256"]:
                raise RuntimeError(f"missing or changed micro piece: {path}")
            count += 1
    print(f"[OFFLINE PIECES VERIFIED] {count} SHA256/size checks", flush=True)
    for item in original["files"]:
        target = output / item["name"]
        if target.is_file() and target.stat().st_size == item["size"] and sha(target) == item["sha256"]:
            continue
        temp = target.with_name(target.name + ".assembling")
        file_hash = hashlib.sha256()
        bad_chunk = None
        with temp.open("wb") as destination:
            for old in item["chunks"]:
                chunk_hash = hashlib.sha256()
                chunk_size = 0
                for piece in by_old[old["name"]]["pieces"]:
                    with (parts / piece["name"]).open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            destination.write(block)
                            chunk_hash.update(block)
                            file_hash.update(block)
                            chunk_size += len(block)
                if chunk_size != old["size"] or chunk_hash.hexdigest() != old["sha256"]:
                    bad_chunk = old["name"]
                    break
        if bad_chunk is not None:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f"original chunk SHA mismatch: {bad_chunk}")
        if temp.stat().st_size != item["size"] or file_hash.hexdigest() != item["sha256"]:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f"full OOF SHA mismatch: {item['name']}")
        os.replace(temp, target)
        print(f"[OFFLINE ASSEMBLED] {item['name']}", flush=True)
    rows = validate_files(output, expected_names())
    if rows != original["rows_by_split"]:
        raise RuntimeError(f"row counts differ from original manifest: {rows}")
    atomic_json(output / "verified.json", {"manifest_sha256": sha(original_path),
                                                  "micro_manifest_sha256": sha(micro_path),
                                                  "rows_by_split": rows, "transport": "colab_microchunks_offline",
                                                  "verified_utc": datetime.now(timezone.utc).isoformat()})
    print(f"[MICRO OFFLINE VERIFIED] pieces={count} files=48 rows={rows}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prepare", "pull", "verify-local"), nargs="?", default="prepare")
    ap.add_argument("--chunk-mib", type=int, default=3)
    ap.add_argument("--source", type=Path, default=DRIVE_PACK)
    ap.add_argument("--remote", type=Path)
    ap.add_argument("--local-out", type=Path, default=LOCAL_OUT)
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    name = namespace(args.chunk_mib)
    remote = args.remote or WORK_ART / name
    if args.action == "prepare":
        prepare(args.chunk_mib, args.source, remote)
    elif args.action == "pull":
        pull(args.session, args.chunk_mib, args.jobs, args.retries, remote, args.local_out)
    else:
        verify_local(args.chunk_mib, args.local_out)


if __name__ == "__main__":
    main()
