"""V4-0 OOF transfer. Remote: pack; Windows: pull; both: verify.

Remote invocation: colab exec -s shein-f4 -f scripts/transfer_v4_oof.py
Local invocation:  python scripts/transfer_v4_oof.py pull
The default remote invocation packs only; it never downloads or stops a session.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

FAMILIES = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
SPLITS = ("val_early", "val_clean", "val_main")
SEEDS = ("", "_seed2026", "_seed2027")
CHUNK_BYTES = 18 * 1024 * 1024
REMOTE_ART = Path("/content/work_f4/artifacts")
REMOTE_PACK = REMOTE_ART / "v4_oof_transfer"
DRIVE_PACK = Path("/content/drive/MyDrive/shein_f4_checkpoints/v4/artifacts/v4_oof_transfer")
LOCAL_OUT = Path(__file__).resolve().parent.parent / "artifacts/v4_oof"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def expected_names() -> list[str]:
    return [f"opt_{family}_oof_{split}{seed}.parquet"
            for split in SPLITS for family in FAMILIES for seed in SEEDS] + [
                f"{split}_truth.csv" for split in SPLITS]


def truth_keys(path: Path) -> set[str]:
    import pandas as pd

    keys: set[str] = set()
    for frame in pd.read_csv(path, usecols=["pkg_no"], dtype={"pkg_no": "string"}, chunksize=200_000):
        col = frame["pkg_no"]
        if col.isna().any() or col.duplicated().any():
            raise ValueError(f"truth invalid pkg_no: {path}")
        part = set(col.astype(str))
        if keys.intersection(part):
            raise ValueError(f"truth duplicate pkg_no across batches: {path}")
        keys.update(part)
    if not keys:
        raise ValueError(f"empty truth: {path}")
    return keys


def parquet_keys(path: Path) -> tuple[set[str], int]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    if "pkg_no" not in pf.schema.names:
        raise ValueError(f"missing pkg_no: {path}")
    keys: set[str] = set()
    count = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=["pkg_no"]):
        values = batch.column(0).to_pylist()
        if any(v is None or not str(v) for v in values):
            raise ValueError(f"null pkg_no: {path}")
        part = set(values)
        if len(part) != len(values) or keys.intersection(part):
            raise ValueError(f"duplicate pkg_no: {path}")
        keys.update(part)
        count += len(values)
    return keys, count


def validate_files(folder: Path, names: list[str]) -> dict[str, int]:
    rows = {}
    for split in SPLITS:
        truth = truth_keys(folder / f"{split}_truth.csv")
        rows[split] = len(truth)
        for family in FAMILIES:
            for seed in SEEDS:
                name = f"opt_{family}_oof_{split}{seed}.parquet"
                if name not in names:
                    raise ValueError(f"missing expected OOF {name}")
                keys, count = parquet_keys(folder / name)
                if count != len(truth) or keys != truth:
                    raise ValueError(f"OOF/truth key mismatch {name}: {count} vs {len(truth)}")
    return rows


def pack(source: Path, destination: Path, drive: Path) -> None:
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("private Google Drive is not mounted")
    names = expected_names()
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    rows = validate_files(source, names)
    destination.mkdir(parents=True, exist_ok=True)
    drive.mkdir(parents=True, exist_ok=True)
    files = []
    for name in names:
        path = source / name
        chunks = []
        with path.open("rb") as input_file:
            i = 0
            while block := input_file.read(CHUNK_BYTES):
                part_name = f"{name}.part{i:04d}"
                digest = hashlib.sha256(block).hexdigest()
                for root in (destination, drive):
                    part = root / part_name
                    if not (part.is_file() and part.stat().st_size == len(block) and sha(part) == digest):
                        tmp = part.with_name(part.name + ".tmp")
                        with tmp.open("wb") as output_file:
                            output_file.write(block)
                        os.replace(tmp, part)
                    if sha(part) != digest:
                        raise RuntimeError(f"chunk copy changed: {part}")
                chunks.append({"name": part_name, "size": len(block), "sha256": digest})
                i += 1
        if not chunks:
            raise ValueError(f"empty file: {path}")
        files.append({"name": name, "size": path.stat().st_size, "sha256": sha(path), "chunks": chunks})
        print(f"[PACK] {name} {path.stat().st_size:,} bytes {len(chunks)} chunks", flush=True)
    manifest = {"version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": str(source), "rows_by_split": rows, "files": files}
    atomic_json(destination / "manifest.json", manifest)
    atomic_json(drive / "manifest.json", manifest)
    if sha(destination / "manifest.json") != sha(drive / "manifest.json"):
        raise RuntimeError("Drive manifest mismatch")
    print(f"[PACK VERIFIED] files={len(files)} rows={rows} private_drive={drive}", flush=True)


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if manifest.get("version") != 1 or len(files) != 48 or [f["name"] for f in files] != expected_names():
        raise ValueError("manifest file list/version mismatch")
    for item in files:
        if not item["chunks"] or sum(c["size"] for c in item["chunks"]) != item["size"]:
            raise ValueError(f"invalid chunk lengths: {item['name']}")
        for i, chunk in enumerate(item["chunks"]):
            if chunk["name"] != f"{item['name']}.part{i:04d}" or not 0 < chunk["size"] <= CHUNK_BYTES:
                raise ValueError(f"invalid chunk: {chunk}")
    return manifest


def download(session: str, remote: str, target: Path, retries: int) -> None:
    from push_code import build_colab_env

    target.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(1, retries + 1):
        tmp = target.with_name(target.name + ".download")
        tmp.unlink(missing_ok=True)
        try:
            proc = subprocess.run(["colab", "download", "-s", session, remote, str(tmp)],
                                  env=build_colab_env(), capture_output=True, text=True,
                                  check=False, timeout=180)
            if proc.returncode == 0 and tmp.is_file():
                os.replace(tmp, target)
                return
            last_error = (proc.stderr or proc.stdout)[-500:]
        except subprocess.TimeoutExpired:
            last_error = "colab download exceeded 180 seconds"
        finally:
            tmp.unlink(missing_ok=True)
        if attempt < retries:
            time.sleep(min(3 * attempt, 12))
    raise RuntimeError(f"download failed ({retries} attempts): {remote}: {last_error}")


def pull(session: str, destination: Path, remote: Path, retries: int, jobs: int = 1) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    download(session, (remote / "manifest.json").as_posix(), manifest_path, retries)
    manifest = load_manifest(manifest_path)
    parts = destination / "parts"
    parts.mkdir(exist_ok=True)
    def fetch_chunk(chunk: dict) -> None:
        target = parts / chunk["name"]
        if target.is_file() and target.stat().st_size == chunk["size"] and sha(target) == chunk["sha256"]:
            return
        last_error = ""
        for attempt in range(1, retries + 1):
            try:
                download(session, (remote / chunk["name"]).as_posix(), target, 1)
                if target.stat().st_size == chunk["size"] and sha(target) == chunk["sha256"]:
                    return
                last_error = "size/SHA256 mismatch"
            except RuntimeError as exc:
                last_error = str(exc)
            target.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(3 * attempt, 12))
        raise RuntimeError(f"download failed verification: {target}: {last_error}")

    chunks = [chunk for item in manifest["files"] for chunk in item["chunks"]]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(fetch_chunk, chunk) for chunk in chunks]
        for future in as_completed(futures):
            future.result()
    for item in manifest["files"]:
        for chunk in item["chunks"]:
            target = parts / chunk["name"]
            if target.stat().st_size != chunk["size"] or sha(target) != chunk["sha256"]:
                raise RuntimeError(f"download checksum mismatch: {target}")
        output = destination / item["name"]
        if not (output.is_file() and output.stat().st_size == item["size"] and sha(output) == item["sha256"]):
            tmp = output.with_name(output.name + ".assembling")
            with tmp.open("wb") as f:
                for chunk in item["chunks"]:
                    with (parts / chunk["name"]).open("rb") as source:
                        shutil.copyfileobj(source, f, 8 * 1024 * 1024)
            if tmp.stat().st_size != item["size"] or sha(tmp) != item["sha256"]:
                raise RuntimeError(f"assembled checksum mismatch: {item['name']}")
            os.replace(tmp, output)
        print(f"[PULL] {item['name']} SHA256={item['sha256']}", flush=True)
    rows = validate_files(destination, expected_names())
    if rows != manifest["rows_by_split"]:
        raise RuntimeError(f"row counts differ from remote: {rows}")
    atomic_json(destination / "verified.json", {"manifest_sha256": sha(manifest_path), "rows_by_split": rows,
                                                 "verified_utc": datetime.now(timezone.utc).isoformat()})
    print(f"[TRANSFER VERIFIED] 48 files; rows={rows}; local={destination}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pack", "pull", "verify"], nargs="?", default="pack")
    ap.add_argument("-s", "--session", default="shein-f4")
    ap.add_argument("--source", type=Path, default=REMOTE_ART / "v4_base")
    ap.add_argument("--remote-pack", type=Path, default=REMOTE_PACK)
    ap.add_argument("--drive-pack", type=Path, default=DRIVE_PACK)
    ap.add_argument("--local-out", type=Path, default=LOCAL_OUT)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=1, help="concurrent local chunk downloads (try 3)")
    args = ap.parse_args()
    if args.jobs < 1 or args.retries < 1:
        ap.error("--jobs and --retries must be positive")
    if args.action == "pack":
        pack(args.source, args.remote_pack, args.drive_pack)
    elif args.action == "pull":
        pull(args.session, args.local_out, args.remote_pack, args.retries, args.jobs)
    else:
        manifest = load_manifest(args.local_out / "manifest.json")
        for item in manifest["files"]:
            path = args.local_out / item["name"]
            if path.stat().st_size != item["size"] or sha(path) != item["sha256"]:
                raise RuntimeError(f"local checksum mismatch: {path}")
        rows = validate_files(args.local_out, expected_names())
        if rows != manifest["rows_by_split"]:
            raise RuntimeError("local row count mismatch")
        print(f"[LOCAL VERIFIED] 48 files; rows={rows}")


if __name__ == "__main__":
    main()
