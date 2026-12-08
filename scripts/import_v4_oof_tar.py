"""Import the private V4 OOF archive after local download.

The archive producer stores 48 data files in the tar and its verified transfer
manifest separately. Supply that manifest with --manifest if it is not already
in artifacts/v4_oof/manifest.json. No archive path is used as a filesystem path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from transfer_v4_oof import LOCAL_OUT, atomic_json, expected_names, load_manifest, sha, validate_files


def import_archive(archive: Path, sidecar: Path, manifest_path: Path, output: Path) -> dict[str, int]:
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    if (info.get("archive") != archive.name or info.get("size") != archive.stat().st_size
            or info.get("sha256") != sha(archive) or info.get("files") != 48):
        raise ValueError("tar size/SHA or sidecar metadata mismatch")
    names = expected_names()
    allowed = set(names)
    manifest_sha = info.get("source_manifest_sha256")
    if not isinstance(manifest_sha, str) or len(manifest_sha) != 64:
        raise ValueError("sidecar has no source manifest SHA256")
    # The current producer puts the manifest beside the tar, not inside it.
    if not manifest_path.is_file() or sha(manifest_path) != manifest_sha:
        raise ValueError("separate transfer manifest missing or SHA256 mismatch")
    manifest = load_manifest(manifest_path)
    by_name = {item["name"]: item for item in manifest["files"]}
    if set(by_name) != allowed or manifest["rows_by_split"] != info.get("rows_by_split"):
        raise ValueError("manifest contents differ from archive sidecar")
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:") as tf:
        members = tf.getmembers()
        seen: set[str] = set()
        for member in members:
            name = member.name
            if (not member.isfile() or name not in allowed or name in seen
                    or name != Path(name).name or "\\" in name or member.size != by_name.get(name, {}).get("size")):
                raise ValueError(f"unsafe, duplicate, extra, or wrong-size tar member: {name!r}")
            seen.add(name)
        if seen != allowed or len(members) != 48:
            raise ValueError(f"tar is incomplete: missing={sorted(allowed - seen)}")
        for member in members:
            item = by_name[member.name]
            target = output / member.name
            valid_existing = (target.is_file() and target.stat().st_size == item["size"]
                              and sha(target) == item["sha256"])
            temp = target.with_name(target.name + ".importing")
            if not valid_existing:
                temp.unlink(missing_ok=True)
            digest = hashlib.sha256()
            count = 0
            source = tf.extractfile(member)
            if source is None:
                raise ValueError(f"unable to read tar member: {member.name}")
            with source:
                with (open(temp, "wb") if not valid_existing else open(os.devnull, "wb")) as sink:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        count += len(block)
                        digest.update(block)
                        if not valid_existing:
                            sink.write(block)
            if count != item["size"] or digest.hexdigest() != item["sha256"]:
                temp.unlink(missing_ok=True)
                raise ValueError(f"tar member SHA256 mismatch: {member.name}")
            if not valid_existing:
                os.replace(temp, target)
            print(f"[IMPORTED] {member.name} SHA256={item['sha256']}", flush=True)
    local_manifest = output / "manifest.json"
    if local_manifest.resolve() != manifest_path.resolve():
        temp_manifest = local_manifest.with_name(local_manifest.name + ".importing")
        temp_manifest.write_bytes(manifest_path.read_bytes())
        if sha(temp_manifest) != manifest_sha:
            raise ValueError("manifest copy changed")
        os.replace(temp_manifest, local_manifest)
    rows = validate_files(output, names)
    if rows != info["rows_by_split"]:
        raise ValueError(f"row counts differ from sidecar: {rows}")
    atomic_json(output / "verified.json", {"manifest_sha256": manifest_sha,
                                                   "archive_sha256": info["sha256"],
                                                   "rows_by_split": rows,
                                                   "verified_utc": datetime.now(timezone.utc).isoformat(),
                                                   "transport": "private_drive_tar"})
    print(f"[V4 TAR IMPORT VERIFIED] files=48 rows={rows} output={output}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path, help="downloaded v4_oof_verified.tar")
    ap.add_argument("--sidecar", type=Path, help="downloaded v4_oof_verified.tar.json")
    ap.add_argument("--manifest", type=Path, default=LOCAL_OUT / "manifest.json")
    ap.add_argument("--output", type=Path, default=LOCAL_OUT)
    args = ap.parse_args()
    import_archive(args.archive, args.sidecar or Path(str(args.archive) + ".json"),
                   args.manifest, args.output)


if __name__ == "__main__":
    main()
