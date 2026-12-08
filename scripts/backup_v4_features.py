"""Back up the six V4-0 feature Parquets from Colab NVMe to private Drive.

Run on the existing Colab VM: python3 -u -m scripts.backup_v4_features
This script never reads or writes the original competition CSVs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path("/content/work_f4/artifacts/v4_base/features")
DESTINATION = Path("/content/drive/MyDrive/shein_f4_checkpoints/v4/artifacts/features")
NAMES = tuple(f"feat_{split}_{kind}.parquet"
              for split in ("val_early", "val_clean", "val_main")
              for kind in ("train", "target"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not os.path.ismount("/content/drive") or not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Private Google Drive is not mounted at /content/drive")
    missing = [str(SOURCE / name) for name in NAMES if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError(f"V4-0 features incomplete: {missing}")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    entries = []
    for name in NAMES:
        source = SOURCE / name
        target = DESTINATION / name
        source_size = source.stat().st_size
        source_sha = sha256(source)
        copied = False
        if not (target.is_file() and target.stat().st_size == source_size and sha256(target) == source_sha):
            temp = target.with_name(target.name + ".tmp")
            shutil.copyfile(source, temp)
            if temp.stat().st_size != source_size or sha256(temp) != source_sha or sha256(source) != source_sha:
                temp.unlink(missing_ok=True)
                raise RuntimeError(f"Source changed or Drive copy differs: {name}")
            os.replace(temp, target)
            copied = True
        if target.stat().st_size != source_size or sha256(target) != source_sha:
            raise RuntimeError(f"Drive verification failed: {name}")
        entries.append({"name": name, "source_path": str(source), "drive_path": str(target),
                        "size_bytes": source_size, "source_sha256": source_sha,
                        "drive_sha256": source_sha})
        print(f"[{'COPIED' if copied else 'VERIFIED'}] {name} {source_size:,} bytes SHA256={source_sha}", flush=True)
    manifest = {"version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_root": str(SOURCE), "drive_root": str(DESTINATION), "files": entries}
    manifest_path = DESTINATION / "feature_backup_manifest.json"
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, manifest_path)
    print(f"[V4 FEATURES BACKED UP] files={len(entries)} manifest={manifest_path} "
          f"SHA256={sha256(manifest_path)}", flush=True)


if __name__ == "__main__":
    main()
