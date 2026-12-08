"""Restore verified V4-0 evidence from private Drive and resume scoring only.

Run in a fresh, same-account Colab session after mounting private Drive and
uploading the current code. No model training or original CSV access occurs.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from scripts.transfer_v4_oof import expected_names, load_manifest, validate_files

WORK = Path("/content/work_f4")
PRIVATE = Path("/content/drive/MyDrive/shein_f4_checkpoints/v4")
ART = WORK / "artifacts"
BASE = ART / "v4_base"
ANCHOR = ART / "v4_anchor"
EXPECTED_CORE = {
    "train_core.parquet": "ee05addb8a62b8c7586b66cf692ac14ae7216e9194155f0f31057049f4060806",
    "test_core.parquet": "95cf97fa2e8a2e572cab5760d86fa0945ad15000bd04d117a53065f770d21d1a",
}
CORE_BACKUP_EVIDENCE = (
    "The old private Drive artifacts and the V4 checkpoint artifacts core copies "
    "were independently compared byte-for-byte; schema and row counts were checked "
    "(train 5267074, test 911415)."
)
FAMILIES = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
SEEDS = ("", "_seed2026", "_seed2027")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_checked(source: Path, target: Path, expected: str, size: int | None = None) -> None:
    if not source.is_file() or (size is not None and source.stat().st_size != size) or sha(source) != expected:
        raise RuntimeError(f"Private backup missing or SHA mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == source.stat().st_size and sha(target) == expected:
        return
    temp = target.with_name(target.name + ".restoring")
    shutil.copyfile(source, temp)
    if (size is not None and temp.stat().st_size != size) or sha(temp) != expected:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"NVMe restore SHA mismatch: {target}")
    os.replace(temp, target)


def restore_chunked(item: dict, chunks_root: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == item["size"] and sha(target) == item["sha256"]:
        return
    temp = target.with_name(target.name + ".restoring")
    with temp.open("wb") as output:
        for chunk in item["chunks"]:
            source = chunks_root / chunk["name"]
            if not source.is_file() or source.stat().st_size != chunk["size"] or sha(source) != chunk["sha256"]:
                temp.unlink(missing_ok=True)
                raise RuntimeError(f"Private OOF chunk missing or SHA mismatch: {source}")
            with source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, 8 * 1024 * 1024)
    if temp.stat().st_size != item["size"] or sha(temp) != item["sha256"]:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Assembled OOF SHA mismatch: {target}")
    os.replace(temp, target)


def restore_base() -> dict[str, int]:
    source = PRIVATE / "artifacts"
    manifest_path = source / "v4_oof_transfer/manifest.json"
    manifest = load_manifest(manifest_path)
    if set(expected_names()) != {item["name"] for item in manifest["files"]}:
        raise RuntimeError("OOF manifest does not contain exactly the expected 48 files")
    for name, expected in EXPECTED_CORE.items():
        copy_checked(source / name, BASE / name, expected)
        print(f"[CORE RESTORED] {name} SHA256={expected}", flush=True)
    for item in manifest["files"]:
        target = BASE / item["name"]
        direct = source / item["name"]
        if direct.is_file():
            copy_checked(direct, target, item["sha256"], item["size"])
        else:
            restore_chunked(item, manifest_path.parent, target)
        print(f"[OOF RESTORED] {item['name']} SHA256={item['sha256']}", flush=True)
    rows = validate_files(BASE, expected_names())
    if rows != manifest["rows_by_split"]:
        raise RuntimeError(f"OOF row counts differ from verified transfer manifest: {rows}")
    provenance = {"core_sha256": EXPECTED_CORE, "core_backup_evidence": CORE_BACKUP_EVIDENCE,
                  "oof_manifest_sha256": sha(manifest_path), "rows_by_split": rows}
    (BASE / "v4_s0_restore_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return rows


def restore_anchor() -> dict:
    source = PRIVATE / "anchor"
    manifest_src = source / "anchor_manifest.json"
    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    if (manifest.get("target_split") != "val_anchor" or
            manifest.get("cutoff") != "2026-08-16 00:00:00" or
            manifest.get("val_start") != manifest.get("cutoff") or
            manifest.get("val_end") != "2026-08-24 23:59:59"):
        raise ValueError("Private anchor manifest has unexpected provenance")
    copy_checked(manifest_src, ANCHOR / manifest_src.name, sha(manifest_src))
    copy_checked(source / "val_early_truth.csv", ANCHOR / "val_early_truth.csv", manifest["truth_sha256"])
    support = source / "anchor_visible_carriers.csv"
    copy_checked(support, ANCHOR / support.name, sha(support))
    for family in FAMILIES:
        for seed in SEEDS:
            name = f"opt_{family}_oof_val_early{seed}.parquet"
            src = source / name
            # The anchor runner copied and SHA-checked each OOF to private Drive.
            # Recheck it on both sides of this restore; the scorer checks all IDs.
            copy_checked(src, ANCHOR / name, sha(src))
            alias = ANCHOR / f"opt_{family}_oof_val_anchor{seed}.parquet"
            if alias.exists() and (not alias.is_symlink() or alias.resolve() != (ANCHOR / name).resolve()):
                raise RuntimeError(f"Unexpected anchor alias: {alias}")
            if not alias.exists():
                alias.symlink_to(ANCHOR / name)
    alias = ANCHOR / "val_anchor_truth.csv"
    if alias.exists() and (not alias.is_symlink() or alias.resolve() != (ANCHOR / "val_early_truth.csv").resolve()):
        raise RuntimeError(f"Unexpected anchor truth alias: {alias}")
    if not alias.exists():
        alias.symlink_to(ANCHOR / "val_early_truth.csv")
    if sha(alias) != manifest["truth_sha256"]:
        raise RuntimeError("Anchor truth alias SHA mismatch")
    print(f"[ANCHOR RESTORED] 15 OOFs and truth; visible={manifest['visible_labels']}", flush=True)
    return manifest


def score(mode: str, *extra: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK)
    subprocess.run([sys.executable, "-u", "-m", "scripts.score_v4_s0", "--mode", mode, *extra],
                   cwd=WORK, env=env, check=True)
    from scripts.continue_v4_s0_remote import score_evidence
    files = score_evidence(mode)
    print(f"[SCORE VERIFIED] {mode}: {len(files)} evidence files", flush=True)


def private_tar_archive() -> None:
    """Optional single-file download fallback; kept solely on mounted private Drive."""
    source_manifest = PRIVATE / "artifacts/v4_oof_transfer/manifest.json"
    manifest = load_manifest(source_manifest)
    names = expected_names()
    if {item["name"] for item in manifest["files"]} != set(names):
        raise RuntimeError("Verified source manifest is incomplete")
    dest = PRIVATE / "artifacts/v4_oof_verified.tar"
    temp = dest.with_name(dest.name + ".tmp")
    with tarfile.open(temp, "w") as archive:
        for item in manifest["files"]:
            path = BASE / item["name"]
            if path.stat().st_size != item["size"] or sha(path) != item["sha256"]:
                temp.unlink(missing_ok=True)
                raise RuntimeError(f"Source changed before private archive: {path}")
            archive.add(path, arcname=item["name"], recursive=False)
    archive_sha = sha(temp)
    os.replace(temp, dest)
    if sha(dest) != archive_sha:
        raise RuntimeError("Private tar changed after publication")
    info = {"archive": dest.name, "size": dest.stat().st_size, "sha256": archive_sha,
            "source_manifest_sha256": sha(source_manifest), "files": len(names),
            "rows_by_split": manifest["rows_by_split"], "core_sha256": EXPECTED_CORE,
            "core_backup_evidence": CORE_BACKUP_EVIDENCE}
    sidecar = dest.with_suffix(dest.suffix + ".json")
    sidecar.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[PRIVATE TAR VERIFIED] size={info['size']} SHA256={archive_sha}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-tar", action="store_true",
                    help="Also create a single uncompressed OOF tar in private Drive")
    ap.add_argument("--archive-only", action="store_true",
                    help="Verify/restore OOFs and create private tar without rerunning scores")
    args = ap.parse_args()
    if not os.path.ismount("/content/drive") or not (PRIVATE / "artifacts").is_dir():
        raise RuntimeError("Same-account private Google Drive is not mounted")
    if not (WORK / "tools/score.py").is_file() or sha(WORK / "tools/score.py") != \
            "13c47c6e8eafab7822171a1e48e75581a471e208017e504393a850c8254b9a45":
        raise RuntimeError("Official scorer missing or SHA mismatch")
    rows = restore_base()
    if args.archive_only:
        print(f"[RESTORE VERIFIED] rows={rows}", flush=True)
        private_tar_archive()
        return
    anchor = restore_anchor()
    print(f"[RESTORE VERIFIED] rows={rows}; anchor cutoff={anchor['cutoff']}", flush=True)
    score("A_dev")
    score("B_replay", "--anchor-dir", str(ANCHOR))
    from scripts.continue_v4_s0_remote import backup
    backup()
    if args.private_tar:
        private_tar_archive()
    print("[V4-0 SCORING CONTINUED] summaries backed up; no stage gate asserted", flush=True)


if __name__ == "__main__":
    main()
