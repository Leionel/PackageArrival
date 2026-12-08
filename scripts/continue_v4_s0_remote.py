"""Wait for v4_s0, then run V4-0 scoring, isolated anchor, replay, and OOF packing.

Run on the existing Colab VM. A JSON journal records verified completed steps so
restarting this script does not append duplicate score rows to experiments_log.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/content/work_f4")
ART = WORK / "artifacts"
BASE = ART / "v4_base"
ANCHOR = ART / "v4_anchor"
SCORES = BASE / "v4_s0_scores"
PRIVATE = Path("/content/drive/MyDrive/shein_f4_checkpoints/v4")
JOURNAL = ART / "v4_s0_continue.json"
STEPS = ("A_dev", "anchor", "B_replay", "backup", "pack")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file() and stat.read_text().split()[2] == "Z":
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def wait_base(interval: int, max_wait: int) -> None:
    rc_file = ART / "bg_logs/v4_s0.rc"
    pid_file = ART / "bg_logs/v4_s0.pid"
    if not pid_file.is_file():
        raise RuntimeError(f"missing background PID file: {pid_file}")
    pid = int(pid_file.read_text().strip())
    deadline = time.monotonic() + max_wait
    timer = threading.Event()
    while True:
        if rc_file.is_file():
            rc = int(rc_file.read_text().strip())
            if rc != 0:
                raise RuntimeError(f"v4_s0 failed with rc={rc}; see bg_logs/v4_s0.log")
            print(f"[BASE COMPLETE] rc=0 pid={pid}", flush=True)
            return
        if not alive(pid):
            raise RuntimeError("v4_s0 PID disappeared without rc; refusing to run comparisons")
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"v4_s0 still active after {max_wait}s; resume this script later")
        print(f"[BASE WAIT] pid={pid}; next check in {min(interval, int(left))}s", flush=True)
        timer.wait(min(interval, left))


def run(*command: str) -> None:
    print(f"[RUN] {' '.join(command)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK)
    subprocess.run([sys.executable, "-u", "-m", *command], cwd=WORK, env=env, check=True)


def score_evidence(mode: str) -> list[Path]:
    table = SCORES / f"seed_comparison_{mode}.csv"
    provenance = SCORES / f"provenance_{mode}.json"
    if not table.is_file() or not provenance.is_file():
        raise FileNotFoundError(f"incomplete {mode} scoring summary")
    rows = list(csv.DictReader(table.open(newline="", encoding="utf-8")))
    expected = 6 if mode == "A_dev" else 9
    if len(rows) != expected:
        raise ValueError(f"{mode} expected {expected} score rows, got {len(rows)}")
    wanted = {("A_dev_fit", "val_clean"), ("A_dev", "val_main")} if mode == "A_dev" else {
        ("B_replay", split) for split in ("val_early", "val_clean", "val_main")}
    if {(r["mode"], r["target"], r["variant"]) for r in rows} != {
            (mode_name, split, variant) for mode_name, split in wanted
            for variant in ("2026", "2027", "two_seed")}:
        raise ValueError(f"{mode} scoring rows have unexpected modes/splits/seeds")
    paths = [table, provenance]
    for row in rows:
        pred = SCORES / f"pred_{row['mode']}_{row['variant']}_{row['target']}.csv"
        carrier = SCORES / f"carrier_{row['mode']}_{row['variant']}_{row['target']}.csv"
        if not carrier.is_file() or not pred.is_file() or digest(pred) != row["pred_sha256"]:
            raise RuntimeError(f"score output missing or digest mismatch: {pred}")
        paths.extend((pred, carrier))
    return paths


def anchor_evidence() -> list[Path]:
    manifest = ANCHOR / "anchor_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["target_split"] != "val_anchor" or digest(ANCHOR / "val_anchor_truth.csv") != data["truth_sha256"]:
        raise ValueError("anchor manifest/truth mismatch")
    paths = [manifest, ANCHOR / "anchor_visible_carriers.csv", ANCHOR / "val_early_truth.csv"]
    for family in ("xgb", "xgb_log", "xgb_aft", "nn", "cat"):
        for suffix in ("", "_seed2026", "_seed2027"):
            paths.append(ANCHOR / f"opt_{family}_oof_val_early{suffix}.parquet")
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("anchor evidence incomplete")
    return paths


def copy_verified(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = digest(source)
    if destination.is_file() and digest(destination) == source_hash:
        return
    tmp = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, tmp)
    if digest(tmp) != source_hash:
        raise RuntimeError(f"Drive backup changed: {source}")
    os.replace(tmp, destination)


def backup() -> list[Path]:
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("private Google Drive is not mounted")
    score_paths = score_evidence("A_dev") + score_evidence("B_replay")
    anchor_paths = anchor_evidence()
    for path in score_paths:
        copy_verified(path, PRIVATE / "artifacts/v4_base/v4_s0_scores" / path.name)
    # The anchor runner already backs up all 15 OOFs and its evidence. Do not
    # copy those large files a second time or blur the separate anchor location.
    private_anchor = PRIVATE / "anchor/anchor_manifest.json"
    if not private_anchor.is_file() or digest(private_anchor) != digest(ANCHOR / "anchor_manifest.json"):
        raise RuntimeError("isolated anchor manifest backup missing or changed")
    # Small, direct-download package: summaries and carrier tables, never OOF/prediction CSV.
    small = [p for p in score_paths if not p.name.startswith("pred_")]
    small += [ANCHOR / "anchor_manifest.json", ANCHOR / "anchor_visible_carriers.csv"]
    package = BASE / "v4_s0_summaries.tar.gz"
    tmp = package.with_name(package.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as archive:
        for path in small:
            archive.add(path, arcname=("anchor/" if path.parent == ANCHOR else "scores/") + path.name)
    os.replace(tmp, package)
    if package.stat().st_size > 18 * 1024 * 1024:
        raise RuntimeError("summary package exceeds 18 MiB")
    copy_verified(package, PRIVATE / "artifacts/v4_base" / package.name)
    print(f"[BACKUP] {len(score_paths)} score files; {len(anchor_paths)} anchor files; "
          f"summary={package.stat().st_size:,} bytes SHA256={digest(package)}", flush=True)
    return score_paths + [private_anchor, package]


def pack_evidence() -> list[Path]:
    from scripts.transfer_v4_oof import expected_names, load_manifest, sha

    folder = ART / "v4_oof_transfer"
    manifest = load_manifest(folder / "manifest.json")
    private_manifest = PRIVATE / "artifacts/v4_oof_transfer/manifest.json"
    if not private_manifest.is_file() or sha(private_manifest) != sha(folder / "manifest.json"):
        raise RuntimeError("OOF transfer manifest is not backed up")
    if len(expected_names()) != len(manifest["files"]):
        raise RuntimeError("OOF transfer file count mismatch")
    return [folder / "manifest.json", private_manifest]


def evidence(step: str) -> list[Path]:
    return {"A_dev": lambda: score_evidence("A_dev"), "anchor": anchor_evidence,
            "B_replay": lambda: score_evidence("B_replay"), "backup": backup,
            "pack": pack_evidence}[step]()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=50, help="bounded rc check interval, seconds (45..60)")
    ap.add_argument("--max-wait", type=int, default=12 * 3600)
    args = ap.parse_args()
    if not 45 <= args.interval <= 60 or args.max_wait <= 0:
        ap.error("interval must be 45..60 seconds and max-wait positive")
    wait_base(args.interval, args.max_wait)
    journal = json.loads(JOURNAL.read_text(encoding="utf-8")) if JOURNAL.exists() else {"steps": {}}
    commands = {"A_dev": ("scripts.score_v4_s0", "--mode", "A_dev"),
                "anchor": ("scripts.run_v4_anchor_remote",),
                "B_replay": ("scripts.score_v4_s0", "--mode", "B_replay", "--anchor-dir", str(ANCHOR)),
                "pack": ("scripts.transfer_v4_oof", "pack")}
    for step in STEPS:
        print(f"[STEP] {step}", flush=True)
        recorded = journal["steps"].get(step)
        if recorded:
            paths = evidence(step) if step != "backup" else [Path(p) for p in recorded["sha256"]]
            if {str(p): digest(p) for p in paths} != recorded["sha256"]:
                raise RuntimeError(f"recorded {step} evidence changed; stopping instead of rerunning")
            print(f"[RESUME VERIFIED] {step}", flush=True)
            continue
        # A completed output may precede its journal write after a disconnect.
        # Partial scoring would append duplicate experiment rows if restarted.
        if step in ("A_dev", "B_replay"):
            mode = step
            if (SCORES / f"seed_comparison_{mode}.csv").exists() or \
                    (SCORES / f"provenance_{mode}.json").exists():
                paths = score_evidence(mode)
                journal["steps"][step] = {"sha256": {str(p): digest(p) for p in paths},
                                          "finished_utc": datetime.now(timezone.utc).isoformat()}
                write_json(JOURNAL, journal)
                print(f"[RECOVERED VERIFIED] {step}", flush=True)
                continue
            if list(SCORES.glob(f"pred_*{'A_dev' if step == 'A_dev' else 'B_replay'}*.csv")):
                raise RuntimeError(f"partial {step} score outputs exist without journal; inspect before rerun")
        if step == "anchor" and (ANCHOR / "anchor_manifest.json").exists():
            paths = anchor_evidence()
            journal["steps"][step] = {"sha256": {str(p): digest(p) for p in paths},
                                      "finished_utc": datetime.now(timezone.utc).isoformat()}
            write_json(JOURNAL, journal)
            print("[RECOVERED VERIFIED] anchor", flush=True)
            continue
        if step == "backup":
            paths = backup()
        else:
            run(*commands[step])
            paths = evidence(step)
        journal["steps"][step] = {"sha256": {str(p): digest(p) for p in paths},
                                  "finished_utc": datetime.now(timezone.utc).isoformat()}
        write_json(JOURNAL, journal)
        print(f"[STEP VERIFIED] {step} ({len(paths)} evidence files)", flush=True)
    print("[CONTINUATION COMPLETE] A_dev, anchor, B_replay, backup, OOF pack", flush=True)


if __name__ == "__main__":
    main()
