"""Restore the private NVMe workspace and produce V4 Stage 0 family OOFs."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.sync_checkpoint import compute_sha256, init_workspace, load_config, resolve_runtime_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/exp_v4_base.yaml")
    opts = parser.parse_args()
    cfg = load_config(opts.config)
    paths = resolve_runtime_paths(cfg)
    work = paths["work_root"]
    output = paths["artifacts_dir"]
    private = paths["drive_mount_root"]
    if not os.path.ismount(private.parent) or not private.is_dir():
        raise SystemExit("Private Drive is not mounted")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
    if "L4" not in gpu:
        raise SystemExit(f"Expected an NVIDIA L4: {gpu.strip()}")
    print(f"L4 and private Drive verified: {gpu.strip()}", flush=True)
    expected = {
        "train_csv": "cc0f25569dd728de613753a85489d463cbce0f607fc9eb0bf76184ca991587b1",
        "test_csv": "f2280f016543dbbd61b42c9752b197d2115989fba0d413e5f914f564a2b8aed4",
        "score_script": "13c47c6e8eafab7822171a1e48e75581a471e208017e504393a850c8254b9a45",
    }
    manifest = init_workspace(cfg)
    if any(manifest["files"].get(key, {}).get("sha256") != digest for key, digest in expected.items()):
        raise RuntimeError("Original asset SHA256 mismatch")
    prior = paths["drive_checkpoint_dir"].parent / "artifacts"
    for name in ("train_core.parquet", "test_core.parquet", "category_maps.json", "data_profile.json",
                 "post_no_map.parquet", "stage_events_clean.parquet", "stage_events_clean.json"):
        source = prior / name
        destination = output / name
        if not destination.exists() and source.is_file():
            shutil.copy2(source, destination)
            if compute_sha256(source) != compute_sha256(destination):
                raise RuntimeError(f"Checkpoint copy changed: {name}")

    def run(module: str, *args: str) -> None:
        subprocess.run([sys.executable, "-u", "-m", module, "--config", opts.config, *args], cwd=work, check=True)

    if any(not (output / name).exists() for name in ("train_core.parquet", "test_core.parquet", "category_maps.json", "post_no_map.parquet")):
        run("src.preprocess")
    run("src.split_and_ipcw")
    run("src.stage_agg")
    splits = "val_early,val_clean,val_main"
    run("src.features", "--splits", splits)
    run("tests.test_no_leakage")
    run("src.sync_checkpoint", "--push")
    run("src.train_opt_suite", "--splits", splits, "--save-per-seed", "--skip-existing", "--do-blend")
    run("src.sync_checkpoint", "--push")


if __name__ == "__main__":
    main()
