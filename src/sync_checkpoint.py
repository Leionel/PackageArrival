"""双层存储与断点同步管理器（Colab NVMe <-> 私有 Google Drive <-> 本地离线复现）。

遵循全局红线：
1. 原始资产只读，绝不修改 train/test CSV 与 tools/score.py；
2. Colab 远端严禁直接对 /content/drive/... 下的 3.3GB CSV 流式计算，首次必须拷入本地 NVMe /content/work_f4/raw_data/；
3. 完整兼容非 Colab 纯本地相对路径 ./data/ 与 ./F4_包裹何时到_资料包/data/（评委离线复现）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_colab_env() -> bool:
    if any(k in os.environ for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_JUPYTER_IP")):
        return True
    return Path("/content").exists() and platform.system() == "Linux"


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def probe_hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": None,
        "ram_avail_gb": None,
        "gpu_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "is_colab": is_colab_env(),
    }
    try:
        if Path("/proc/meminfo").exists():
            mem: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    mem[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in mem:
                info["ram_total_gb"] = round(mem["MemTotal"] / (1024 * 1024), 2)
            if "MemAvailable" in mem:
                info["ram_avail_gb"] = round(mem["MemAvailable"] / (1024 * 1024), 2)
    except Exception:
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_available"] = True
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    return info


def get_work_root(cfg: dict[str, Any], project_root: Path | None = None) -> Path:
    if is_colab_env():
        return Path(cfg["paths"]["colab_work_dir"])
    if project_root is not None:
        return project_root.resolve()
    return Path.cwd().resolve()


def _find_file_in_candidates(
    candidates: list[Path], filename: str, fallback_search_root: Path | None = None, max_depth: int = 4
) -> Path | None:
    for c in candidates:
        p = c / filename
        if p.is_file():
            return p
    if fallback_search_root is not None and fallback_search_root.exists():
        root_depth = len(fallback_search_root.parts)
        for dirpath, dirnames, filenames in os.walk(fallback_search_root):
            cur_depth = len(Path(dirpath).parts) - root_depth
            if cur_depth >= max_depth:
                dirnames[:] = []
            if filename in filenames:
                return Path(dirpath) / filename
    return None


def resolve_runtime_paths(cfg: dict[str, Any], project_root: Path | None = None) -> dict[str, Path]:
    work_root = get_work_root(cfg, project_root)
    p_cfg = cfg["paths"]
    paths = {
        "work_root": work_root,
        "raw_data_dir": work_root / p_cfg["raw_data_dir"],
        "artifacts_dir": work_root / p_cfg["artifacts_dir"],
        "models_dir": work_root / p_cfg["models_dir"],
        "submissions_dir": work_root / p_cfg["submissions_dir"],
        "figures_dir": work_root / p_cfg["figures_dir"],
        "score_script": work_root / p_cfg["score_script"],
        "drive_mount_root": Path(p_cfg["drive_mount_root"]),
        "drive_checkpoint_dir": Path(p_cfg["drive_checkpoint_dir"]),
    }
    train_name = p_cfg["train_filename"]
    test_name = p_cfg["test_filename"]

    if is_colab_env():
        paths["train_csv"] = paths["raw_data_dir"] / train_name
        paths["test_csv"] = paths["raw_data_dir"] / test_name
    else:
        local_candidates = [paths["raw_data_dir"]] + [work_root / c for c in p_cfg["local_raw_candidates"]]
        found_train = _find_file_in_candidates(local_candidates, train_name)
        found_test = _find_file_in_candidates(local_candidates, test_name)
        paths["train_csv"] = found_train if found_train else (paths["raw_data_dir"] / train_name)
        paths["test_csv"] = found_test if found_test else (paths["raw_data_dir"] / test_name)
    return paths


def _copy_if_needed(src: Path, dst: Path, label: str) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        print(f"[SKIP] {label} 已就绪（字节数一致: {dst.stat().st_size:,}）: {dst}")
        return False
    t0 = time.time()
    print(f"[COPY] 正在拷贝 {label} ({src.stat().st_size / (1024**2):.1f} MB): {src} -> {dst}")
    shutil.copy2(src, dst)
    elapsed = time.time() - t0
    speed = (dst.stat().st_size / (1024**2)) / max(elapsed, 1e-3)
    print(f"[DONE] {label} 拷贝完成，耗时 {elapsed:.2f}s ({speed:.1f} MB/s)")
    return True


def init_workspace(cfg: dict[str, Any], skip_sha256: bool = False) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    for key in ("raw_data_dir", "artifacts_dir", "models_dir", "submissions_dir", "figures_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)

    p_cfg = cfg["paths"]
    train_name = p_cfg["train_filename"]
    test_name = p_cfg["test_filename"]
    in_colab = is_colab_env()

    manifest: dict[str, Any] = {
        "initialized_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_colab": in_colab,
        "work_root": str(paths["work_root"]),
        "hardware": probe_hardware(),
        "files": {},
        "parquet_restored_from_drive": False,
    }

    if in_colab:
        drive_root = paths["drive_mount_root"]
        drive_ckpt = paths["drive_checkpoint_dir"]
        if not drive_root.exists():
            raise RuntimeError(
                f"未检测到已挂载的 Google Drive 目录: {drive_root}。\n"
                "请先在交互式终端执行 `colab drivemount -s shein-f4` 完成私有云盘授权挂载。"
            )
        try:
            _makedirs_fuse_safe(drive_ckpt)
        except OSError as exc:
            fallback_ckpt = drive_root / "shein_f4_v5_fallback_ckpts"
            print(
                f"[WARN] Drive 断点目录不可写（可能为失效共享快捷方式）: {drive_ckpt} ({exc})，"
                f"自动切换至自有目录: {fallback_ckpt}",
                flush=True,
            )
            try:
                _makedirs_fuse_safe(fallback_ckpt)
                drive_ckpt = fallback_ckpt
                p_cfg["drive_checkpoint_dir"] = str(fallback_ckpt)
            except OSError as exc2:
                print(f"[WARN] Drive 回退目录就绪检查异常（将仅使用本地 NVMe）: {exc2}", flush=True)

        # 1. 若 Drive 已有备份 Parquet，3 秒冷启动拷回 NVMe
        ckpt_art = drive_ckpt / "artifacts"
        restored_any = False
        for fname in ("train_core.parquet", "test_core.parquet", "category_maps.json", "data_profile.json"):
            src_p = ckpt_art / fname
            dst_p = paths["artifacts_dir"] / fname
            try:
                has_src = src_p.is_file()
            except OSError:
                has_src = False
            if has_src:
                _copy_if_needed(src_p, dst_p, f"Drive缓存/{fname}")
                restored_any = True
        manifest["parquet_restored_from_drive"] = restored_any

        # 2. 从 Drive 定位原始 CSV 并拷入本地 NVMe /content/work_f4/raw_data/
        drive_candidates = [Path(c) for c in p_cfg["drive_raw_candidates"]]
        src_train = _find_file_in_candidates(drive_candidates, train_name, fallback_search_root=drive_root)
        src_test = _find_file_in_candidates(drive_candidates, test_name, fallback_search_root=drive_root)
        if src_train is None or src_test is None:
            raise FileNotFoundError(
                f"未在私有 Google Drive ({drive_root}) 中找到原始数据文件！\n"
                f"  train_found={src_train}\n"
                f"  test_found={src_test}\n"
                f"请先将 {train_name} 与 {test_name} 上传到私有 Google Drive（例如 MyDrive/shein/F4_包裹何时到_资料包/data/）。"
            )
        _copy_if_needed(src_train, paths["train_csv"], train_name)
        _copy_if_needed(src_test, paths["test_csv"], test_name)
        manifest["drive_sources"] = {"train_csv": str(src_train), "test_csv": str(src_test)}

        # 检查 score.py 是否在工作目录；若无则尝试从 Drive 同步
        if not paths["score_script"].is_file():
            src_score = _find_file_in_candidates(
                [src_train.parent.parent / "tools", drive_root / "shein" / "F4_包裹何时到_资料包" / "tools"],
                "score.py",
                fallback_search_root=drive_root,
            )
            if src_score is not None:
                _copy_if_needed(src_score, paths["score_script"], "tools/score.py")
    else:
        if not paths["train_csv"].is_file() or not paths["test_csv"].is_file():
            raise FileNotFoundError(
                f"本地未找到原始数据文件：train={paths['train_csv']}, test={paths['test_csv']}"
            )
        if not paths["score_script"].is_file():
            alt_score = paths["work_root"] / "F4_包裹何时到_资料包" / "tools" / "score.py"
            if alt_score.is_file():
                _copy_if_needed(alt_score, paths["score_script"], "tools/score.py")

    # 校验文件大小与 SHA256
    for key in ("train_csv", "test_csv", "score_script"):
        fpath = paths[key]
        if fpath.is_file():
            entry: dict[str, Any] = {
                "path": str(fpath),
                "size_bytes": fpath.stat().st_size,
            }
            if not skip_sha256:
                t0 = time.time()
                entry["sha256"] = compute_sha256(fpath)
                entry["sha256_sec"] = round(time.time() - t0, 2)
            manifest["files"][key] = entry

    manifest_path = paths["artifacts_dir"] / "raw_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 初始化完成，资产清单已写入: {manifest_path}")
    return manifest


def _makedirs_fuse_safe(p: Path, retries: int = 3) -> None:
    """Create directory safely across transient Google Drive FUSE stat/mkdir races."""
    for attempt in range(retries):
        try:
            if p.parent.exists():
                os.listdir(p.parent)
        except OSError:
            pass
        try:
            if p.is_dir():
                return
            p.mkdir(parents=True, exist_ok=True)
            return
        except (FileExistsError, OSError):
            try:
                os.listdir(p)
                return
            except OSError:
                pass
            if p.is_dir():
                return
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def push_checkpoints(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    if not is_colab_env():
        print("[INFO] 当前为非 Colab 本地模式，无需向 Google Drive 推送断点。")
        return {"pushed_files": 0, "skipped_files": 0}

    drive_root = paths["drive_mount_root"]
    if not drive_root.exists():
        raise RuntimeError(f"Google Drive 未挂载: {drive_root}")

    drive_ckpt = paths["drive_checkpoint_dir"]
    pushed = 0
    skipped = 0
    total_mb = 0.0

    sync_pairs = [
        (paths["artifacts_dir"], drive_ckpt / "artifacts"),
        (paths["submissions_dir"], drive_ckpt / "submissions"),
        (paths["figures_dir"], drive_ckpt / "report" / "figures"),
    ]
    for src_dir, dst_dir in sync_pairs:
        if not src_dir.exists():
            continue
        for src_file in sorted(src_dir.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(src_dir)
            # 跳过可秒级从 core/stage 重建的超大临时特征宽表目录与临时打包 zip，防拖慢 Drive FUSE
            if rel.parts and rel.parts[0] == "features":
                continue
            if src_file.name == "code_bundle.zip":
                continue
            dst_file = dst_dir / rel
            try:
                _makedirs_fuse_safe(dst_file.parent)
                if (
                    dst_file.is_file()
                    and dst_file.stat().st_size == src_file.stat().st_size
                    and int(dst_file.stat().st_mtime) >= int(src_file.stat().st_mtime)
                ):
                    skipped += 1
                    continue
                shutil.copy2(src_file, dst_file)
                pushed += 1
                total_mb += src_file.stat().st_size / (1024**2)
            except OSError as exc:
                print(f"[PUSH WARN] 跳过瞬时 Drive FUSE 错误 ({rel}): {exc}", flush=True)

    print(f"[PUSH OK] 已增量同步 {pushed} 个文件（{total_mb:.1f} MB），跳过未变更 {skipped} 个 -> {drive_ckpt}")
    return {"pushed_files": pushed, "skipped_files": skipped, "total_mb": round(total_mb, 2)}


def pull_checkpoints(cfg: dict[str, Any]) -> dict[str, Any]:
    """冷启动续跑：将私有 Google Drive 备份的全部 artifacts/checkpoints 增量拉回远端 NVMe。"""
    paths = resolve_runtime_paths(cfg)
    if not is_colab_env():
        print("[INFO] 当前为非 Colab 本地模式，无需从 Google Drive 拉取断点。")
        return {"pulled_files": 0, "skipped_files": 0}

    drive_root = paths["drive_mount_root"]
    if not drive_root.exists():
        raise RuntimeError(f"Google Drive 未挂载: {drive_root}")

    drive_ckpt = paths["drive_checkpoint_dir"]
    pulled = 0
    skipped = 0
    total_mb = 0.0

    sync_pairs = [
        (drive_ckpt / "artifacts", paths["artifacts_dir"]),
        (drive_ckpt / "submissions", paths["submissions_dir"]),
    ]
    for src_dir, dst_dir in sync_pairs:
        if not src_dir.exists():
            continue
        for src_file in sorted(src_dir.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(src_dir)
            if rel.parts and rel.parts[0] in ("bg_logs",):
                continue
            dst_file = dst_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if (
                dst_file.is_file()
                and dst_file.stat().st_size == src_file.stat().st_size
                and int(dst_file.stat().st_mtime) >= int(src_file.stat().st_mtime)
            ):
                skipped += 1
                continue
            shutil.copy2(src_file, dst_file)
            pulled += 1
            total_mb += src_file.stat().st_size / (1024**2)

    print(f"[PULL CKPT OK] 从 Drive 恢复 {pulled} 个文件（{total_mb:.1f} MB），跳过未变更 {skipped} 个 <- {drive_ckpt}")
    return {"pulled_files": pulled, "skipped_files": skipped, "total_mb": round(total_mb, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="SHEIN F4 双层存储与断点同步工具")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML 配置文件路径")
    parser.add_argument("--init", action="store_true", help="初始化工作区并从 Drive 同步原始/缓存数据至 NVMe")
    parser.add_argument("--pull", action="store_true", help="从 Drive 全量恢复 artifacts / submissions 断点至 NVMe")
    parser.add_argument("--push", action="store_true", help="将 artifacts / models / submissions 增量同步回 Drive")
    parser.add_argument("--skip-sha256", action="store_true", help="跳过 3.3GB CSV 的 SHA256 耗时计算（仅调试用）")
    args = ap_args = parser.parse_args()

    cfg = load_config(args.config)
    if not args.init and not args.push and not args.pull:
        parser.print_help()
        sys.exit(1)
    if args.init:
        init_workspace(cfg, skip_sha256=args.skip_sha256)
    if args.pull:
        pull_checkpoints(cfg)
    if args.push:
        push_checkpoints(cfg)


if __name__ == "__main__":
    main()
