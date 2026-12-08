"""官方评分脚本包装器 + 分服务商详细诊断表 + 实验台账真实追加器。

严格遵守红线 1 与红线 6：
  - 所有官方 ME / pen_ontime / pen_severe / B / A 一律通过子进程原样调用 `python tools/score.py` 获得；
  - 绝不伪造任何指标，每次评估自动向 artifacts/experiments_log.csv 追加真实记录。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.sync_checkpoint import load_config, probe_hardware, resolve_runtime_paths

LOG_HEADER = [
    "timestamp_utc",
    "version",
    "split",
    "hardware",
    "feature_set",
    "elapsed_sec",
    "ME",
    "pen_ontime",
    "pen_severe",
    "B",
    "A",
    "worst_carrier",
    "worst_r_g",
    "worst_s_g",
    "decision",
    "notes",
]


def _wilson_lower(k: float, n: float, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, (center - half) / denom)


def _wilson_upper(k: float, n: float, z: float = 1.96) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return min(1.0, (center + half) / denom)


def call_official_score_py(score_script: Path, truth_csv: Path, pred_csv: Path) -> dict[str, float]:
    """通过子进程原样调用官方 tools/score.py 并解析标准输出。"""
    if not score_script.is_file():
        raise FileNotFoundError(f"未找到官方评分脚本: {score_script}")
    cmd = [sys.executable, str(score_script), "--truth", str(truth_csv), "--pred", str(pred_csv)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"官方 score.py 执行失败 (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    metrics: dict[str, float] = {}
    for line in proc.stdout.strip().splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] in {"ME", "pen_ontime", "pen_severe", "B", "A"}:
            metrics[parts[0]] = float(parts[1].replace(",", ""))
    required = {"ME", "pen_ontime", "pen_severe", "B", "A"}
    if not required.issubset(metrics.keys()):
        raise ValueError(f"无法完整解析 score.py 输出:\n{proc.stdout}")
    return metrics


def validate_scoring_contract(score_script: Path, metric_cfg: dict[str, Any]) -> None:
    official_hash = "13c47c6e8eafab7822171a1e48e75581a471e208017e504393a850c8254b9a45"
    if hashlib.sha256(score_script.read_bytes()).hexdigest() != official_hash:
        return
    official = {"ontime_target": 0.90, "severe_hours": 24.0, "severe_limit": 0.03, "penalty_weight_per_pct": 5.0}
    mismatches = [key for key, value in official.items() if float(metric_cfg[key]) != value]
    if mismatches:
        raise ValueError(f"原始官方评分脚本固定计罚口径，配置不匹配：{', '.join(mismatches)}。延展任务需配置主办方对应版本的评分脚本。")


def compute_carrier_diagnostics(
    truth_csv: Path,
    pred_csv: Path,
    metric_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """计算分服务商准时率、严重超时率、变异系数、Wilson 95% 置信界与单项罚分。"""
    t = pd.read_csv(truth_csv, usecols=["pkg_no", "lgs_company_nm", "y_total_hours"])
    p = pd.read_csv(pred_csv, usecols=["pkg_no", "pred_hours"])
    m = t.merge(p, on="pkg_no", how="inner")
    assert len(m) == len(t), f"合并行数不一致: merged={len(m)}, truth={len(t)}"

    ontime_target = float(metric_cfg["ontime_target"])
    severe_hours = float(metric_cfg["severe_hours"])
    severe_limit = float(metric_cfg["severe_limit"])
    pen_w = float(metric_cfg["penalty_weight_per_pct"])

    rows = []
    for g, sub in m.groupby("lgs_company_nm"):
        n = len(sub)
        y = sub["y_total_hours"].to_numpy(dtype=np.float64)
        T = sub["pred_hours"].to_numpy(dtype=np.float64)
        k_on = float((y <= T).sum())
        k_sev = float(((y - T) > severe_hours).sum())
        r_g = k_on / n
        s_g = k_sev / n
        y_mean = float(y.mean())
        y_std = float(y.std(ddof=1)) if n > 1 else 0.0
        y_cv = y_std / y_mean if y_mean > 0 else 0.0
        T_mean = float(T.mean())
        pen_on = pen_w * max(0.0, (ontime_target - r_g) * 100.0)
        pen_sev = pen_w * max(0.0, (s_g - severe_limit) * 100.0)
        rows.append(
            {
                "lgs_company_nm": str(g),
                "n": int(n),
                "y_mean": round(y_mean, 3),
                "y_cv": round(y_cv, 4),
                "T_mean": round(T_mean, 3),
                "bias_T_minus_y": round(T_mean - y_mean, 3),
                "r_g": round(r_g, 5),
                "wilson_low95_r": round(_wilson_lower(k_on, n), 5),
                "s_g": round(s_g, 5),
                "wilson_high95_s": round(_wilson_upper(k_sev, n), 5),
                "pen_ontime_g": round(pen_on, 4),
                "pen_severe_g": round(pen_sev, 4),
                "total_pen_g": round(pen_on + pen_sev, 4),
            }
        )
    diag_df = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    # 找出综合罚分最高（若全 0 则取准时率最低）的最差服务商
    if diag_df["total_pen_g"].max() > 0:
        worst = diag_df.sort_values(["total_pen_g", "r_g"], ascending=[False, True]).iloc[0]
    else:
        worst = diag_df.sort_values(["r_g", "s_g"], ascending=[True, False]).iloc[0]

    worst_info = {
        "worst_carrier": str(worst["lgs_company_nm"]),
        "worst_r_g": float(worst["r_g"]),
        "worst_s_g": float(worst["s_g"]),
    }
    return diag_df, worst_info


def append_experiment_log(log_csv: Path, row: dict[str, Any]) -> None:
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_csv.is_file() or log_csv.stat().st_size == 0
    with log_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_HEADER})


def evaluate_and_log(
    cfg: dict[str, Any],
    version: str,
    split_name: str,
    truth_csv: Path,
    pred_csv: Path,
    feature_set: str,
    elapsed_sec: float,
    decision: str = "recorded",
    notes: str = "",
    write_log: bool = True,
) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    score_script = paths["score_script"]

    validate_scoring_contract(score_script, cfg["metric"])
    metrics = call_official_score_py(score_script, truth_csv, pred_csv)
    diag_df, worst_info = compute_carrier_diagnostics(truth_csv, pred_csv, cfg["metric"])

    diag_path = artifacts_dir / f"diag_{version}_{split_name}.csv"
    diag_df.to_csv(diag_path, index=False)

    hw = probe_hardware()
    hw_tag = f"{hw['gpu_name']}" if hw["gpu_available"] else f"CPU-{hw['cpu_count']}c-{hw['ram_total_gb']}G"

    log_row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": version,
        "split": split_name,
        "hardware": hw_tag,
        "feature_set": feature_set,
        "elapsed_sec": round(float(elapsed_sec), 2),
        "ME": round(metrics["ME"], 4),
        "pen_ontime": round(metrics["pen_ontime"], 4),
        "pen_severe": round(metrics["pen_severe"], 4),
        "B": round(metrics["B"], 4),
        "A": round(metrics["A"], 4),
        "worst_carrier": worst_info["worst_carrier"],
        "worst_r_g": round(worst_info["worst_r_g"], 5),
        "worst_s_g": round(worst_info["worst_s_g"], 5),
        "decision": decision,
        "notes": notes,
    }
    if write_log:
        append_experiment_log(artifacts_dir / "experiments_log.csv", log_row)

    print(
        f"[EVAL {version} | {split_name}] "
        f"ME={metrics['ME']:.4f} | pen_on={metrics['pen_ontime']:.4f} | pen_sev={metrics['pen_severe']:.4f} | "
        f"B={metrics['B']:.4f} | A={metrics['A']:.4f} | "
        f"worst={worst_info['worst_carrier']}(r={worst_info['worst_r_g']*100:.2f}%, s={worst_info['worst_s_g']*100:.2f}%)"
    )
    print(diag_df.to_string(index=False))
    return {"metrics": metrics, "worst": worst_info, "diag_path": str(diag_path), "log_row": log_row}


def main() -> None:
    ap = argparse.ArgumentParser(description="SHEIN F4 官方评分与分服务商详细诊断")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--version", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--feature-set", default="unknown")
    ap.add_argument("--elapsed-sec", type=float, default=0.0)
    ap.add_argument("--decision", default="recorded")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    evaluate_and_log(
        cfg=cfg,
        version=args.version,
        split_name=args.split,
        truth_csv=Path(args.truth),
        pred_csv=Path(args.pred),
        feature_set=args.feature_set,
        elapsed_sec=args.elapsed_sec,
        decision=args.decision,
        notes=args.notes,
    )


if __name__ == "__main__":
    main()
