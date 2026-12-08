"""Exercise CPU model training and official scoring directly from a small raw-data sample."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.evaluate_detail import call_official_score_py, validate_scoring_contract
from src.features import _add_deterministic_features
from src.spatial_oof import CLEAN_BASE_NUM_COLS
from src.sync_checkpoint import load_config, probe_hardware, resolve_runtime_paths
from src.train_opt_suite import train_seeded_heads


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = resolve_runtime_paths(cfg)
    validate_scoring_contract(paths["score_script"], cfg["metric"])
    if probe_hardware()["gpu_available"]:
        raise RuntimeError("CPU 冒烟需要 CUDA_VISIBLE_DEVICES 为空")

    splits = cfg["splits"]["val_main"]
    cutoff, start, end = (datetime.fromisoformat(splits[k]) for k in ("cutoff", "val_start", "val_end"))
    raw = pl.scan_csv(
        paths["train_csv"],
        schema_overrides={"pay_time": pl.String, "issue_time": pl.String, "sign_time": pl.String,
                          "weight": pl.Float64, "pkg_goods_cnt": pl.Float64, "y_total_hours": pl.Float64},
    ).select(
        "pkg_no", "lgs_company_nm", "weight", "pkg_goods_cnt", "send_country_nm",
        "pay_time", "issue_time", "sign_time", "y_total_hours",
    ).with_columns([
        pl.col(name).str.strptime(pl.Datetime("ms"), "%Y-%m-%d %H:%M:%S")
        for name in ("pay_time", "issue_time", "sign_time")
    ]).with_columns(
        ((pl.col("issue_time") - pl.col("pay_time")).dt.total_seconds() / 3600.0)
        .clip(lower_bound=0.0).alias("pre_issue_hours"),
        pl.col("send_country_nm").is_null().alias("is_send_country_null"),
    ).with_columns((pl.col("y_total_hours") - pl.col("pre_issue_hours")).clip(lower_bound=0.01).alias("y_rem_hours"))

    train = raw.filter((pl.col("pay_time") < cutoff) & (pl.col("sign_time") < cutoff)).head(50_000).collect(engine="streaming")
    valid = raw.filter(pl.col("pay_time").is_between(start, end)).head(10_000).collect(engine="streaming")
    if min(train.height, valid.height) < 500:
        raise ValueError("CPU 冒烟至少需要 500 条真实训练记录和 500 条验证记录")

    def numeric(data: pl.DataFrame) -> np.ndarray:
        return np.nan_to_num(_add_deterministic_features(data, cutoff).select(CLEAN_BASE_NUM_COLS).to_numpy().astype(np.float32))

    bundle = {
        "split_name": "val_main_cpu_smoke", "num_cols": CLEAN_BASE_NUM_COLS, "cat_cols": [],
        "low_card_cats": [], "cat_card": {},
        "X_tr_num": numeric(train), "X_tg_num": numeric(valid),
        "X_tr_cat": np.empty((train.height, 0), dtype=np.int32),
        "X_tg_cat": np.empty((valid.height, 0), dtype=np.int32),
        "y_tr_rem": train["y_rem_hours"].to_numpy(), "w_tr": np.ones(train.height, dtype=np.float32),
        "pre_tg": valid["pre_issue_hours"].to_numpy(),
    }
    model_parameters = {
        "xgb": {"n_estimators": 25, "max_depth": 4},
        "lgb": {"n_estimators": 25, "num_leaves": 15},
    }
    seeds = [int(cfg["project"]["seed"])]
    result = {"train_rows": train.height, "validation_rows": valid.height, "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        truth = Path(tmp) / "truth.csv"
        pred = Path(tmp) / "pred.csv"
        valid.select("pkg_no", "lgs_company_nm", "y_total_hours").write_csv(truth)
        for family, settings in model_parameters.items():
            first = train_seeded_heads(family, bundle, seeds, **settings)
            second = train_seeded_heads(family, bundle, seeds, **settings)
            heads = ("pred_mean", "pred_q90", "pred_q97", "pred_q98")
            diff = max(float(np.max(np.abs(first[head] - second[head]))) for head in heads)
            if not np.isfinite(diff) or diff >= 1e-4:
                raise RuntimeError(f"{family} 两次 CPU 训练不一致，最大差值 {diff}")
            pd.DataFrame({"pkg_no": valid["pkg_no"].to_numpy(), "pred_hours": first["pred_q90"]}).to_csv(pred, index=False)
            call_official_score_py(paths["score_script"], truth, pred)
            result["models"][family] = {"max_abs_diff": diff, "official_scoring_ok": True}

    art = paths["artifacts_dir"]
    art.mkdir(parents=True, exist_ok=True)
    (art / "cpu_smoke_repro.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CPU_SMOKE_REPRO_PASS", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
