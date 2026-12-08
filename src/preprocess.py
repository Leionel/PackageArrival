"""Phase 1 / T02: Polars 流式清洗、词表编码与降精度 Parquet 落盘。

产出:
  - artifacts/train_core.parquet  (25 核心列 + 衍生特征, ~150MB)
  - artifacts/test_core.parquet   (23 核心列 + 衍生特征, ~25MB)
  - artifacts/category_maps.json  (常规类别词表, 固定 0="<UNK>")
  - artifacts/post_no_map.parquet (超高基数邮编映射表, 固定 0="<UNK>")
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import polars as pl

from src.sync_checkpoint import load_config, resolve_runtime_paths

CORE_NUMERIC_COLS = ["pkg_goods_cnt", "weight"]
CORE_TIME_COLS = ["pay_time", "issue_time"]
HIGH_CARD_COL = "shpp_post_no"


def _parse_dt(col_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .cast(pl.Utf8)
        .str.strip_chars()
        .replace("", None)
        .str.to_datetime(strict=False, time_unit="ms")
    )


def run_preprocess(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    paths = resolve_runtime_paths(cfg)
    dc = cfg["data_contract"]
    artifacts_dir = paths["artifacts_dir"]
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_csv = paths["train_csv"]
    test_csv = paths["test_csv"]
    if not train_csv.is_file() or not test_csv.is_file():
        raise FileNotFoundError(f"未找到原始 CSV: train={train_csv}, test={test_csv}")

    # 读取 Phase 0 data_profile.json 获取自动识别的单取值常数列
    profile_path = artifacts_dir / "data_profile.json"
    auto_dropped_consts: list[str] = []
    if profile_path.is_file():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        auto_dropped_consts = profile.get("auto_dropped_constant_cols", [])

    test_header = pl.scan_csv(test_csv, n_rows=0).collect_schema().names()
    train_core_cols = test_header + [dc["sign_time_col"], dc["target_col"]]

    # 显式 schema（字符串读取时间与类别，Float64 读取数值）
    base_schema = {c: pl.Utf8 for c in test_header}
    base_schema["pkg_goods_cnt"] = pl.Float64
    base_schema["weight"] = pl.Float64
    train_schema = dict(base_schema)
    train_schema[dc["sign_time_col"]] = pl.Utf8
    train_schema[dc["target_col"]] = pl.Float64

    print(f"[PREPROCESS] 正在流式读取 train({len(train_core_cols)}列) 与 test({len(test_header)}列)...")
    null_vals = ["", "NULL", "null", "NaN", "nan", "None"]
    df_tr = (
        pl.scan_csv(train_csv, schema_overrides=train_schema, null_values=null_vals)
        .select(train_core_cols)
        .collect(engine="streaming")
    )
    df_te = (
        pl.scan_csv(test_csv, schema_overrides=base_schema, null_values=null_vals)
        .select(test_header)
        .collect(engine="streaming")
    )
    print(f"[PREPROCESS] 读取完成: train={df_tr.shape}, test={df_te.shape} ({time.time()-t0:.1f}s)")

    # 识别待编码的常规类别列（排除 id、数值、时间、单取值常数列、超高基数邮编）
    skip_cat = {
        dc["id_col"],
        *CORE_NUMERIC_COLS,
        *CORE_TIME_COLS,
        HIGH_CARD_COL,
        *auto_dropped_consts,
    }
    cat_cols = [c for c in test_header if c not in skip_cat]

    # 基础清洗与衍生列（is_send_country_null, 时间解析, pre_issue_hours, y_rem_hours）
    def _clean_base(df: pl.DataFrame, is_train: bool) -> pl.DataFrame:
        exprs: list[pl.Expr] = [
            pl.col("pkg_goods_cnt").fill_null(1).round(0).clip(0, 32767).cast(pl.Int16).alias("pkg_goods_cnt"),
            pl.col("weight").cast(pl.Float32).alias("weight"),
            pl.col("send_country_nm").is_null().cast(pl.UInt8).alias("is_send_country_null"),
            _parse_dt(dc["pay_time_col"]).alias(dc["pay_time_col"]),
            _parse_dt(dc["issue_time_col"]).alias(dc["issue_time_col"]),
            pl.col(dc["group_col"]).cast(pl.Utf8).fill_null("MISSING").alias("lgs_company_nm_str"),
        ]
        for c in cat_cols:
            exprs.append(pl.col(c).cast(pl.Utf8).str.strip_chars().fill_null("MISSING").alias(c))
        exprs.append(
            pl.col(HIGH_CARD_COL).cast(pl.Utf8).str.strip_chars().fill_null("MISSING").alias(HIGH_CARD_COL)
        )
        if is_train:
            exprs.append(_parse_dt(dc["sign_time_col"]).alias(dc["sign_time_col"]))
            exprs.append(pl.col(dc["target_col"]).cast(pl.Float32).alias(dc["target_col"]))

        out = df.with_columns(exprs)
        # V5-1a: deterministic zero-label raw postcode hash (preserves 47.27% unseen postcodes & repeat signals without leaking IDs)
        out = out.with_columns(
            pl.when(pl.col(HIGH_CARD_COL).is_in(["MISSING", "<UNK>", ""]))
            .then(pl.lit(0, dtype=pl.Int64))
            .otherwise(pl.col(HIGH_CARD_COL).hash(seed=20260921).reinterpret(signed=True))
            .cast(pl.Int64)
            .alias("post_raw_hash")
        )
        out = out.with_columns(
            ((pl.col(dc["issue_time_col"]) - pl.col(dc["pay_time_col"])).dt.total_seconds() / 3600.0)
            .clip(lower_bound=0.0)
            .cast(pl.Float32)
            .alias("pre_issue_hours")
        )
        if is_train:
            out = out.with_columns(
                (pl.col(dc["target_col"]) - pl.col("pre_issue_hours"))
                .clip(lower_bound=0.01)
                .cast(pl.Float32)
                .alias("y_rem_hours")
            )
        # 剔除自动识别的常数列（若未来延展换多国数据，auto_dropped_consts 为空则自动保留）
        drop_cols = [c for c in auto_dropped_consts if c in out.columns]
        if drop_cols:
            out = out.drop(drop_cols)
        return out

    df_tr = _clean_base(df_tr, is_train=True)
    df_te = _clean_base(df_te, is_train=False)

    # 基于训练集构建确定性持久化词表：固定 0="<UNK>"，已知类别按字典序映射为 1..K
    print(f"[PREPROCESS] 构建词表（{len(cat_cols)} 个常规类别列 + {HIGH_CARD_COL}）...")
    category_maps: dict[str, dict[str, int]] = {}
    cardinality: dict[str, int] = {}

    for c in cat_cols:
        uniq_vals = sorted(df_tr[c].unique().to_list())
        mapping = {"<UNK>": 0}
        for idx, val in enumerate(uniq_vals, start=1):
            mapping[str(val)] = idx
        category_maps[c] = mapping
        cardinality[c] = len(mapping)

        map_df = pl.DataFrame(
            {
                c: list(mapping.keys()),
                f"{c}__id": list(mapping.values()),
            },
            schema={c: pl.Utf8, f"{c}__id": pl.Int32},
        )
        df_tr = (
            df_tr.join(map_df, on=c, how="left")
            .with_columns(pl.col(f"{c}__id").fill_null(0).cast(pl.Int32).alias(c))
            .drop(f"{c}__id")
        )
        df_te = (
            df_te.join(map_df, on=c, how="left")
            .with_columns(pl.col(f"{c}__id").fill_null(0).cast(pl.Int32).alias(c))
            .drop(f"{c}__id")
        )

    # 超高基数邮编单独使用 Parquet 映射表（0="<UNK>"），大幅减小 JSON 体积与内存占用
    post_uniq = df_tr.select(pl.col(HIGH_CARD_COL).unique().sort()).with_row_index(
        name="post_id", offset=1
    ).with_columns(pl.col("post_id").cast(pl.Int32))
    post_map_path = artifacts_dir / "post_no_map.parquet"
    post_uniq.write_parquet(post_map_path)
    cardinality[HIGH_CARD_COL] = int(post_uniq.height) + 1

    df_tr = (
        df_tr.join(post_uniq, on=HIGH_CARD_COL, how="left")
        .with_columns(pl.col("post_id").fill_null(0).cast(pl.Int32).alias(HIGH_CARD_COL))
        .drop("post_id")
    )
    df_te = (
        df_te.join(post_uniq, on=HIGH_CARD_COL, how="left")
        .with_columns(pl.col("post_id").fill_null(0).cast(pl.Int32).alias(HIGH_CARD_COL))
        .drop("post_id")
    )

    # 落盘词表与 Parquet（zstd 压缩兼顾极致体积与毫秒级解压速度）
    cat_map_payload = {
        "unk_id": 0,
        "unk_token": "<UNK>",
        "auto_dropped_constant_cols": auto_dropped_consts,
        "cat_cols": cat_cols,
        "high_card_col": HIGH_CARD_COL,
        "cardinality": cardinality,
        "maps": category_maps,
    }
    cat_map_path = artifacts_dir / "category_maps.json"
    cat_map_path.write_text(json.dumps(cat_map_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    train_pq = artifacts_dir / "train_core.parquet"
    test_pq = artifacts_dir / "test_core.parquet"
    df_tr.write_parquet(train_pq, compression="zstd", compression_level=3)
    df_te.write_parquet(test_pq, compression="zstd", compression_level=3)

    # 完整性断言
    assert df_tr.height == dc["expected_train_rows"], f"train_core 行数异常: {df_tr.height}"
    assert df_te.height == dc["expected_test_rows"], f"test_core 行数异常: {df_te.height}"
    assert df_tr["y_rem_hours"].null_count() == 0, "y_rem_hours 存在空值"
    assert df_tr["pre_issue_hours"].null_count() == 0, "pre_issue_hours 存在空值"
    assert df_te["pre_issue_hours"].null_count() == 0, "test pre_issue_hours 存在空值"
    assert float(df_tr["y_rem_hours"].min()) >= 0.01, "y_rem_hours 下界异常"

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "train_core_shape": list(df_tr.shape),
        "test_core_shape": list(df_te.shape),
        "train_core_mb": round(train_pq.stat().st_size / (1024**2), 2),
        "test_core_mb": round(test_pq.stat().st_size / (1024**2), 2),
        "cat_cols": cat_cols,
        "auto_dropped_constant_cols": auto_dropped_consts,
        "cardinality": cardinality,
    }
    print(
        f"[PREPROCESS OK] train_core.parquet={summary['train_core_mb']} MB {summary['train_core_shape']} | "
        f"test_core.parquet={summary['test_core_mb']} MB {summary['test_core_shape']} | "
        f"耗时 {summary['elapsed_sec']}s"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: Polars 清洗与降精度 Parquet 落盘")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_preprocess(cfg)


if __name__ == "__main__":
    main()
