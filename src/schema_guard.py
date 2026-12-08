"""Phase 0 / T01: 全量流式数据体检与模式守护脚本（Polars Lazy 引擎）。

功能：
1. 校验训练集（5,267,074 × 67）、测试集（911,415 × 23）及前 23 列顺序一致性；
2. 自动识别单取值常数列（n_unique <= 1）记入 auto_dropped_constant_cols；
3. 逐列统计测试集相对训练集的未见新编码（Unseen Categories）数量与行数占比；
4. 统计 send_country_nm 缺失率、shpp_post_no 基数、issue_time - pay_time 分布；
5. 确认最晚签收时间 T_snap = max(sign_time)，输出 08-01 ~ 09-20 逐日订单量与 y_total_hours P50/P90/P97 曲线；
6. 统计第 24~66 列非空率、全空列名单及相对 issue_time 的倒挂率；
7. 对照各服务商 lgs_company_nm 在训练与测试集的样本量 N_g；
8. 输出 artifacts/data_profile.json，更新 artifacts/stage_status.json，并打印四张门禁报告表 + STAGE_0_PASS。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from src.sync_checkpoint import load_config, probe_hardware, resolve_runtime_paths


TIME_FORMAT_CANDIDATES = ("%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%d %H:%M:%S")


def _parse_dt(col_name: str) -> pl.Expr:
    return pl.col(col_name).str.strip_chars().str.to_datetime(strict=False)


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [sep]
    lines.append("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    lines.append(sep)
    for r in rows:
        lines.append("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    lines.append(sep)
    return "\n".join(lines)


def run_schema_guard(cfg: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    paths = resolve_runtime_paths(cfg)
    dc = cfg["data_contract"]
    train_csv = paths["train_csv"]
    test_csv = paths["test_csv"]

    if not train_csv.is_file() or not test_csv.is_file():
        raise FileNotFoundError(
            f"未找到原始 CSV（请先执行 sync_checkpoint.py --init）：train={train_csv}, test={test_csv}"
        )

    print(f"[INFO] 正在使用 Polars {pl.__version__} 流式扫描全量数据...")
    print(f"       train: {train_csv}")
    print(f"       test : {test_csv}")

    # 强制字符串读取模式以便精确无损扫描全部列，数值列按需显式转换
    train_header = pl.scan_csv(train_csv, n_rows=0).collect_schema().names()
    test_header = pl.scan_csv(test_csv, n_rows=0).collect_schema().names()

    schema_train = {c: pl.Utf8 for c in train_header}
    schema_test = {c: pl.Utf8 for c in test_header}

    lf_train = pl.scan_csv(train_csv, schema=schema_train, null_values=["", "NULL", "null", "NaN", "nan"])
    lf_test = pl.scan_csv(test_csv, schema=schema_test, null_values=["", "NULL", "null", "NaN", "nan"])

    # 1. 行列契约校验
    n_train = int(lf_train.select(pl.len()).collect().item())
    n_test = int(lf_test.select(pl.len()).collect().item())
    header_aligned = test_header == train_header[: len(test_header)]

    contract_check = {
        "train_rows": n_train,
        "train_cols": len(train_header),
        "test_rows": n_test,
        "test_cols": len(test_header),
        "expected_train_rows": dc["expected_train_rows"],
        "expected_train_cols": dc["expected_train_cols"],
        "expected_test_rows": dc["expected_test_rows"],
        "expected_test_cols": dc["expected_test_cols"],
        "train_rows_match": n_train == dc["expected_train_rows"],
        "train_cols_match": len(train_header) == dc["expected_train_cols"],
        "test_rows_match": n_test == dc["expected_test_rows"],
        "test_cols_match": len(test_header) == dc["expected_test_cols"],
        "first_23_cols_aligned": header_aligned,
        "train_columns": train_header,
        "test_columns": test_header,
    }
    assert header_aligned, "测试集前 23 列与训练集顺序不一致！"

    # 2. 前 23 列基础体检：唯一值数、空值率、单取值常数列
    decision_cols = test_header
    non_cat_cols = {
        dc["id_col"],
        "pkg_goods_cnt",
        "weight",
        dc["pay_time_col"],
        dc["issue_time_col"],
    }
    cat_check_cols = [c for c in decision_cols if c not in non_cat_cols]

    train_stats_exprs = []
    test_stats_exprs = []
    for c in decision_cols:
        train_stats_exprs.append(pl.col(c).null_count().alias(f"{c}__null"))
        train_stats_exprs.append(pl.col(c).drop_nulls().n_unique().alias(f"{c}__nuniq"))
        test_stats_exprs.append(pl.col(c).null_count().alias(f"{c}__null"))
        test_stats_exprs.append(pl.col(c).drop_nulls().n_unique().alias(f"{c}__nuniq"))

    tr_summary = lf_train.select(train_stats_exprs).collect().row(0, named=True)
    te_summary = lf_test.select(test_stats_exprs).collect().row(0, named=True)

    auto_dropped_constant_cols: list[str] = []
    decision_col_profile: dict[str, Any] = {}
    for c in decision_cols:
        tr_null = int(tr_summary[f"{c}__null"])
        tr_nuniq = int(tr_summary[f"{c}__nuniq"])
        te_null = int(te_summary[f"{c}__null"])
        te_nuniq = int(te_summary[f"{c}__nuniq"])
        if c not in non_cat_cols and tr_nuniq <= 1 and tr_null == 0 and te_nuniq <= 1 and te_null == 0:
            auto_dropped_constant_cols.append(c)
        decision_col_profile[c] = {
            "train_null_count": tr_null,
            "train_null_rate": round(tr_null / max(n_train, 1), 6),
            "train_n_unique": tr_nuniq,
            "test_null_count": te_null,
            "test_null_rate": round(te_null / max(n_test, 1), 6),
            "test_n_unique": te_nuniq,
        }

    # 3. 测试集相对训练集的未见新编码（Unseen Categories）数量与行数占比
    unseen_profile: dict[str, Any] = {}
    for c in cat_check_cols:
        tr_vals = lf_train.select(pl.col(c).drop_nulls().unique()).collect()
        te_vc = (
            lf_test.select(pl.col(c))
            .filter(pl.col(c).is_not_null())
            .group_by(c)
            .len()
            .collect()
        )
        unseen_df = te_vc.join(tr_vals, on=c, how="anti")
        unseen_cnt = int(unseen_df.height)
        unseen_rows = int(unseen_df["len"].sum()) if unseen_cnt > 0 else 0
        unseen_profile[c] = {
            "train_n_unique": int(tr_vals.height),
            "test_n_unique": int(te_vc.height),
            "unseen_code_count": unseen_cnt,
            "unseen_row_count": unseen_rows,
            "unseen_row_ratio": round(unseen_rows / max(n_test, 1), 6),
        }

    # 4. pre_issue_hours = issue_time - pay_time 分布（训练 + 测试）
    def _pre_issue_stats(lf: pl.LazyFrame, n_total: int) -> dict[str, Any]:
        s = (
            lf.select(
                (
                    (_parse_dt(dc["issue_time_col"]) - _parse_dt(dc["pay_time_col"])).dt.total_seconds()
                    / 3600.0
                ).alias("pre_h")
            )
            .select(
                pl.col("pre_h").null_count().alias("null_cnt"),
                (pl.col("pre_h") < 0).sum().alias("neg_cnt"),
                ((pl.col("pre_h") < 0) & (pl.col("pre_h") >= -60.0 / 3600.0)).sum().alias("neg_small_60s"),
                (pl.col("pre_h") < -60.0 / 3600.0).sum().alias("neg_gt_60s"),
                pl.col("pre_h").min().alias("min"),
                pl.col("pre_h").quantile(0.01).alias("p01"),
                pl.col("pre_h").quantile(0.50).alias("p50"),
                pl.col("pre_h").quantile(0.90).alias("p90"),
                pl.col("pre_h").quantile(0.99).alias("p99"),
                pl.col("pre_h").max().alias("max"),
                pl.col("pre_h").mean().alias("mean"),
            )
            .collect()
            .row(0, named=True)
        )
        out = {k: (round(float(v), 4) if isinstance(v, float) else int(v or 0)) for k, v in s.items()}
        out["neg_rate"] = round(out["neg_cnt"] / max(n_total, 1), 6)
        return out

    pre_issue_distribution = {
        "train": _pre_issue_stats(lf_train, n_train),
        "test": _pre_issue_stats(lf_test, n_test),
    }

    # 5. 最晚签收时间 T_snap、目标分布、以及逐日订单量与 P50/P90/P97 右截尾曲线
    sign_col = dc["sign_time_col"]
    target_col = dc["target_col"]
    pay_col = dc["pay_time_col"]

    target_core = (
        lf_train.select(
            _parse_dt(pay_col).alias("pay_dt"),
            _parse_dt(sign_col).alias("sign_dt"),
            pl.col(target_col).cast(pl.Float64, strict=False).alias("y"),
        )
        .select(
            pl.col("pay_dt").min().alias("min_pay_time"),
            pl.col("pay_dt").max().alias("max_pay_time"),
            pl.col("sign_dt").min().alias("min_sign_time"),
            pl.col("sign_dt").max().alias("T_snap"),
            pl.col("y").null_count().alias("y_null_cnt"),
            pl.col("y").min().alias("y_min"),
            pl.col("y").mean().alias("y_mean"),
            pl.col("y").quantile(0.50).alias("y_p50"),
            pl.col("y").quantile(0.90).alias("y_p90"),
            pl.col("y").quantile(0.95).alias("y_p95"),
            pl.col("y").quantile(0.97).alias("y_p97"),
            pl.col("y").quantile(0.99).alias("y_p99"),
            pl.col("y").max().alias("y_max"),
        )
        .collect()
        .row(0, named=True)
    )
    target_summary = {
        k: (
            v.isoformat(sep=" ")
            if isinstance(v, datetime)
            else (round(float(v), 4) if isinstance(v, float) else int(v or 0))
        )
        for k, v in target_core.items()
    }

    test_time_bounds = (
        lf_test.select(
            _parse_dt(pay_col).min().alias("min_pay_time"),
            _parse_dt(pay_col).max().alias("max_pay_time"),
            _parse_dt(dc["issue_time_col"]).min().alias("min_issue_time"),
            _parse_dt(dc["issue_time_col"]).max().alias("max_issue_time"),
        )
        .collect()
        .row(0, named=True)
    )
    test_time_summary = {
        k: (v.isoformat(sep=" ") if isinstance(v, datetime) else str(v))
        for k, v in test_time_bounds.items()
    }

    daily_curve_df = (
        lf_train.select(
            _parse_dt(pay_col).dt.date().alias("pay_date"),
            pl.col(target_col).cast(pl.Float64, strict=False).alias("y"),
        )
        .group_by("pay_date")
        .agg(
            pl.len().alias("order_cnt"),
            pl.col("y").mean().alias("y_mean"),
            pl.col("y").quantile(0.50).alias("y_p50"),
            pl.col("y").quantile(0.90).alias("y_p90"),
            pl.col("y").quantile(0.97).alias("y_p97"),
            pl.col("y").max().alias("y_max"),
        )
        .sort("pay_date")
        .collect()
    )
    daily_curve = [
        {
            "pay_date": str(r["pay_date"]),
            "order_cnt": int(r["order_cnt"]),
            "y_mean": round(float(r["y_mean"]), 3),
            "y_p50": round(float(r["y_p50"]), 3),
            "y_p90": round(float(r["y_p90"]), 3),
            "y_p97": round(float(r["y_p97"]), 3),
            "y_max": round(float(r["y_max"]), 3),
        }
        for r in daily_curve_df.iter_rows(named=True)
    ]

    # 6. 第 24~66 列（43 个环节时间戳）非空率、全空列、相对 issue_time 倒挂率
    stage_cols = train_header[23:66]  # 0-based index 23..65 -> 43 columns including sign_time
    stage_stats: list[dict[str, Any]] = []
    all_null_stage_cols: list[str] = []

    # 分批聚合并避免一次构建过大表达式树
    batch_size = 11
    for i in range(0, len(stage_cols), batch_size):
        batch = stage_cols[i : i + batch_size]
        exprs = []
        issue_dt = _parse_dt(dc["issue_time_col"])
        for c in batch:
            dt_c = _parse_dt(c)
            diff_sec = (dt_c - issue_dt).dt.total_seconds()
            exprs.extend(
                [
                    dt_c.is_not_null().sum().alias(f"{c}__non_null"),
                    (diff_sec < 0).sum().alias(f"{c}__neg_total"),
                    ((diff_sec < 0) & (diff_sec >= -60.0)).sum().alias(f"{c}__neg_le60s"),
                    (diff_sec < -60.0).sum().alias(f"{c}__neg_gt60s"),
                ]
            )
        row = lf_train.select(exprs).collect().row(0, named=True)
        for c in batch:
            nn = int(row[f"{c}__non_null"] or 0)
            neg_tot = int(row[f"{c}__neg_total"] or 0)
            neg_60 = int(row[f"{c}__neg_le60s"] or 0)
            neg_gt = int(row[f"{c}__neg_gt60s"] or 0)
            if nn == 0:
                all_null_stage_cols.append(c)
            stage_stats.append(
                {
                    "col": c,
                    "col_idx_1based": train_header.index(c) + 1,
                    "non_null_count": nn,
                    "non_null_rate": round(nn / max(n_train, 1), 6),
                    "neg_vs_issue_count": neg_tot,
                    "neg_vs_issue_rate_among_non_null": round(neg_tot / max(nn, 1), 6) if nn > 0 else 0.0,
                    "neg_le60s_count": neg_60,
                    "neg_gt60s_count": neg_gt,
                }
            )
    stage_stats_sorted = sorted(stage_stats, key=lambda x: x["non_null_rate"], reverse=True)

    # 7. 各服务商 lgs_company_nm 在训练与测试集的样本量对比
    grp = dc["group_col"]
    tr_grp = (
        lf_train.group_by(grp)
        .agg(
            pl.len().alias("train_n"),
            pl.col(target_col).cast(pl.Float64, strict=False).mean().alias("train_y_mean"),
            pl.col(target_col).cast(pl.Float64, strict=False).std().alias("train_y_std"),
            pl.col(target_col).cast(pl.Float64, strict=False).quantile(0.90).alias("train_y_p90"),
            pl.col(target_col).cast(pl.Float64, strict=False).quantile(0.97).alias("train_y_p97"),
        )
        .collect()
    )
    te_grp = lf_test.group_by(grp).agg(pl.len().alias("test_n")).collect()
    carrier_df = (
        tr_grp.join(te_grp, on=grp, how="full", coalesce=True)
        .with_columns(
            pl.col("train_n").fill_null(0).cast(pl.Int64),
            pl.col("test_n").fill_null(0).cast(pl.Int64),
        )
        .sort("test_n", descending=True)
    )
    carrier_comparison = []
    for r in carrier_df.iter_rows(named=True):
        y_mean = float(r["train_y_mean"]) if r["train_y_mean"] is not None else None
        y_std = float(r["train_y_std"]) if r["train_y_std"] is not None else None
        y_cv = round(y_std / y_mean, 4) if (y_mean is not None and y_std is not None and y_mean > 0) else None
        carrier_comparison.append(
            {
                "lgs_company_nm": str(r[grp]),
                "train_n": int(r["train_n"]),
                "train_share": round(int(r["train_n"]) / max(n_train, 1), 6),
                "test_n": int(r["test_n"]),
                "test_share": round(int(r["test_n"]) / max(n_test, 1), 6),
                "train_y_mean": round(y_mean, 2) if y_mean is not None else None,
                "train_y_std": round(y_std, 2) if y_std is not None else None,
                "train_y_cv": y_cv,
                "train_y_p90": round(float(r["train_y_p90"]), 2) if r["train_y_p90"] is not None else None,
                "train_y_p97": round(float(r["train_y_p97"]), 2) if r["train_y_p97"] is not None else None,
            }
        )

    elapsed = round(time.time() - t0, 2)
    hw = probe_hardware()

    profile = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "polars_version": pl.__version__,
        "hardware": hw,
        "contract_check": contract_check,
        "auto_dropped_constant_cols": auto_dropped_constant_cols,
        "decision_col_profile": decision_col_profile,
        "unseen_category_profile": unseen_profile,
        "special_fields": {
            "send_country_nm_train_null_rate": decision_col_profile.get("send_country_nm", {}).get("train_null_rate"),
            "send_country_nm_test_null_rate": decision_col_profile.get("send_country_nm", {}).get("test_null_rate"),
            "shpp_post_no_train_n_unique": decision_col_profile.get("shpp_post_no", {}).get("train_n_unique"),
            "shpp_post_no_test_n_unique": decision_col_profile.get("shpp_post_no", {}).get("test_n_unique"),
        },
        "pre_issue_hours_distribution": pre_issue_distribution,
        "target_summary": target_summary,
        "test_time_summary": test_time_summary,
        "daily_truncation_curve": daily_curve,
        "all_null_stage_cols": all_null_stage_cols,
        "stage_timestamp_profile_sorted": stage_stats_sorted,
        "carrier_comparison": carrier_comparison,
    }

    out_path = paths["artifacts_dir"] / "data_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

    # 更新 stage_status.json
    status_path = paths["artifacts_dir"] / "stage_status.json"
    stage_status = {}
    if status_path.is_file():
        try:
            stage_status = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            stage_status = {}

    passed = (
        contract_check["train_rows_match"]
        and contract_check["train_cols_match"]
        and contract_check["test_rows_match"]
        and contract_check["test_cols_match"]
        and contract_check["first_23_cols_aligned"]
    )
    stage_status["stage_0"] = {
        "status": "STAGE_0_PASS" if passed else "STAGE_0_WARN",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "train_shape": [n_train, len(train_header)],
        "test_shape": [n_test, len(test_header)],
        "T_snap": target_summary["T_snap"],
        "auto_dropped_constant_cols": auto_dropped_constant_cols,
        "all_null_stage_cols_count": len(all_null_stage_cols),
    }
    status_path.write_text(json.dumps(stage_status, ensure_ascii=False, indent=2), encoding="utf-8")

    # 打印四张标准门禁表
    print("\n" + "=" * 78)
    print("【表 1：运行环境与硬件实测规格】")
    print(
        _format_table(
            ["Item", "Value"],
            [
                ["OS", str(hw["os"])],
                ["Python / Polars", f"{hw['python']} / {pl.__version__}"],
                ["CPU Cores", str(hw["cpu_count"])],
                ["RAM (Total / Avail GB)", f"{hw['ram_total_gb']} / {hw['ram_avail_gb']}"],
                ["GPU", f"{hw['gpu_name']} ({hw['gpu_vram_gb']} GB)" if hw["gpu_available"] else "CPU-Only"],
                ["Train / Test Shape", f"{n_train:,} x {len(train_header)}  |  {n_test:,} x {len(test_header)}"],
                ["T_snap (max sign_time)", str(target_summary["T_snap"])],
                ["Auto-Dropped Constant Cols", ", ".join(auto_dropped_constant_cols) or "(none)"],
                ["All-Null Stage Cols", f"{len(all_null_stage_cols)} cols"],
                ["Elapsed Sec", f"{elapsed:.2f}s"],
            ],
        )
    )

    print("\n【表 2：服务商训练/测试样本与变异系数(CV)对比表（按 test_n 降序）】")
    carrier_rows = [
        [
            c["lgs_company_nm"],
            f"{c['train_n']:,}",
            f"{c['train_share'] * 100:.2f}%",
            f"{c['test_n']:,}",
            f"{c['test_share'] * 100:.2f}%",
            f"{c['train_y_mean']}" if c["train_y_mean"] is not None else "-",
            f"{c['train_y_cv']}" if c["train_y_cv"] is not None else "-",
            f"{c['train_y_p90']}" if c["train_y_p90"] is not None else "-",
            f"{c['train_y_p97']}" if c["train_y_p97"] is not None else "-",
        ]
        for c in carrier_comparison
    ]
    print(
        _format_table(
            ["lgs_company_nm", "train_n", "train_%", "test_n", "test_%", "y_mean", "y_cv", "y_p90", "y_p97"],
            carrier_rows,
        )
    )

    print("\n【表 3：测试集未知编码（Unseen Categories）占比表】")
    unseen_rows = [
        [
            col,
            f"{info['train_n_unique']:,}",
            f"{info['test_n_unique']:,}",
            f"{info['unseen_code_count']:,}",
            f"{info['unseen_row_count']:,}",
            f"{info['unseen_row_ratio'] * 100:.4f}%",
        ]
        for col, info in sorted(
            unseen_profile.items(), key=lambda kv: kv[1]["unseen_row_ratio"], reverse=True
        )
    ]
    print(
        _format_table(
            ["column", "tr_nuniq", "te_nuniq", "unseen_codes", "unseen_rows", "unseen_row_%"],
            unseen_rows,
        )
    )

    print("\n【表 4：第 24~66 列（43 个环节时间戳）非空率排行与倒挂率】")
    stage_rows = [
        [
            str(s["col_idx_1based"]),
            s["col"],
            f"{s['non_null_rate'] * 100:.2f}%",
            f"{s['neg_vs_issue_rate_among_non_null'] * 100:.3f}%",
            f"{s['neg_le60s_count']:,}",
            f"{s['neg_gt60s_count']:,}",
        ]
        for s in stage_stats_sorted
    ]
    print(
        _format_table(
            ["#", "stage_col", "non_null_%", "neg_vs_issue_%", "neg<=60s", "neg>60s"],
            stage_rows,
        )
    )

    print(f"\n[SAVED] {out_path}")
    print(f"[SAVED] {status_path}")
    if passed:
        print("\n>>> STAGE_0_PASS <<<")
    else:
        print("\n>>> STAGE_0_WARN: 行列契约存在偏差，请核查 data_profile.json <<<")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="SHEIN F4 Phase 0 全量数据体检")
    parser.add_argument("--config", default="configs/default.yaml", help="配置文件路径")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_schema_guard(cfg)


if __name__ == "__main__":
    main()
