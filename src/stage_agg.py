"""Phase 2 / T05: 43 列全链路时间戳四阶段无泄漏流式聚合。

严格遵守红线 3（零特征穿越铁律）：
  - 先按 Phase 0 体检自动跳过全空列，流式提取非空率 >= 5% 的有效阶段列；
  - 倒挂清洗：顺向耗时中 [-60s, 0) 置 0.0，<-60s 或 >2160h 置 Null；
  - 严格因果可见性：阶段事件仅在完成时刻 event_end_time 之后的下一个自然日 00:00:00
    (visible_at = trunc('1d') + 1d) 可见，且在给定 cutoff 下严格截断 event_end_time < cutoff；
  - 产出供 features.py 使用的紧凑日快照表 artifacts/stage_snapshots_<split>.parquet。
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from src.sync_checkpoint import compute_sha256, load_config, resolve_runtime_paths

# 43 列中非空率充足且物理含义清晰的四阶段主力时间戳列（经 Phase 0 data_profile.json 实证锁定）
STAGE_RAW_COLS = [
    "pkg_no",
    "stk_cate_tp_nm",
    "shpp_chnl",
    "lgs_company_nm",
    "start_airport_cd",
    "end_airport_cd",
    "shpp_prvn_nm",
    "issue_time",
    # Stage-W: 仓内 / 3P 商家预约
    "pack_time",
    "goods_send_time",
    "fillcarcmplt_time",
    "merchant_shpp_time",
    # Stage-L: 头程干线与起飞延误
    "plantakeoff_time",
    "takeoff_time",
    "arrive_time",
    # Stage-C: 口岸清关
    "customs_clear_time",
    "outbound_transfer_time",
    "fully_released_time",
    # Stage-M: 尾程派送与签收
    "accept_time",
    "outsend_time",
    "sign_time",
    # 路由结构探针（子仓合包）
    "subfillcar_time",
]

# 耗时的所有输入都可见后，历史包裹才可进入该项统计。
STAGE_DURATION_TIMES = {
    "w_send_h": ("goods_send_time", "issue_time"),
    "w_pack_h": ("pack_time", "issue_time"),
    "w_fillcar_h": ("fillcarcmplt_time", "goods_send_time"),
    "w_merchant_h": ("merchant_shpp_time", "issue_time"),
    "l_linehaul_h": ("takeoff_time", "goods_send_time"),
    "l_flight_h": ("arrive_time", "takeoff_time"),
    "l_delay_h": ("takeoff_time", "plantakeoff_time"),
    "c_clear_h": ("customs_clear_time", "arrive_time"),
    "c_release_h": ("fully_released_time", "arrive_time"),
    "c_port_hold_h": ("outbound_transfer_time", "arrive_time"),
    "m_hub_h": ("outsend_time", "accept_time"),
    "m_delivery_h": ("sign_time", "accept_time"),
    "m_outsend_h": ("sign_time", "outsend_time"),
}
STAGE_VISIBLE_COLS = {value: f"{value}_known_at" for value in STAGE_DURATION_TIMES}
STAGE_VISIBLE_COLS.update({value: "route_known_at" for value in ("is_merchant_pkg", "is_sub_combine_pkg")})


def _parse_dt(col_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .cast(pl.Utf8)
        .str.strip_chars()
        .replace("", None)
        .str.to_datetime(strict=False, time_unit="ms")
    )


def _clean_forward_hours(end_col: str, start_col: str, alias: str) -> pl.Expr:
    """顺向阶段耗时（小时）：[-60s, 0) -> 0.0；<-60s 或 >2160h -> Null。"""
    diff_sec = (pl.col(end_col) - pl.col(start_col)).dt.total_seconds()
    return (
        pl.when(diff_sec.is_null())
        .then(None)
        .when((diff_sec >= -60.0) & (diff_sec < 0.0))
        .then(0.0)
        .when((diff_sec < -60.0) | (diff_sec > 2160.0 * 3600.0))
        .then(None)
        .otherwise(diff_sec / 3600.0)
        .cast(pl.Float32)
        .alias(alias)
    )


def _clean_signed_delay_hours(actual_col: str, plan_col: str, alias: str) -> pl.Expr:
    """偏差型耗时（如实际起飞 - 计划起飞）：允许 [-48h, +720h]，越界置 Null。"""
    diff_h = (pl.col(actual_col) - pl.col(plan_col)).dt.total_seconds() / 3600.0
    return (
        pl.when(diff_h.is_null() | (diff_h < -48.0) | (diff_h > 720.0))
        .then(None)
        .otherwise(diff_h)
        .cast(pl.Float32)
        .alias(alias)
    )


def extract_clean_stage_events(cfg: dict[str, Any], force: bool = False) -> Path:
    """流式扫描原始 train.csv 提取干净的四阶段事件紧凑表（仅做一次，后续多切分秒级复用）。"""
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    out_pq = artifacts_dir / "stage_events_clean.parquet"
    train_csv = paths["train_csv"]
    maps_path = artifacts_dir / "category_maps.json"
    stat = train_csv.stat()
    signature = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "maps_sha256": compute_sha256(maps_path),
                 "stage_source_sha256": compute_sha256(Path(__file__))}
    stamp = out_pq.with_suffix(".json")
    if (
        not force and out_pq.is_file() and stamp.is_file()
        and json.loads(stamp.read_text(encoding="utf-8")) == signature
        and set(STAGE_VISIBLE_COLS.values()).issubset(pl.read_parquet_schema(out_pq))
    ):
        print(f"[STAGE_AGG] 复用已有干净阶段事件表: {out_pq}")
        return out_pq

    t0 = time.time()
    cat_maps = json.loads(maps_path.read_text(encoding="utf-8"))["maps"]

    schema = {c: pl.Utf8 for c in STAGE_RAW_COLS}
    null_vals = ["", "NULL", "null", "NaN", "nan", "None"]
    lf = pl.scan_csv(train_csv, schema_overrides=schema, null_values=null_vals).select(STAGE_RAW_COLS)

    time_cols = [
        "issue_time",
        "pack_time",
        "goods_send_time",
        "fillcarcmplt_time",
        "merchant_shpp_time",
        "plantakeoff_time",
        "takeoff_time",
        "arrive_time",
        "customs_clear_time",
        "outbound_transfer_time",
        "fully_released_time",
        "accept_time",
        "outsend_time",
        "sign_time",
        "subfillcar_time",
    ]
    cat_keys = [
        "stk_cate_tp_nm",
        "shpp_chnl",
        "lgs_company_nm",
        "start_airport_cd",
        "end_airport_cd",
        "shpp_prvn_nm",
    ]

    df = lf.with_columns(
        [_parse_dt(c).alias(c) for c in time_cols]
        + [pl.col(c).str.strip_chars().fill_null("MISSING").alias(c) for c in cat_keys]
    ).collect(engine="streaming")

    # 用 category_maps 将分组键对齐为完全一致的 Int32 编码（0=<UNK>）
    for c in cat_keys:
        mapping = cat_maps[c]
        map_df = pl.DataFrame(
            {c: list(mapping.keys()), f"{c}__id": list(mapping.values())},
            schema={c: pl.Utf8, f"{c}__id": pl.Int32},
        )
        df = (
            df.join(map_df, on=c, how="left")
            .with_columns(pl.col(f"{c}__id").fill_null(0).cast(pl.Int32).alias(c))
            .drop(f"{c}__id")
        )

    # 计算四阶段干净耗时与路由结构指示，仅保留事件完成时刻与耗时数值，体积极小
    df_clean = df.select(
        "pkg_no",
        *cat_keys,
        "issue_time",
        "goods_send_time",
        "takeoff_time",
        "customs_clear_time",
        "sign_time",
        _clean_forward_hours("goods_send_time", "issue_time", "w_send_h"),
        _clean_forward_hours("pack_time", "issue_time", "w_pack_h"),
        _clean_forward_hours("fillcarcmplt_time", "goods_send_time", "w_fillcar_h"),
        _clean_forward_hours("merchant_shpp_time", "issue_time", "w_merchant_h"),
        _clean_forward_hours("takeoff_time", "goods_send_time", "l_linehaul_h"),
        _clean_forward_hours("arrive_time", "takeoff_time", "l_flight_h"),
        _clean_signed_delay_hours("takeoff_time", "plantakeoff_time", "l_delay_h"),
        _clean_forward_hours("customs_clear_time", "arrive_time", "c_clear_h"),
        _clean_forward_hours("fully_released_time", "arrive_time", "c_release_h"),
        _clean_forward_hours("outbound_transfer_time", "arrive_time", "c_port_hold_h"),
        _clean_forward_hours("outsend_time", "accept_time", "m_hub_h"),
        _clean_forward_hours("sign_time", "accept_time", "m_delivery_h"),
        _clean_forward_hours("sign_time", "outsend_time", "m_outsend_h"),
        (pl.col("merchant_shpp_time") <= pl.col("sign_time")).fill_null(False).cast(pl.UInt8).alias("is_merchant_pkg"),
        (pl.col("subfillcar_time") <= pl.col("sign_time")).fill_null(False).cast(pl.UInt8).alias("is_sub_combine_pkg"),
        pl.max_horizontal("sign_time", "issue_time").alias("route_known_at"),
        *[
            pl.when(pl.col(end).is_not_null() & pl.col(start).is_not_null())
            .then(pl.max_horizontal(end, start, "issue_time"))
            .alias(STAGE_VISIBLE_COLS[value])
            for value, (end, start) in STAGE_DURATION_TIMES.items()
        ],
    )

    # 倒挂零残留硬断言（顺向耗时不得存在 <0 数值）
    for col_h in [
        "w_send_h",
        "w_pack_h",
        "w_fillcar_h",
        "w_merchant_h",
        "l_linehaul_h",
        "l_flight_h",
        "c_clear_h",
        "c_release_h",
        "c_port_hold_h",
        "m_hub_h",
        "m_delivery_h",
        "m_outsend_h",
    ]:
        neg_cnt = int(df_clean.filter(pl.col(col_h) < 0).height)
        assert neg_cnt == 0, f"顺向耗时 {col_h} 存在 {neg_cnt} 条负值残留！"

    with tempfile.TemporaryDirectory(dir=artifacts_dir) as staging:
        pending = Path(staging) / out_pq.name
        df_clean.write_parquet(pending, compression="zstd", compression_level=3)
        pending.replace(out_pq)
        signature_file = Path(staging) / stamp.name
        signature_file.write_text(json.dumps(signature), encoding="utf-8")
        signature_file.replace(stamp)
    print(
        f"[STAGE_AGG OK] stage_events_clean.parquet 已落盘 "
        f"({out_pq.stat().st_size / (1024**2):.1f} MB, {df_clean.height:,} 行, 耗时 {time.time() - t0:.1f}s)"
    )
    return out_pq


def build_rolling_daily_snapshot(
    df_events: pl.DataFrame,
    event_end_col: str,
    group_cols: list[str],
    value_cols: list[tuple[str, list[str]]],
    cutoff_dt: datetime,
    windows_days: list[int | None],
    prefix: str,
    min_cnt: int = 10,
    value_known_at: dict[str, str] | None = None,
) -> pl.DataFrame:
    """按严格因果日切分计算滚动/扩展分位数快照表。

    核心因果保障：
      1. 仅保留 event_end_time < cutoff_dt 的历史已发生事件；
      2. 对每个可见日 D（对应 issue_time >= D 00:00:00），窗口仅包含
         event_end_time ∈ [D - W days, D)，即严格满足 event_end_time < D <= issue_time。
    """
    valid = df_events.filter(
        pl.col(event_end_col).is_not_null() & (pl.col(event_end_col) < cutoff_dt)
    ).with_columns(
        pl.col(event_end_col).dt.truncate("1d").alias("_ev_day")
    )
    if valid.height == 0:
        return pl.DataFrame()

    min_day: datetime = valid["_ev_day"].min()  # type: ignore[assignment]
    # 可见日从 min_day + 1 天一直生成到 cutoff_dt（含当天快照，供 cutoff 之后的验证/测试集 asof 关联）
    start_vis = min_day + timedelta(days=1)
    end_vis = cutoff_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    vis_days: list[datetime] = []
    cur = start_vis
    while cur <= end_vis:
        vis_days.append(cur)
        cur += timedelta(days=1)

    parts: list[pl.DataFrame] = []
    for vis_d in vis_days:
        day_frames: list[pl.DataFrame] = []
        for w in windows_days:
            w_tag = f"{w}d" if w is not None else "exp"
            if w is None:
                sub = valid.filter(pl.col(event_end_col) < vis_d)
            else:
                win_start = vis_d - timedelta(days=w)
                sub = valid.filter(
                    (pl.col(event_end_col) >= win_start) & (pl.col(event_end_col) < vis_d)
                )
            if sub.height == 0:
                continue

            agg_exprs: list[pl.Expr] = [pl.len().alias(f"{prefix}_{w_tag}_cnt")]
            for vcol, stats in value_cols:
                value = pl.col(vcol)
                if value_known_at is not None:
                    value = value.filter(pl.col(value_known_at[vcol]) < vis_d)
                for st in stats:
                    out_name = f"{prefix}_{vcol}_{w_tag}_{st}"
                    if st == "mean":
                        agg_exprs.append(value.mean().cast(pl.Float32).alias(out_name))
                    elif st == "p50":
                        agg_exprs.append(value.quantile(0.50).cast(pl.Float32).alias(out_name))
                    elif st == "p90":
                        agg_exprs.append(value.quantile(0.90).cast(pl.Float32).alias(out_name))
                    elif st == "p95":
                        agg_exprs.append(value.quantile(0.95).cast(pl.Float32).alias(out_name))
                    elif st == "p97":
                        agg_exprs.append(value.quantile(0.97).cast(pl.Float32).alias(out_name))
                    elif st == "std":
                        agg_exprs.append(value.std().cast(pl.Float32).alias(out_name))

            g_df = sub.group_by(group_cols).agg(agg_exprs).filter(pl.col(f"{prefix}_{w_tag}_cnt") >= min_cnt)
            if g_df.height > 0:
                day_frames.append(g_df)

        if not day_frames:
            continue
        merged = day_frames[0]
        for nxt in day_frames[1:]:
            merged = merged.join(nxt, on=group_cols, how="full", coalesce=True)
        merged = merged.with_columns(pl.lit(vis_d).cast(pl.Datetime("ms")).alias("visible_at"))
        parts.append(merged)

    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="diagonal_relaxed").sort(group_cols + ["visible_at"])


def build_all_stage_snapshots_for_cutoff(
    df_events: pl.DataFrame,
    cutoff_dt: datetime,
    out_dir: Path,
    tag: str,
) -> dict[str, Path]:
    """针对指定切分时刻 cutoff_dt，生成四大物理阶段的严格无泄漏快照表。"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    specs = [
        # 1. Stage-W 仓内出库（按发货仓 3d/7d/14d 极短延迟爆仓探针 + 按渠道 7d 路由结构比例）
        (
            "stage_w_wh",
            "goods_send_time",
            ["stk_cate_tp_nm"],
            [("w_send_h", ["p50", "p90"]), ("w_pack_h", ["p90"])],
            [3, 7, 14],
            "sw_wh",
            20,
        ),
        (
            "stage_w_chnl",
            "goods_send_time",
            ["lgs_company_nm", "shpp_chnl"],
            [("w_send_h", ["p50", "p90"]), ("is_merchant_pkg", ["mean"]), ("is_sub_combine_pkg", ["mean"])],
            [3, 7],
            "sw_ch",
            20,
        ),
        # 2. Stage-L 头程干线与起飞延误（按始发机场 7d/14d）
        (
            "stage_l_air",
            "takeoff_time",
            ["start_airport_cd"],
            [("l_linehaul_h", ["p50", "p90"]), ("l_delay_h", ["mean", "p90"])],
            [7, 14],
            "sl_air",
            20,
        ),
        # 3. Stage-C 口岸清关（按目的机场 7d/14d）
        (
            "stage_c_air",
            "customs_clear_time",
            ["end_airport_cd"],
            [("c_clear_h", ["p50", "p90"]), ("c_release_h", ["p90"])],
            [7, 14],
            "sc_air",
            20,
        ),
        # 4. Stage-M 尾程派送（按服务商×州 7d/14d/expanding；以及服务商级兜底）
        (
            "stage_m_lgs_prvn",
            "sign_time",
            ["lgs_company_nm", "shpp_prvn_nm"],
            [("m_delivery_h", ["p50", "p90"]), ("m_outsend_h", ["p90"])],
            [7, 14, None],
            "sm_lp",
            20,
        ),
        (
            "stage_m_lgs",
            "sign_time",
            ["lgs_company_nm"],
            [("m_delivery_h", ["mean", "p50", "p90", "p97"]), ("m_outsend_h", ["p90"])],
            [7, 14, None],
            "sm_lgs",
            20,
        ),
    ]

    for name, ev_col, grp_cols, val_cols, wins, pref, mcnt in specs:
        events = df_events.with_columns(
            pl.when(pl.col(ev_col).is_not_null())
            .then(pl.max_horizontal(ev_col, "issue_time"))
            .alias(ev_col)
        )
        snap = build_rolling_daily_snapshot(
            df_events=events,
            event_end_col=ev_col,
            group_cols=grp_cols,
            value_cols=val_cols,
            cutoff_dt=cutoff_dt,
            windows_days=wins,
            prefix=pref,
            min_cnt=mcnt,
            value_known_at=STAGE_VISIBLE_COLS,
        )
        p = out_dir / f"{name}_{tag}.parquet"
        snap.write_parquet(p, compression="zstd", compression_level=3)
        saved[name] = p

    print(f"[STAGE_SNAP {tag}] 6 张四阶段因果快照表生成完成 (cutoff={cutoff_dt}, 耗时 {time.time() - t0:.1f}s)")
    return saved


def run_stage_agg(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    splits_cfg = cfg["splits"]

    events_pq = extract_clean_stage_events(cfg)
    df_events = pl.read_parquet(events_pq)

    snap_dir = artifacts_dir / "stage_snaps"
    manifest: dict[str, Any] = {}
    cutoffs = {
        "val_clean": datetime.strptime(splits_cfg["val_clean"]["cutoff"], "%Y-%m-%d %H:%M:%S"),
        "val_main": datetime.strptime(splits_cfg["val_main"]["cutoff"], "%Y-%m-%d %H:%M:%S"),
        "full_test": datetime.strptime(splits_cfg["full_train_cutoff"], "%Y-%m-%d %H:%M:%S"),
    }
    if "val_early" in splits_cfg:
        cutoffs["val_early"] = datetime.fromisoformat(splits_cfg["val_early"]["cutoff"])
    for tag, dt_cut in cutoffs.items():
        saved = build_all_stage_snapshots_for_cutoff(df_events, dt_cut, snap_dir, tag)
        manifest[tag] = {k: str(v) for k, v in saved.items()}

    # 汇总表留存方便报告分析与 Phase 2 特征读取
    (artifacts_dir / "hist_stage_stats_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: 43 列时间戳四阶段无泄漏日快照聚合")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_stage_agg(cfg)


if __name__ == "__main__":
    main()
