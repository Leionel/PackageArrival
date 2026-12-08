"""Standalone read-only Raw CSV final verifier for Stage V4-4 production submission.

Hard assertions:
  1. 3-way SHA256 equality: pred_f4.csv == submission_audit.json["sha256"] == calibration_params_prod_applied.json["submission_sha256"]
  2. UTF-8 without BOM, exact header "pkg_no,pred_hours"
  3. Exact row count (911,415 on production raw CSV), 0 duplicates, 100% pkg_no set match vs raw test CSV
  4. All pred_hours finite, 0 violations <= pre_issue_hours, 0 violations >= 2160.0

Prints & saves V4 vs V3 (and optional V2) summary table across ALL, LSP_0001 (chnl=226/51/0),
LSP_0007, LSP_0006, LSP_0004, and LSP_0008.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sync_checkpoint import compute_sha256, load_config, resolve_runtime_paths


def _dist_stats(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 4),
        "p50": round(float(np.quantile(a, 0.50)), 4),
        "p90": round(float(np.quantile(a, 0.90)), 4),
        "p97": round(float(np.quantile(a, 0.97)), 4),
    }


def _load_shpp_chnl_map(category_maps_path: Path | None) -> dict[str, int]:
    if category_maps_path is not None and category_maps_path.is_file():
        cm = json.loads(category_maps_path.read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in cm.get("maps", cm).get("shpp_chnl", {}).items()}
    return {}


def verify_raw_csv_submission(
    v4_pred_csv: Path,
    raw_test_csv: Path,
    audit_json: Path,
    applied_cal_json: Path,
    v3_pred_csv: Path | None = None,
    v2_pred_csv: Path | None = None,
    category_maps_path: Path | None = None,
    out_report_json: Path | None = None,
    expected_rows: int | None = 911415,
    max_pred_hours: float = 2160.0,
) -> dict[str, Any]:
    """Verify V4 production CSV strictly against raw test CSV and audit/applied contracts."""
    if not v4_pred_csv.is_file():
        raise FileNotFoundError(f"Missing V4 prediction CSV: {v4_pred_csv}")
    if not raw_test_csv.is_file():
        raise FileNotFoundError(f"Missing raw test CSV: {raw_test_csv}")
    if not audit_json.is_file():
        raise FileNotFoundError(f"Missing audit JSON: {audit_json}")
    if not applied_cal_json.is_file():
        raise FileNotFoundError(f"Missing applied calibrator JSON: {applied_cal_json}")

    raw_bytes = v4_pred_csv.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    first_line = raw_bytes.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
    if has_bom:
        raise AssertionError(f"BOM detected in {v4_pred_csv}")
    if first_line != "pkg_no,pred_hours":
        raise AssertionError(f"Unexpected CSV header in {v4_pred_csv}: {first_line!r}")

    sha_v4 = compute_sha256(v4_pred_csv)
    audit = json.loads(audit_json.read_text(encoding="utf-8"))
    applied = json.loads(applied_cal_json.read_text(encoding="utf-8"))
    sha_audit = str(audit.get("sha256", ""))
    sha_applied = str(applied.get("submission_sha256", ""))
    if not (sha_v4 == sha_audit == sha_applied):
        raise AssertionError(
            f"3-way SHA256 mismatch: csv={sha_v4} | audit={sha_audit} | applied={sha_applied}"
        )

    df_v4 = pl.read_csv(v4_pred_csv, schema={"pkg_no": pl.Utf8, "pred_hours": pl.Float64}).rename(
        {"pred_hours": "pred_v4"}
    )
    df_raw = (
        pl.read_csv(
            raw_test_csv,
            columns=["pkg_no", "lgs_company_nm", "shpp_chnl", "pay_time", "issue_time"],
        )
        .with_columns([
            pl.col("pkg_no").cast(pl.Utf8),
            pl.col("lgs_company_nm").cast(pl.Utf8),
            pl.col("shpp_chnl").cast(pl.Utf8),
            pl.col("pay_time").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
            pl.col("issue_time").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        ])
        .with_columns(
            ((pl.col("issue_time") - pl.col("pay_time")).dt.total_seconds() / 3600.0)
            .clip(lower_bound=0.0)
            .cast(pl.Float64)
            .alias("pre_issue_hours")
        )
    )

    n_v4 = df_v4.height
    n_raw = df_raw.height
    if expected_rows is not None and n_raw != int(expected_rows):
        raise AssertionError(f"Raw test CSV row count {n_raw} != expected {expected_rows}")
    if n_v4 != n_raw:
        raise AssertionError(f"Prediction row count {n_v4} != raw CSV row count {n_raw}")
    if df_v4["pkg_no"].n_unique() != n_v4:
        raise AssertionError("Duplicate pkg_no detected in V4 prediction CSV")
    if set(df_v4["pkg_no"].to_list()) != set(df_raw["pkg_no"].to_list()):
        raise AssertionError("pkg_no set mismatch between V4 prediction CSV and raw test CSV")

    joined = df_raw.join(df_v4, on="pkg_no", how="left", validate="1:1", maintain_order="left")
    p4 = joined["pred_v4"].to_numpy().astype(np.float64)
    pre = joined["pre_issue_hours"].to_numpy().astype(np.float64)

    if not (np.isfinite(p4).all() and np.isfinite(pre).all()):
        raise AssertionError("Non-finite pred_hours or pre_issue_hours detected")
    viol_le_pre = int(np.sum((p4 <= pre) | (p4 <= 0.0)))
    viol_ge_max = int(np.sum(p4 >= float(max_pred_hours)))
    if viol_le_pre != 0:
        raise AssertionError(f"Found {viol_le_pre} rows with pred_hours <= pre_issue_hours")
    if viol_ge_max != 0:
        raise AssertionError(f"Found {viol_ge_max} rows with pred_hours >= {max_pred_hours}")

    if v3_pred_csv is not None and v3_pred_csv.is_file():
        df_v3 = pl.read_csv(v3_pred_csv, schema={"pkg_no": pl.Utf8, "pred_hours": pl.Float64}).rename(
            {"pred_hours": "pred_v3"}
        )
        joined = joined.join(df_v3, on="pkg_no", how="left", validate="1:1", maintain_order="left")
    if v2_pred_csv is not None and v2_pred_csv.is_file():
        df_v2 = pl.read_csv(v2_pred_csv, schema={"pkg_no": pl.Utf8, "pred_hours": pl.Float64}).rename(
            {"pred_hours": "pred_v2"}
        )
        joined = joined.join(df_v2, on="pkg_no", how="left", validate="1:1", maintain_order="left")

    chnl_map = _load_shpp_chnl_map(category_maps_path)
    raw_ch = joined["shpp_chnl"].to_list()
    ch_ids = np.array([chnl_map.get(c, 0) if c is not None else 0 for c in raw_ch], dtype=np.int64)
    lgs_arr = joined["lgs_company_nm"].to_numpy()
    has_v3 = "pred_v3" in joined.columns
    has_v2 = "pred_v2" in joined.columns
    p3 = joined["pred_v3"].to_numpy().astype(np.float64) if has_v3 else None
    p2 = joined["pred_v2"].to_numpy().astype(np.float64) if has_v2 else None

    segments: list[tuple[str, np.ndarray]] = [
        ("ALL", np.ones(len(lgs_arr), dtype=bool)),
        ("LSP_0001_ALL", lgs_arr == "LSP_0001"),
        ("LSP_0001_chnl_226", (lgs_arr == "LSP_0001") & (ch_ids == 226)),
        ("LSP_0001_chnl_51", (lgs_arr == "LSP_0001") & (ch_ids == 51)),
        ("LSP_0001_chnl_0", (lgs_arr == "LSP_0001") & (ch_ids == 0)),
        ("LSP_0007", lgs_arr == "LSP_0007"),
        ("LSP_0006", lgs_arr == "LSP_0006"),
        ("LSP_0004", lgs_arr == "LSP_0004"),
        ("LSP_0008", lgs_arr == "LSP_0008"),
    ]

    comparison: dict[str, Any] = {}
    for seg_name, mask in segments:
        if not np.any(mask):
            continue
        entry: dict[str, Any] = {"v4": _dist_stats(p4[mask])}
        if p3 is not None:
            entry["v3"] = _dist_stats(p3[mask])
            entry["delta_v4_minus_v3_mean"] = round(entry["v4"]["mean"] - entry["v3"]["mean"], 4)
            entry["delta_v4_minus_v3_p90"] = round(entry["v4"]["p90"] - entry["v3"]["p90"], 4)
            entry["delta_v4_minus_v3_p97"] = round(entry["v4"]["p97"] - entry["v3"]["p97"], 4)
        if p2 is not None:
            entry["v2"] = _dist_stats(p2[mask])
        comparison[seg_name] = entry

    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "v4_pred_csv": str(v4_pred_csv),
        "raw_test_csv": str(raw_test_csv),
        "sha256_verified_3way": sha_v4,
        "utf8_no_bom": not has_bom,
        "header": first_line,
        "n_rows": n_v4,
        "n_unique_pkg_no": df_v4["pkg_no"].n_unique(),
        "pkg_no_exact_match": True,
        "all_finite": True,
        "violations_le_pre_issue": viol_le_pre,
        "violations_ge_max_pred": viol_ge_max,
        "comparison": comparison,
    }

    print("\n" + "=" * 92)
    print(f"[RAW CSV VERIFY PASS] rows={n_v4:,} | 3-way sha256={sha_v4}")
    print(f"{'Segment':<22} {'N':>8} | {'V4 (Mean/P50/P90/P97)':<34} | {'V3 (Mean/P90/P97)':<28} | {'dMean(V4-V3)':>12}")
    print("-" * 92)
    for seg_name, entry in comparison.items():
        v4s = entry["v4"]
        v4_txt = f"{v4s['mean']:.2f}/{v4s['p50']:.2f}/{v4s['p90']:.2f}/{v4s['p97']:.2f}"
        if "v3" in entry:
            v3s = entry["v3"]
            v3_txt = f"{v3s['mean']:.2f}/{v3s['p90']:.2f}/{v3s['p97']:.2f}"
            dm = f"{entry['delta_v4_minus_v3_mean']:+.2f}h"
        else:
            v3_txt, dm = "N/A", "N/A"
        print(f"{seg_name:<22} {v4s['n']:>8,} | {v4_txt:<34} | {v3_txt:<28} | {dm:>12}")
    print("=" * 92, flush=True)

    if out_report_json is not None:
        out_report_json.parent.mkdir(parents=True, exist_ok=True)
        out_report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent read-only Raw CSV verifier for Stage V4-4")
    ap.add_argument("--config", default="configs/exp_v4_prod.yaml")
    ap.add_argument("--raw-test-csv", default=None)
    ap.add_argument("--v4-pred", default="submissions/v4_prod/pred_f4.csv")
    ap.add_argument("--audit", default="artifacts/v4_prod/submission_audit.json")
    ap.add_argument("--applied-cal", default="artifacts/v4_prod/calibration_params_prod_applied.json")
    ap.add_argument("--v3-pred", default="submissions/pred_f4.csv")
    ap.add_argument("--v2-pred", default="submissions/pred_f4_v2_backup.csv")
    ap.add_argument("--category-maps", default="artifacts/category_maps.json")
    ap.add_argument("--out", default="artifacts/v4_prod/raw_csv_verify_report.json")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    paths = resolve_runtime_paths(cfg, ROOT)
    raw_csv = Path(args.raw_test_csv) if args.raw_test_csv else paths["test_csv"]
    verify_raw_csv_submission(
        v4_pred_csv=ROOT / args.v4_pred,
        raw_test_csv=raw_csv,
        audit_json=ROOT / args.audit,
        applied_cal_json=ROOT / args.applied_cal,
        v3_pred_csv=(ROOT / args.v3_pred if args.v3_pred else None),
        v2_pred_csv=(ROOT / args.v2_pred if args.v2_pred else None),
        category_maps_path=(ROOT / args.category_maps if args.category_maps else None),
        out_report_json=ROOT / args.out,
        expected_rows=int(cfg["data_contract"]["expected_test_rows"]),
        max_pred_hours=float(cfg["data_contract"]["max_pred_hours"]),
    )


if __name__ == "__main__":
    main()
