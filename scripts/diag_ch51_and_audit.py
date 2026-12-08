"""诊断新 pred_f4.csv 的 Check #5 / Check #5b 漂移及 LSP_0001 未见渠道 CH_0051 预测分布。"""

from __future__ import annotations

import json
import pathlib
import polars as pl


def main() -> None:
    work = pathlib.Path("/content/work_f4")
    art = work / "artifacts"
    audit = json.loads((art / "submission_audit.json").read_text(encoding="utf-8"))
    print("=== CHECK 5 (CALIBRATED DRIFT) ===")
    for r in audit["checks"]["5_carrier_drift_lt_15pct"]["per_carrier"]:
        print(
            f"  {r['lgs_company_nm']}: test_cal={r['test_pred_mean']:.2f} vs val_main_cal={r['val_main_cal_mean']:.2f} "
            f"(drift={r['mean_drift_pct']:.2f}%) | p90: {r['test_pred_p90']:.2f} vs {r['val_main_cal_p90']:.2f} ({r['p90_drift_pct']:.2f}%)"
        )

    print("\n=== CHECK 5b (RAW PRE-CAL ALIGNMENT) ===")
    for r in audit["checks"]["5b_raw_precal_alignment"]["per_carrier"]:
        print(
            f"  {r['lgs_company_nm']}: raw_q90 {r['test_raw_q90_mean']:.2f} vs {r['val_main_raw_q90_mean']:.2f} ({r['signed_q90_drift_pct']:+.2f}%) "
            f"| raw_q97 {r['test_raw_q97_mean']:.2f} vs {r['val_main_raw_q97_mean']:.2f} ({r['signed_q97_drift_pct']:+.2f}%)"
        )

    sub = pl.read_csv(work / "submissions/pred_f4.csv")
    raw_te = pl.read_csv(work / "raw_data/test_202609.csv", columns=["pkg_no", "lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "mode_category"])
    df = raw_te.join(sub, on="pkg_no", how="left")
    print("\n=== LSP_0001 SUBGROUP DIAGNOSTIC (CH_0051 vs WH_0005 air vs WH_0002 local) ===")
    lsp1 = df.filter(pl.col("lgs_company_nm") == "LSP_0001")
    for lbl, sub_df in [
        ("ALL LSP_0001", lsp1),
        ("CH_0051 (unseen, WH_0005 air)", lsp1.filter(pl.col("shpp_chnl") == "CH_0051")),
        ("WH_0005 seen channels (air)", lsp1.filter((pl.col("stk_cate_tp_nm") == "WH_0005") & (pl.col("shpp_chnl") != "CH_0051"))),
        ("WH_0002 (local fast)", lsp1.filter(pl.col("stk_cate_tp_nm") == "WH_0002")),
    ]:
        print(
            f"  {lbl:32s}: n={len(sub_df):5d} | mean={sub_df['pred_hours'].mean():.2f}h "
            f"| p50={sub_df['pred_hours'].median():.2f}h | p90={sub_df['pred_hours'].quantile(0.90):.2f}h"
        )


if __name__ == "__main__":
    main()
