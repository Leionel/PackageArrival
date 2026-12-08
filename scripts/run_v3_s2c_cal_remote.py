"""Colab 远端 Stage V3-2c V10_emp 与渠道残差收缩校准受控消融脚本（严格 val_clean 拟合 -> val_main OOT）。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.calibrate import (
    _promise_pinball97,
    _read_eval_oof,
    _update_fit_diagnostics,
    apply_calibrator,
    fit_calibrator,
    serialize_promises,
)
from src.evaluate_detail import evaluate_and_log
from src.sync_checkpoint import load_config


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    base_art = work_dir / "artifacts"
    cfg_path = "configs/exp_v3_s2b_multi.yaml"
    cfg = load_config(cfg_path)
    art = work_dir / cfg["paths"]["artifacts_dir"]
    metric_cfg = cfg["metric"]
    cal_cfg = {**cfg["calibration"], "max_pred_hours": float(cfg["data_contract"].get("max_pred_hours", 2160.0))}

    oof_clean = _read_eval_oof(art / "opt_blend_oof_val_clean.parquet", art / "val_clean_truth.csv")
    oof_main = _read_eval_oof(art / "opt_blend_oof_val_main.parquet", art / "val_main_truth.csv")

    # 补充只读的静态输入下单渠道编码 shpp_chnl 用于 v10_emp_ch 消融
    chnl_map = pl.scan_parquet(art / "train_core.parquet").select(["pkg_no", "shpp_chnl"]).collect()
    oof_clean = oof_clean.join(chnl_map, on="pkg_no", how="left", maintain_order="left")
    oof_main = oof_main.join(chnl_map, on="pkg_no", how="left", maintain_order="left")

    test_counts = dict(
        pl.read_parquet(art / "test_core.parquet", columns=["lgs_company_nm_str"])
        .group_by("lgs_company_nm_str")
        .len()
        .iter_rows()
    )

    runs = []
    for method in ("v9", "v10_emp", "v10_emp_ch"):
        for z_val in (3.0, 2.5, 2.0, 1.64):
            t0 = time.monotonic()
            tag = f"V3S2C_{method}_z{str(z_val).replace('.', 'p')}"
            params = fit_calibrator(
                oof_clean,
                test_counts,
                metric_cfg,
                cal_cfg,
                method=method,
                z_override=z_val,
                kappa=float(cal_cfg.get("carrier_shrinkage", 0.6)),
                mega_sev_margin=float(cal_cfg.get("large_carrier_severe_margin", 0.007)),
            )
            params["fit_split"] = "val_clean"
            _update_fit_diagnostics(oof_clean, params, cal_cfg["max_pred_hours"])

            prom_c = serialize_promises(apply_calibrator(oof_clean, params), cal_cfg["max_pred_hours"])
            prom_m = serialize_promises(apply_calibrator(oof_main, params), cal_cfg["max_pred_hours"])
            pb97_c = _promise_pinball97(oof_clean["y_total_hours"].to_numpy(), prom_c)
            pb97_m = _promise_pinball97(oof_main["y_total_hours"].to_numpy(), prom_m)

            p_c_csv = art / f"pred_{tag}_val_clean.csv"
            p_m_csv = art / f"pred_{tag}_val_main.csv"
            pd.DataFrame({"pkg_no": oof_clean["pkg_no"].to_numpy(), "pred_hours": prom_c}).to_csv(p_c_csv, index=False)
            pd.DataFrame({"pkg_no": oof_main["pkg_no"].to_numpy(), "pred_hours": prom_m}).to_csv(p_m_csv, index=False)

            ev_c = evaluate_and_log(
                cfg, tag, "val_clean", art / "val_clean_truth.csv", p_c_csv,
                f"s2c_{method}_z{z_val}", time.monotonic() - t0, write_log=False,
            )
            ev_m = evaluate_and_log(
                cfg, tag, "val_main", art / "val_main_truth.csv", p_m_csv,
                f"s2c_{method}_z{z_val}", time.monotonic() - t0, write_log=True, decision="v3_s2c_ablation",
            )

            # 按服务商拆解 val_main OOT 表现
            lgs_m = oof_main["lgs_company_nm"].to_numpy()
            y_m = oof_main["y_total_hours"].to_numpy()
            per_carrier = {}
            for g in sorted(np.unique(lgs_m).tolist()):
                mk = lgs_m == g
                r_g = float(np.mean(y_m[mk] <= prom_m[mk]))
                s_g = float(np.mean((y_m[mk] - prom_m[mk]) > float(metric_cfg["severe_hours"])))
                per_carrier[str(g)] = {
                    "n": int(mk.sum()),
                    "r_g": round(r_g, 5),
                    "s_g": round(s_g, 5),
                    "T_mean": round(float(prom_m[mk].mean()), 2),
                    "bias": round(float(prom_m[mk].mean() - y_m[mk].mean()), 2),
                }

            runs.append({
                "tag": tag,
                "method": method,
                "z_score": z_val,
                "val_clean_fit": ev_c["metrics"],
                "val_main_oot": ev_m["metrics"],
                "promise_pb97_clean": round(pb97_c, 6),
                "promise_pb97_main": round(pb97_m, 6),
                "per_carrier_val_main": per_carrier,
            })

    best_row = min(runs, key=lambda r: (r["val_main_oot"]["A"], r["promise_pb97_main"]))
    summary = {"best": best_row, "runs": runs}
    (art / "v3_s2c_cal_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (base_art / "v3_s2c_cal_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"[STAGE V3-2c CALIBRATION SUMMARY] Best={best_row['tag']} val_main A={best_row['val_main_oot']['A']:.4f}")
    for r in runs:
        m = r["val_main_oot"]
        c = r["val_clean_fit"]
        c7 = r["per_carrier_val_main"].get("LSP_0007", {})
        print(
            f"  {r['tag']:22s} | clean_A={c['A']:.3f} | main_A={m['A']:.4f} "
            f"(ME={m['ME']:.4f}, pen_on={m['pen_ontime']:.4f}, pen_sev={m['pen_severe']:.4f}) | "
            f"pb97={r['promise_pb97_main']:.5f} | LSP_0007 r={c7.get('r_g',0)*100:.2f}% s={c7.get('s_g',0)*100:.2f}%"
        )
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
