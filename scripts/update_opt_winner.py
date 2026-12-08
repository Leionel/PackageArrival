"""更新 artifacts/opt_winner.json 至 V2 胜出组合并打印每家服务商 V9 正式校准参数摘要。"""

from __future__ import annotations

import json
import pathlib


def main() -> None:
    art = pathlib.Path("/content/work_f4/artifacts")
    if not art.exists():
        art = pathlib.Path("artifacts")

    cal = json.loads((art / "calibration_params_prod_opt_v2.json").read_text(encoding="utf-8"))
    print("CAL METHOD=", cal["method"], flush=True)
    for k, v in sorted(cal["carriers"].items()):
        print(
            f"  {k}: mode={v['mode']} a={v.get('a')} b={v.get('b')} c={v.get('c')} "
            f"delta={v['delta']} r*={v['target']['r_star']} s*={v['target']['s_star']}",
            flush=True,
        )

    rep = json.loads((art / "phase4_calibration_report_opt_v2.json").read_text(encoding="utf-8"))
    old_w = json.loads((art / "opt_winner.json").read_text(encoding="utf-8")) if (art / "opt_winner.json").is_file() else {}
    best_oot_v2 = rep["oot_experiments"]["V9b_v9_robust_opt_v2"]["val_main_oot"]
    prod_v2 = rep["val_main_in_sample_and_boot"][rep["selected_production_calibrator_key"]]

    winner = {
        "winner_mode": "opt_4fam_spatial",
        "winner_cal_file": "calibration_params_prod_opt_v2.json",
        "v1_opt_4fam_spatial_v8": old_w.get("opt_4fam_spatial_v8", {"best_oot_A": 97.6494, "prod_val_main_ME": 92.8861}),
        "v2_opt_6fam_spatial_v9": {
            "best_oot_version": "V9b_v9_robust_opt_v2",
            "best_oot_A": best_oot_v2["A"],
            "best_oot_ME": best_oot_v2["ME"],
            "prod_key": rep["selected_production_calibrator_key"],
            "prod_val_main_ME": prod_v2["metrics"]["ME"],
            "prod_boot_exp_pen": rep["selected_bootstrap_expected_pen"],
        },
        "delta_oot_A_v2_minus_v1": round(best_oot_v2["A"] - 97.6494, 4),
        "delta_prod_ME_v2_minus_v1": round(prod_v2["metrics"]["ME"] - 92.8861, 4),
    }
    (art / "opt_winner.json").write_text(json.dumps(winner, indent=2, ensure_ascii=False), encoding="utf-8")
    print("UPDATED opt_winner.json:", json.dumps(winner, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
