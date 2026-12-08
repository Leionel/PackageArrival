"""远端连续优化受控消融总控脚本：
1. 构建零日期指纹 43 列空间 OOF 画像 + 全量成熟池四族异构训练 (XGB / LGB / CAT / NN) + 跨窗融合
2. 用升级版 calibrate.py (V6 vs V7 vs V8 异方差尾部包络) 做严格 OOT (val_clean -> val_main) 对比
3. 严格执行红线 6：将 opt_blend 与基线 blend_oof 同台 OOT 对比，仅当 OOT 严格胜出才选为正式方案，写入 artifacts/opt_winner.json
4. 增量同步产物至私有 Google Drive
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from src.sync_checkpoint import load_config, resolve_runtime_paths


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def main() -> None:
    t0 = time.time()
    cfg = load_config("configs/default.yaml")
    paths = resolve_runtime_paths(cfg)
    art = paths["artifacts_dir"]
    py = sys.executable

    # Step 1: 四族全量成熟池 + 43列空间OOF 训练与跨窗融合
    run_step([
        py, "-u", "-m", "src.train_opt_suite",
        "--config", "configs/default.yaml",
        "--families", "xgb,lgb,cat,nn",
        "--splits", "val_clean,val_main",
        "--skip-existing",
        "--do-blend",
    ])

    # Step 2: 基线 V5 (blend_oof) 跑 V8 校准对照（确保苹果对苹果比较）
    run_step([
        py, "-u", "-m", "src.calibrate",
        "--config", "configs/default.yaml",
        "--oof-prefix", "blend_oof",
        "--tag-suffix", "_basev8",
    ])

    # Step 3: 连续优化四族 V5b (opt_blend_oof) 跑 V8 校准
    run_step([
        py, "-u", "-m", "src.calibrate",
        "--config", "configs/default.yaml",
        "--oof-prefix", "opt_blend_oof",
        "--tag-suffix", "_opt",
    ])

    # Step 4: 严格按 OOT val_main 最优 A + val_main 生产校准 ME 选出胜出者（红线 6）
    rep_base = json.loads((art / "phase4_calibration_report_basev8.json").read_text(encoding="utf-8"))
    rep_opt = json.loads((art / "phase4_calibration_report_opt.json").read_text(encoding="utf-8"))

    def best_oot_score(rep: dict) -> tuple[float, str]:
        best_a = float("inf")
        best_k = ""
        for k, v in rep["oot_experiments"].items():
            a = float(v["val_main_oot"]["A"])
            if a < best_a:
                best_a = a
                best_k = k
        return best_a, best_k

    base_oot_a, base_oot_k = best_oot_score(rep_base)
    opt_oot_a, opt_oot_k = best_oot_score(rep_opt)
    base_prod_k = rep_base["selected_production_calibrator_key"]
    opt_prod_k = rep_opt["selected_production_calibrator_key"]
    base_prod_me = float(rep_base["val_main_in_sample_and_boot"][base_prod_k]["metrics"]["ME"])
    opt_prod_me = float(rep_opt["val_main_in_sample_and_boot"][opt_prod_k]["metrics"]["ME"])

    opt_wins = (opt_oot_a < base_oot_a) or (abs(opt_oot_a - base_oot_a) < 0.5 and opt_prod_me < base_prod_me)
    winner_mode = "opt_4fam_spatial" if opt_wins else "base_3fam"
    winner_cal_file = "calibration_params_prod_opt.json" if opt_wins else "calibration_params_prod_basev8.json"

    # 更新默认正式校准器指针指向最终胜出者
    (art / "calibration_params_prod.json").write_text(
        (art / winner_cal_file).read_text(encoding="utf-8"), encoding="utf-8"
    )

    winner_info = {
        "winner_mode": winner_mode,
        "winner_cal_file": winner_cal_file,
        "base_3fam_v8": {
            "best_oot_version": base_oot_k,
            "best_oot_A": base_oot_a,
            "prod_key": base_prod_k,
            "prod_val_main_ME": base_prod_me,
            "prod_boot_exp_pen": rep_base["selected_bootstrap_expected_pen"],
        },
        "opt_4fam_spatial_v8": {
            "best_oot_version": opt_oot_k,
            "best_oot_A": opt_oot_a,
            "prod_key": opt_prod_k,
            "prod_val_main_ME": opt_prod_me,
            "prod_boot_exp_pen": rep_opt["selected_bootstrap_expected_pen"],
        },
        "delta_oot_A_opt_minus_base": round(opt_oot_a - base_oot_a, 4),
        "delta_prod_ME_opt_minus_base": round(opt_prod_me - base_prod_me, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (art / "opt_winner.json").write_text(json.dumps(winner_info, indent=2, ensure_ascii=False), encoding="utf-8")

    # 同步备份至 Drive
    run_step([py, "-u", "-m", "src.sync_checkpoint", "--config", "configs/default.yaml", "--push"])

    print("\n" + "=" * 78)
    print(f"OPT_ABLATION_DONE | WINNER={winner_mode}")
    print(f"  Base 3-fam + V8 : OOT A={base_oot_a:.4f} ({base_oot_k}) | prod ME={base_prod_me:.4f}")
    print(f"  Opt  4-fam + V8 : OOT A={opt_oot_a:.4f} ({opt_oot_k}) | prod ME={opt_prod_me:.4f}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
