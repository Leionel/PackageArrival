"""Colab 远端 Stage V3-2b 异构多家族执行脚本（xgb_aft + TabM-NN + cat + lgb_log + 递进子集融合消融）。"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from src.calibrate import run_phase4_calibration
from src.sync_checkpoint import load_config
from src.train_opt_suite import blend_opt_families

UPSTREAM_ITEMS = (
    "train_core.parquet",
    "test_core.parquet",
    "stage_events_clean.parquet",
    "stage_snaps",
    "hist_stage_stats_manifest.json",
    "split_ipcw_val_clean.parquet",
    "split_ipcw_val_main.parquet",
    "val_clean_truth.csv",
    "val_main_truth.csv",
    "category_maps.json",
    "post_no_map.parquet",
    "data_profile.json",
    "feature_manifest.json",
    "features",
    "spatial_oof_v2",
)


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"Command failed (rc={rc}): {' '.join(cmd)}")


def prepare_art_dir(base_art: Path, target_art: Path, donor_dir: Path | None) -> None:
    target_art.mkdir(parents=True, exist_ok=True)
    (base_art / "live_state_v1").mkdir(parents=True, exist_ok=True)
    (base_art / "aft_cache").mkdir(parents=True, exist_ok=True)
    for name in [*UPSTREAM_ITEMS, "live_state_v1", "aft_cache"]:
        src = base_art / name
        dst = target_art / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)

    if donor_dir is not None and donor_dir.exists():
        for fam in ("xgb", "xgb_log"):
            for sp in ("val_clean", "val_main"):
                for ext in (".parquet", ".signature"):
                    src_f = donor_dir / f"opt_{fam}_oof_{sp}{ext}"
                    dst_f = target_art / f"opt_{fam}_oof_{sp}{ext}"
                    if src_f.exists() and not dst_f.exists():
                        shutil.copy2(src_f, dst_f)
        print(f"[DONOR REUSE] Reused xgb & xgb_log OOFs from {donor_dir} -> {target_art}", flush=True)


def main() -> None:
    work_dir = Path("/content/work_f4") if Path("/content/work_f4").exists() else Path.cwd()
    os.chdir(work_dir)
    base_art = work_dir / "artifacts"

    cfg_path = "configs/exp_v3_s2b_multi.yaml"
    cfg = load_config(cfg_path)
    ls_mode = str(cfg.get("opt_v2", {}).get("live_state_mode", "none"))
    donor_map = {
        "none": base_art / "v3_s1",
        "full18": base_art / "v3_s2a_full18",
        "core6": base_art / "v3_s2a_core6",
    }
    art_multi = base_art / "v3_s2b_multi"
    prepare_art_dir(base_art, art_multi, donor_map.get(ls_mode))

    # 若 donor 缺任意 xgb/xgb_log 文件则补齐；否则逐个训练新增家族 (xgb_aft, nn, cat, lgb_log)
    need_init = [
        f for f in ("xgb", "xgb_log")
        if not ((art_multi / f"opt_{f}_oof_val_clean.parquet").exists() and (art_multi / f"opt_{f}_oof_val_main.parquet").exists())
    ]
    if need_init:
        run_cmd(
            [
                sys.executable, "-m", "src.train_opt_suite",
                "--config", cfg_path,
                "--families", ",".join(need_init),
                "--splits", "val_clean,val_main",
                "--skip-existing",
            ],
            work_dir,
        )

    for fam in ("xgb_aft", "nn", "cat", "lgb_log"):
        vc_pq = art_multi / f"opt_{fam}_oof_val_clean.parquet"
        vm_pq = art_multi / f"opt_{fam}_oof_val_main.parquet"
        if vc_pq.exists() and vm_pq.exists():
            print(f"[SKIP FAMILY] {fam} OOFs already exist in {art_multi}", flush=True)
            continue
        run_cmd(
            [
                sys.executable, "-m", "src.train_opt_suite",
                "--config", cfg_path,
                "--families", fam,
                "--splits", "val_clean,val_main",
            ],
            work_dir,
        )
        gc.collect()

    # 递进子集融合 + V9 严格冻结 OOT 校准评估
    subsets = [
        ("s1_xgb2", ["xgb", "xgb_log"]),
        ("s2_xgb2_aft", ["xgb", "xgb_log", "xgb_aft"]),
        ("s3_xgb2_nn", ["xgb", "xgb_log", "nn"]),
        ("s4_xgb2_aft_nn", ["xgb", "xgb_log", "xgb_aft", "nn"]),
        ("s5_add_cat", ["xgb", "xgb_log", "xgb_aft", "nn", "cat"]),
        ("s6_all6", ["xgb", "xgb_log", "xgb_aft", "nn", "cat", "lgb_log"]),
    ]

    ablation_rows = []
    for tag, fams in subsets:
        print(f"\n--- [SUBSET BLEND ABLATION: {tag}] families={fams} ---", flush=True)
        b_rep = blend_opt_families(fams, cfg, oof_prefix="opt_blend_oof", seeds=[2026])
        c_rep = run_phase4_calibration(cfg, oof_prefix="opt_blend_oof", tag_suffix=f"_{tag}", report_only=True)
        v9_m = c_rep["oot_experiments"][f"V9_lagrange_cal_{tag}"]
        ablation_rows.append({
            "tag": tag,
            "families": fams,
            "raw_val_main": b_rep["val_main_oot"],
            "weights": b_rep["weights_fit_on_val_clean"],
            "cal_val_clean_fit": v9_m["val_clean_fit"],
            "cal_val_main_oot": v9_m["val_main_oot"],
            "promise_pb97": v9_m["promise_pinball97"],
        })

    # 基于 s6_all6 权重执行剪枝子集（剔除 pred_q90 与 pred_q97 权重之和 < 0.02 且未显著帮到 OOT 的家族）
    all6_row = ablation_rows[-1]
    w_q90 = all6_row["weights"].get("pred_q90", {})
    w_q97 = all6_row["weights"].get("pred_q97", {})
    pruned_fams = [
        f for f in ["xgb", "xgb_log", "xgb_aft", "nn", "cat", "lgb_log"]
        if (w_q90.get(f, 0.0) + w_q97.get(f, 0.0)) >= 0.02 or f in ("xgb", "xgb_log")
    ]
    if pruned_fams != all6_row["families"]:
        tag = "s7_pruned"
        print(f"\n--- [SUBSET BLEND ABLATION: {tag}] families={pruned_fams} ---", flush=True)
        b_rep = blend_opt_families(pruned_fams, cfg, oof_prefix="opt_blend_oof", seeds=[2026])
        c_rep = run_phase4_calibration(cfg, oof_prefix="opt_blend_oof", tag_suffix=f"_{tag}", report_only=True)
        v9_m = c_rep["oot_experiments"][f"V9_lagrange_cal_{tag}"]
        ablation_rows.append({
            "tag": tag,
            "families": pruned_fams,
            "raw_val_main": b_rep["val_main_oot"],
            "weights": b_rep["weights_fit_on_val_clean"],
            "cal_val_clean_fit": v9_m["val_clean_fit"],
            "cal_val_main_oot": v9_m["val_main_oot"],
            "promise_pb97": v9_m["promise_pinball97"],
        })

    # 选出 val_main OOT Calibrated A 最优子集并重新落盘为正式 opt_blend_oof_{val_clean,val_main}.parquet
    best_row = min(
        ablation_rows,
        key=lambda r: (r["cal_val_main_oot"]["A"], r["promise_pb97"]["val_main"], r["raw_val_main"]["sum_pb90_97"]),
    )
    print(f"\n[REGENERATING WINNER OOF] {best_row['tag']} families={best_row['families']}", flush=True)
    blend_opt_families(best_row["families"], cfg, oof_prefix="opt_blend_oof", seeds=[2026])

    summary = {
        "live_state_mode": ls_mode,
        "winner_subset": best_row["tag"],
        "winner_families": best_row["families"],
        "winner_cal_val_main_oot": best_row["cal_val_main_oot"],
        "ablation_rows": ablation_rows,
    }
    (art_multi / "v3_s2b_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (base_art / "v3_s2b_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 96)
    print(f"[STAGE V3-2b MULTI-FAMILY SUMMARY] live_state={ls_mode} | Winner={best_row['tag']} {best_row['families']}")
    for r in ablation_rows:
        oot = r["cal_val_main_oot"]
        raw = r["raw_val_main"]
        print(
            f"  {r['tag']:16s} | A={oot['A']:.4f} (ME={oot['ME']:.4f}, pen_on={oot['pen_ontime']:.4f}, "
            f"pen_sev={oot['pen_severe']:.4f}, prom_pb97={r['promise_pb97']['val_main']:.5f}) | "
            f"raw pb90={raw['pb90']:.5f}, pb97={raw['pb97']:.5f}, TE980={raw['te980_q98']:.2f}h"
        )
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
