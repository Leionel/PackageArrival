"""Stage V5-4 verified promotion script (dry-run by default; requires --promote to mutate root).

Verifies:
  1. Stage V5-4 8+1 Hard Audit passed (`artifacts/v5_prod/submission_audit.json`)
  2. Standalone Raw CSV 3-way SHA256 + row/ID/bound check against raw `test_202609.csv`
  3. Only when `--promote` is passed:
       - Backs up current `submissions/pred_f4.csv` -> `submissions/pred_f4_v4_backup.csv`
       - Copies verified `submissions/v5_prod/pred_f4.csv` -> `submissions/pred_f4.csv`
       - Updates `configs/default.yaml` & `configs/extension.yaml` with V5 winner recipe
       - Appends promotion record to `artifacts/experiments_log.csv`
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v5_s0_ablation import _append_log_rows_dedup  # noqa: E402
from scripts.run_v5_s4_prod import resolve_v5_winner_recipe  # noqa: E402
from scripts.verify_raw_csv_v4_prod import verify_raw_csv_submission  # noqa: E402
from src.sync_checkpoint import compute_sha256, load_config, probe_hardware, resolve_runtime_paths  # noqa: E402


def _apply_v5_recipe_to_config(
    cfg_dict: dict[str, Any],
    winner_rec: dict[str, Any],
    prod_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Update opt_v2 / v5_s0 / v5_prod keys cleanly without dropping existing paths or splits."""
    out = dict(cfg_dict)
    opt = dict(out.get("opt_v2", {}))
    prod_opt = prod_cfg.get("opt_v2", {})
    opt["families"] = list(winner_rec["selected_families"])
    opt["seeds"] = [2026, 2027] if winner_rec["seed_mode"] == "two_seed" else [2026]
    for k in (
        "min_obs_prob",
        "use_ipcw",
        "blend_strategy",
        "causal_snapshot_every",
        "drop_anomalous_dates",
        "time_decay_half_life_days",
        "train_outlier_cap_hours",
        "min_history_burnin_days",
        "use_v3_quantile_grid",
        "live_state_mode",
        "spatial_feature_version",
        "spatial_cache_subdir",
        "drop_high_card_raw_int_for_trees",
        "use_v5_stage_aux",
        "temporal_early_stop",
        "xgb_aft_km_cal",
        "cat_stratified_floor",
    ):
        if k in prod_opt:
            opt[k] = prod_opt[k]
    out["opt_v2"] = opt

    v5_s0 = dict(prod_cfg.get("v5_s0", {}))
    v5_s0_mw = dict(v5_s0.get("multi_window", {}))
    v5_s0_mw["enabled"] = bool(winner_rec["use_multi_window"])
    v5_s0["multi_window"] = v5_s0_mw
    v5_s0_dec = dict(v5_s0.get("decision", {}))
    for fk, fv in winner_rec.get("v5_0b_winner_flags", {}).items():
        v5_s0_dec[fk] = bool(fv)
    v5_s0["decision"] = v5_s0_dec
    v5_s0_rr = dict(v5_s0.get("risk_reshape", {}))
    nr = int(winner_rec.get("best_risk_n_rounds", 2))
    v5_s0_rr["enabled"] = nr > 0
    v5_s0_rr["n_rounds"] = max(1, nr) if nr > 0 else 0
    v5_s0["risk_reshape"] = v5_s0_rr
    out["v5_s0"] = v5_s0
    if "v5_prod" in prod_cfg:
        out["v5_prod"] = dict(prod_cfg["v5_prod"])
    return out


def promote_v5_submission(
    *,
    root_dir: Path = ROOT,
    prod_cfg_path: Path | None = None,
    cand_csv: Path | None = None,
    audit_json: Path | None = None,
    applied_cal_json: Path | None = None,
    raw_test_csv: Path | None = None,
    target_root_csv: Path | None = None,
    backup_v4_csv: Path | None = None,
    default_yaml: Path | None = None,
    extension_yaml: Path | None = None,
    experiments_log_csv: Path | None = None,
    promote: bool = False,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    cfg_path = prod_cfg_path or (root_dir / "configs" / "exp_v5_prod.yaml")
    prod_cfg = load_config(cfg_path)
    paths = resolve_runtime_paths(prod_cfg, root_dir)

    sub_cand = cand_csv or (root_dir / "submissions" / "v5_prod" / "pred_f4.csv")
    aud_p = audit_json or (root_dir / "artifacts" / "v5_prod" / "submission_audit.json")
    app_p = applied_cal_json or (root_dir / "artifacts" / "v5_prod" / "calibration_params_prod_applied.json")
    raw_csv = raw_test_csv or paths["test_csv"]
    root_sub = target_root_csv or (root_dir / "submissions" / "pred_f4.csv")
    bak_sub = backup_v4_csv or (root_dir / "submissions" / "pred_f4_v4_backup.csv")
    def_yml = default_yaml or (root_dir / "configs" / "default.yaml")
    ext_yml = extension_yaml or (root_dir / "configs" / "extension.yaml")
    log_csv = experiments_log_csv or (root_dir / "artifacts" / "experiments_log.csv")

    if not aud_p.is_file():
        raise FileNotFoundError(f"Missing V5 audit JSON: {aud_p}")
    audit = json.loads(aud_p.read_text(encoding="utf-8"))
    if not bool(audit.get("all_8plus1_passed")) or not all(audit.get("checks", {}).values()):
        raise RuntimeError(f"Stage V5-4 8+1 Hard Audit NOT passed: {audit.get('checks')}")

    if raw_csv is None or not raw_csv.is_file():
        raise FileNotFoundError(f"Missing raw test CSV for verification: {raw_csv}")

    exp_n = expected_rows if expected_rows is not None else int(prod_cfg["data_contract"]["expected_test_rows"])
    cat_maps_p = paths["artifacts_dir"] / "category_maps.json"
    if not cat_maps_p.is_file():
        cat_maps_p = root_dir / "artifacts" / "category_maps.json"

    verify_rep = verify_raw_csv_submission(
        v4_pred_csv=sub_cand,
        raw_test_csv=raw_csv,
        audit_json=aud_p,
        applied_cal_json=app_p,
        v3_pred_csv=(root_sub if root_sub.is_file() else None),
        category_maps_path=(cat_maps_p if cat_maps_p.is_file() else None),
        out_report_json=aud_p.parent / "raw_csv_verify_report.json",
        expected_rows=exp_n,
        max_pred_hours=float(prod_cfg["data_contract"]["max_pred_hours"]),
    )
    cand_sha = str(verify_rep["sha256_verified_3way"])

    if not promote:
        print(f"[DRY-RUN VERIFY PASS] sha256={cand_sha} | checks=8+1 OK | pass --promote to publish", flush=True)
        return {"promoted": False, "sha256": cand_sha, "verify_report": verify_rep, "gate_status": "DRY_RUN_PASS"}

    root_sub.parent.mkdir(parents=True, exist_ok=True)
    if root_sub.is_file():
        cur_sha = compute_sha256(root_sub)
        if cur_sha != cand_sha and (not bak_sub.is_file()):
            shutil.copy2(root_sub, bak_sub)
            print(f"[BACKUP V4] {root_sub} (sha={cur_sha[:12]}) -> {bak_sub}", flush=True)

    shutil.copy2(sub_cand, root_sub)
    if compute_sha256(root_sub) != cand_sha:
        raise RuntimeError("Promoted submission SHA256 verification failed!")
    print(f"[PROMOTED SUBMISSION] {sub_cand} -> {root_sub} (sha256={cand_sha})", flush=True)

    winner_rec = resolve_v5_winner_recipe(prod_cfg, root_dir)
    for ypath in (def_yml, ext_yml):
        if ypath.is_file():
            loaded = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
            updated = _apply_v5_recipe_to_config(loaded, winner_rec, prod_cfg)
            ypath.write_text(yaml.safe_dump(updated, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(f"[UPDATED CONFIG] {ypath}", flush=True)

    if log_csv.is_file():
        hw = probe_hardware()
        hw_tag = f"{'GPU' if hw['gpu_available'] else 'CPU'}-{hw['cpu_count']}c"
        ts_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        applied = json.loads(app_p.read_text(encoding="utf-8"))
        cal_stats = audit.get("details", {}).get("cal_carrier_stats", {})
        worst_r_g = min((v["r_g"] for v in cal_stats.values()), default=0.0)
        worst_s_g = max((v["s_g"] for v in cal_stats.values()), default=0.0)
        worst_c = min(cal_stats.items(), key=lambda kv: kv[1]["r_g"])[0] if cal_stats else "UNKNOWN"
        _append_log_rows_dedup(
            log_csv,
            [{
                "timestamp_utc": ts_utc,
                "version": "v5_prod_promoted",
                "split": str(applied.get("cal_split", "val_main")),
                "hardware": hw_tag,
                "feature_set": f"v5_prod:{','.join(winner_rec['selected_families'])}",
                "elapsed_sec": 0.0,
                "ME": audit.get("details", {}).get("mean_pred_hours", 0.0),
                "pen_ontime": 0.0,
                "pen_severe": 0.0,
                "B": audit.get("details", {}).get("mean_pred_hours", 0.0),
                "A": audit.get("details", {}).get("mean_pred_hours", 0.0),
                "worst_carrier": worst_c,
                "worst_r_g": worst_r_g,
                "worst_s_g": worst_s_g,
                "decision": "keep",
                "notes": f"sha256={cand_sha};cal_split={applied.get('cal_split')};risk_rounds={winner_rec['best_risk_n_rounds']}",
            }],
        )

    print(f"STAGE_V5_4_PASS sha256={cand_sha}", flush=True)
    return {"promoted": True, "sha256": cand_sha, "verify_report": verify_rep, "gate_status": "STAGE_V5_4_PASS"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Stage V5-4 submission and optionally promote to root")
    ap.add_argument("--config", default="configs/exp_v5_prod.yaml")
    ap.add_argument("--promote", action="store_true", help="Backup V4 submission and promote V5 submission + configs to root")
    ap.add_argument("--run-tests", action="store_true", help="Run leakage & unit tests after verification/promotion")
    args = ap.parse_args()

    res = promote_v5_submission(root_dir=ROOT, prod_cfg_path=ROOT / args.config, promote=bool(args.promote))
    if args.run_tests:
        subprocess.run([sys.executable, "-m", "tests.test_no_leakage", "--config", "configs/default.yaml", "--regression-only"], cwd=str(ROOT), check=True)
        subprocess.run([sys.executable, "-m", "unittest", "tests.test_v5_features", "tests.test_v5_decision", "tests.test_v5_stage3_4", "-v"], cwd=str(ROOT), check=True)
    print(json.dumps({"status": res["gate_status"], "sha256": res["sha256"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
