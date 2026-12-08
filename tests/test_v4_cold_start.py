"""CPU-only unit tests for Stage V4-1 cold-start guard and TV exemption."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import polars as pl

from src.calibrate import apply_calibrator, serialize_promises
from src.cold_start_guard import (
    apply_cold_start_guard,
    compute_carrier_tv_distance,
    fit_cold_start_priors,
)
from src.sync_checkpoint import compute_sha256


def _load_functions(path: Path, names: list[str], namespace: dict[str, Any]) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = set(names)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if len(selected) != len(wanted):
        found = {node.name for node in selected}
        raise RuntimeError(f"Missing functions {wanted - found} in {path}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)


def _make_train_rows(cutoff: datetime) -> pl.DataFrame:
    n_past = 120
    n_future = 40
    rows: list[dict[str, Any]] = []
    # Mature past rows (< cutoff)
    for i in range(n_past):
        ch = 101 if i < 100 else 102  # ch=102 only has 20 past rows
        rows.append({
            "lgs_company_nm_str": "LSP_A" if i < 60 else "LSP_B",
            "shpp_chnl": ch,
            "mode_category": 3,
            "route_cat": 2,
            "start_airport_cd": 5,
            "end_airport_cd": 2,
            "pre_issue_hours": 10.0,
            "y_total_hours": 240.0 + float(i % 25),
            "sign_time": datetime(2026, 9, 10, 12, 0, 0),
        })
    # Future rows (>= cutoff) that must be strictly excluded
    for i in range(n_future):
        rows.append({
            "lgs_company_nm_str": "LSP_A",
            "shpp_chnl": 999,
            "mode_category": 3,
            "route_cat": 2,
            "start_airport_cd": 5,
            "end_airport_cd": 2,
            "pre_issue_hours": 10.0,
            "y_total_hours": 300.0 + float(i),
            "sign_time": datetime(2026, 9, 21, 0, 0, 0) if i == 0 else datetime(2026, 9, 22, 0, 0, 0),
        })
    # Invalid / non-finite / <= pre_issue rows
    rows.append({
        "lgs_company_nm_str": "LSP_A",
        "shpp_chnl": 101,
        "mode_category": 3,
        "route_cat": 2,
        "start_airport_cd": 5,
        "end_airport_cd": 2,
        "pre_issue_hours": 50.0,
        "y_total_hours": 40.0,
        "sign_time": datetime(2026, 9, 10, 0, 0, 0),
    })
    return pl.DataFrame(rows)


class V4ColdStartTest(unittest.TestCase):
    def test_strict_zero_leakage_cutoff(self) -> None:
        cutoff = datetime(2026, 9, 21, 0, 0, 0)
        df_clean = _make_train_rows(cutoff)
        # Tamper with all sign_time >= cutoff rows massively
        df_tampered = df_clean.with_columns(
            pl.when(pl.col("sign_time") >= cutoff)
            .then(pl.lit(1900.0))
            .otherwise(pl.col("y_total_hours"))
            .alias("y_total_hours")
        )
        priors_clean = fit_cold_start_priors(df_clean, cutoff, min_route_samples=10)
        priors_tampered = fit_cold_start_priors(df_tampered, cutoff, min_route_samples=10)
        self.assertEqual(priors_clean, priors_tampered)
        self.assertNotIn("LSP_A|999", priors_clean["cell_chnl"])

        df_target = pl.DataFrame({
            "lgs_company_nm_str": ["LSP_A", "LSP_A", "LSP_A"],
            "shpp_chnl": [999, 102, 101],
            "mode_category": [3, 3, 3],
            "route_cat": [2, 2, 2],
            "start_airport_cd": [5, 5, 5],
            "end_airport_cd": [2, 2, 2],
            "pre_issue_hours": [10.0, 10.0, 10.0],
        })
        base = np.array([180.0, 180.0, 180.0], dtype=np.float64)
        pred_clean, _ = apply_cold_start_guard(df_target, base, priors_clean)
        pred_tampered, _ = apply_cold_start_guard(df_target, base, priors_tampered)
        self.assertEqual(float(np.max(np.abs(pred_clean - pred_tampered))), 0.0)

    def test_tv_exemption_in_censoring_transfer(self) -> None:
        root = Path(__file__).resolve().parents[1]
        ns: dict[str, Any] = {
            "Any": Any,
            "Path": Path,
            "copy": copy,
            "pl": pl,
            "apply_calibrator": apply_calibrator,
            "compute_carrier_tv_distance": compute_carrier_tv_distance,
        }
        _load_functions(
            root / "src/predict_and_check.py",
            ["_resolve_tv_covariates", "_adjust_calibrator_for_censoring_transfer"],
            ns,
        )
        adjust_fn = ns["_adjust_calibrator_for_censoring_transfer"]

        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            (art / "features").mkdir()
            n = 100
            vm_rows = []
            ft_rows = []
            for i in range(n):
                vm_rows.append({
                    "pkg_no": f"P_VM_{i}",
                    "lgs_company_nm": "LSP_HIGH_TV",
                    "lgs_company_nm_str": "LSP_HIGH_TV",
                    "shpp_chnl": 10,
                    "mode_category": 1,
                    "pre_issue_hours": 10.0,
                    "pred_mean": 180.0,
                    "pred_q90": 200.0,
                    "pred_q97": 210.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
                ft_rows.append({
                    "pkg_no": f"P_FT_{i}",
                    "lgs_company_nm": "LSP_HIGH_TV",
                    "lgs_company_nm_str": "LSP_HIGH_TV",
                    "shpp_chnl": 99 if i < 60 else 10,  # TV = 0.60 > 0.20
                    "mode_category": 2 if i < 60 else 1,
                    "pre_issue_hours": 10.0,
                    "pred_mean": 220.0,
                    "pred_q90": 250.0,
                    "pred_q97": 260.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
                vm_rows.append({
                    "pkg_no": f"Q_VM_{i}",
                    "lgs_company_nm": "LSP_LOW_TV",
                    "lgs_company_nm_str": "LSP_LOW_TV",
                    "shpp_chnl": 20,
                    "mode_category": 1,
                    "pre_issue_hours": 10.0,
                    "pred_mean": 180.0,
                    "pred_q90": 200.0,
                    "pred_q97": 210.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
                ft_rows.append({
                    "pkg_no": f"Q_FT_{i}",
                    "lgs_company_nm": "LSP_LOW_TV",
                    "lgs_company_nm_str": "LSP_LOW_TV",
                    "shpp_chnl": 20,  # TV = 0.0 <= 0.20
                    "mode_category": 1,
                    "pre_issue_hours": 10.0,
                    "pred_mean": 220.0,
                    "pred_q90": 250.0,
                    "pred_q97": 260.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
            df_vm = pl.DataFrame(vm_rows)
            df_ft = pl.DataFrame(ft_rows)
            df_vm.write_parquet(art / "features/feat_val_main_target.parquet")
            df_ft.write_parquet(art / "features/feat_full_test_target.parquet")

            calibrator = {
                "method": "v6",
                "severe_hours": 24.0,
                "min_rem_hours": 1.0,
                "max_pred_hours": 2160.0,
                "carriers": {
                    "LSP_HIGH_TV": {"mode": "v6_shift", "delta": 60.0},
                    "LSP_LOW_TV": {"mode": "v6_shift", "delta": 60.0},
                },
                "global_fallback": {"mode": "v6_shift", "delta": 0.0},
            }
            cal_adj, log = adjust_fn(calibrator, df_vm, df_ft, art, tv_exemption_threshold=0.20)
            self.assertTrue(log["LSP_HIGH_TV"]["tv_exempt"])
            self.assertGreater(log["LSP_HIGH_TV"]["max_tv"], 0.20)
            self.assertEqual(log["LSP_HIGH_TV"]["excess"], 0.0)
            self.assertEqual(cal_adj["carriers"]["LSP_HIGH_TV"]["delta"], 60.0)

            self.assertFalse(log["LSP_LOW_TV"]["tv_exempt"])
            self.assertLessEqual(log["LSP_LOW_TV"]["max_tv"], 0.20)
            self.assertGreater(log["LSP_LOW_TV"]["excess"], 0.0)
            self.assertLess(cal_adj["carriers"]["LSP_LOW_TV"]["delta"], 60.0)

            # Verify 0.0 / 0.5 / 1.0 debias_scale exact scaling
            excess_full = log["LSP_LOW_TV"]["excess"]
            cal0, log0 = adjust_fn(calibrator, df_vm, df_ft, art, tv_exemption_threshold=0.20, debias_scale=0.0)
            cal5, log5 = adjust_fn(calibrator, df_vm, df_ft, art, tv_exemption_threshold=0.20, debias_scale=0.5)
            cal1, log1 = adjust_fn(calibrator, df_vm, df_ft, art, tv_exemption_threshold=0.20, debias_scale=1.0)
            self.assertEqual(log0["LSP_LOW_TV"]["applied_deduction"], 0.0)
            self.assertEqual(cal0["carriers"]["LSP_LOW_TV"]["delta"], 60.0)
            self.assertAlmostEqual(log5["LSP_LOW_TV"]["applied_deduction"], 0.5 * excess_full, places=3)
            self.assertAlmostEqual(cal5["carriers"]["LSP_LOW_TV"]["delta"], 60.0 - 0.5 * excess_full, places=3)
            self.assertAlmostEqual(log1["LSP_LOW_TV"]["applied_deduction"], excess_full, places=3)
            self.assertAlmostEqual(cal1["carriers"]["LSP_LOW_TV"]["delta"], 60.0 - excess_full, places=3)

    def test_monotonicity_across_cell_support(self) -> None:
        cutoff = datetime(2026, 9, 21, 0, 0, 0)
        rows = []
        # Market route has 300 rows around p97=280h
        for i in range(300):
            rows.append({
                "lgs_company_nm_str": "LSP_MKT",
                "shpp_chnl": 1,
                "mode_category": 3,
                "route_cat": 2,
                "start_airport_cd": 5,
                "end_airport_cd": 2,
                "pre_issue_hours": 5.0,
                "y_total_hours": 220.0 + 60.0 * (i / 299.0),
                "sign_time": datetime(2026, 9, 10, 0, 0, 0),
            })
        # Target carrier has 0 rows for chnl=0, 19 rows for chnl=51, 200 rows for chnl=226
        for i in range(19):
            rows.append({
                "lgs_company_nm_str": "LSP_TARGET",
                "shpp_chnl": 51,
                "mode_category": 3,
                "route_cat": 2,
                "start_airport_cd": 5,
                "end_airport_cd": 2,
                "pre_issue_hours": 5.0,
                "y_total_hours": 240.0,
                "sign_time": datetime(2026, 9, 10, 0, 0, 0),
            })
        for i in range(200):
            rows.append({
                "lgs_company_nm_str": "LSP_TARGET",
                "shpp_chnl": 226,
                "mode_category": 3,
                "route_cat": 2,
                "start_airport_cd": 5,
                "end_airport_cd": 2,
                "pre_issue_hours": 5.0,
                "y_total_hours": 250.0,
                "sign_time": datetime(2026, 9, 10, 0, 0, 0),
            })
        priors = fit_cold_start_priors(pl.DataFrame(rows), cutoff, min_route_samples=30)
        df_tg = pl.DataFrame({
            "lgs_company_nm_str": ["LSP_TARGET", "LSP_TARGET", "LSP_TARGET"],
            "shpp_chnl": [0, 51, 226],
            "mode_category": [3, 3, 3],
            "route_cat": [2, 2, 2],
            "start_airport_cd": [5, 5, 5],
            "end_airport_cd": [2, 2, 2],
            "pre_issue_hours": [5.0, 5.0, 5.0],
        })
        base = np.array([200.0, 200.0, 200.0], dtype=np.float64)
        guarded, diag = apply_cold_start_guard(df_tg, base, priors, max_pred_hours=2160.0)
        self.assertGreater(guarded[0], guarded[1])
        self.assertGreater(guarded[1], guarded[2])
        self.assertEqual(guarded[2], 200.0)
        self.assertEqual(diag["n_cold_eligible"], 2)
        self.assertEqual(diag["n_triggered_lifted"], 2)

    def test_synthetic_cold_start_recovers_breach_rate(self) -> None:
        rng = np.random.default_rng(2026)
        cutoff = datetime(2026, 9, 21, 0, 0, 0)
        # Market mature route (n=1000) with true durations ~ Normal(240, 25) -> p97 ~ 287h
        y_mkt = np.clip(rng.normal(240.0, 25.0, size=1000), 20.0, 400.0)
        df_tr = pl.DataFrame({
            "lgs_company_nm_str": ["LSP_MKT"] * 1000,
            "shpp_chnl": [1] * 1000,
            "mode_category": [3] * 1000,
            "route_cat": [2] * 1000,
            "start_airport_cd": [3] * 1000,
            "end_airport_cd": [2] * 1000,
            "pre_issue_hours": [5.0] * 1000,
            "y_total_hours": y_mkt,
            "sign_time": [datetime(2026, 9, 12, 0, 0, 0)] * 1000,
        })
        priors = fit_cold_start_priors(df_tr, cutoff, min_route_samples=30)
        n_test = 400
        y_true = np.clip(rng.normal(240.0, 25.0, size=n_test), 20.0, 400.0)
        # Under-predicted cold-start baseline (~215h)
        base_pred = np.full(n_test, 215.0, dtype=np.float64)
        df_tg = pl.DataFrame({
            "lgs_company_nm_str": ["LSP_COLD"] * n_test,
            "shpp_chnl": [51] * n_test,
            "mode_category": [3] * n_test,
            "route_cat": [2] * n_test,
            "start_airport_cd": [3] * n_test,
            "end_airport_cd": [2] * n_test,
            "pre_issue_hours": [5.0] * n_test,
        })
        guarded, _ = apply_cold_start_guard(df_tg, base_pred, priors)
        ontime_before = float(np.mean(y_true <= base_pred))
        severe_before = float(np.mean((y_true - base_pred) > 24.0))
        ontime_after = float(np.mean(y_true <= guarded))
        severe_after = float(np.mean((y_true - guarded) > 24.0))
        self.assertLess(ontime_before, 0.30)
        self.assertGreater(severe_before, 0.40)
        self.assertGreaterEqual(ontime_after, 0.90)
        self.assertLessEqual(severe_after, 0.03)

    def test_calibration_params_prod_applied_contract(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "art"
            sub_dir = Path(tmp) / "subs"
            (art / "features").mkdir(parents=True)
            sub_dir.mkdir(parents=True)

            # Synthetic mature train_core (< 2026-09-21) and target test_core
            tr_rows = []
            for i in range(60):
                tr_rows.append({
                    "pkg_no": f"TR_LOW_{i}",
                    "lgs_company_nm_str": "LSP_LOW_TV",
                    "shpp_chnl": 20,
                    "mode_category": 1,
                    "route_cat": 2,
                    "start_airport_cd": 3,
                    "end_airport_cd": 2,
                    "pre_issue_hours": 10.0,
                    "y_total_hours": 320.0 + float(i % 20),
                    "sign_time": datetime(2026, 9, 10, 0, 0, 0),
                })
            for i in range(60):
                tr_rows.append({
                    "pkg_no": f"TR_HIGH_{i}",
                    "lgs_company_nm_str": "LSP_HIGH_TV",
                    "shpp_chnl": 10,
                    "mode_category": 1,
                    "route_cat": 2,
                    "start_airport_cd": 3,
                    "end_airport_cd": 2,
                    "pre_issue_hours": 10.0,
                    "y_total_hours": 320.0 + float(i % 20),
                    "sign_time": datetime(2026, 9, 10, 0, 0, 0),
                })
            pl.DataFrame(tr_rows).write_parquet(art / "train_core.parquet")

            te_rows = []
            vm_rows = []
            ft_rows = []
            for i in range(40):
                te_rows.append({
                    "pkg_no": f"TE_LOW_{i}",
                    "lgs_company_nm_str": "LSP_LOW_TV",
                    "shpp_chnl": 20,
                    "mode_category": 1,
                    "route_cat": 2,
                    "start_airport_cd": 3,
                    "end_airport_cd": 2,
                    "pre_issue_hours": 10.0,
                })
                te_rows.append({
                    "pkg_no": f"TE_HIGH_{i}",
                    "lgs_company_nm_str": "LSP_HIGH_TV",
                    "shpp_chnl": 99 if i < 30 else 10,
                    "mode_category": 2 if i < 30 else 1,
                    "route_cat": 2,
                    "start_airport_cd": 3,
                    "end_airport_cd": 2,
                    "pre_issue_hours": 10.0,
                })
                vm_rows.append({
                    "pkg_no": f"VM_LOW_{i}",
                    "lgs_company_nm": "LSP_LOW_TV",
                    "lgs_company_nm_str": "LSP_LOW_TV",
                    "shpp_chnl": 20,
                    "mode_category": 1,
                    "pre_issue_hours": 10.0,
                    "y_total_hours": 240.0,
                    "pred_mean": 180.0,
                    "pred_q90": 200.0,
                    "pred_q97": 210.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
                vm_rows.append({
                    "pkg_no": f"VM_HIGH_{i}",
                    "lgs_company_nm": "LSP_HIGH_TV",
                    "lgs_company_nm_str": "LSP_HIGH_TV",
                    "shpp_chnl": 10,
                    "mode_category": 1,
                    "pre_issue_hours": 10.0,
                    "y_total_hours": 240.0,
                    "pred_mean": 180.0,
                    "pred_q90": 200.0,
                    "pred_q97": 210.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
                ft_rows.append({
                    "pkg_no": f"TE_LOW_{i}",
                    "lgs_company_nm_str": "LSP_LOW_TV",
                    "shpp_chnl": 20,
                    "mode_category": 1,
                    "pre_issue_hours": 10.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
                ft_rows.append({
                    "pkg_no": f"TE_HIGH_{i}",
                    "lgs_company_nm_str": "LSP_HIGH_TV",
                    "shpp_chnl": 99 if i < 30 else 10,
                    "mode_category": 2 if i < 30 else 1,
                    "pre_issue_hours": 10.0,
                    "fc_lgs_y_rem_hours_14d_p97": 190.0,
                })
            df_te = pl.DataFrame(te_rows)
            df_te.write_parquet(art / "test_core.parquet")
            df_vm = pl.DataFrame(vm_rows)
            df_vm.write_parquet(art / "features/feat_val_main_target.parquet")
            pl.DataFrame(ft_rows).write_parquet(art / "features/feat_full_test_target.parquet")

            cal_orig = {
                "method": "v6",
                "severe_hours": 24.0,
                "min_rem_hours": 1.0,
                "max_pred_hours": 2160.0,
                "carriers": {
                    "LSP_LOW_TV": {"mode": "v6_shift", "delta": 60.0},
                    "LSP_HIGH_TV": {"mode": "v6_shift", "delta": 60.0},
                },
                "global_fallback": {"mode": "v6_shift", "delta": 0.0},
            }
            df_blend = pl.DataFrame({
                "pkg_no": df_te["pkg_no"].to_list(),
                "lgs_company_nm": df_te["lgs_company_nm_str"].to_list(),
                "pre_issue_hours": df_te["pre_issue_hours"].to_numpy(),
                "pred_mean": np.full(df_te.height, 220.0),
                "pred_q90": np.full(df_te.height, 250.0),
                "pred_q97": np.full(df_te.height, 260.0),
            })
            cfg = {
                "data_contract": {"max_pred_hours": 2160.0},
                "splits": {"full_train_cutoff": "2026-09-21 00:00:00"},
                "calibration": {
                    "min_rem_hours": 1.0,
                    "enable_censoring_transfer_debias": True,
                    "tv_exemption_threshold": 0.20,
                    "censoring_debias_scale": 0.5,
                },
                "cold_start_guard": {
                    "enabled": True,
                    "n_cold_threshold": 200,
                    "eb_m0": 50.0,
                    "prior_quantile": "p97",
                    "margin_base": 24.0,
                    "margin_min": 4.0,
                    "margin_max": 24.0,
                    "min_route_samples": 10,
                },
            }
            spec = {
                "mode": "unit_test",
                "active_families": ["xgb"],
                "cal_file": "calibration_params_prod.json",
                "training_seeds": [2026],
                "training_recipe": {"r": 1},
                "oof_path": art / "opt_blend_oof_val_main.parquet",
                "calibrator": cal_orig,
            }
            bundle = {
                "pkg_tg": df_te["pkg_no"].to_numpy(),
                "lgs_tg": df_te["lgs_company_nm_str"].to_numpy(),
                "pre_tg": df_te["pre_issue_hours"].to_numpy(),
                "X_tr_num": np.zeros((1, 1), dtype=np.float32),
                "X_tr_cat": np.zeros((1, 1), dtype=np.int32),
                "y_tr_rem": np.zeros(1, dtype=np.float32),
                "w_tr": np.ones(1, dtype=np.float32),
                "X_tg_num": np.zeros((df_te.height, 1), dtype=np.float32),
                "X_tg_cat": np.zeros((df_te.height, 1), dtype=np.int32),
            }

            def fake_audit(pending_csv: Path, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
                vals = pd.read_csv(pending_csv)["pred_hours"].to_numpy()
                return {
                    "all_7_checks_passed": True,
                    "file_size_mb": round(pending_csv.stat().st_size / 1e6, 4),
                    "pred_summary": {
                        "n_rows": len(vals),
                        "mean": float(np.mean(vals)),
                        "p50": float(np.median(vals)),
                        "p90": float(np.quantile(vals, 0.90)),
                        "max": float(np.max(vals)),
                    },
                }

            ns: dict[str, Any] = {
                "Any": Any,
                "Path": Path,
                "argparse": argparse,
                "copy": copy,
                "json": json,
                "tempfile": tempfile,
                "time": time,
                "datetime": datetime,
                "timezone": timezone,
                "np": np,
                "pd": pd,
                "pl": pl,
                "CAUSAL_PROFILE_VERSION": "causal_test",
                "QUANTILE_COL_NAMES_V3": ("pred_q90", "pred_q97"),
                "load_config": lambda _p: cfg,
                "resolve_runtime_paths": lambda _c: {"artifacts_dir": art, "submissions_dir": sub_dir},
                "probe_hardware": lambda: {"cpu_count": 4, "gpu_available": False, "gpu_name": None},
                "_load_winner_spec": lambda _a, _c=None: spec,
                "resolve_model_seeds": lambda _c, _s: [2026],
                "resolve_recipe_from_cfg_or_overrides": lambda _c: {"r": 1},
                "model_feature_recipe": lambda _c, _r: {"r": 1},
                "model_data_signature": lambda *_a: "sig_test",
                "load_opt_split_data": lambda *_a, **_k: bundle,
                "_train_predict_full_family": lambda *_a, **_k: {
                    "pred_mean": np.full(df_te.height, 220.0),
                    "pred_q90": np.full(df_te.height, 250.0),
                    "pred_q97": np.full(df_te.height, 260.0),
                },
                "_blend_full_test": lambda *_a, **_k: df_blend,
                "_read_eval_oof": lambda *_a, **_k: df_vm,
                "apply_calibrator": apply_calibrator,
                "compute_carrier_tv_distance": compute_carrier_tv_distance,
                "fit_cold_start_priors": fit_cold_start_priors,
                "apply_cold_start_guard": apply_cold_start_guard,
                "serialize_promises": serialize_promises,
                "audit_submission": fake_audit,
                "compute_sha256": compute_sha256,
                "push_checkpoints": lambda _c: None,
            }
            _load_functions(
                root / "src/predict_and_check.py",
                ["_resolve_tv_covariates", "_adjust_calibrator_for_censoring_transfer", "main"],
                ns,
            )
            with mock.patch.object(sys, "argv", ["predict_and_check.py", "--config", "unused.yaml"]):
                ns["main"]()

            applied_path = art / "calibration_params_prod_applied.json"
            self.assertTrue(applied_path.is_file())
            applied = json.loads(applied_path.read_text(encoding="utf-8"))
            self.assertEqual(applied["source_calibration_params"], cal_orig)
            adj = applied["censoring_transfer_adjustments"]
            self.assertTrue(adj["LSP_HIGH_TV"]["tv_exempt"])
            self.assertEqual(adj["LSP_HIGH_TV"]["applied_deduction"], 0.0)
            self.assertEqual(applied["applied_calibrator"]["carriers"]["LSP_HIGH_TV"]["delta"], 60.0)
            self.assertFalse(adj["LSP_LOW_TV"]["tv_exempt"])
            self.assertEqual(adj["LSP_LOW_TV"]["debias_scale"], 0.5)
            self.assertGreater(adj["LSP_LOW_TV"]["applied_deduction"], 0.0)
            self.assertAlmostEqual(
                applied["applied_calibrator"]["carriers"]["LSP_LOW_TV"]["delta"],
                60.0 - adj["LSP_LOW_TV"]["applied_deduction"],
                places=3,
            )
            self.assertGreater(applied["cold_start_guard"]["n_cold_eligible"], 0)
            self.assertGreater(applied["cold_start_guard"]["n_triggered_lifted"], 0)
            self.assertEqual(applied["submission_sha256"], compute_sha256(sub_dir / "pred_f4.csv"))


if __name__ == "__main__":
    unittest.main()
