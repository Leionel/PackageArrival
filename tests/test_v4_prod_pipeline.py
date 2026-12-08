"""Pure-CPU end-to-end smoke test for Stage V4-4 production pipeline & raw CSV verifier."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v4_prod_remote import (
    _load_cached_full_test_variants,
    _resolve_seed_list,
    _run_prepare_aft_phase,
    _run_prepare_features_phase,
    _run_prepare_spatial_phase,
    prepare_v4_prod_workspace,
    run_v4_prod_inference_pipeline,
)
from scripts.verify_raw_csv_v4_prod import verify_raw_csv_submission
from src.features import _asof_join, build_features_for_split
from src.spatial_oof import get_spatial_oof_cache_paths
from src.sync_checkpoint import compute_sha256, load_config
from src.train_opt_suite import (
    CLEAN_BASE_NUM_COLS,
    _df_slice_to_xgb_tree,
    _make_cat_dataframe,
    _make_tree_dataframe,
    _polars_to_matrices_inplace,
    _resolve_aft_cache_path,
    _standardize_clip_chunked,
    resolve_recipe_from_cfg_or_overrides,
    train_seeded_heads,
)
from src.v4_tail_dist import QUANTILE_COLS, QUANTILE_TAUS

FAMILIES: tuple[str, ...] = ("xgb", "xgb_log", "xgb_aft", "nn", "cat")
Q_PROBS: tuple[tuple[str, float], ...] = tuple(zip(QUANTILE_COLS, [float(t) for t in QUANTILE_TAUS]))


def _make_synth_family_preds(
    rng: np.random.Generator,
    pkg_no: np.ndarray,
    lgs: np.ndarray,
    pre: np.ndarray,
    y_true: np.ndarray | None,
    base_mu: np.ndarray,
    base_sd: np.ndarray,
    include_y: bool,
    cold_mask: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    from scipy.stats import norm

    out: dict[str, dict[str, np.ndarray]] = {}
    for fam in FAMILIES:
        fam_bias = {"xgb": 1.0, "xgb_log": 0.99, "xgb_aft": 1.03, "nn": 1.01, "cat": 0.98}[fam]
        noise = rng.normal(0.0, 2.0, size=len(pkg_no))
        mu = np.maximum(base_mu * fam_bias + noise, pre + 2.0)
        if cold_mask is not None and np.any(cold_mask):
            # Force cold-start cells slightly underestimated before guard so guard visibly lifts them
            mu[cold_mask] = np.maximum(pre[cold_mask] + 5.0, mu[cold_mask] * 0.65)
        rec: dict[str, np.ndarray] = {"pred_mean": mu}
        prev = np.maximum(pre + 1.0, mu * 0.6)
        for q_name, p in Q_PROBS:
            z = float(norm.ppf(p))
            val = np.maximum(mu + z * base_sd, prev + 0.1)
            if cold_mask is not None and np.any(cold_mask):
                val[cold_mask] = np.maximum(pre[cold_mask] + 6.0, val[cold_mask] * 0.72)
            prev = val
            rec[q_name] = val
        out[fam] = rec
    return out


class V4ProdPipelineTest(unittest.TestCase):
    def test_e2e_v4_prod_pipeline_and_raw_csv_verifier(self) -> None:
        cfg = load_config(ROOT / "configs/exp_v4_prod.yaml")
        cfg["v4_prod"]["min_bucket_carrier_samples"] = 80
        cfg["v4_prod"]["blend_min_carrier_samples"] = 50
        cfg["calibration"]["min_carrier_samples_for_envelope"] = 50
        cfg["calibration"]["max_oot_a"] = 200.0

        rng = np.random.default_rng(2026)
        carriers = ("LSP_0001", "LSP_0004", "LSP_0006", "LSP_0007", "LSP_0008")
        probs = (0.16, 0.14, 0.30, 0.25, 0.15)
        base_carrier_mu = {"LSP_0001": 240.0, "LSP_0004": 260.0, "LSP_0006": 150.0, "LSP_0007": 180.0, "LSP_0008": 195.0}
        base_carrier_sd = {"LSP_0001": 28.0, "LSP_0004": 42.0, "LSP_0006": 22.0, "LSP_0007": 30.0, "LSP_0008": 25.0}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_art = tmp_path / "v4_base"
            oof_dir = tmp_path / "v4_oof"
            prod_art = tmp_path / "v4_prod"
            prod_sub = tmp_path / "sub_v4_prod"
            base_art.mkdir(parents=True)
            oof_dir.mkdir(parents=True)

            # Build category maps matching real CH_0228->226, CH_0053->51, <UNK>->0
            cat_maps = {
                "cat_cols": ["shpp_chnl", "mode_category", "route_cat", "start_airport_cd", "end_airport_cd"],
                "maps": {
                    "shpp_chnl": {"<UNK>": 0, "CH_0053": 51, "CH_0228": 226},
                    "mode_category": {"<UNK>": 0, "MC_0001": 1, "MC_0003": 3},
                    "route_cat": {"<UNK>": 0, "RC_0001": 1},
                    "start_airport_cd": {"<UNK>": 0, "SA_0001": 1},
                    "end_airport_cd": {"<UNK>": 0, "EA_0001": 1},
                },
            }
            (base_art / "category_maps.json").write_text(json.dumps(cat_maps), encoding="utf-8")

            def _gen_split(n: int, prefix: str, start_dt: datetime, is_test: bool) -> dict[str, Any]:
                lgs = rng.choice(carriers, size=n, p=probs)
                pre = rng.uniform(1.0, 12.0, size=n)
                mu_true = np.array([base_carrier_mu[g] for g in lgs], dtype=np.float64) + pre
                sd_true = np.array([base_carrier_sd[g] for g in lgs], dtype=np.float64)
                y = np.maximum(mu_true + rng.normal(0.0, sd_true), pre + 2.0)

                # Channel assignment: LSP_0001 has only CH_0228 (226) in train/val; test adds CH_0053 (51) & CH_0051 (0)
                ch_id = np.full(n, 226, dtype=np.int64)
                ch_str = np.full(n, "CH_0228", dtype=object)
                if is_test:
                    m1 = np.where(lgs == "LSP_0001")[0]
                    for j, idx in enumerate(m1):
                        if j % 3 == 1:
                            ch_id[idx] = 51
                            ch_str[idx] = "CH_0053"
                        elif j % 3 == 2:
                            ch_id[idx] = 0
                            ch_str[idx] = "CH_0051"

                pay_dt = [start_dt + timedelta(hours=int(i % 180)) for i in range(n)]
                issue_dt = [pay_dt[i] + timedelta(hours=float(pre[i])) for i in range(n)]
                sign_dt = [pay_dt[i] + timedelta(hours=float(y[i])) for i in range(n)]
                pkg_no = np.array([f"{prefix}_{i:06d}" for i in range(n)], dtype=object)
                return {
                    "pkg_no": pkg_no,
                    "lgs": lgs,
                    "pre": pre,
                    "y": y,
                    "mu_true": mu_true,
                    "sd_true": sd_true,
                    "ch_id": ch_id,
                    "ch_str": ch_str,
                    "pay_dt": pay_dt,
                    "issue_dt": issue_dt,
                    "sign_dt": sign_dt,
                }

            n_sp = 1000
            vc = _gen_split(n_sp, "VC", datetime(2026, 9, 3, 0, 0, 0), is_test=False)
            vm = _gen_split(n_sp, "VM", datetime(2026, 9, 12, 0, 0, 0), is_test=False)
            ft = _gen_split(n_sp, "FT", datetime(2026, 9, 21, 0, 0, 0), is_test=True)

            # Build train_core with mature < 2026-09-21 rows + post-cutoff >= 2026-09-21 poison rows (must be ignored!)
            n_poison = 200
            poison_sign = [datetime(2026, 9, 21, 5, 0, 0) + timedelta(hours=i) for i in range(n_poison)]
            train_core_df = pl.DataFrame({
                "pkg_no": list(vc["pkg_no"]) + list(vm["pkg_no"]) + [f"POISON_{i:04d}" for i in range(n_poison)],
                "lgs_company_nm_str": list(vc["lgs"]) + list(vm["lgs"]) + ["LSP_0001"] * n_poison,
                "shpp_chnl": list(vc["ch_id"]) + list(vm["ch_id"]) + [51] * n_poison,
                "mode_category": [3] * (2 * n_sp + n_poison),
                "route_cat": [1] * (2 * n_sp + n_poison),
                "start_airport_cd": [1] * (2 * n_sp + n_poison),
                "end_airport_cd": [1] * (2 * n_sp + n_poison),
                "pre_issue_hours": list(vc["pre"]) + list(vm["pre"]) + [2.0] * n_poison,
                "y_total_hours": list(vc["y"]) + list(vm["y"]) + [1800.0] * n_poison,
                "pay_time": list(vc["pay_dt"]) + list(vm["pay_dt"]) + poison_sign,
                "sign_time": list(vc["sign_dt"]) + list(vm["sign_dt"]) + poison_sign,
            })
            train_core_df.write_parquet(base_art / "train_core.parquet")

            test_core_df = pl.DataFrame({
                "pkg_no": ft["pkg_no"],
                "lgs_company_nm_str": ft["lgs"],
                "shpp_chnl": ft["ch_id"],
                "mode_category": np.full(n_sp, 3, dtype=np.int64),
                "route_cat": np.full(n_sp, 1, dtype=np.int64),
                "start_airport_cd": np.full(n_sp, 1, dtype=np.int64),
                "end_airport_cd": np.full(n_sp, 1, dtype=np.int64),
                "pre_issue_hours": ft["pre"],
            })
            test_core_df.write_parquet(base_art / "test_core.parquet")

            feat_dir = base_art / "features"
            feat_dir.mkdir(parents=True, exist_ok=True)
            for fname_sp, sp_dict in (("val_main", vm), ("full_test", ft)):
                pl.DataFrame({
                    "pkg_no": sp_dict["pkg_no"],
                    "lgs_company_nm_str": sp_dict["lgs"],
                    "pre_issue_hours": sp_dict["pre"],
                    "fc_lgs_y_rem_hours_14d_p97": np.array([base_carrier_mu[g] + 50.0 for g in sp_dict["lgs"]], dtype=np.float64),
                }).write_parquet(feat_dir / f"feat_{fname_sp}_target.parquet")

            # Raw test CSV + truth CSVs
            raw_test_csv = tmp_path / "test_202609.csv"
            pd.DataFrame({
                "pkg_no": ft["pkg_no"],
                "lgs_company_nm": ft["lgs"],
                "shpp_chnl": ft["ch_str"],
                "pay_time": [d.strftime("%Y-%m-%d %H:%M:%S") for d in ft["pay_dt"]],
                "issue_time": [d.strftime("%Y-%m-%d %H:%M:%S") for d in ft["issue_dt"]],
            }).to_csv(raw_test_csv, index=False, lineterminator="\n")

            for sp_name, sp in (("val_clean", vc), ("val_main", vm)):
                pd.DataFrame({
                    "pkg_no": sp["pkg_no"],
                    "lgs_company_nm": sp["lgs"],
                    "y_total_hours": sp["y"],
                }).to_csv(oof_dir / f"{sp_name}_truth.csv", index=False, lineterminator="\n")

            # Write OOF parquets for seed2026 and two_seed
            for sp_name, sp in (("val_clean", vc), ("val_main", vm)):
                preds_26 = _make_synth_family_preds(rng, sp["pkg_no"], sp["lgs"], sp["pre"], sp["y"], sp["mu_true"], sp["sd_true"], True)
                preds_27 = _make_synth_family_preds(rng, sp["pkg_no"], sp["lgs"], sp["pre"], sp["y"], sp["mu_true"] + 3.0, sp["sd_true"], True)
                for fam in FAMILIES:
                    for sfx, pdict in (("_seed2026", preds_26[fam]), ("", {k: 0.5 * (preds_26[fam][k] + preds_27[fam][k]) for k in preds_26[fam]})):
                        df_oof = pl.DataFrame({
                            "pkg_no": sp["pkg_no"],
                            "lgs_company_nm": sp["lgs"],
                            "pre_issue_hours": sp["pre"],
                            "y_total_hours": sp["y"],
                            **pdict,
                        })
                        df_oof.write_parquet(oof_dir / f"opt_{fam}_oof_{sp_name}{sfx}.parquet")

            cold_ft_mask = (ft["lgs"] == "LSP_0001") & (np.isin(ft["ch_id"], [51, 0]))
            ft_26 = _make_synth_family_preds(rng, ft["pkg_no"], ft["lgs"], ft["pre"], None, ft["mu_true"], ft["sd_true"], False, cold_mask=cold_ft_mask)
            ft_27 = _make_synth_family_preds(rng, ft["pkg_no"], ft["lgs"], ft["pre"], None, ft["mu_true"] + 2.0, ft["sd_true"], False, cold_mask=cold_ft_mask)
            ft_two = {f: {k: 0.5 * (ft_26[f][k] + ft_27[f][k]) for k in ft_26[f]} for f in FAMILIES}
            ft_variants = {"seed2026": ft_26, "two_seed": ft_two}

            # Step A: non-destructive mapping
            mapped = prepare_v4_prod_workspace(cfg, base_art, oof_dir, prod_art, prod_sub)
            self.assertTrue((prod_art / "train_core.parquet").exists())
            self.assertTrue((prod_art / "val_main_truth.csv").exists())
            self.assertIn("oof_reuse_linked", mapped)

            cfg_run = json.loads(json.dumps(cfg))
            cfg_run["data_contract"]["expected_test_rows"] = n_sp

            # Step C + D
            out = run_v4_prod_inference_pipeline(
                cfg=cfg_run,
                prod_art_dir=prod_art,
                prod_sub_dir=prod_sub,
                scorer_path=ROOT / "tools/score.py",
                oof_dir=oof_dir,
                ft_preds_by_variant=ft_variants,
                seed_mode="auto",
                raw_test_csv_path=raw_test_csv,
                run_privacy_check=False,
                smoke=False,
            )

            self.assertTrue(out["audit"]["all_7_checks_passed"])
            sub_csv = Path(out["submission_path"])
            audit_json = Path(out["audit_path"])
            applied_json = Path(out["applied_calibrator_path"])
            self.assertTrue(sub_csv.is_file())
            self.assertTrue(Path(out["submission_gz_path"]).is_file())
            self.assertTrue(Path(out["summaries_tar_path"]).is_file())
            self.assertTrue(Path(out["comparison_path"]).is_file())

            applied = json.loads(applied_json.read_text(encoding="utf-8"))
            self.assertEqual(applied["val_main_same_window"]["ontime_violations"], 0)
            self.assertEqual(applied["val_main_same_window"]["severe_violations"], 0)
            self.assertGreater(applied["cold_start_guard"]["n_triggered_lifted"], 0)
            # Zero leakage: cold-start guard must NOT lift to poison 1800h values!
            sub_df = pl.read_csv(sub_csv)
            self.assertLess(float(sub_df["pred_hours"].max()), 600.0)
            # debias_scale == 0.0 => applied_deduction == 0.0 for all carriers
            for g, info in applied["censoring_transfer_adjustments"].items():
                self.assertEqual(float(info["debias_scale"]), 0.0)
                self.assertEqual(float(info["applied_deduction"]), 0.0)

            # Create synthetic V3 pred for comparison
            v3_csv = tmp_path / "v3_pred.csv"
            pd.DataFrame({"pkg_no": ft["pkg_no"], "pred_hours": ft["mu_true"] + 25.0}).to_csv(
                v3_csv, index=False, lineterminator="\n"
            )

            report = verify_raw_csv_submission(
                v4_pred_csv=sub_csv,
                raw_test_csv=raw_test_csv,
                audit_json=audit_json,
                applied_cal_json=applied_json,
                v3_pred_csv=v3_csv,
                category_maps_path=base_art / "category_maps.json",
                out_report_json=prod_art / "raw_csv_verify_report.json",
                expected_rows=n_sp,
                max_pred_hours=2160.0,
            )
            self.assertEqual(report["sha256_verified_3way"], compute_sha256(sub_csv))
            self.assertIn("LSP_0001_chnl_51", report["comparison"])
            self.assertIn("LSP_0001_chnl_0", report["comparison"])
            self.assertIn("LSP_0001_chnl_226", report["comparison"])

            # Negative check: tampered audit sha256 must raise AssertionError
            bad_audit = tmp_path / "bad_audit.json"
            bad_obj = json.loads(audit_json.read_text(encoding="utf-8"))
            bad_obj["sha256"] = "0" * 64
            bad_audit.write_text(json.dumps(bad_obj), encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify_raw_csv_submission(
                    v4_pred_csv=sub_csv,
                    raw_test_csv=raw_test_csv,
                    audit_json=bad_audit,
                    applied_cal_json=applied_json,
                    expected_rows=n_sp,
                )

    def test_low_mem_dataframe_builders_and_seed_guard(self) -> None:
        rng = np.random.default_rng(2026)
        n = 120
        num_cols = ["f0", "f1", "f2"]
        cat_cols = ["lgs_company_nm", "high_card_col"]
        low_card_cats = ["lgs_company_nm"]
        cat_card = {"lgs_company_nm": 5, "high_card_col": 300}

        X_num = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
        X_cat = np.column_stack([
            rng.integers(-1, 7, size=n, dtype=np.int32),
            rng.integers(0, 300, size=n, dtype=np.int32),
        ])

        # Verify _df_slice_to_xgb_tree matches clamped _make_tree_dataframe column-for-column
        X_cat_clamped = X_cat.copy()
        for j, c in enumerate(cat_cols):
            bad = (X_cat_clamped[:, j] < 0) | (X_cat_clamped[:, j] >= cat_card[c])
            X_cat_clamped[bad, j] = 0
        df_ref = _make_tree_dataframe(
            X_num, X_cat_clamped, num_cols, cat_cols, low_card_cats, cat_card,
            as_pandas_cat=True, copy=True,
        )

        pl_slice = pl.DataFrame({
            **{c: X_num[:, i] for i, c in enumerate(num_cols)},
            **{c: X_cat[:, j] for j, c in enumerate(cat_cols)},
        })
        df_stream = _df_slice_to_xgb_tree(pl_slice, num_cols, cat_cols, low_card_cats, cat_card)
        self.assertEqual(pl_slice.width, 0)
        self.assertEqual(list(df_stream.columns), list(df_ref.columns))
        for c in num_cols:
            np.testing.assert_allclose(df_stream[c].to_numpy(), df_ref[c].to_numpy(), rtol=0.0, atol=0.0)
        for c in low_card_cats:
            self.assertTrue((df_stream[c].cat.codes.to_numpy() == df_ref[c].cat.codes.to_numpy()).all())
        np.testing.assert_array_equal(df_stream["high_card_col"].to_numpy(), X_cat[:, 1])

        # Verify _make_cat_dataframe preserves dtypes and view values without copying
        df_cat = _make_cat_dataframe(X_num, X_cat_clamped, num_cols, cat_cols, set(low_card_cats), copy=False)
        self.assertEqual(str(df_cat["lgs_company_nm"].dtype), "int32")
        self.assertEqual(str(df_cat["high_card_col"].dtype), "float32")
        np.testing.assert_allclose(df_cat["f0"].to_numpy(), X_num[:, 0], rtol=0.0, atol=0.0)

        # Guard: free_bundle_inputs=True with multiple seeds must fail fast
        with self.assertRaises(ValueError):
            train_seeded_heads("xgb", {}, [2026, 2027], free_bundle_inputs=True)

    def test_phase_cli_seed2026_default_and_cached_infer_audit(self) -> None:
        import subprocess

        cfg = load_config(ROOT / "configs/exp_v4_prod.yaml")
        self.assertEqual(cfg["v4_prod"]["seed_mode"], "seed2026")
        self.assertEqual(_resolve_seed_list(cfg, "seed2026"), [2026])
        self.assertEqual(_resolve_seed_list(cfg, "two_seed"), [2026, 2027])

        # Verify --phase choices and CLI help
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/run_v4_prod_remote.py"), "--help"],
            capture_output=True, text=True, check=True,
        )
        for ph in ("prepare-features", "prepare-spatial", "prepare-data", "prepare-aft", "train-fam", "infer-audit"):
            self.assertIn(ph, proc.stdout)

        # Verify workspace isolated cache mapping + _load_cached_full_test_variants for seed2026
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            base_art = tmp_p / "v4_base"
            oof_dir = tmp_p / "v4_oof"
            prod_art = tmp_p / "v4_prod"
            (base_art / "features").mkdir(parents=True)
            (base_art / "stage_snaps").mkdir(parents=True)
            oof_dir.mkdir(parents=True)

            (base_art / "stage_events_clean.parquet").write_bytes(b"mock")
            (base_art / "hist_stage_stats_manifest.json").write_text("{}", encoding="utf-8")
            (base_art / "split_ipcw_full.parquet").write_bytes(b"mock")
            (base_art / "features/feat_val_clean_train.parquet").write_bytes(b"mock")

            pkg = np.array([f"FT_{i:04d}" for i in range(40)], dtype=object)
            pre = np.full(40, 2.0, dtype=np.float64)
            pl.DataFrame({"pkg_no": pkg, "pre_issue_hours": pre}).write_parquet(base_art / "test_core.parquet")

            mapped = prepare_v4_prod_workspace(cfg, base_art, oof_dir, prod_art)
            self.assertTrue((prod_art / "stage_events_clean.parquet").exists())
            self.assertTrue((prod_art / "hist_stage_stats_manifest.json").exists())
            self.assertTrue((prod_art / "split_ipcw_full.parquet").exists())
            self.assertTrue((prod_art / "stage_snaps").exists())
            # features/ in v4_prod must be a real dir so writing full_test never mutates v4_base/features
            self.assertTrue((prod_art / "features").is_dir() and not (prod_art / "features").is_symlink())
            self.assertIn("linked_1", mapped["features"])

            pred_dir = prod_art / "full_test_preds_v4"
            pred_dir.mkdir(parents=True, exist_ok=True)
            payload = {"pkg_no": pkg, "pred_mean": pre + 100.0}
            for j, qn in enumerate(QUANTILE_COLS):
                payload[qn] = pre + 100.0 + (j + 1) * 5.0
            for fam in FAMILIES:
                pl.DataFrame(payload).write_parquet(pred_dir / f"full_test_{fam}_s2026.parquet")

            ft_vars = _load_cached_full_test_variants(cfg, prod_art, "seed2026")
            self.assertEqual(list(ft_vars.keys()), ["seed2026"])
            self.assertEqual(set(ft_vars["seed2026"].keys()), set(FAMILIES))
            self.assertEqual(len(ft_vars["seed2026"]["cat"]["pred_q97"]), 40)

    def test_indexed_asof_join_bit_for_bit_equivalence(self) -> None:
        rng = np.random.default_rng(2026)
        n = 500
        t0 = datetime(2026, 9, 1, 0, 0, 0)
        # Deliberately include tied timestamps, unsorted order, and missing keys (999)
        issue_times = [t0 + timedelta(hours=int(h)) for h in rng.integers(0, 40, size=n)]
        lgs_vals = rng.choice([1, 2, 3, 999], size=n, p=[0.35, 0.35, 0.2, 0.1]).astype(np.int32)
        chnl_vals = rng.choice([10, 20, 999], size=n, p=[0.45, 0.45, 0.1]).astype(np.int32)
        payload = rng.normal(100.0, 15.0, size=n).astype(np.float32)

        df_in = pl.DataFrame({
            "pkg_no": [f"P_{i:04d}" for i in range(n)],
            "lgs_company_nm": lgs_vals,
            "shpp_chnl": chnl_vals,
            "issue_time": pl.Series(issue_times).cast(pl.Datetime("ms")),
            "payload_f32": payload,
        })

        snap = pl.DataFrame({
            "lgs_company_nm": np.array([1, 1, 1, 2, 2, 3], dtype=np.int32),
            "shpp_chnl": np.array([10, 10, 20, 10, 20, 10], dtype=np.int32),
            "visible_at": pl.Series([
                t0 + timedelta(hours=5),
                t0 + timedelta(hours=20),
                t0 + timedelta(hours=10),
                t0 + timedelta(hours=12),
                t0 + timedelta(hours=8),
                t0 + timedelta(hours=15),
            ]).cast(pl.Datetime("ms")),
            "snap_val_a": np.array([11.5, 19.25, 22.0, 31.0, 41.5, 55.25], dtype=np.float32),
            "snap_val_b": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32),
        })

        by_cols = ["lgs_company_nm", "shpp_chnl"]
        got = _asof_join(df_in, snap, by_cols)

        # Reference legacy full-table sort -> join_asof -> restore original row order
        ref_sorted = (
            df_in.with_row_index("_orig_row_id")
            .sort(by_cols + ["issue_time"], maintain_order=True)
            .join_asof(
                snap.sort(by_cols + ["visible_at"], maintain_order=True),
                left_on="issue_time",
                right_on="visible_at",
                by=by_cols,
                strategy="backward",
            )
            .drop("visible_at")
            .sort("_orig_row_id")
            .drop("_orig_row_id")
        )

        self.assertEqual(got.columns, ref_sorted.columns)
        self.assertEqual(got.height, ref_sorted.height)
        self.assertTrue(got["pkg_no"].equals(df_in["pkg_no"]))
        for col in ("snap_val_a", "snap_val_b"):
            self.assertTrue(got[col].null_count() > 0)
            self.assertTrue(got[col].equals(ref_sorted[col], null_equal=True))
            g_arr = got[col].fill_null(-999.0).to_numpy()
            r_arr = ref_sorted[col].fill_null(-999.0).to_numpy()
            self.assertEqual(float(np.max(np.abs(g_arr - r_arr))), 0.0)

    def test_streaming_chunked_features_exact_equivalence(self) -> None:
        rng = np.random.default_rng(2026)
        n_tr = 500
        n_te = 120
        cutoff_dt = datetime(2026, 9, 21, 0, 0, 0)
        t_start = datetime(2026, 9, 1, 0, 0, 0)

        base_cat_cols = [
            "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm", "shpp_prvn_nm", "shpp_city_nm",
            "mode_category", "operation_type", "route_cat", "start_airport_cd", "end_airport_cd",
            "combine_flag", "combine_type", "business_tp", "sale_area", "send_country_nm",
        ]

        def _make_core(n: int, prefix: str, start_dt: datetime, is_train: bool) -> pl.DataFrame:
            pay_dt = [start_dt + timedelta(hours=int(i % 240)) for i in range(n)]
            pre = rng.uniform(0.5, 10.0, size=n).astype(np.float32)
            iss_dt = [pay_dt[i] + timedelta(hours=float(pre[i])) for i in range(n)]
            d: dict[str, Any] = {
                "pkg_no": [f"{prefix}_{i:05d}" for i in range(n)],
                "lgs_company_nm_str": rng.choice(["LSP_0001", "LSP_0006", "LSP_0007"], size=n).tolist(),
                "pay_time": pl.Series(pay_dt).cast(pl.Datetime("ms")),
                "issue_time": pl.Series(iss_dt).cast(pl.Datetime("ms")),
                "pre_issue_hours": pre,
                "pkg_goods_cnt": rng.integers(1, 5, size=n, dtype=np.int32),
                "weight": rng.uniform(100.0, 2000.0, size=n).astype(np.float32),
                "is_send_country_null": rng.integers(0, 2, size=n, dtype=np.int8),
                # Force >= 30 rows on post_no 101 so post_snap path is exercised
                "shpp_post_no": np.where(np.arange(n) % 4 == 0, 101, rng.integers(102, 250, size=n)).astype(np.int32),
            }
            for c in base_cat_cols:
                d[c] = rng.integers(1, 5, size=n, dtype=np.int32)
            if is_train:
                y_tot = pre + rng.uniform(40.0, 350.0, size=n).astype(np.float32)
                d["y_total_hours"] = y_tot
                d["y_rem_hours"] = (y_tot - pre).astype(np.float32)
                d["sign_time"] = pl.Series(
                    [pay_dt[i] + timedelta(hours=float(y_tot[i])) for i in range(n)]
                ).cast(pl.Datetime("ms"))
            return pl.DataFrame(d)

        df_tr_core = _make_core(n_tr, "TR", t_start, is_train=True)
        df_te_core = _make_core(n_te, "TE", cutoff_dt, is_train=False)
        inflow_cols = ["stk_cate_tp_nm", "lgs_company_nm", "shpp_chnl", "issue_time", "weight", "pay_time"]
        df_inflow = pl.concat([df_tr_core.select(inflow_cols), df_te_core.select(inflow_cols)], how="vertical")
        df_stage_ev = pl.DataFrame({
            "stk_cate_tp_nm": df_tr_core["stk_cate_tp_nm"],
            "w_send_h_known_at": df_tr_core["sign_time"],
        })
        stage_snaps = {
            k: pl.DataFrame()
            for k in ("stage_w_wh", "stage_w_chnl", "stage_l_air", "stage_c_air", "stage_m_lgs_prvn", "stage_m_lgs")
        }
        base_card = {c: 8 for c in base_cat_cols}

        df_tr_mem, df_te_mem, man_mem = build_features_for_split(
            split_name="synth_mem",
            df_train_core=df_tr_core,
            df_target_core=df_te_core,
            df_all_inflow=df_inflow,
            df_stage_events=df_stage_ev,
            stage_snaps=stage_snaps,
            ipcw_df=None,
            cutoff_dt=cutoff_dt,
            base_cat_cols=base_cat_cols,
            base_card=base_card,
            is_full_test=True,
            tr_out_pq=None,
            te_out_pq=None,
            min_chunk_rows=10_000,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tr_pq = tmp_p / "feat_full_test_train.parquet"
            te_pq = tmp_p / "feat_full_test_target.parquet"
            src_box = {
                "df_train_core": df_tr_core,
                "df_target": df_te_core,
                "df_inflow": df_inflow,
                "df_stage_events": df_stage_ev,
            }
            tr_ret, te_ret, man_disk = build_features_for_split(
                split_name="synth_disk",
                df_train_core=src_box["df_train_core"],
                df_target_core=src_box["df_target"],
                df_all_inflow=src_box["df_inflow"],
                df_stage_events=src_box["df_stage_events"],
                stage_snaps=stage_snaps,
                ipcw_df=None,
                cutoff_dt=cutoff_dt,
                base_cat_cols=base_cat_cols,
                base_card=base_card,
                is_full_test=True,
                tr_out_pq=tr_pq,
                te_out_pq=te_pq,
                chunk_count=8,
                min_chunk_rows=100,
                source_box=src_box,
            )
            self.assertIsNone(tr_ret)
            self.assertIsNone(te_ret)
            self.assertEqual(len(src_box), 0)
            self.assertTrue(tr_pq.is_file() and te_pq.is_file())
            self.assertFalse((tmp_p / ".tmp_feat_full_test_train_chunks").exists())

            df_tr_disk = pl.read_parquet(tr_pq)
            df_te_disk = pl.read_parquet(te_pq)

        self.assertEqual(man_disk["num_cols"], man_mem["num_cols"])
        self.assertEqual(man_disk["cat_cols"], man_mem["cat_cols"])
        for label, d_disk, d_mem in (("train", df_tr_disk, df_tr_mem), ("target", df_te_disk, df_te_mem)):
            self.assertEqual(d_disk.shape, d_mem.shape, msg=f"{label} shape mismatch")
            self.assertEqual(d_disk.columns, d_mem.columns, msg=f"{label} columns mismatch")
            self.assertEqual(d_disk.dtypes, d_mem.dtypes, msg=f"{label} dtypes mismatch")
            for c in d_mem.columns:
                if d_mem[c].dtype in (pl.Float32, pl.Float64):
                    a = d_disk[c].fill_nan(-9999.0).fill_null(-8888.0).to_numpy()
                    b = d_mem[c].fill_nan(-9999.0).fill_null(-8888.0).to_numpy()
                    self.assertEqual(float(np.max(np.abs(a - b))), 0.0, msg=f"{label}/{c} diff != 0")
                else:
                    self.assertTrue(d_disk[c].equals(d_mem[c], null_equal=True), msg=f"{label}/{c} mismatch")

    def test_polars_to_matrices_inplace_exact_equivalence(self) -> None:
        """Verify _polars_to_matrices_inplace matches select().to_numpy() + nan_to_num bit-for-bit."""
        rng = np.random.default_rng(77)
        n = 513
        num_cols = ["f_a", "f_b", "f_inf", "f_null"]
        cat_cols = ["c_0", "c_1"]
        f_a = rng.normal(10.0, 3.0, size=n).astype(np.float32)
        f_b = rng.normal(-2.0, 5.0, size=n).astype(np.float64)
        f_inf = np.where(np.arange(n) % 19 == 0, np.inf, np.where(np.arange(n) % 23 == 0, -np.inf, f_a))
        f_null_list: list[float | None] = [None if i % 11 == 0 else float(f_a[i]) for i in range(n)]
        df = pl.DataFrame({
            "pkg_no": [f"P{i}" for i in range(n)],
            "f_a": pl.Series(f_a, dtype=pl.Float32),
            "f_b": pl.Series(f_b, dtype=pl.Float64),
            "f_inf": pl.Series(f_inf.astype(np.float32), dtype=pl.Float32),
            "f_null": pl.Series(f_null_list, dtype=pl.Float32),
            "c_0": pl.Series(rng.integers(0, 7, size=n, dtype=np.int32), dtype=pl.Int32),
            "c_1": pl.Series(rng.integers(0, 13, size=n, dtype=np.int32), dtype=pl.Int32),
        })
        X_num_ref = np.nan_to_num(
            df.select(num_cols).to_numpy().astype(np.float32, copy=False),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        X_cat_ref = df.select(cat_cols).to_numpy().astype(np.int32, copy=False)

        X_num_got, X_cat_got = _polars_to_matrices_inplace(df, num_cols, cat_cols)
        self.assertEqual(X_num_got.dtype, np.float32)
        self.assertEqual(X_cat_got.dtype, np.int32)
        self.assertEqual(float(np.max(np.abs(X_num_got - X_num_ref))), 0.0)
        self.assertTrue(np.array_equal(X_cat_got, X_cat_ref))
        self.assertEqual(df.columns, ["pkg_no"])

    def test_nn_chunked_inplace_standardize_equivalence(self) -> None:
        """Verify chunked in-place NN standardization equals copy-mode bit-for-bit."""
        rng = np.random.default_rng(88)
        X_orig = rng.normal(12.0, 20.0, size=(1234, 17)).astype(np.float32)
        mu_x = X_orig.mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_orig.std(axis=0, keepdims=True), 1e-4)

        X_copy = _standardize_clip_chunked(X_orig, mu_x, sd_x, inplace=False, chunk_rows=300)
        X_buf = X_orig.copy()
        X_inp = _standardize_clip_chunked(X_buf, mu_x, sd_x, inplace=True, chunk_rows=300)

        self.assertIs(X_inp, X_buf)
        self.assertEqual(X_inp.dtype, np.float32)
        self.assertEqual(float(np.max(np.abs(X_inp - X_copy))), 0.0)

    def test_prepare_phases_skip_existing_without_rebuild_or_push(self) -> None:
        """Verify prepare-features/spatial/aft skip instantly without rebuild or push when caches exist."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_art = root / "v4_base"
            oof_dir = root / "v4_oof"
            prod_art = root / "v4_prod"
            prod_sub = root / "sub_prod"
            for d in (base_art, oof_dir, prod_art / "features", prod_sub):
                d.mkdir(parents=True, exist_ok=True)

            # Minimal base files required for workspace + cache hashes
            pl.DataFrame({"pkg_no": ["P1"]}).write_parquet(base_art / "train_core.parquet")
            pl.DataFrame({"pkg_no": ["T1"]}).write_parquet(base_art / "test_core.parquet")
            pl.DataFrame({"pkg_no": ["P1"]}).write_parquet(base_art / "stage_events_clean.parquet")
            (base_art / "category_maps.json").write_text('{"cat_cols": ["lgs_company_nm"]}', encoding="utf-8")
            pl.DataFrame({"pkg_no": ["O1"]}).write_parquet(oof_dir / "v4_oof_preds_v2_seed2026_clean.parquet")
            pl.DataFrame({"pkg_no": ["F1"]}).write_parquet(prod_art / "features/feat_full_test_train.parquet")
            pl.DataFrame({"pkg_no": ["T1"]}).write_parquet(prod_art / "features/feat_full_test_target.parquet")

            cfg = load_config(ROOT / "configs/exp_v4_prod.yaml")
            cfg["paths"]["artifacts_dir"] = str(prod_art)
            cfg["paths"]["submissions_dir"] = str(prod_sub)
            cfg["paths"]["models_dir"] = str(root / "models_prod")
            cfg["paths"]["figures_dir"] = str(root / "figs_prod")
            cfg["paths"]["drive_checkpoint_dir"] = str(root / "drive_ckpt")

            def _forbid_push(_cfg: dict) -> None:
                raise AssertionError("push_fn must NOT be called when skip_existing hits cache")

            # Run workspace mapping first so symlinked/copied core parquets have final mtime_ns
            prepare_v4_prod_workspace(cfg, base_art, oof_dir, prod_art, prod_sub)
            cutoff_dt = datetime.fromisoformat(cfg["splits"]["full_train_cutoff"])
            opt = cfg["opt_v2"]
            rec = resolve_recipe_from_cfg_or_overrides(cfg)

            # Create matching spatial_oof_v4 caches
            tr_sp, tg_sp, _ = get_spatial_oof_cache_paths(
                split_name="full_test",
                artifacts_dir=prod_art,
                cutoff_dt=cutoff_dt,
                p_obs_min=float(opt.get("min_obs_prob", 0.96)),
                cache_subdir=str(rec["spatial_cache_subdir"]),
                drop_anomalous_dates=rec["drop_anomalous_dates"],
                include_post_oof=bool(rec["include_post_oof"]),
                split_end_dt=None,
                snapshot_every=str(opt.get("causal_snapshot_every", "1w")),
                burnin_days=int(rec.get("burnin_days", 0)),
            )
            pl.DataFrame({"pkg_no": ["P1"], "sp_col_a": [1.0]}).write_parquet(tr_sp)
            pl.DataFrame({"pkg_no": ["T1"], "sp_col_a": [1.0]}).write_parquet(tg_sp)

            # Create matching aft_cache parquet with required minimal columns
            aft_pq = _resolve_aft_cache_path("full_test", prod_art, rec, cutoff_dt, str(opt.get("causal_snapshot_every", "1w")))
            aft_dict = {c: [1.0] for c in CLEAN_BASE_NUM_COLS}
            aft_dict.update({"y_lo": [10.0], "y_hi": [10.0], "is_obs": [True], "elapsed_h": [100.0], "lgs_company_nm": [0]})
            pl.DataFrame(aft_dict).write_parquet(aft_pq)

            mapped = _run_prepare_features_phase(
                cfg, base_art, oof_dir, prod_art, prod_sub, skip_existing=True, push_fn=_forbid_push
            )
            self.assertIn("train_core.parquet", mapped)

            sp_cols = _run_prepare_spatial_phase(
                cfg, base_art, oof_dir, prod_art, prod_sub, skip_existing=True, push_fn=_forbid_push
            )
            self.assertEqual(sp_cols, ["sp_col_a"])

            got_aft = _run_prepare_aft_phase(cfg, skip_existing=True, push_fn=_forbid_push)
            self.assertEqual(got_aft, aft_pq)


if __name__ == "__main__":
    unittest.main()
