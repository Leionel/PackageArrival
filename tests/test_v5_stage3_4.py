"""Unit tests for Stage V5-3 and Stage V5-4 additions (risk V5 enrichment, G1 _uncens bounds, 8+1 audit, promote dry-run)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.promote_v5_to_prod import promote_v5_submission
from scripts.run_v5_s4_prod import audit_v5_prod_submission
from src.spatial_oof import build_or_load_spatial_oof
from src.train_opt_suite import TRAINERS, _resolve_split_window, train_seeded_heads
from src.v5_risk_reshape import (
    OPTIONAL_V5_RISK_COLS,
    apply_dual_boundary_risk_reshaper,
    build_risk_features,
    fit_dual_boundary_risk_reshaper,
)


def _make_synth_frames(n: int = 800, seed: int = 7, include_opt_v5: bool = False):
    rng = np.random.default_rng(seed)
    pre = rng.uniform(1.0, 20.0, n)
    q90 = pre + rng.uniform(40.0, 120.0, n)
    q97 = q90 + rng.uniform(15.0, 60.0, n)
    q98 = q97 + rng.uniform(8.0, 30.0, n)
    q994 = q98 + rng.uniform(10.0, 40.0, n)
    mu = q90 * 0.72 + pre * 0.15
    y = pre + rng.lognormal(3.6, 0.45, n) + np.where(rng.random(n) < 0.06, 90.0, 0.0)
    lgs = np.where(np.arange(n) % 2 == 0, "LSP_0001", "LSP_0004")
    pkg = [f"PKG_{i:06d}" for i in range(n)]

    df_base = pl.DataFrame({
        "pkg_no": pkg,
        "lgs_company_nm": lgs,
        "pre_issue_hours": pre,
        "y_total_hours": y,
        "pred_mean": mu,
        "pred_q50": mu,
        "pred_q90": q90,
        "pred_q97": q97,
        "pred_q98": q98,
        "pred_q994": q994,
    })
    frames = {
        "xgb_spec": df_base,
        "cat_gpu_full": df_base.with_columns((pl.col("pred_q97") + rng.normal(0.0, 2.0, n)).alias("pred_q97")),
    }
    base_dt = datetime(2026, 9, 1, 0, 0, 0)
    pay_ts = [base_dt + timedelta(hours=int(i % 140)) for i in range(n)]
    meta_dict: dict[str, object] = {
        "pkg_no": pkg,
        "pay_time": pay_ts,
        "issue_time": [t + timedelta(hours=2) for t in pay_ts],
        "weight": rng.uniform(100.0, 1500.0, n),
        "pkg_goods_cnt": rng.integers(1, 5, n),
        "business_tp": rng.integers(1, 4, n),
        "route_cat": np.zeros(n, dtype=np.int32),
        "mode_category": np.ones(n, dtype=np.int32),
        "combine_flag": np.ones(n, dtype=np.int32),
        "is_send_country_null": np.zeros(n, dtype=np.int32),
        "stk_cate_tp_nm": np.ones(n, dtype=np.int32),
        "start_airport_cd": np.ones(n, dtype=np.int32),
        "end_airport_cd": np.ones(n, dtype=np.int32),
        "shpp_prvn_nm": np.ones(n, dtype=np.int32),
        "shpp_chnl": np.where(np.arange(n) % 3 == 0, 226, 51),
    }
    if include_opt_v5:
        for idx, col in enumerate(OPTIONAL_V5_RISK_COLS[:4]):
            vals = rng.uniform(1.0, 40.0, n).astype(np.float32)
            vals[0] = np.nan
            meta_dict[col] = vals
    meta = pl.DataFrame(meta_dict)
    return df_base, frames, meta


class V5Stage34Test(unittest.TestCase):
    def test_v5_risk_reshape_optional_v5_cols_and_backward_compat(self) -> None:
        df0, frames0, meta0 = _make_synth_frames(n=400, seed=11, include_opt_v5=False)
        t0 = df0["pred_q97"].to_numpy()
        X0 = build_risk_features(df0, frames0, meta0, t0, ["LSP_0001", "LSP_0004"])

        df1, frames1, meta1 = _make_synth_frames(n=400, seed=11, include_opt_v5=True)
        X1 = build_risk_features(df1, frames1, meta1, t0, ["LSP_0001", "LSP_0004"])
        self.assertEqual(X1.shape[1], X0.shape[1] + 4)

        targets = {"LSP_0001": {"r_star": 0.91, "s_star": 0.025}, "LSP_0004": {"r_star": 0.91, "s_star": 0.025}}
        resh, t_fit = fit_dual_boundary_risk_reshaper(
            df1, frames1, meta1, t0, targets,
            v5_risk_cfg={"n_rounds": 1, "min_samples_leaf": 20, "max_iter": 25},
        )
        self.assertEqual(len(resh["optional_risk_cols"]), 4)
        self.assertTrue(np.all(np.isfinite(t_fit)))
        # Even if target lacks optional cols later, apply_dual_boundary_risk_reshaper falls back gracefully
        t_app = apply_dual_boundary_risk_reshaper(df0, frames0, meta0, t0, resh)
        self.assertTrue(np.all(np.isfinite(t_app)))

    def test_uncens_split_window_and_spatial_causal_bounds(self) -> None:
        cfg = {
            "splits": {
                "full_train_cutoff": "2026-09-21 00:00:00",
                "val_clean": {"cutoff": "2026-09-03 00:00:00", "val_end": "2026-09-11 23:59:59"},
                "val_main": {"cutoff": "2026-09-12 00:00:00", "val_end": "2026-09-20 23:59:59"},
            }
        }
        cu, eu, bu = _resolve_split_window(cfg, "val_clean_uncens")
        self.assertEqual(cu, datetime(2026, 9, 3, 0, 0, 0))
        self.assertEqual(eu, datetime(2026, 9, 11, 23, 59, 59))
        self.assertEqual(bu, "val_clean")

        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            feat_dir = art / "features"
            feat_dir.mkdir(parents=True)
            cutoff = datetime(2026, 9, 3, 0, 0, 0)
            # 1 row has sign_time AFTER cutoff (09-05), pay_time BEFORE cutoff (09-01)
            tr_core = pl.DataFrame({
                "pkg_no": ["H1", "H2", "SLOW1", "TG1"],
                "shpp_post_no": [101, 102, 101, 101],
                "pay_time": [datetime(2026, 8, 10), datetime(2026, 8, 12), datetime(2026, 9, 1), datetime(2026, 9, 4)],
                "issue_time": [datetime(2026, 8, 10, 4), datetime(2026, 8, 12, 4), datetime(2026, 9, 1, 4), datetime(2026, 9, 4, 4)],
                "sign_time": [datetime(2026, 8, 15), datetime(2026, 8, 17), datetime(2026, 9, 5), datetime(2026, 9, 8)],
                "weight": [500.0, 600.0, 550.0, 520.0],
                "pre_issue_hours": [4.0, 4.0, 4.0, 4.0],
                "y_rem_hours": [116.0, 116.0, 92.0, 92.0],
                "lgs_company_nm": [1, 1, 1, 1],
                "shpp_chnl": [1, 1, 1, 1],
                "stk_cate_tp_nm": [1, 1, 1, 1],
                "mode_category": [1, 1, 1, 1],
                "operation_type": [1, 1, 1, 1],
                "shpp_prvn_nm": [1, 1, 1, 1],
                "shpp_city_nm": [1, 1, 1, 1],
                "start_airport_cd": [1, 1, 1, 1],
                "end_airport_cd": [1, 1, 1, 1],
                "combine_flag": [0, 0, 0, 0],
            })
            tr_core.write_parquet(art / "train_core.parquet")
            from src.spatial_oof import SPATIAL_STAGE_VALUES, STAGE_VISIBLE_COLS
            ev_exprs = [
                pl.lit(15.0).cast(pl.Float32).alias(c)
                for c in SPATIAL_STAGE_VALUES
            ] + [
                pl.lit(datetime(2026, 8, 13)).alias(k)
                for k in sorted(set(STAGE_VISIBLE_COLS[v] for v in SPATIAL_STAGE_VALUES))
            ]
            tr_core.select(["pkg_no"]).with_columns(ev_exprs).write_parquet(art / "stage_events_clean.parquet")
            (art / "category_maps.json").write_text(json.dumps({"maps": {"start_airport_cd": {"MISSING": 1}, "end_airport_cd": {"MISSING": 8}, "combine_flag": {"CF_0001": 1}}}), encoding="utf-8")

            base_feat_cols = ["pkg_no", "pre_issue_hours", "lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "mode_category", "operation_type", "shpp_prvn_nm", "shpp_city_nm", "start_airport_cd", "end_airport_cd", "y_rem_hours"]
            # Write censored split erroneously containing SLOW1 -> must raise ValueError!
            tr_core.filter(pl.col("pkg_no").is_in(["H1", "H2", "SLOW1"])).select(base_feat_cols).with_columns(pl.lit(1.0).alias("p_obs")).write_parquet(feat_dir / "feat_val_clean_train.parquet")
            tr_core.filter(pl.col("pkg_no") == "TG1").select(base_feat_cols[:-1]).write_parquet(feat_dir / "feat_val_clean_target.parquet")
            with self.assertRaises(ValueError):
                build_or_load_spatial_oof("val_clean", art, cutoff, cache_subdir="sp_test", split_end_dt=datetime(2026, 9, 11, 23, 59, 59), feature_version="v2")

            # Write _uncens split containing SLOW1 -> allowed cleanly while history excludes SLOW1
            tr_core.filter(pl.col("pkg_no").is_in(["H1", "H2", "SLOW1"])).select(base_feat_cols).with_columns(pl.lit(1.0).alias("p_obs")).write_parquet(feat_dir / "feat_val_clean_uncens_train.parquet")
            tr_core.filter(pl.col("pkg_no") == "TG1").select(base_feat_cols[:-1]).write_parquet(feat_dir / "feat_val_clean_uncens_target.parquet")
            df_sp_tr, df_sp_tg, sp_cols = build_or_load_spatial_oof(
                "val_clean_uncens", art, cutoff, cache_subdir="sp_test",
                split_end_dt=datetime(2026, 9, 11, 23, 59, 59), feature_version="v2",
            )
            self.assertEqual(df_sp_tr.height, 3)
            self.assertEqual(df_sp_tg.height, 1)
            self.assertGreater(len(sp_cols), 5)

    def test_audit_v5_prod_submission_8plus1_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cfg = yaml.safe_load((ROOT / "configs" / "exp_v5_prod.yaml").read_text(encoding="utf-8"))
            n = 200
            pre = np.full(n, 4.0)
            q90 = np.full(n, 90.0)
            q97_raw = np.full(n, 140.0)
            y_cal = np.concatenate([np.full(190, 100.0), np.full(10, 130.0)])
            lgs = np.array(["LSP_0001"] * 100 + ["LSP_0004"] * 100)
            pkg = [f"P{i:05d}" for i in range(n)]

            df_ft = pl.DataFrame({
                "pkg_no": pkg,
                "lgs_company_nm": lgs,
                "pre_issue_hours": pre,
                "pred_q90": q90,
                "pred_q97": q97_raw,
            })
            meta_ft = pl.DataFrame({
                "pkg_no": pkg,
                "shpp_chnl": [226] * 50 + [51] * 50 + [10] * 100,
            })
            df_cal = pl.DataFrame({
                "pkg_no": pkg,
                "lgs_company_nm": lgs,
                "pre_issue_hours": pre,
                "y_total_hours": y_cal,
            })

            # 1) Clean valid predictions pass all 8+1 gates
            t_good = np.where(meta_ft["shpp_chnl"].to_numpy() == 226, 200.0, 195.0)
            sub_csv = td / "pred_good.csv"
            pl.DataFrame({"pkg_no": pkg, "pred_hours": t_good}).write_csv(sub_csv)
            rep_ok = audit_v5_prod_submission(
                sub_csv=sub_csv, df_ft=df_ft, meta_ft=meta_ft, t_ft_final=t_good,
                df_cal=df_cal, t_cal_final=np.full(n, 190.0),
                cold_report={"summary": {}}, censor_report={"tv_by_carrier": {}},
                cfg=cfg, expected_rows=n, strict_privacy=False, root_dir=ROOT,
            )
            self.assertTrue(rep_ok["all_8plus1_passed"], rep_ok["checks"])

            # 2) -24h blind-clip stacking triggers Check 8 failure
            t_clip = q97_raw - 24.6
            sub_clip = td / "pred_clip.csv"
            pl.DataFrame({"pkg_no": pkg, "pred_hours": t_clip}).write_csv(sub_clip)
            rep_clip = audit_v5_prod_submission(
                sub_csv=sub_clip, df_ft=df_ft, meta_ft=meta_ft, t_ft_final=t_clip,
                df_cal=df_cal, t_cal_final=np.full(n, 190.0),
                cold_report={"summary": {}}, censor_report={"tv_by_carrier": {}},
                cfg=cfg, t0_ft=q97_raw, expected_rows=n, strict_privacy=False, root_dir=ROOT,
            )
            self.assertFalse(rep_clip["checks"]["check8_zero_blind_clip_and_asym_safety"])
            self.assertFalse(rep_clip["all_8plus1_passed"])

            # 2b) Wide raw_q97 spread does NOT false-fail Check 8 when post-t0 shift is bounded in [-24, +24]
            df_ft_wide = df_ft.with_columns((pl.col("pred_q97") + 80.0).alias("pred_q97"))
            rep_t0_ok = audit_v5_prod_submission(
                sub_csv=sub_csv, df_ft=df_ft_wide, meta_ft=meta_ft, t_ft_final=t_good,
                df_cal=df_cal, t_cal_final=np.full(n, 190.0),
                cold_report={"summary": {}}, censor_report={"tv_by_carrier": {}},
                cfg=cfg, t0_ft=t_good + 10.0, expected_rows=n, strict_privacy=False, root_dir=ROOT,
            )
            self.assertTrue(rep_t0_ok["checks"]["check8_zero_blind_clip_and_asym_safety"])

            # 3) <= pre_issue_hours triggers Check 2 failure
            t_bad_pre = t_good.copy()
            t_bad_pre[0] = 3.0
            sub_pre = td / "pred_pre.csv"
            pl.DataFrame({"pkg_no": pkg, "pred_hours": t_bad_pre}).write_csv(sub_pre)
            rep_pre = audit_v5_prod_submission(
                sub_csv=sub_pre, df_ft=df_ft, meta_ft=meta_ft, t_ft_final=t_bad_pre,
                df_cal=df_cal, t_cal_final=np.full(n, 190.0),
                cold_report={"summary": {}}, censor_report={"tv_by_carrier": {}},
                cfg=cfg, expected_rows=n, strict_privacy=False, root_dir=ROOT,
            )
            self.assertFalse(rep_pre["checks"]["check2_physical_bounds"])

    def test_promote_v5_to_prod_dry_run_and_promote_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "configs").mkdir()
            (td / "submissions").mkdir()
            (td / "artifacts").mkdir()

            cfg = yaml.safe_load((ROOT / "configs" / "exp_v5_prod.yaml").read_text(encoding="utf-8"))
            cfg["data_contract"]["expected_test_rows"] = 10
            prod_cfg_p = td / "configs" / "exp_v5_prod.yaml"
            prod_cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            def_yml = td / "configs" / "default.yaml"
            ext_yml = td / "configs" / "extension.yaml"
            def_yml.write_text((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            ext_yml.write_text((ROOT / "configs" / "extension.yaml").read_text(encoding="utf-8"), encoding="utf-8")

            raw_test = td / "raw_test.csv"
            pkg = [f"P{i:03d}" for i in range(10)]
            pl.DataFrame({
                "pkg_no": pkg,
                "lgs_company_nm": ["LSP_0001"] * 5 + ["LSP_0004"] * 5,
                "shpp_chnl": ["CH_0"] * 10,
                "pay_time": ["2026-09-21 01:00:00"] * 10,
                "issue_time": ["2026-09-21 03:00:00"] * 10,
            }).write_csv(raw_test)

            v4_root = td / "submissions" / "pred_f4.csv"
            pl.DataFrame({"pkg_no": pkg, "pred_hours": [100.0] * 10}).write_csv(v4_root)
            bak_v4 = td / "submissions" / "pred_f4_v4_backup.csv"

            cand_csv = td / "cand_pred.csv"
            pl.DataFrame({"pkg_no": pkg, "pred_hours": [95.0] * 10}).write_csv(cand_csv)
            from src.sync_checkpoint import compute_sha256
            sha = compute_sha256(cand_csv)

            aud_p = td / "audit.json"
            aud_p.write_text(json.dumps({
                "sha256": sha,
                "all_8plus1_passed": True,
                "checks": {f"c{i}": True for i in range(1, 10)},
                "details": {"cal_carrier_stats": {"LSP_0001": {"r_g": 0.91, "s_g": 0.02}}, "mean_pred_hours": 95.0},
            }), encoding="utf-8")
            app_p = td / "applied.json"
            app_p.write_text(json.dumps({"submission_sha256": sha, "cal_split": "val_main_uncens"}), encoding="utf-8")

            dry = promote_v5_submission(
                root_dir=ROOT, prod_cfg_path=prod_cfg_p, cand_csv=cand_csv,
                audit_json=aud_p, applied_cal_json=app_p, raw_test_csv=raw_test,
                target_root_csv=v4_root, backup_v4_csv=bak_v4,
                default_yaml=def_yml, extension_yaml=ext_yml,
                experiments_log_csv=td / "artifacts" / "experiments_log.csv",
                promote=False, expected_rows=10,
            )
            self.assertFalse(dry["promoted"])
            self.assertFalse(bak_v4.exists())

            prom = promote_v5_submission(
                root_dir=ROOT, prod_cfg_path=prod_cfg_p, cand_csv=cand_csv,
                audit_json=aud_p, applied_cal_json=app_p, raw_test_csv=raw_test,
                target_root_csv=v4_root, backup_v4_csv=bak_v4,
                default_yaml=def_yml, extension_yaml=ext_yml,
                experiments_log_csv=td / "artifacts" / "experiments_log.csv",
                promote=True, expected_rows=10,
            )
            self.assertTrue(prom["promoted"])
            self.assertTrue(bak_v4.is_file())
            self.assertEqual(compute_sha256(v4_root), sha)
            ext_loaded = yaml.safe_load(ext_yml.read_text(encoding="utf-8"))
            self.assertEqual(ext_loaded["opt_v2"]["spatial_feature_version"], "v5")
            self.assertTrue(ext_loaded["opt_v2"]["use_v5_stage_aux"])

    def test_train_seeded_heads_preserves_val_mask_single_seed(self) -> None:
        def _fake_trainer(bundle, seed=2026, **kwargs):
            return {
                "pred_mean": np.array([10.0, 12.0]),
                "val_mask": np.array([True, False]),
                "val_rem_mean": np.array([9.0], dtype=np.float32),
                "val_rem_q90": np.array([11.0], dtype=np.float32),
                "val_rem_q97": np.array([13.0], dtype=np.float32),
                "val_rem_q98": np.array([14.0], dtype=np.float32),
            }

        with mock.patch.dict(TRAINERS, {"_fake": _fake_trainer}):
            res = train_seeded_heads("_fake", {}, [2026], return_val_preds=True)
        self.assertIn("val_mask", res)
        self.assertIn("val_rem_q97", res)
        self.assertTrue(np.array_equal(res["val_mask"], np.array([True, False])))

    def test_stage_aux_handles_null_known_at_clocks_cleanly(self) -> None:
        from src.v5_stage_aux import STAGE_VISIBLE_COLS, compute_stage_aux_causal_features

        n_tr, n_tg = 40, 10
        base = datetime(2026, 8, 1)
        df_tr = pl.DataFrame({
            "pkg_no": [f"T{i}" for i in range(n_tr)],
            "issue_time": [base + timedelta(days=i // 4) for i in range(n_tr)],
            "lgs_company_nm": [1] * n_tr,
            "num0": [float(i) for i in range(n_tr)],
        })
        df_tg = pl.DataFrame({
            "pkg_no": [f"V{i}" for i in range(n_tg)],
            "issue_time": [datetime(2026, 9, 3) + timedelta(hours=i) for i in range(n_tg)],
            "lgs_company_nm": [1] * n_tg,
            "num0": [float(i) for i in range(n_tg)],
        })
        # Deliberately set half the known_at clocks to None (uncensored/missing stage events in real data)
        df_hist = pl.DataFrame({
            "pkg_no": [f"T{i}" for i in range(n_tr)],
            "w_send_h": [10.0 if i % 2 == 0 else None for i in range(n_tr)],
            STAGE_VISIBLE_COLS["w_send_h"]: [base + timedelta(days=i // 4, hours=4) if i % 2 == 0 else None for i in range(n_tr)],
            "l_linehaul_h": [20.0 if i % 2 == 0 else None for i in range(n_tr)],
            "l_delay_h": [1.0] * n_tr,
            STAGE_VISIBLE_COLS["l_linehaul_h"]: [base + timedelta(days=i // 4, hours=8) if i % 2 == 0 else None for i in range(n_tr)],
            "m_hub_h": [15.0 if i % 2 == 0 else None for i in range(n_tr)],
            STAGE_VISIBLE_COLS["m_hub_h"]: [base + timedelta(days=i // 4, hours=12) if i % 2 == 0 else None for i in range(n_tr)],
            "m_outsend_h": [25.0 if i % 2 == 0 else None for i in range(n_tr)],
            STAGE_VISIBLE_COLS["m_outsend_h"]: [base + timedelta(days=i // 4, hours=16) if i % 2 == 0 else None for i in range(n_tr)],
        })
        dtr, dtg = compute_stage_aux_causal_features(
            df_tr, df_tg, df_hist, datetime(2026, 9, 3),
            num_cols=["num0"], cat_cols=["lgs_company_nm"], cat_card={"lgs_company_nm": 3},
        )
        self.assertEqual(dtr.height, n_tr)
        self.assertEqual(dtg.height, n_tg)
        self.assertTrue(bool(dtg["aux_stage_sum_p90"].is_finite().all()))

    def test_v5_models_nan_expm1_safety_and_aft_cache_key_v5(self) -> None:
        from src.train_opt_suite import _resolve_aft_cache_path
        from src.v5_models import ANCHOR_TAUS_V5, _assemble_v5_output, _interp_anchors_log1p_to_v3

        pre = np.array([4.0, 5.0, 6.0])
        mu = np.array([50.0, np.nan, 80.0])
        qs = np.full((3, 11), 90.0)
        qs[1, 7] = np.nan  # q97
        qs[2, 10] = np.inf
        out = _assemble_v5_output(pre, mu, qs)
        self.assertTrue(np.all(np.isfinite(out["pred_mean"])))
        self.assertTrue(np.all(np.isfinite(out["pred_q97"])))
        self.assertTrue(np.all(np.isfinite(out["pred_q994"])))

        anc_log = np.log1p(np.full((3, len(ANCHOR_TAUS_V5)), 100.0))
        q_v3 = _interp_anchors_log1p_to_v3(anc_log, ANCHOR_TAUS_V5, in_log_space=True)
        self.assertEqual(q_v3.shape, (3, 11))
        self.assertTrue(np.allclose(q_v3, 100.0, atol=1e-4))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "train_core.parquet").write_bytes(b"a")
            (td / "stage_events_clean.parquet").write_bytes(b"b")
            p_v4 = _resolve_aft_cache_path("val_clean", td, {"spatial_feature_version": "v2", "use_v5_stage_aux": False}, datetime(2026, 9, 3), "1w")
            p_v5 = _resolve_aft_cache_path("val_clean", td, {"spatial_feature_version": "v5", "use_v5_stage_aux": True}, datetime(2026, 9, 3), "1w")
            self.assertNotEqual(p_v4.name, p_v5.name)
            self.assertIn("_spv5_aux1", p_v5.name)

    def test_train_res_carrier_spec_single_target_quantile_fit(self) -> None:
        import src.v5_models as v5_mod
        from src.v5_models import QUANTILE_COL_NAMES_V3, train_res_carrier_spec

        class _StrictFakeXgbMod:
            class XGBRegressor:
                def __init__(self, **kw):
                    self.alpha = kw.get("quantile_alpha")
                    if kw.get("objective") != "reg:quantileerror":
                        raise AssertionError(f"Expected reg:quantileerror, got {kw.get('objective')}")
                    if not isinstance(self.alpha, float):
                        raise AssertionError(f"Expected scalar quantile_alpha, got {type(self.alpha)}")

                def fit(self, X, y, verbose=False):
                    if np.asarray(y).ndim != 1:
                        raise AssertionError(f"Multi-target quantile not supported: shape={np.asarray(y).shape}")
                    self._mean = float(np.mean(y))
                    return self

                def predict(self, X):
                    return np.full(len(X), self._mean, dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            (art / "category_maps.json").write_text(json.dumps({"maps": {"lgs_company_nm": {"LSP_0006": 2}}}), encoding="utf-8")
            n_tr, n_tg = 120, 40
            rng = np.random.default_rng(19)
            X_tr_num = rng.normal(size=(n_tr, 3)).astype(np.float32)
            X_tg_num = rng.normal(size=(n_tg, 3)).astype(np.float32)
            X_tr_cat = np.full((n_tr, 1), 2, dtype=np.int32)
            X_tg_cat = np.full((n_tg, 1), 2, dtype=np.int32)
            pre_tg = np.full(n_tg, 4.0, dtype=np.float64)
            y_tr_rem = np.maximum(60.0 + 18.0 * X_tr_num[:, 0] + rng.normal(0.0, 5.0, n_tr), 5.0).astype(np.float32)

            bundle = {
                "split_name": "val_test",
                "artifacts_dir": art,
                "num_cols": ["f0", "f1", "f2"],
                "cat_cols": ["lgs_company_nm"],
                "low_card_cats": ["lgs_company_nm"],
                "cat_card": {"lgs_company_nm": 4},
                "X_tr_num": X_tr_num,
                "X_tr_cat": X_tr_cat,
                "X_tg_num": X_tg_num,
                "X_tg_cat": X_tg_cat,
                "y_tr_rem": y_tr_rem,
                "pre_tg": pre_tg,
                "lgs_tg": np.array(["LSP_0006"] * n_tg),
            }
            val_mask = np.ones(n_tr, dtype=bool)
            base_val = {
                "mean": np.full(n_tr, 55.0),
                "q90": np.full(n_tr, 70.0),
                "q97": np.full(n_tr, 80.0),
                "q98": np.full(n_tr, 85.0),
            }
            base_tg: dict[str, np.ndarray] = {"pred_mean": pre_tg + 55.0}
            for cname in QUANTILE_COL_NAMES_V3:
                base_tg[cname] = pre_tg + 80.0

            xgb_ctx = mock.patch.object(v5_mod, "xgb", _StrictFakeXgbMod) if v5_mod.xgb is None else mock.nullcontext()
            with xgb_ctx:
                res = train_res_carrier_spec(
                    bundle=bundle,
                    base_val_preds=base_val,
                    base_tg_preds=base_tg,
                    val_mask=val_mask,
                    target_carriers=("LSP_0006",),
                    min_val_carrier_rows=20,
                    min_cv_gain=-10.0,
                    seed=2026,
                )
            self.assertIn("LSP_0006", res["diag"])
            self.assertTrue(res["diag"]["LSP_0006"]["kept"])
            self.assertTrue(np.all(np.isfinite(res["pred_q97"])))

    def test_crossgen_s4_family_spec_workspace_and_pipeline(self) -> None:
        from scripts.run_v5_s4_prod import (
            _fit_apply_v5_pipeline,
            _resolve_family_spec,
            _resolve_tree_base_for_res,
            _resolve_two_seed_set,
            prepare_v5_prod_workspace,
            resolve_v5_winner_recipe,
        )

        cfg = yaml.safe_load((ROOT / "configs" / "exp_v5_prod.yaml").read_text(encoding="utf-8"))
        rec = resolve_v5_winner_recipe(cfg, ROOT)
        self.assertEqual(rec["best_risk_n_rounds"], 0)
        self.assertIn("v4_xgb", rec["selected_families"])
        self.assertIn("v5_cat_gpu_full", rec["selected_families"])
        two_set = _resolve_two_seed_set(cfg, rec["selected_families"], rec)
        self.assertEqual(len(two_set), 6)
        self.assertNotIn("v5_lgb_spec", two_set)
        self.assertEqual(
            _resolve_tree_base_for_res(cfg, rec["selected_families"]),
            ["v5_xgb_spec", "v5_xgb_log_spec", "v5_cat_gpu_full", "v5_lgb_spec"],
        )

        t_v4, rec_v4 = _resolve_family_spec(cfg, "v4_xgb")
        self.assertEqual(t_v4, "xgb")
        self.assertEqual(rec_v4["spatial_cache_subdir"], "spatial_oof_v4")
        self.assertNotIn("use_v5_stage_aux", rec_v4)

        t_v5, rec_v5 = _resolve_family_spec(cfg, "v5_xgb_spec")
        self.assertEqual(t_v5, "xgb_spec")
        self.assertEqual(rec_v5["spatial_cache_subdir"], "spatial_oof_v5")
        self.assertTrue(rec_v5.get("use_v5_stage_aux"))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            base_art = td / "base_art"
            v5_oof = td / "v5_oof"
            v4_oof = td / "v4_oof"
            prod_art = td / "prod_art"
            prod_sub = td / "prod_sub"
            for d in (base_art, v5_oof, v4_oof):
                d.mkdir(parents=True)
            (v4_oof / "opt_xgb_oof_val_main.parquet").write_bytes(b"v4")
            (v5_oof / "opt_xgb_spec_oof_val_main.parquet").write_bytes(b"v5")
            mapped = prepare_v5_prod_workspace(cfg, base_art, v5_oof, prod_art, prod_sub, v4_oof_dir=v4_oof)
            self.assertIn("v4_1", mapped["v5_oof_reuse"])
            self.assertTrue((prod_art / "v5_oof_reuse" / "opt_v4_xgb_oof_val_main.parquet").is_file())
            self.assertTrue((prod_art / "v5_oof_reuse" / "opt_v5_xgb_spec_oof_val_main.parquet").is_file())

        df0, frames0, meta0 = _make_synth_frames(n=500, seed=23, include_opt_v5=False)
        def _add_mid_q(df_in: pl.DataFrame) -> pl.DataFrame:
            return df_in.with_columns([
                (0.5 * (pl.col("pred_q50") + pl.col("pred_q90"))).alias("pred_q75"),
                (0.25 * pl.col("pred_q50") + 0.75 * pl.col("pred_q90")).alias("pred_q85"),
                (0.5 * (pl.col("pred_q90") + pl.col("pred_q97"))).alias("pred_q93"),
                (0.25 * pl.col("pred_q90") + 0.75 * pl.col("pred_q97")).alias("pred_q95"),
                (0.1 * pl.col("pred_q90") + 0.9 * pl.col("pred_q97")).alias("pred_q965"),
                (0.5 * (pl.col("pred_q98") + pl.col("pred_q994"))).alias("pred_q988"),
            ])
        cg_frames = {
            "v4_xgb": _add_mid_q(frames0["xgb_spec"]),
            "v4_cat": _add_mid_q(frames0["cat_gpu_full"]),
            "v5_xgb_spec": _add_mid_q(frames0["xgb_spec"].with_columns((pl.col("pred_q97") + 1.0).alias("pred_q97"))),
            "v5_cat_gpu_full": _add_mid_q(frames0["cat_gpu_full"]),
        }
        cal_cfg = {**cfg["calibration"], "max_pred_hours": float(cfg["data_contract"]["max_pred_hours"])}
        out = _fit_apply_v5_pipeline(
            fc=cg_frames, mc=meta0, ftg=cg_frames, mtg=meta0,
            use_mw=False, cal_flags=rec["v5_0b_winner_flags"],
            n_risk_rounds=0, v5_risk_cfg=cfg["v5_s0"]["risk_reshape"],
            metric_cfg=cfg["metric"], cal_cfg=cal_cfg,
            safety_floor_ontime=0.90, safety_floor_severe=0.05,
        )
        self.assertIsNone(out["reshaper"])
        self.assertEqual(len(out["t_t_final"]), 500)
        self.assertTrue(np.all(np.isfinite(out["t_t_final"])))

    def test_rebase_stage_and_feature_manifests_in_prod_workspace(self) -> None:
        from scripts.run_v5_s4_prod import (
            _stage_manifest_complete,
            prepare_v5_prod_workspace,
        )

        cfg = yaml.safe_load((ROOT / "configs" / "exp_v5_prod.yaml").read_text(encoding="utf-8"))
        req_keys = ("stage_w_wh", "stage_w_chnl", "stage_l_air", "stage_c_air", "stage_m_lgs_prvn", "stage_m_lgs")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            base_art = td / "base_art"
            v5_oof = td / "v5_oof"
            prod_art = td / "prod_art"
            prod_sub = td / "prod_sub"
            for d in (base_art / "stage_snaps", base_art / "features", v5_oof):
                d.mkdir(parents=True)

            stale_hist = {}
            for sp in ("val_clean", "val_main", "full_test"):
                stale_hist[sp] = {}
                for k in req_keys:
                    fn = f"{k}_{sp}.parquet"
                    (base_art / "stage_snaps" / fn).write_bytes(b"snap")
                    stale_hist[sp][k] = f"/content/work_f4/artifacts/stage_snaps/{fn}"
            orig_hm_txt = json.dumps(stale_hist, indent=2)
            (base_art / "hist_stage_stats_manifest.json").write_text(orig_hm_txt, encoding="utf-8")

            (base_art / "features" / "feat_full_test_train.parquet").write_bytes(b"feat_tr")
            (base_art / "features" / "feat_full_test_target.parquet").write_bytes(b"feat_te")
            stale_fm = {
                "splits": {
                    "full_test": {
                        "train_parquet": "/content/work_f4/artifacts/features/feat_full_test_train.parquet",
                        "target_parquet": "/content/work_f4/artifacts/features/feat_full_test_target.parquet",
                    }
                }
            }
            (base_art / "feature_manifest.json").write_text(json.dumps(stale_fm, indent=2), encoding="utf-8")

            prepare_v5_prod_workspace(cfg, base_art, v5_oof, prod_art, prod_sub)

            self.assertEqual((base_art / "hist_stage_stats_manifest.json").read_text(encoding="utf-8"), orig_hm_txt)
            self.assertTrue(_stage_manifest_complete(prod_art, ["val_clean", "val_main", "full_test"]))
            rebased_hm = json.loads((prod_art / "hist_stage_stats_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                Path(rebased_hm["full_test"]["stage_w_wh"]),
                prod_art / "stage_snaps" / "stage_w_wh_full_test.parquet",
            )
            rebased_fm = json.loads((prod_art / "feature_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                Path(rebased_fm["splits"]["full_test"]["train_parquet"]),
                prod_art / "features" / "feat_full_test_train.parquet",
            )
            (prod_art / "stage_snaps" / "stage_w_wh_full_test.parquet").unlink()
            self.assertFalse(_stage_manifest_complete(prod_art, ["val_clean", "val_main", "full_test"]))

    def test_ensure_target_features_for_censoring_only_builds_missing(self) -> None:
        from unittest.mock import patch

        from scripts.run_v5_s4_prod import _ensure_target_features_for_censoring

        cfg = yaml.safe_load((ROOT / "configs" / "exp_v5_prod.yaml").read_text(encoding="utf-8"))
        req_keys = ("stage_w_wh", "stage_w_chnl", "stage_l_air", "stage_c_air", "stage_m_lgs_prvn", "stage_m_lgs")

        with tempfile.TemporaryDirectory() as tmp:
            prod_art = Path(tmp) / "prod_art"
            (prod_art / "features").mkdir(parents=True)
            (prod_art / "stage_snaps").mkdir(parents=True)
            pl.DataFrame({"w_fillcar_h": [1.0]}).write_parquet(prod_art / "stage_events_clean.parquet")
            (prod_art / "features" / "feat_full_test_target.parquet").write_bytes(b"ft")

            man = {}
            for sp in ("val_main", "full_test"):
                man[sp] = {}
                for k in req_keys:
                    p = prod_art / "stage_snaps" / f"{k}_{sp}.parquet"
                    p.write_bytes(b"snap")
                    man[sp][k] = str(p)
            (prod_art / "hist_stage_stats_manifest.json").write_text(json.dumps(man), encoding="utf-8")

            built_calls: list[list[str] | None] = []

            def _fake_run_features(_cfg: dict[str, Any], target_splits: list[str] | None = None) -> dict[str, Any]:
                built_calls.append(target_splits)
                return {}

            with patch("src.features.run_features", side_effect=_fake_run_features):
                need = _ensure_target_features_for_censoring(cfg, prod_art, ["val_main", "full_test"])
                self.assertEqual(need, ["val_main"])
                self.assertEqual(built_calls, [["val_main"]])

                built_calls.clear()
                (prod_art / "features" / "feat_full_test_target.parquet").unlink()
                need2 = _ensure_target_features_for_censoring(cfg, prod_art, ["val_main", "full_test"])
                self.assertEqual(need2, ["val_main", "full_test"])
                self.assertEqual(built_calls, [["val_main"], ["full_test"]])


if __name__ == "__main__":
    unittest.main()
