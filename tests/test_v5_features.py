"""Unit and zero-leakage tests for Stage V5-1 features, G9 stage aux, and V5-2 model utilities."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.spatial_oof import (
    SPATIAL_STAGE_VALUES_V5,
    attach_forward_spatial_profiles,
    compute_causal_pkg_features,
)
from src.stage_agg import STAGE_VISIBLE_COLS
from src.v5_models import ANCHOR_TAUS_V5, _interp_anchors_log1p_to_v3, get_early_stop_mask
from src.v5_stage_aux import AUX_COLS, compute_stage_aux_causal_features


class V5FeaturesAndAuxTest(unittest.TestCase):
    def test_v5_causal_pkg_hash_and_repeat_prior_zero_leakage(self) -> None:
        t0 = datetime(2026, 8, 10, 10, 0, 0)
        t1 = datetime(2026, 8, 11, 10, 0, 0)
        t2 = datetime(2026, 8, 12, 10, 0, 0)
        pool = pl.DataFrame({
            "pkg_no": ["p0", "p1", "p2", "p_fut"],
            "shpp_post_no": [0, 0, 0, 0],  # Unseen in train encoding (<UNK>)
            "post_raw_hash": [123456789, 123456789, 123456789, 123456789],
            "stk_cate_tp_nm": [1, 1, 2, 1],
            "issue_time": [t0, t1, t1, t2],
            "pay_time": [t0, t1, t1, t2],
            "weight": [2.0, 3.0, 5.0, 999.0],
            "start_airport_cd": [2, 2, 2, 2],
            "end_airport_cd": [3, 3, 3, 3],
            "combine_flag": [1, 1, 1, 1],
        })
        tg = pool.filter(pl.col("pkg_no").is_in(["p1", "p2"])).select("pkg_no")
        out1, cols = compute_causal_pkg_features(pool, tg, 0, 0, 1, include_repeat_v5=True)
        pool_tamp = pool.with_columns(
            pl.when(pl.col("issue_time") >= t2).then(pl.lit(999999999, dtype=pl.Int64)).otherwise(pl.col("post_raw_hash")).alias("post_raw_hash"),
            pl.when(pl.col("issue_time") >= t2).then(pl.lit(88888.0)).otherwise(pl.col("weight")).alias("weight"),
        )
        out2, _ = compute_causal_pkg_features(pool_tamp, tg, 0, 0, 1, include_repeat_v5=True)
        for c in cols:
            np.testing.assert_allclose(out1[c].to_numpy(), out2[c].to_numpy(), rtol=0.0, atol=0.0)
        # p1 and p2 are at same issue_time=t1 after 1 prior row p0 at t0 => prior count must be 1 -> log1p(1)
        self.assertAlmostEqual(float(out1.filter(pl.col("pkg_no") == "p1")["post_hist_prior_cnt_log1p"][0]), np.log1p(1.0), places=5)
        self.assertGreater(float(out1.filter(pl.col("pkg_no") == "p1")["same_post_24h_cnt_log1p"][0]), 0.0)

    def test_v5_spatial_rec14_and_interactions_zero_future_leakage(self) -> None:
        old = datetime(2026, 8, 2)
        rec = datetime(2026, 8, 25)
        issue = datetime(2026, 9, 1, 14, 0, 0)
        cutoff = datetime(2026, 9, 3, 0, 0, 0)
        fut = datetime(2026, 9, 2, 12, 0, 0)

        keys = [
            "lgs_company_nm", "stk_cate_tp_nm", "mode_category", "operation_type", "shpp_chnl",
            "shpp_prvn_nm", "shpp_city_nm", "shpp_post_no", "start_airport_cd", "end_airport_cd",
            "business_tp", "route_cat", "weight",
        ]
        n = 6
        vals = {
            "pkg_no": [f"h{i}" for i in range(n)],
            "pre_issue_hours": [2.0] * n,
            "issue_time": [old, old, rec, rec, issue, old],
            "pay_time": [old, old, rec, rec, issue, old],
            "sign_time": [old, old, rec, rec, fut, cutoff],
            "y_rem_hours": [40.0, 42.0, 80.0, 84.0, 999.0, 777.0],
            **{k: [1] * n if k != "weight" else [2.0] * n for k in keys},
            **{s: [10.0] * n for s in SPATIAL_STAGE_VALUES_V5},
            **{c: [old, old, rec, rec, fut, cutoff] for c in set(STAGE_VISIBLE_COLS.values())},
        }
        history = pl.DataFrame(vals)
        targets = history.head(2).select("pkg_no", "pre_issue_hours", "issue_time", "pay_time", *keys).with_columns(
            pl.Series("pkg_no", ["tg_in", "tg_post"]),
            pl.Series("issue_time", [issue, datetime(2026, 9, 4, 8, 0, 0)]),
            pl.Series("pay_time", [issue, datetime(2026, 9, 4, 7, 0, 0)]),
        )
        changed_in = history.with_columns(
            pl.when(pl.col("sign_time") >= issue).then(5000.0).otherwise(pl.col("y_rem_hours")).alias("y_rem_hours"),
            pl.when(pl.col("sign_time") >= issue).then(4000.0).otherwise(pl.col("m_hub_h")).alias("m_hub_h"),
        )
        changed_cut = history.with_columns(
            pl.when(pl.col("sign_time") >= cutoff).then(5000.0).otherwise(pl.col("y_rem_hours")).alias("y_rem_hours"),
            pl.when(pl.col("sign_time") >= cutoff).then(4000.0).otherwise(pl.col("m_hub_h")).alias("m_hub_h"),
        )
        p_in_1, cols = attach_forward_spatial_profiles(targets.head(1), history, cutoff, "1w", include_post_oof=True, feature_version="v5")
        p_in_2, _ = attach_forward_spatial_profiles(targets.head(1), changed_in, cutoff, "1w", include_post_oof=True, feature_version="v5")
        p_cut_1, _ = attach_forward_spatial_profiles(targets.tail(1), history, cutoff, "1w", include_post_oof=True, feature_version="v5")
        p_cut_2, _ = attach_forward_spatial_profiles(targets.tail(1), changed_cut, cutoff, "1w", include_post_oof=True, feature_version="v5")
        self.assertIn("sp_lstart_rec14_p90", cols)
        self.assertIn("sp_lwm_mhub90", cols)
        self.assertIn("issue_wave_bin", cols)
        for c in cols:
            self.assertTrue(bool(p_in_1[c].is_finite().all()), f"non-finite in {c}")
            self.assertTrue(bool(p_cut_1[c].is_finite().all()), f"non-finite cut {c}")
            np.testing.assert_allclose(p_in_1[c].to_numpy(), p_in_2[c].to_numpy(), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(p_cut_1[c].to_numpy(), p_cut_2[c].to_numpy(), rtol=0.0, atol=0.0)

    def test_v5_stage_aux_weekly_causal_zero_leakage(self) -> None:
        rng = np.random.default_rng(2026)
        n_tr, n_tg = 120, 30
        base_dt = datetime(2026, 8, 1)
        cutoff = datetime(2026, 9, 3)

        tr_times = [base_dt + timedelta(days=int(i // 4)) for i in range(n_tr)]
        tg_times = [cutoff + timedelta(hours=int(i)) for i in range(n_tg)]

        df_tr = pl.DataFrame({
            "pkg_no": [f"tr_{i}" for i in range(n_tr)],
            "issue_time": tr_times,
            "lgs_company_nm": (rng.integers(1, 4, size=n_tr)).astype(np.int32),
            "f1": rng.normal(size=n_tr).astype(np.float32),
            "f2": rng.uniform(size=n_tr).astype(np.float32),
        })
        df_tg = pl.DataFrame({
            "pkg_no": [f"tg_{i}" for i in range(n_tg)],
            "issue_time": tg_times,
            "lgs_company_nm": (rng.integers(1, 4, size=n_tg)).astype(np.int32),
            "f1": rng.normal(size=n_tg).astype(np.float32),
            "f2": rng.uniform(size=n_tg).astype(np.float32),
        })
        # Stage completions happen >=3 days after issue; last week crosses cutoff
        df_hist = pl.DataFrame({
            "pkg_no": df_tr["pkg_no"],
            "w_send_h": rng.uniform(5.0, 40.0, size=n_tr).astype(np.float32),
            STAGE_VISIBLE_COLS["w_send_h"]: [t + timedelta(days=3) for t in tr_times],
            "l_linehaul_h": rng.uniform(10.0, 60.0, size=n_tr).astype(np.float32),
            "l_delay_h": rng.uniform(0.0, 10.0, size=n_tr).astype(np.float32),
            STAGE_VISIBLE_COLS["l_linehaul_h"]: [t + timedelta(days=4) for t in tr_times],
            "m_hub_h": rng.uniform(5.0, 50.0, size=n_tr).astype(np.float32),
            STAGE_VISIBLE_COLS["m_hub_h"]: [t + timedelta(days=5) for t in tr_times],
            "m_outsend_h": rng.uniform(5.0, 50.0, size=n_tr).astype(np.float32),
            STAGE_VISIBLE_COLS["m_outsend_h"]: [t + timedelta(days=6) for t in tr_times],
        })
        df_hist_tamp = df_hist.with_columns([
            pl.when(pl.col(STAGE_VISIBLE_COLS["m_hub_h"]) >= cutoff).then(9999.0).otherwise(pl.col("m_hub_h")).cast(pl.Float32).alias("m_hub_h"),
            pl.when(pl.col(STAGE_VISIBLE_COLS["m_outsend_h"]) >= cutoff).then(9999.0).otherwise(pl.col("m_outsend_h")).cast(pl.Float32).alias("m_outsend_h"),
        ])
        aux1_tr, aux1_tg = compute_stage_aux_causal_features(
            df_tr, df_tg, df_hist, cutoff, ["f1", "f2"], ["lgs_company_nm"], {"lgs_company_nm": 5},
            min_fit_rows=15, n_estimators=20, max_depth=3,
        )
        aux2_tr, aux2_tg = compute_stage_aux_causal_features(
            df_tr, df_tg, df_hist_tamp, cutoff, ["f1", "f2"], ["lgs_company_nm"], {"lgs_company_nm": 5},
            min_fit_rows=15, n_estimators=20, max_depth=3,
        )
        for c in AUX_COLS:
            self.assertTrue(bool(aux1_tg[c].is_finite().all()))
            np.testing.assert_allclose(aux1_tg[c].to_numpy(), aux2_tg[c].to_numpy(), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(aux1_tr[c].to_numpy(), aux2_tr[c].to_numpy(), rtol=0.0, atol=0.0)

    def test_v5_model_utils_interp_and_temporal_mask(self) -> None:
        anc = np.array([[20.0, 40.0, 60.0, 85.0, 100.0, 120.0, 160.0]], dtype=np.float64)
        q11 = _interp_anchors_log1p_to_v3(anc, ANCHOR_TAUS_V5, in_log_space=False)
        self.assertEqual(q11.shape, (1, 11))
        self.assertTrue(bool(np.all(np.diff(q11[0]) >= -1e-9)))

        bundle = {
            "y_tr_rem": np.ones(100, dtype=np.float32),
            "tr_pay_ts": np.arange(100, dtype=np.int64),
            "recipe": {"temporal_early_stop": True},
        }
        m = get_early_stop_mask(bundle, seed=2026, frac=0.10)
        self.assertEqual(int(m.sum()), 10)
        self.assertTrue(bool(np.all(m[-10:])))


if __name__ == "__main__":
    unittest.main()
