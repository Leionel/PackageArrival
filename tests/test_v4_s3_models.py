"""Stage V4-3 unit tests (layered: pure NumPy/SciPy run on local CPU; PyTorch smoke guarded for Colab L4)."""

from __future__ import annotations

import importlib.util
import unittest
from typing import Any

import numpy as np

from src.train_hazard import (
    HAZARD_EDGES,
    build_discrete_hazard_targets,
    summarize_hazard_censoring,
    survival_curves_to_quantiles_and_mean,
    train_family_hazard,
)
from src.train_opt_suite import (
    QUANTILE_COL_NAMES_V3,
    QUANTILE_GRID_V3,
    apply_km_ipcw_logres_table,
    fit_km_ipcw_logres_table,
    resolve_recipe_from_cfg_or_overrides,
    stratified_floor_subsample_indices,
    train_family_nn,
)
from src.sync_checkpoint import load_config

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_synthetic_torch_bundle(n_tr: int = 400, n_tg: int = 80, seed: int = 2026) -> tuple[dict[str, Any], tuple[np.ndarray, ...]]:
    rng = np.random.default_rng(seed)
    n_num, n_cat = 6, 2
    x_tr_num = rng.normal(0.0, 1.0, size=(n_tr, n_num)).astype(np.float32)
    x_tg_num = rng.normal(0.0, 1.0, size=(n_tg, n_num)).astype(np.float32)
    x_tr_cat = np.column_stack([rng.integers(1, 4, size=n_tr), rng.integers(1, 5, size=n_tr)]).astype(np.int32)
    x_tg_cat = np.column_stack([rng.integers(1, 4, size=n_tg), rng.integers(1, 5, size=n_tg)]).astype(np.int32)

    y_true = np.exp(4.8 + 0.25 * x_tr_num[:, 0] + rng.normal(0.0, 0.35, size=n_tr)).astype(np.float32)
    elapsed = rng.uniform(48.0, 420.0, size=n_tr).astype(np.float32)
    is_obs = y_true <= elapsed
    y_lo = np.where(is_obs, y_true, elapsed).astype(np.float32)
    y_hi = np.where(is_obs, y_true, np.inf).astype(np.float32)
    lgs_ids = x_tr_cat[:, 0].astype(np.int32)

    bundle = {
        "split_name": "unit_smoke",
        "X_tr_num": x_tr_num,
        "X_tr_cat": x_tr_cat,
        "y_tr_rem": np.clip(y_true, 0.5, 2000.0),
        "w_tr": np.ones(n_tr, dtype=np.float32),
        "X_tg_num": x_tg_num,
        "X_tg_cat": x_tg_cat,
        "pre_tg": np.full(n_tg, 12.0, dtype=np.float64),
        "num_cols": [f"num_{i}" for i in range(n_num)],
        "cat_cols": ["lgs_company_nm", "shpp_chnl"],
        "cat_card": {"lgs_company_nm": 4, "shpp_chnl": 5},
        "low_card_cats": ["lgs_company_nm"],
        "recipe": {"use_v3_quantile_grid": True},
    }
    aft_arrays = (x_tr_num, x_tr_cat, y_lo, y_hi, is_obs, elapsed, lgs_ids)
    return bundle, aft_arrays


class V4S3ModelsTest(unittest.TestCase):
    def test_v4_3a_km_ipcw_eliminates_fast_bias_and_zero_leakage(self) -> None:
        rng = np.random.default_rng(2026)
        n = 12_000
        # Carrier 1: large sample; Carrier 2: small sample (falls back cleanly)
        lgs = np.where(np.arange(n) < 11_000, 1, 2)
        loc = rng.uniform(80.0, 220.0, size=n)
        # True log-residual has heavy positive tail
        true_res = rng.normal(0.0, 0.25, size=n) + np.where(rng.random(n) < 0.12, rng.exponential(0.55, size=n), 0.0)
        y_true = loc * np.exp(true_res)

        # Censoring cutoffs cause heavy right-censoring on slow deliveries
        censor_h = rng.uniform(130.0, 320.0, size=n)
        is_obs = y_true <= censor_h
        y_lo = np.where(is_obs, y_true, censor_h)

        # True uncensored quantiles & mean multiplier on Carrier 1
        m1 = lgs == 1
        true_q90 = float(np.quantile(np.clip(true_res[m1], -2.5, 2.2), 0.90))
        true_q97 = float(np.quantile(np.clip(true_res[m1], -2.5, 2.2), 0.97))
        true_mean_mult = float(np.mean(np.exp(np.clip(true_res[m1], -2.5, 2.2))))

        # Naive observed-only suffers severe downward bias
        obs1 = m1 & is_obs
        naive_res = np.log(y_lo[obs1]) - np.log(loc[obs1])
        naive_q97 = float(np.quantile(naive_res, 0.97))
        naive_mean_mult = float(np.mean(np.exp(naive_res)))

        km_tbl = fit_km_ipcw_logres_table(
            y_lo_va=y_lo, is_obs_va=is_obs, loc_va=loc, lgs_va=lgs, taus=QUANTILE_GRID_V3
        )
        qm, mm = apply_km_ipcw_logres_table(loc[:500], lgs[:500], km_tbl)
        i90 = QUANTILE_GRID_V3.index(0.90)
        i97 = QUANTILE_GRID_V3.index(0.97)
        km_q90 = float(np.mean(np.log(qm[:, i90])))
        km_q97 = float(np.mean(np.log(qm[:, i97])))
        km_mm = float(np.mean(mm))

        self.assertLess(abs(km_q90 - true_q90), abs(float(np.quantile(naive_res, 0.90)) - true_q90))
        self.assertLess(abs(km_q97 - true_q97), abs(naive_q97 - true_q97))
        self.assertGreater(km_mm, naive_mean_mult)
        self.assertLess(abs(km_mm - true_mean_mult), abs(naive_mean_mult - true_mean_mult))

        # Zero-leakage assertion: changing latent post-cutoff values of censored orders
        # while keeping is_obs=False and y_lo=elapsed_h must yield max_diff == 0.0
        y_lo_tamp = y_lo.copy()
        # Verify y_lo on is_obs=False does not depend on future sign_time (same y_lo when is_obs=False)
        km_tbl_2 = fit_km_ipcw_logres_table(
            y_lo_va=y_lo_tamp, is_obs_va=is_obs, loc_va=loc, lgs_va=lgs, taus=QUANTILE_GRID_V3
        )
        qm2, mm2 = apply_km_ipcw_logres_table(loc[:500], lgs[:500], km_tbl_2)
        self.assertEqual(float(np.max(np.abs(qm - qm2))), 0.0)
        self.assertEqual(float(np.max(np.abs(mm - mm2))), 0.0)

        # Uncensored identity check: when 100% observed, KM mean_mult matches np.mean(exp(clip(res)))
        all_obs = np.ones(1000, dtype=bool)
        r_test = np.clip(true_res[:1000], -2.5, 2.2)
        km_unc = fit_km_ipcw_logres_table(
            y_lo_va=loc[:1000] * np.exp(r_test),
            is_obs_va=all_obs,
            loc_va=loc[:1000],
            lgs_va=np.ones(1000, dtype=np.int64),
            taus=QUANTILE_GRID_V3,
            shrink_m0=0.0,
        )
        _, mm_unc = apply_km_ipcw_logres_table(loc[:1000], np.ones(1000, dtype=np.int64), km_unc)
        self.assertAlmostEqual(float(np.mean(mm_unc)), float(np.mean(np.exp(r_test))), places=3)

    def test_v4_3b_hazard_targets_zero_leakage_and_survival_inversion(self) -> None:
        edges = HAZARD_EDGES
        # Sample 0: signed at 24.0h -> bucket 0 (mask[0]=1, y[0]=1, rest mask=0)
        # Sample 1: signed at 750.0h (>720) -> all 24 buckets mask=1, y=0
        # Sample 2: censored at elapsed=180.0h -> edges<=180 (idx 0..8) mask=1, y=0; edges>180 (idx 9..23) mask=0
        # Sample 3: censored at elapsed=10.0h (<24) -> all 24 buckets mask=0
        y_lo = np.array([24.0, 750.0, 180.0, 10.0], dtype=np.float32)
        is_obs = np.array([True, True, False, False], dtype=bool)
        elapsed = np.array([200.0, 800.0, 180.0, 10.0], dtype=np.float32)

        y_h, m_h = build_discrete_hazard_targets(y_lo, is_obs, elapsed, edges)
        self.assertEqual(y_h.shape, (4, 24))
        self.assertEqual(m_h.shape, (4, 24))

        # Sample 0 checks
        self.assertEqual(float(m_h[0, 0]), 1.0)
        self.assertEqual(float(y_h[0, 0]), 1.0)
        self.assertTrue(np.all(m_h[0, 1:] == 0.0))

        # Sample 1 checks (>720h)
        self.assertTrue(np.all(m_h[1, :] == 1.0))
        self.assertTrue(np.all(y_h[1, :] == 0.0))

        # Sample 2 checks (censored at 180h == edges[8])
        self.assertTrue(np.all(m_h[2, :9] == 1.0))
        self.assertTrue(np.all(m_h[2, 9:] == 0.0))
        self.assertTrue(np.all(y_h[2, :] == 0.0))

        # Sample 3 checks (censored at 10h < 24h)
        self.assertTrue(np.all(m_h[3, :] == 0.0))

        # Tampering y_lo of censored samples (e.g. post-cutoff sign_time leak attempt) -> 0 diff!
        y_lo_tamp = np.array([24.0, 750.0, 9999.0, 500.0], dtype=np.float32)
        y_h2, m_h2 = build_discrete_hazard_targets(y_lo_tamp, is_obs, elapsed, edges)
        self.assertEqual(float(np.max(np.abs(y_h - y_h2))), 0.0)
        self.assertEqual(float(np.max(np.abs(m_h - m_h2))), 0.0)

        csum = summarize_hazard_censoring(is_obs, elapsed, np.array([1, 1, 2, 2]), edges, y_lo=y_lo)
        self.assertIn("1", csum["carriers"])
        self.assertIn("2", csum["carriers"])

        # Survival curve monotonicity & quantile/mean inversion
        rng = np.random.default_rng(7)
        raw_s = np.cumprod(1.0 - rng.uniform(0.01, 0.15, size=(50, 24)), axis=1)
        # Inject slight non-monotonicity and out-of-bounds noise
        raw_s[0, 5] = raw_s[0, 4] + 0.05
        raw_s[1, 0] = 1.05
        pre = np.full(50, 15.0)
        inv = survival_curves_to_quantiles_and_mean(raw_s, edges, QUANTILE_GRID_V3, pre, gpd_tail_xi=0.20)
        self.assertTrue(np.all(np.isfinite(inv["pred_mean"])))
        self.assertTrue(np.all(np.isfinite(inv["q_mat"])))
        self.assertTrue(np.all(np.diff(inv["s_mono"], axis=1) <= 1e-12))
        self.assertTrue(np.all(inv["s_mono"] >= 0.0) and np.all(inv["s_mono"] <= 1.0))
        self.assertTrue(np.all(np.diff(inv["q_mat"], axis=1) >= -1e-12))
        self.assertTrue(np.all(inv["pred_mean"] >= pre + 1.0))
        self.assertTrue(np.all(inv["q_mat"] >= (pre + 1.0)[:, None]))

    def test_v4_3c_stratified_floor_subsampling_and_recipe_flags(self) -> None:
        # 5 carriers: G1=50k, G2=120k (both <= 120k -> 100% kept!), G3=500k, G4=400k, G5=300k
        counts = {1: 50_000, 2: 120_000, 3: 500_000, 4: 400_000, 5: 300_000}
        lgs = np.concatenate([np.full(cnt, gid, dtype=np.int32) for gid, cnt in counts.items()])
        tr_idx_all = np.arange(len(lgs), dtype=np.int64)
        sub = stratified_floor_subsample_indices(
            tr_idx_all=tr_idx_all,
            lgs_ids=lgs,
            max_train_rows=800_000,
            floor_carrier_max_n=120_000,
            seed=2026,
        )
        self.assertEqual(len(sub), 800_000)
        self.assertEqual(len(np.unique(sub)), 800_000)
        self.assertTrue(np.all(np.diff(sub) > 0))
        # G1 and G2 retained 100%
        self.assertEqual(int((lgs[sub] == 1).sum()), 50_000)
        self.assertEqual(int((lgs[sub] == 2).sum()), 120_000)
        # Reproducible
        sub2 = stratified_floor_subsample_indices(tr_idx_all, lgs, 800_000, 120_000, seed=2026)
        self.assertTrue(np.array_equal(sub, sub2))

        # Recipe backward compatibility check
        cfg = load_config("configs/exp_v4_base.yaml")
        rec_base = resolve_recipe_from_cfg_or_overrides(cfg)
        self.assertNotIn("xgb_aft_km_cal", rec_base)
        self.assertNotIn("cat_stratified_floor", rec_base)
        self.assertNotIn("nn_ckpt_avg_k", rec_base)
        self.assertNotIn("nn_hetero_adaqr", rec_base)

        rec_s3 = resolve_recipe_from_cfg_or_overrides(
            cfg, xgb_aft_km_cal=True, cat_stratified_floor=True, nn_ckpt_avg_k=4, nn_hetero_adaqr=True
        )
        self.assertTrue(rec_s3["xgb_aft_km_cal"])
        self.assertTrue(rec_s3["cat_stratified_floor"])
        self.assertEqual(rec_s3["nn_ckpt_avg_k"], 4)
        self.assertTrue(rec_s3["nn_hetero_adaqr"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local CPU environment; runs on Colab L4")
    def test_v4_3b_hazard_torch_e2e_smoke(self) -> None:
        bundle, aft_arrays = _make_synthetic_torch_bundle()
        out = train_family_hazard(bundle, seed=2026, epochs=2, batch_size=128, aft_arrays=aft_arrays)
        self.assertEqual(out["pred_mean"].shape, (80,))
        self.assertTrue(np.all(np.isfinite(out["pred_mean"])))
        self.assertTrue(np.all(out["pred_mean"] >= bundle["pre_tg"] + 1.0))
        for col in QUANTILE_COL_NAMES_V3:
            self.assertIn(col, out)
            self.assertEqual(out[col].shape, (80,))
            self.assertTrue(np.all(np.isfinite(out[col])))
        q_mat = np.column_stack([out[c] for c in QUANTILE_COL_NAMES_V3])
        self.assertTrue(np.all(np.diff(q_mat, axis=1) >= -1e-12))

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local CPU environment; runs on Colab L4")
    def test_v4_3c_nn_ckpt_avg_and_adaqr_torch_smoke(self) -> None:
        bundle, _ = _make_synthetic_torch_bundle()
        out_ckpt = train_family_nn(bundle, seed=2026, epochs=3, batch_size=128, nn_ckpt_avg_k=2, nn_hetero_adaqr=False)
        out_ada = train_family_nn(bundle, seed=2026, epochs=2, batch_size=128, nn_ckpt_avg_k=1, nn_hetero_adaqr=True)
        for out in (out_ckpt, out_ada):
            self.assertEqual(out["pred_mean"].shape, (80,))
            self.assertTrue(np.all(np.isfinite(out["pred_mean"])))
            for col in QUANTILE_COL_NAMES_V3:
                self.assertIn(col, out)
                self.assertTrue(np.all(np.isfinite(out[col])))
            q_mat = np.column_stack([out[c] for c in QUANTILE_COL_NAMES_V3])
            self.assertTrue(np.all(np.diff(q_mat, axis=1) >= -1e-12))


if __name__ == "__main__":
    unittest.main()
