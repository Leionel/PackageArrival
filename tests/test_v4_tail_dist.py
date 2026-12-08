"""CPU-only unit tests for Stage V4-2b tail distribution & anchored isotonic layers."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.v4_tail_dist import (
    ACTION_DELTAS,
    QUANTILE_COLS,
    eval_anchored_isotonic,
    eval_pchip_gpd,
    eval_pure_pchip,
    fit_anchored_isotonic_model,
    fit_carrier_gpd_params,
)


def _make_sample_df(n_clean: int = 1000, n_main: int = 200, seed: int = 2026, tamper_main: str = "none") -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_clean + n_main
    lgs = np.array(["LSP_A" if i % 2 == 0 else "LSP_B" for i in range(n)])
    pre = rng.uniform(5.0, 15.0, size=n)
    q50 = pre + 140.0 + rng.uniform(0.0, 20.0, size=n)
    q_cols = {
        "pred_q50": q50,
        "pred_q75": q50 + 30.0,
        "pred_q85": q50 + 50.0,
        "pred_q90": q50 + 70.0,
        "pred_q93": q50 + 85.0,
        "pred_q95": q50 + 100.0,
        "pred_q965": q50 + 115.0,
        "pred_q97": q50 + 125.0,
        "pred_q98": q50 + 150.0,
        "pred_q988": q50 + 180.0,
        "pred_q994": q50 + 210.0,
    }
    mu = q50 - 5.0
    # Heavy-tailed draw above q95 for GPD MLE
    u = rng.uniform(0.0, 1.0, size=n)
    y = np.where(u <= 0.95, pre + 10.0 + u * 230.0, q_cols["pred_q95"] + 30.0 * ((1.0 - (u - 0.95) / 0.05) ** (-0.25) - 1.0))
    if tamper_main == "nan":
        y[n_clean:] = np.nan
    elif tamper_main == "extreme":
        y[n_clean:] = 1999.0
    t0 = q_cols["pred_q97"] + np.where(lgs == "LSP_A", 10.0, 35.0)
    pay_times = np.array([datetime(2026, 9, 3) + timedelta(days=int(i % 9)) for i in range(n)])
    df = pl.DataFrame({
        "pkg_no": [f"P_{i}" for i in range(n)],
        "lgs_company_nm": lgs.tolist(),
        "pre_issue_hours": pre,
        "y_total_hours": y,
        "pred_mean": mu,
        **q_cols,
    })
    mask = np.zeros(n, dtype=bool)
    mask[:n_clean] = True
    return df, mask, pay_times, t0


class V4TailDistTest(unittest.TestCase):
    def test_survival_monotonicity_bounds_and_boundary_continuity(self) -> None:
        df = pl.DataFrame({
            "pkg_no": ["A", "B", "C"],
            "lgs_company_nm": ["LSP_ZERO", "LSP_HEAVY", "LSP_DEGEN"],
            "pre_issue_hours": [10.0, 10.0, 10.0],
            "pred_mean": [150.0, 160.0, 140.0],
            "pred_q50": [150.0, 160.0, 140.0],
            "pred_q75": [180.0, 190.0, 170.0],
            "pred_q85": [200.0, 215.0, 185.0],
            "pred_q90": [220.0, 240.0, 200.0],
            "pred_q93": [235.0, 260.0, 205.0],
            "pred_q95": [250.0, 280.0, 210.0],
            "pred_q965": [265.0, 305.0, 210.0],
            "pred_q97": [275.0, 320.0, 210.0],
            "pred_q98": [295.0, 360.0, 210.0],  # q98 == q95 degenerate case!
            "pred_q988": [315.0, 400.0, 210.0],
            "pred_q994": [335.0, 450.0, 210.0],
        })
        gpd_params = {
            "xi_global": 0.20,
            "carriers": {
                "LSP_ZERO": {"xi": 0.0},
                "LSP_HEAVY": {"xi": 0.30},
                "LSP_DEGEN": {"xi": 0.25},
            },
        }
        grid = np.linspace(5.0, 800.0, 200)
        for idx_pkg in range(3):
            df_one = df.slice(idx_pkg, 1)
            df_rep = pl.concat([df_one] * len(grid))
            s_gpd, mae_gpd = eval_pchip_gpd(df_rep, grid, gpd_params)
            s_pure, mae_pure = eval_pure_pchip(df_rep, grid)
            for name, s_arr, mae_arr in [("gpd", s_gpd, mae_gpd), ("pure", s_pure, mae_pure)]:
                self.assertTrue(np.all(np.isfinite(s_arr)), name)
                self.assertTrue(np.all(np.isfinite(mae_arr)), name)
                self.assertTrue(np.all((s_arr >= 0.0) & (s_arr <= 1.0)), name)
                self.assertTrue(np.all(np.diff(s_arr) <= 1e-12), f"{name} non-monotonic for row {idx_pkg}")

        # Boundary continuity at q95 and floor
        q95_vals = df["pred_q95"].to_numpy()
        s_left, _ = eval_pchip_gpd(df, q95_vals - 1e-7, gpd_params)
        s_right, _ = eval_pchip_gpd(df, q95_vals + 1e-7, gpd_params)
        np.testing.assert_allclose(s_left, 0.05, atol=1e-5)
        np.testing.assert_allclose(s_right, 0.05, atol=1e-5)

        floor_vals = df["pre_issue_hours"].to_numpy() + 1.0
        s_fl_l, _ = eval_pchip_gpd(df, floor_vals - 1e-7, gpd_params)
        s_fl_r, _ = eval_pchip_gpd(df, floor_vals + 1e-7, gpd_params)
        np.testing.assert_allclose(s_fl_l, 1.0, atol=1e-5)
        np.testing.assert_allclose(s_fl_r, 1.0, atol=1e-5)

    def test_expected_mae_matches_trapezoid_grid(self) -> None:
        df = pl.DataFrame({
            "pkg_no": ["P0", "P1", "P2", "P3"],
            "lgs_company_nm": ["LSP_ZERO", "LSP_MOD", "LSP_HEAVY", "LSP_HEAVY"],
            "pre_issue_hours": [10.0, 12.0, 8.0, 15.0],
            "pred_mean": [145.0, 175.0, 210.0, 190.0],
            "pred_q50": [150.0, 170.0, 200.0, 185.0],
            "pred_q75": [180.0, 205.0, 245.0, 220.0],
            "pred_q85": [200.0, 230.0, 280.0, 250.0],
            "pred_q90": [220.0, 255.0, 315.0, 280.0],
            "pred_q93": [235.0, 275.0, 345.0, 305.0],
            "pred_q95": [250.0, 295.0, 375.0, 330.0],
            "pred_q965": [265.0, 320.0, 410.0, 360.0],
            "pred_q97": [275.0, 335.0, 435.0, 380.0],
            "pred_q98": [295.0, 370.0, 490.0, 425.0],
            "pred_q988": [315.0, 405.0, 550.0, 470.0],
            "pred_q994": [335.0, 450.0, 620.0, 520.0],
        })
        gpd_params = {
            "xi_global": 0.25,
            "carriers": {"LSP_ZERO": {"xi": 0.0}, "LSP_MOD": {"xi": 0.20}, "LSP_HEAVY": {"xi": 0.35}},
        }
        # Test points spanning below floor, body [floor..q95], and far tail > q95
        t_test = np.array([5.0, 185.0, 340.0, 500.0], dtype=np.float64)
        _, mae_gpd = eval_pchip_gpd(df, t_test, gpd_params)
        _, mae_pure = eval_pure_pchip(df, t_test)

        # Verify against ultra-dense piecewise numerical quadrature with np.trapezoid
        for idx_pkg in range(4):
            df_one = df.slice(idx_pkg, 1)
            t0 = float(t_test[idx_pkg])
            mu = float(df_one["pred_mean"][0])
            q95 = float(df_one["pred_q95"][0])
            # Multi-zone dense grid up to very far tail (tail mass past 1e6 is < 1e-10 for xi <= 0.35)
            y_grid = np.unique(np.concatenate([
                np.linspace(t0, max(t0, q95 + 300.0), 15000),
                np.geomspace(max(t0 + 1.0, q95 + 300.0), max(t0 + 2.0, q95 + 80000.0), 8000),
            ]))
            df_grid = pl.concat([df_one] * len(y_grid))
            s_gpd_grid, _ = eval_pchip_gpd(df_grid, y_grid, gpd_params)
            s_pure_grid, _ = eval_pure_pchip(df_grid, y_grid)
            num_mae_gpd = t0 - mu + 2.0 * float(np.trapezoid(s_gpd_grid, y_grid))
            num_mae_pure = t0 - mu + 2.0 * float(np.trapezoid(s_pure_grid, y_grid))
            self.assertAlmostEqual(float(mae_gpd[idx_pkg]), num_mae_gpd, delta=1e-3)
            self.assertAlmostEqual(float(mae_pure[idx_pkg]), num_mae_pure, delta=1e-3)

    def test_zero_leakage_from_unmasked_future_window(self) -> None:
        df_c, mask_c, pt_c, t0_c = _make_sample_df(tamper_main="none")
        df_n, mask_n, pt_n, t0_n = _make_sample_df(tamper_main="nan")
        df_e, mask_e, pt_e, t0_e = _make_sample_df(tamper_main="extreme")

        gpd_c = fit_carrier_gpd_params(df_c, mask=mask_c)
        gpd_n = fit_carrier_gpd_params(df_n, mask=mask_n)
        gpd_e = fit_carrier_gpd_params(df_e, mask=mask_e)
        self.assertEqual(gpd_c, gpd_n)
        self.assertEqual(gpd_c, gpd_e)

        iso_c = fit_anchored_isotonic_model(df_c, t0_c, pt_c, mask=mask_c)
        iso_n = fit_anchored_isotonic_model(df_n, t0_n, pt_n, mask=mask_n)
        iso_e = fit_anchored_isotonic_model(df_e, t0_e, pt_e, mask=mask_e)
        self.assertEqual(iso_c, iso_n)
        self.assertEqual(iso_c, iso_e)

        # Verify monotonicity across action grid for anchored model
        df_sub = df_c.slice(0, 50)
        t0_sub = t0_c[:50]
        prev_on = np.zeros(50)
        prev_sv = np.zeros(50)
        for d in ACTION_DELTAS:
            pon, psv = eval_anchored_isotonic(df_sub, t0_sub, iso_c, delta=d)
            self.assertTrue(np.all(pon >= prev_on - 1e-12))
            self.assertTrue(np.all(psv >= prev_sv - 1e-12))
            self.assertTrue(np.all(psv >= pon - 1e-12))
            prev_on, prev_sv = pon, psv

        # Check eval outputs identical on clean slice when future rows were tampered
        s_c, m_c = eval_pchip_gpd(df_c.slice(0, 1000), t0_c[:1000], gpd_c)
        s_e, m_e = eval_pchip_gpd(df_e.slice(0, 1000), t0_e[:1000], gpd_e)
        self.assertEqual(float(np.max(np.abs(s_c - s_e))), 0.0)
        self.assertEqual(float(np.max(np.abs(m_c - m_e))), 0.0)


if __name__ == "__main__":
    unittest.main()
