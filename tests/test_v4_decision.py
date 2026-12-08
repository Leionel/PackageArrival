"""CPU-only unit tests for Stage V4-2c three independent decision controls."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.calibrate import apply_calibrator, fit_calibrator
from src.v4_tail_dist import fit_carrier_gpd_params
from src.v4_decision import (
    apply_iso_density_bucket_calibrator,
    apply_wip_pid_tightening,
    assign_buckets,
    compute_5fam_divergence,
    compute_day_block_targets,
    compute_nex_crc_weights,
    compute_wip_aging_pid_signals,
    enforce_empirical_safety_floor,
    fit_bucket_spec,
    fit_iso_density_bucket_calibrator,
    fit_v10_emp_calibrator_with_controls,
)


def _metric_cal_cfg() -> tuple[dict, dict]:
    metric_cfg = {
        "ontime_target": 0.90,
        "severe_hours": 24.0,
        "severe_limit": 0.03,
        "penalty_weight_per_pct": 5.0,
    }
    cal_cfg = {
        "z_score": 3.0,
        "min_carrier_samples_for_envelope": 2000,
        "max_target_ontime": 0.945,
        "min_target_severe": 0.012,
        "min_ontime_margin": 0.015,
        "min_severe_margin": 0.010,
        "min_rem_hours": 1.0,
        "max_pred_hours": 2160.0,
        "carrier_shrinkage": 0.6,
        "large_carrier_severe_margin": 0.007,
    }
    return metric_cfg, cal_cfg


class V4DecisionTest(unittest.TestCase):
    def test_nex_crc_weights_bounds_kish_and_equivalence(self) -> None:
        rng = np.random.default_rng(2026)
        n = 600
        t0 = datetime(2026, 9, 3, 0, 0, 0)
        df_cal = pl.DataFrame({
            "pkg_no": [f"C_{i}" for i in range(n)],
            "lgs_company_nm": ["LSP_A" if i < 300 else "LSP_B" for i in range(n)],
            "shpp_chnl": [1 if (i % 10 != 0) else 2 for i in range(n)],
            "start_airport_cd": [3 for _ in range(n)],
            "pay_time": [t0 + timedelta(days=int(i % 9)) for i in range(n)],
            "pre_issue_hours": np.full(n, 10.0),
            "y_total_hours": 200.0 + rng.normal(0.0, 20.0, size=n),
            "pred_mean": np.full(n, 200.0),
            "pred_q90": np.full(n, 225.0),
            "pred_q95": np.full(n, 235.0),
            "pred_q97": np.full(n, 245.0),
            "pred_q98": np.full(n, 255.0),
        })
        # Target shifts chnl=2 from 10% to 90% in LSP_A (strong shift -> ratio hits clip bounds)
        df_tg_shift = pl.DataFrame({
            "lgs_company_nm": ["LSP_A"] * 300 + ["LSP_B"] * 300,
            "shpp_chnl": [2 if i < 270 else 1 for i in range(300)] + [1 if (i % 10 != 0) else 2 for i in range(300)],
            "start_airport_cd": [3] * 600,
            "y_total_hours": np.full(600, np.nan),  # NaN labels on target must never leak
        })
        w_sh, kish = compute_nex_crc_weights(df_cal, df_tg_shift, rho=1.0, cov_cols=("shpp_chnl",))
        # Before carrier mean-normalization, LSP_B is identical -> all weights == 1.0
        np.testing.assert_allclose(w_sh[300:], 1.0, atol=1e-12)
        # Check clip ratio bounds relative to carrier mean in LSP_A (max/min ratio <= 3.5 / 0.35 = 10.0)
        self.assertLessEqual(float(np.max(w_sh[:300]) / np.min(w_sh[:300])), 10.0 + 1e-9)
        self.assertLessEqual(kish["LSP_A"]["n_eff_kish"], 300.0)
        self.assertAlmostEqual(kish["LSP_B"]["n_eff_kish"], 300.0, places=2)

        # Identical target distribution & rho=1.0 must match fit_calibrator(..., method="v10_emp")
        w_eq, _ = compute_nex_crc_weights(df_cal, df_cal, rho=1.0, cov_cols=("shpp_chnl",))
        np.testing.assert_allclose(w_eq, 1.0, atol=1e-12)
        metric_cfg, cal_cfg = _metric_cal_cfg()
        test_counts = {"LSP_A": 300, "LSP_B": 300}
        cal_ref = fit_calibrator(df_cal, test_counts, metric_cfg, cal_cfg, method="v10_emp", kappa=0.6, mega_sev_margin=0.007)
        cal_ctl = fit_v10_emp_calibrator_with_controls(df_cal, test_counts, metric_cfg, cal_cfg)
        np.testing.assert_allclose(apply_calibrator(df_cal, cal_ref), apply_calibrator(df_cal, cal_ctl), atol=1e-6)

        # Tampering target y_total_hours has zero effect on weights
        df_tg_ext = df_tg_shift.with_columns(pl.lit(9999.0).alias("y_total_hours"))
        w_sh2, kish2 = compute_nex_crc_weights(df_cal, df_tg_ext, rho=0.95, cov_cols=("shpp_chnl",))
        np.testing.assert_allclose(w_sh2, compute_nex_crc_weights(df_cal, df_tg_shift, rho=0.95, cov_cols=("shpp_chnl",))[0], atol=0.0)
        self.assertEqual(kish2["LSP_A"]["n_eff_kish"], compute_nex_crc_weights(df_cal, df_tg_shift, rho=0.95, cov_cols=("shpp_chnl",))[1]["LSP_A"]["n_eff_kish"])

    def test_day_block_variance_and_bounds(self) -> None:
        t0 = datetime(2026, 9, 3, 0, 0, 0)
        rows = []
        # 8 days: LSP_STABLE has constant ~2% severe breach every day;
        # LSP_VOLATILE oscillates between 0% and 8% severe breach across days.
        for d in range(8):
            for i in range(100):
                rows.append({
                    "lgs_company_nm": "LSP_STABLE",
                    "pay_time": t0 + timedelta(days=d),
                    "y_total_hours": 250.0 if i < 2 else 180.0,
                })
                sv_count = 0 if d % 2 == 0 else 8
                rows.append({
                    "lgs_company_nm": "LSP_VOLATILE",
                    "pay_time": t0 + timedelta(days=d),
                    "y_total_hours": 250.0 if i < sv_count else 180.0,
                })
        df = pl.DataFrame(rows)
        t0_arr = np.full(df.height, 200.0)
        metric_cfg, cal_cfg = _metric_cal_cfg()
        targets = compute_day_block_targets(
            df, t0_arr, df["pay_time"], {"LSP_STABLE": 5000, "LSP_VOLATILE": 5000},
            metric_cfg, cal_cfg, k_r=1.5, k_s=1.5, r_bounds=(0.908, 0.945), s_bounds=(0.012, 0.026),
        )
        self.assertAlmostEqual(targets["LSP_STABLE"]["d_eff"], 8.0, places=2)
        self.assertEqual(targets["LSP_STABLE"]["sigma_day_s"], 0.0)
        self.assertEqual(targets["LSP_STABLE"]["s_star"], 0.026)  # Released to s_max
        self.assertGreater(targets["LSP_VOLATILE"]["sigma_day_s"], 0.03)
        self.assertLess(targets["LSP_VOLATILE"]["s_star"], targets["LSP_STABLE"]["s_star"])
        self.assertGreaterEqual(targets["LSP_VOLATILE"]["s_star"], 0.012)
        self.assertGreaterEqual(targets["LSP_VOLATILE"]["r_star"], 0.908)
        self.assertLessEqual(targets["LSP_VOLATILE"]["r_star"], 0.945)

    def test_wip_pid_causal_cutoff_and_one_way_tightening(self) -> None:
        t_c = datetime(2026, 9, 12, 0, 0, 0)
        rows = []
        ev_rows = []
        # Build prior week cohort [t_c-17d, t_c-12d) (10% unsigned at t_c-7d) and
        # current cohort [t_c-10d, t_c-5d) (30% unsigned at t_c -> +0.20 aging jump for LSP_BAD, 0% jump for LSP_GOOD)
        for i in range(100):
            # Prior week
            p_prev = t_c - timedelta(days=15)
            rows.append({
                "pkg_no": f"PREV_BAD_{i}",
                "lgs_company_nm_str": "LSP_BAD",
                "pay_time": p_prev,
                "sign_time": (t_c - timedelta(days=6)) if i < 10 else (t_c - timedelta(days=9)),
            })
            rows.append({
                "pkg_no": f"PREV_GOOD_{i}",
                "lgs_company_nm_str": "LSP_GOOD",
                "pay_time": p_prev,
                "sign_time": (t_c - timedelta(days=6)) if i < 20 else (t_c - timedelta(days=9)),
            })
            # Current week
            p_cur = t_c - timedelta(days=8)
            rows.append({
                "pkg_no": f"CUR_BAD_{i}",
                "lgs_company_nm_str": "LSP_BAD",
                "pay_time": p_cur,
                "sign_time": (t_c + timedelta(days=3)) if i < 30 else (t_c - timedelta(days=1)),
            })
            rows.append({
                "pkg_no": f"CUR_GOOD_{i}",
                "lgs_company_nm_str": "LSP_GOOD",
                "pay_time": p_cur,
                "sign_time": (t_c + timedelta(days=3)) if i < 10 else (t_c - timedelta(days=1)),
            })
            # Linehaul events
            ev_rows.append({"pkg_no": f"PREV_BAD_{i}", "l_linehaul_h": 40.0, "l_linehaul_h_known_at": t_c - timedelta(days=6)})
            ev_rows.append({"pkg_no": f"CUR_BAD_{i}", "l_linehaul_h": 80.0, "l_linehaul_h_known_at": t_c - timedelta(days=2)})
            ev_rows.append({"pkg_no": f"PREV_GOOD_{i}", "l_linehaul_h": 40.0, "l_linehaul_h_known_at": t_c - timedelta(days=6)})
            ev_rows.append({"pkg_no": f"CUR_GOOD_{i}", "l_linehaul_h": 35.0, "l_linehaul_h_known_at": t_c - timedelta(days=2)})

        # Add future post-cutoff orders that MUST be completely ignored
        for i in range(50):
            rows.append({
                "pkg_no": f"FUT_{i}",
                "lgs_company_nm_str": "LSP_GOOD",
                "pay_time": t_c + timedelta(hours=i),
                "sign_time": t_c + timedelta(days=10),
            })
            ev_rows.append({"pkg_no": f"FUT_{i}", "l_linehaul_h": 9999.0, "l_linehaul_h_known_at": t_c + timedelta(hours=1)})

        df_tr = pl.DataFrame(rows)
        df_ev = pl.DataFrame(ev_rows)
        sig_clean = compute_wip_aging_pid_signals(df_tr, df_ev, t_c)

        # Tamper post-cutoff sign_time (still >= t_c) and post-cutoff linehaul events -> 0 diff!
        df_tr_tamp = df_tr.with_columns([
            pl.when(pl.col("sign_time") >= t_c).then(pl.lit(t_c + timedelta(days=99))).otherwise(pl.col("sign_time")).alias("sign_time"),
        ])
        df_ev_tamp = df_ev.with_columns([
            pl.when(pl.col("l_linehaul_h_known_at") >= t_c).then(pl.lit(12345.0)).otherwise(pl.col("l_linehaul_h")).alias("l_linehaul_h"),
        ])
        sig_tamp = compute_wip_aging_pid_signals(df_tr_tamp, df_ev_tamp, t_c)
        self.assertEqual(sig_clean, sig_tamp)

        self.assertAlmostEqual(sig_clean["LSP_BAD"]["delta_wip_aging"], 0.20, places=4)
        self.assertAlmostEqual(sig_clean["LSP_BAD"]["delta_lh_p90"], 40.0, places=3)
        self.assertAlmostEqual(sig_clean["LSP_GOOD"]["delta_wip_aging"], -0.10, places=4)
        self.assertAlmostEqual(sig_clean["LSP_GOOD"]["delta_lh_p90"], -5.0, places=3)

        _, cal_cfg = _metric_cal_cfg()
        base_targets = {
            "LSP_BAD": {"r_star": 0.915, "s_star": 0.020},
            "LSP_GOOD": {"r_star": 0.915, "s_star": 0.020},
        }
        adj = apply_wip_pid_tightening(base_targets, sig_clean, cal_cfg)
        # LSP_BAD tightened one-way
        self.assertLess(adj["LSP_BAD"]["s_star"], 0.020)
        self.assertGreater(adj["LSP_BAD"]["r_star"], 0.915)
        # LSP_GOOD negative signals MUST NOT relax targets
        self.assertEqual(adj["LSP_GOOD"]["s_star"], 0.020)
        self.assertEqual(adj["LSP_GOOD"]["r_star"], 0.915)

    def test_iso_density_buckets_fallback_floor_and_zero_leakage(self) -> None:
        rng = np.random.default_rng(123)
        # Carrier A: 12,000 samples (>= 10,000 -> B=4), Carrier B: 1,500 samples (< 10,000 -> B=1)
        n_a, n_b = 12000, 1500
        n = n_a + n_b
        lgs = np.array(["LSP_A"] * n_a + ["LSP_B"] * n_b)
        pre = np.full(n, 20.0)
        q50 = rng.uniform(100.0, 140.0, size=n)
        # Create wide-tail vs tight-tail variance + risky channel
        ch = np.where((np.arange(n) % 4) == 0, 2, 1)
        spread = np.where(ch == 2, 70.0, 25.0) + rng.uniform(0.0, 15.0, size=n)
        q75 = q50 + 0.35 * spread
        q85 = q50 + 0.55 * spread
        q90 = q50 + 0.72 * spread
        q93 = q50 + 0.85 * spread
        q95 = q50 + 1.00 * spread
        q965 = q50 + 1.15 * spread
        q97 = q50 + 1.25 * spread
        q98 = q50 + 1.45 * spread
        q988 = q50 + 1.65 * spread
        q994 = q50 + 1.90 * spread
        mu = q50 + 0.15 * spread
        # Synthetic realized delivery times matching heavy right tail on ch=2
        y = q50 + rng.normal(0.0, 0.25 * spread) + np.where(rng.random(n) < np.where(ch == 2, 0.06, 0.015), 2.2 * spread, 0.0)
        y = np.maximum(y, pre + 2.0)
        # Make ch=2 risky with higher q95..q98 concentration near T0+24 (t0=q90 on ch=2 vs t0=q994 on ch=1)
        t0 = np.where(ch == 2, q90, q994)
        t0 = np.maximum(t0, pre + 1.5)
        t0[n_a] = pre[n_a] + 1.2

        df_fit = pl.DataFrame({
            "pkg_no": [f"P_{i}" for i in range(n)],
            "lgs_company_nm": lgs,
            "pre_issue_hours": pre,
            "y_total_hours": y,
            "pred_mean": mu,
            "pred_q50": q50,
            "pred_q75": q75,
            "pred_q85": q85,
            "pred_q90": q90,
            "pred_q93": q93,
            "pred_q95": q95,
            "pred_q965": q965,
            "pred_q97": q97,
            "pred_q98": q98,
            "pred_q988": q988,
            "pred_q994": q994,
        })
        std_5fam_fit = np.where(ch == 2, 12.0, 2.0)

        # Verify compute_5fam_divergence helper works on family dictionary
        div_check = compute_5fam_divergence({f: df_fit for f in ("xgb", "xgb_log", "xgb_aft", "nn", "cat")})
        self.assertEqual(div_check.shape, (n,))
        np.testing.assert_allclose(div_check, 0.0, atol=1e-12)

        spec = fit_bucket_spec(df_fit, t0, std_5fam_fit, ch, n_buckets=4, min_carrier_samples=10000)
        self.assertEqual(spec["carriers"]["LSP_A"]["n_buckets"], 4)
        self.assertEqual(spec["carriers"]["LSP_B"]["n_buckets"], 1)
        self.assertEqual(spec["carriers"]["LSP_B"]["edges"], [])

        b_fit = assign_buckets(df_fit, std_5fam_fit, ch, spec)
        self.assertTrue(np.all(b_fit[n_a:] == 0))
        self.assertEqual(set(b_fit[:n_a].tolist()), {0, 1, 2, 3})

        gpd_params = fit_carrier_gpd_params(df_fit)
        base_targets = {
            "LSP_A": {"r_star": 0.945, "s_star": 0.015},
            "LSP_B": {"r_star": 0.920, "s_star": 0.020},
        }

        # Target dataframe with NaN labels vs tampered extreme labels -> max_diff == 0.0
        df_tg_nan = df_fit.slice(0, 2000).with_columns(pl.lit(float("nan")).alias("y_total_hours"))
        df_tg_tamp = df_fit.slice(0, 2000).with_columns(pl.lit(9999.0).alias("y_total_hours"))
        t0_tg = t0[:2000].copy()
        t0_tg[0] = pre[0] + 1.1  # Force floor clipping when Delta < 0
        std_tg = std_5fam_fit[:2000]
        ch_tg = ch[:2000]

        for solver in ("slsqp", "discrete"):
            cal_nan = fit_iso_density_bucket_calibrator(
                df_fit, t0, std_5fam_fit, ch, gpd_params, base_targets,
                n_buckets=4, solver=solver, rate_anchor="cal_emp_anchored", eta=0.01,
                df_target_cov=df_tg_nan, t0_target=t0_tg, std_5fam_target=std_tg, target_ch=ch_tg,
            )
            cal_tamp = fit_iso_density_bucket_calibrator(
                df_fit, t0, std_5fam_fit, ch, gpd_params, base_targets,
                n_buckets=4, solver=solver, rate_anchor="cal_emp_anchored", eta=0.01,
                df_target_cov=df_tg_tamp, t0_target=t0_tg, std_5fam_target=std_tg, target_ch=ch_tg,
            )
            self.assertEqual(cal_nan["bucket_spec"], cal_tamp["bucket_spec"])
            self.assertEqual(cal_nan["carrier_deltas"], cal_tamp["carrier_deltas"])

            pred_nan = apply_iso_density_bucket_calibrator(df_tg_nan, t0_tg, std_tg, ch_tg, cal_nan)
            pred_tamp = apply_iso_density_bucket_calibrator(df_tg_tamp, t0_tg, std_tg, ch_tg, cal_tamp)
            self.assertEqual(float(np.max(np.abs(pred_nan - pred_tamp))), 0.0)
            self.assertTrue(np.all(pred_nan >= pre[:2000] + 1.0))

            # High-risk bucket (bucket 3) must receive >= shift of lowest-risk bucket (bucket 0)
            d_a = cal_nan["carrier_deltas"]["LSP_A"]
            self.assertGreaterEqual(d_a[-1], d_a[0])

        # Verify physical floor clipping explicitly when forcing large negative shift
        cal_neg = dict(cal_nan)
        cal_neg["carrier_deltas"] = {**cal_nan["carrier_deltas"], "LSP_A": [-50.0, -50.0, -50.0, -50.0]}
        pred_neg = apply_iso_density_bucket_calibrator(df_tg_nan, t0_tg, std_tg, ch_tg, cal_neg)
        self.assertTrue(np.all(pred_neg >= pre[:2000] + 1.0))

    def test_enforce_empirical_safety_floor(self) -> None:
        rng = np.random.default_rng(2026)
        n_bad, n_good = 1000, 1000
        n = n_bad + n_good
        lgs = np.array(["LSP_BAD"] * n_bad + ["LSP_GOOD"] * n_good)
        pre = np.full(n, 20.0)
        ch = np.where((np.arange(n) % 2) == 0, 1, 2)
        std = np.where((np.arange(n) % 3) == 0, 8.0, 2.0)

        t0 = np.full(n, 100.0)
        # Put a few samples near physical floor to verify floor protection when deltas < 0
        t0[0] = pre[0] + 0.2
        y = np.full(n, 95.0)
        # LSP_BAD: 4% with severe miss (+30h over t0+delta -> >24h) and 11% late (> t0+delta)
        y[10:50] = 132.0   # 40/1000 = 4.0% severe miss (also late)
        y[50:120] = 106.0  # additional 70/1000 late -> total 11% late -> r_0 = 0.89
        # LSP_GOOD: comfortably compliant (1% severe miss, 4% late -> r_0 = 0.96, s_0 = 0.01)
        y[n_bad : n_bad + 10] = 132.0
        y[n_bad + 10 : n_bad + 40] = 103.0

        df_fit = pl.DataFrame({
            "pkg_no": [f"E_{i}" for i in range(n)],
            "lgs_company_nm": lgs,
            "pre_issue_hours": pre,
            "y_total_hours": y,
            "pred_q50": t0 - 15.0 + rng.uniform(-2.0, 2.0, size=n),
            "pred_q90": t0,
            "pred_q97": t0 + 10.0 + std,
        })
        spec = fit_bucket_spec(df_fit, t0, std, ch, n_buckets=4, min_carrier_samples=500)
        old_bad_deltas = [-2.0, -0.5, 1.0, 3.0]
        old_good_deltas = [-1.0, 0.0, 1.5, 4.0]
        bcal_in = {
            "method": "iso_density_bucket",
            "n_buckets": 4,
            "min_rem_hours": 1.0,
            "max_pred_hours": 2160.0,
            "bucket_spec": spec,
            "carrier_deltas": {
                "LSP_BAD": list(old_bad_deltas),
                "LSP_GOOD": list(old_good_deltas),
            },
            "carrier_diagnostics": {
                "LSP_BAD": {"bucket_counts": [250, 250, 250, 250], "deltas": list(old_bad_deltas)},
                "LSP_GOOD": {"bucket_counts": [250, 250, 250, 250], "deltas": list(old_good_deltas)},
            },
        }

        bcal_out = enforce_empirical_safety_floor(
            df_fit=df_fit,
            t0_fit=t0,
            std_5fam_fit=std,
            ch_fit=ch,
            bucket_cal=bcal_in,
            ontime_floor=0.905,
            severe_ceiling=0.027,
            severe_hours=24.0,
        )

        # Input must not be mutated
        self.assertEqual(bcal_in["carrier_deltas"]["LSP_BAD"], old_bad_deltas)

        # Compliant carrier untouched
        self.assertEqual(bcal_out["carrier_diagnostics"]["LSP_GOOD"]["emp_guard_shift_h"], 0.0)
        self.assertEqual(bcal_out["carrier_deltas"]["LSP_GOOD"], old_good_deltas)

        # Violating carrier shifted uniformly upward to satisfy both targets
        shift_bad = bcal_out["carrier_diagnostics"]["LSP_BAD"]["emp_guard_shift_h"]
        self.assertGreater(shift_bad, 0.0)
        new_bad_deltas = np.asarray(bcal_out["carrier_deltas"]["LSP_BAD"], dtype=np.float64)
        np.testing.assert_allclose(
            np.diff(new_bad_deltas),
            np.diff(np.asarray(old_bad_deltas, dtype=np.float64)),
            atol=1e-9,
        )

        pred = apply_iso_density_bucket_calibrator(df_fit, t0, std, ch, bcal_out)
        self.assertTrue(np.all(pred >= pre + 1.0))
        y_bad, p_bad = y[:n_bad], pred[:n_bad]
        self.assertGreaterEqual(float(np.mean(y_bad <= p_bad)), 0.905)
        self.assertLessEqual(float(np.mean((y_bad - p_bad) > 24.0)), 0.027)
        self.assertGreaterEqual(bcal_out["carrier_diagnostics"]["LSP_BAD"]["r_emp_after"], 0.905)
        self.assertLessEqual(bcal_out["carrier_diagnostics"]["LSP_BAD"]["s_emp_after"], 0.027)

        # Minimality: stepping back by 0.01h breaks at least one threshold
        bcal_tighter = {
            **bcal_out,
            "carrier_deltas": {
                **bcal_out["carrier_deltas"],
                "LSP_BAD": [d - 0.01 for d in bcal_out["carrier_deltas"]["LSP_BAD"]],
            },
        }
        pred_tighter = apply_iso_density_bucket_calibrator(df_fit, t0, std, ch, bcal_tighter)
        r_less = float(np.mean(y_bad <= pred_tighter[:n_bad]))
        s_less = float(np.mean((y_bad - pred_tighter[:n_bad]) > 24.0))
        self.assertTrue((r_less < 0.905) or (s_less > 0.027))


if __name__ == "__main__":
    unittest.main()
