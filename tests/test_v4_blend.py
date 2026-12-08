"""CPU-only unit tests for Stage V4-2a carrier-regularized hierarchical blending."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.v4_blend import (
    FAMILIES,
    apply_carrier_blend_weights,
    fit_carrier_shrinkage_blend_weights,
    fit_global_blend_weights,
)

Q_COLS = (
    "pred_q50", "pred_q75", "pred_q85", "pred_q90", "pred_q93",
    "pred_q95", "pred_q965", "pred_q97", "pred_q98", "pred_q988", "pred_q994",
)


def _make_synthetic_frames(
    n_clean: int = 1600,
    n_main: int = 400,
    seed: int = 2026,
    tamper_main: str = "none",
) -> tuple[dict[str, pl.DataFrame], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_tot = n_clean + n_main
    pkg_no = [f"PKG_{i:06d}" for i in range(n_tot)]
    lgs = np.array(
        ["LSP_A" if i % 2 == 0 else ("LSP_B" if i % 10 != 9 else "LSP_SMALL") for i in range(n_tot)]
    )
    pre = rng.uniform(5.0, 20.0, size=n_tot)
    t0 = datetime(2026, 9, 3, 0, 0, 0)
    pay_times = np.array([t0 + timedelta(hours=int((i % 216))) for i in range(n_tot)])
    # On clean: LSP_A tracks xgb best, LSP_B tracks cat best
    y = np.where(lgs == "LSP_A", 200.0, 320.0) + rng.normal(0.0, 20.0, size=n_tot)
    if tamper_main == "nan":
        y[n_clean:] = np.nan
    elif tamper_main == "extreme":
        y[n_clean:] = 1999.0

    frames: dict[str, pl.DataFrame] = {}
    for f_idx, fam in enumerate(FAMILIES):
        base_bias = 0.0
        if fam == "xgb":
            pred_base = np.where(lgs == "LSP_A", y + rng.normal(0.0, 2.0, n_tot), 180.0)
        elif fam == "cat":
            pred_base = np.where(lgs == "LSP_B", y + rng.normal(0.0, 2.0, n_tot), 420.0)
        else:
            pred_base = 240.0 + f_idx * 10.0 + rng.normal(0.0, 15.0, n_tot)
        if tamper_main != "none":
            pred_base[n_clean:] = 500.0
        payload: dict[str, object] = {
            "pkg_no": pkg_no,
            "lgs_company_nm": lgs.tolist(),
            "pre_issue_hours": pre,
            "y_total_hours": y,
            "pred_mean": pred_base + base_bias,
        }
        for j, qcol in enumerate(Q_COLS):
            payload[qcol] = pred_base + (j + 1) * 4.0
        frames[fam] = pl.DataFrame(payload)

    train_mask = np.zeros(n_tot, dtype=bool)
    train_mask[:n_clean] = True
    return frames, train_mask, pay_times


class V4BlendTest(unittest.TestCase):
    def test_simplex_and_monotonic_physical_bounds(self) -> None:
        frames, train_mask, pay_times = _make_synthetic_frames(n_clean=1600, n_main=200)
        w_global = fit_global_blend_weights(frames, mask=train_mask)
        for col, w in w_global.items():
            arr = np.asarray(w, dtype=np.float64)
            self.assertTrue(np.all(arr >= -1e-9))
            self.assertAlmostEqual(float(arr.sum()), 1.0, places=6)

        spec = fit_carrier_shrinkage_blend_weights(frames, train_mask, pay_times)
        self.assertIn(spec["chosen_gamma"], (0.05, 0.2, 0.5, 1.5, 5.0))
        for g, cw in spec["per_carrier_weights"].items():
            for col, w in cw.items():
                arr = np.asarray(w, dtype=np.float64)
                self.assertTrue(np.all(arr >= -1e-9), f"{g}/{col} negative weight")
                self.assertAlmostEqual(float(arr.sum()), 1.0, places=6)

        # Small carrier (< 500 samples) must fall back strictly to w_global
        for col in ["pred_mean", *Q_COLS]:
            np.testing.assert_allclose(
                spec["per_carrier_weights"]["LSP_SMALL"][col], spec["w_global"][col], atol=1e-12
            )

        out = apply_carrier_blend_weights(frames, spec)
        pre = out["pre_issue_hours"].to_numpy()
        mu = out["pred_mean"].to_numpy()
        self.assertTrue(np.all(mu >= pre + 1.0 - 1e-12))
        prev = out[Q_COLS[0]].to_numpy()
        self.assertTrue(np.all(prev >= pre + 1.0 - 1e-12))
        for qcol in Q_COLS[1:]:
            cur = out[qcol].to_numpy()
            self.assertTrue(np.all(cur >= prev - 1e-12), f"Non-monotonic at {qcol}")
            prev = cur
        i90 = Q_COLS.index("pred_q90")
        for qcol in Q_COLS[i90:]:
            cur = out[qcol].to_numpy()
            self.assertTrue(np.all(cur >= mu + 0.1 - 1e-12), f"{qcol} < pred_mean + 0.1")

    def test_high_gamma_degenerates_to_global(self) -> None:
        frames, train_mask, pay_times = _make_synthetic_frames(n_clean=1600, n_main=0)
        spec_hi = fit_carrier_shrinkage_blend_weights(frames, train_mask, pay_times, gammas=(1e6,))
        for g, cw in spec_hi["per_carrier_weights"].items():
            for col in ["pred_mean", *Q_COLS]:
                np.testing.assert_allclose(cw[col], spec_hi["w_global"][col], atol=1e-4)

    def test_zero_leakage_from_unmasked_future_window(self) -> None:
        f_clean, m_clean, pt_clean = _make_synthetic_frames(n_clean=1600, n_main=400, tamper_main="none")
        f_nan, m_nan, pt_nan = _make_synthetic_frames(n_clean=1600, n_main=400, tamper_main="nan")
        f_ext, m_ext, pt_ext = _make_synthetic_frames(n_clean=1600, n_main=400, tamper_main="extreme")

        s_clean = fit_carrier_shrinkage_blend_weights(f_clean, m_clean, pt_clean)
        s_nan = fit_carrier_shrinkage_blend_weights(f_nan, m_nan, pt_nan)
        s_ext = fit_carrier_shrinkage_blend_weights(f_ext, m_ext, pt_ext)

        self.assertEqual(s_clean["chosen_gamma"], s_nan["chosen_gamma"])
        self.assertEqual(s_clean["chosen_gamma"], s_ext["chosen_gamma"])
        for col in ["pred_mean", *Q_COLS]:
            d1 = np.max(np.abs(np.asarray(s_clean["w_global"][col]) - np.asarray(s_nan["w_global"][col])))
            d2 = np.max(np.abs(np.asarray(s_clean["w_global"][col]) - np.asarray(s_ext["w_global"][col])))
            self.assertEqual(float(d1), 0.0)
            self.assertEqual(float(d2), 0.0)
            for g in s_clean["per_carrier_weights"]:
                g1 = np.max(np.abs(np.asarray(s_clean["per_carrier_weights"][g][col]) - np.asarray(s_nan["per_carrier_weights"][g][col])))
                g2 = np.max(np.abs(np.asarray(s_clean["per_carrier_weights"][g][col]) - np.asarray(s_ext["per_carrier_weights"][g][col])))
                self.assertEqual(float(g1), 0.0)
                self.assertEqual(float(g2), 0.0)


if __name__ == "__main__":
    unittest.main()
