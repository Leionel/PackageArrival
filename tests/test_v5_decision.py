"""CPU-only unit tests for Stage V5-0 (multi-window blend, v5_decision, v5_risk_reshape)."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.v4_blend import (
    FAMILIES,
    apply_carrier_blend_weights,
    fit_multi_window_carrier_blend_weights,
)
from src.v5_decision import (
    apply_v5_calibrator,
    compute_asymmetric_carrier_targets,
    compute_dow_importance_weights,
    fit_v5_calibrator,
)
from src.v5_risk_reshape import (
    apply_dual_boundary_risk_reshaper,
    fit_dual_boundary_risk_reshaper,
)

Q_COLS = (
    "pred_q50", "pred_q75", "pred_q85", "pred_q90", "pred_q93",
    "pred_q95", "pred_q965", "pred_q97", "pred_q98", "pred_q988", "pred_q994",
)


def _make_window(
    n: int,
    start_dt: datetime,
    seed: int,
    with_signal: bool = True,
) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    rng = np.random.default_rng(seed)
    pkg_no = [f"PKG_{seed}_{i:05d}" for i in range(n)]
    lgs = np.array(["LSP_0006" if i % 2 == 0 else ("LSP_0007" if i % 4 == 1 else "LSP_0001") for i in range(n)])
    pre = rng.uniform(1.0, 12.0, size=n)
    pay_times = [start_dt + timedelta(hours=int(i % 216)) for i in range(n)]
    issue_times = [pt + timedelta(hours=float(pr)) for pt, pr in zip(pay_times, pre)]
    bt = np.where((np.arange(n) % 3) == 0, 1, 2).astype(np.int32)

    base_y = np.where(lgs == "LSP_0006", 150.0, np.where(lgs == "LSP_0007", 200.0, 160.0))
    if with_signal:
        # True structured heteroscedasticity driven by business_tp & pre_issue_hours
        noise = rng.normal(0.0, 18.0, size=n) + np.where(bt == 1, 35.0, -10.0) + np.where(pre > 6.0, 25.0, 0.0)
    else:
        noise = rng.normal(0.0, 15.0, size=n)
    y = np.maximum(pre + 5.0, base_y + noise)

    frames: dict[str, pl.DataFrame] = {}
    for f_idx, fam in enumerate(FAMILIES):
        if fam == "nn":
            pred_base = base_y + rng.normal(0.0, 30.0, size=n)
        elif fam == "xgb":
            pred_base = base_y + rng.normal(0.0, 8.0, size=n)
        else:
            pred_base = base_y + (f_idx - 2) * 4.0 + rng.normal(0.0, 12.0, size=n)
        payload: dict[str, object] = {
            "pkg_no": pkg_no,
            "lgs_company_nm": lgs.tolist(),
            "pre_issue_hours": pre,
            "y_total_hours": y,
            "pred_mean": pred_base,
        }
        for j, qcol in enumerate(Q_COLS):
            payload[qcol] = pred_base + (j + 1) * 4.0
        frames[fam] = pl.DataFrame(payload)

    meta = pl.DataFrame({
        "pkg_no": pkg_no,
        "lgs_company_nm_str": lgs.tolist(),
        "pay_time": pay_times,
        "issue_time": issue_times,
        "pre_issue_hours": pre,
        "weight": rng.uniform(200.0, 3000.0, size=n),
        "pkg_goods_cnt": rng.integers(1, 10, size=n),
        "business_tp": bt,
        "route_cat": rng.integers(1, 4, size=n),
        "mode_category": np.where(bt == 1, 1, 3),
        "combine_flag": np.full(n, 2),
        "is_send_country_null": np.where(bt == 1, 0, 1),
        "stk_cate_tp_nm": rng.integers(1, 5, size=n),
        "start_airport_cd": rng.integers(1, 6, size=n),
        "end_airport_cd": rng.integers(1, 4, size=n),
        "shpp_prvn_nm": rng.integers(1, 20, size=n),
        "shpp_chnl": rng.integers(1, 15, size=n),
    })
    return frames, meta


class V5DecisionTest(unittest.TestCase):
    def test_multi_window_blend_and_max_weight_cap(self) -> None:
        fe, me = _make_window(1200, datetime(2026, 8, 25), seed=101)
        fc, mc = _make_window(1600, datetime(2026, 9, 3), seed=202)
        spec = fit_multi_window_carrier_blend_weights(
            window_frames=[fe, fc],
            window_pay_times=[me["pay_time"], mc["pay_time"]],
            window_weights=(0.35, 0.65),
            min_carrier_samples=300,
            max_family_weights={"nn": 0.15},
        )
        nn_idx = FAMILIES.index("nn")
        for col, w in spec["w_global"].items():
            arr = np.asarray(w, dtype=np.float64)
            self.assertAlmostEqual(float(arr.sum()), 1.0, places=6)
            self.assertLessEqual(float(arr[nn_idx]), 0.15 + 1e-6)
        for g, cw in spec["per_carrier_weights"].items():
            for col, w in cw.items():
                arr = np.asarray(w, dtype=np.float64)
                self.assertAlmostEqual(float(arr.sum()), 1.0, places=6)
                self.assertLessEqual(float(arr[nn_idx]), 0.15 + 1e-6, f"{g}/{col} violated nn cap")

        out = apply_carrier_blend_weights(fc, spec)
        pre = out["pre_issue_hours"].to_numpy()
        self.assertTrue(np.all(out["pred_mean"].to_numpy() >= pre + 1.0 - 1e-12))
        prev = out[Q_COLS[0]].to_numpy()
        for qcol in Q_COLS[1:]:
            cur = out[qcol].to_numpy()
            self.assertTrue(np.all(cur >= prev - 1e-12))
            prev = cur

    def test_dow_importance_weights_properties(self) -> None:
        # Fit has heavy Thu/Fri (weekdays 3,4); Target has heavy Mon/Tue (weekdays 0,1)
        t0 = datetime(2026, 9, 3)  # Thursday
        fit_pts = [t0 + timedelta(days=int(i % 7)) for i in range(700)]
        # Make weekdays 3,4 2x more frequent in fit
        fit_pts.extend([t0 + timedelta(days=0)] * 200)  # Thu
        tgt_pts = [datetime(2026, 9, 21) + timedelta(days=int(i % 2)) for i in range(400)]  # Mon/Tue
        w = compute_dow_importance_weights(fit_pts, tgt_pts, clip_bounds=(0.5, 2.0))
        self.assertEqual(len(w), len(fit_pts))
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=6)
        self.assertTrue(np.all(w > 0.0))
        self.assertLessEqual(float(np.max(w) / np.min(w)), (2.0 / 0.5) + 1e-6)
        # Mon weight should be strictly higher than Thu weight
        self.assertGreater(float(w[4]), float(w[0]))

    def test_v5_calibrator_hard_constraints_and_bt_fallback(self) -> None:
        fc, mc = _make_window(2400, datetime(2026, 9, 3), seed=303, with_signal=True)
        fm, mm = _make_window(1200, datetime(2026, 9, 12), seed=404, with_signal=True)
        spec = fit_multi_window_carrier_blend_weights([fc], [mc["pay_time"]], min_carrier_samples=300)
        dfc = apply_carrier_blend_weights(fc, spec)
        dfm = apply_carrier_blend_weights(fm, spec)

        metric_cfg = {"ontime_target": 0.90, "severe_hours": 24.0, "severe_limit": 0.03, "penalty_weight_per_pct": 5.0}
        cal_cfg = {
            "z_score": 3.0, "max_target_ontime": 0.945, "min_target_severe": 0.012,
            "min_ontime_margin": 0.015, "min_severe_margin": 0.010, "min_rem_hours": 1.0, "max_pred_hours": 2160.0,
        }
        v5_dec_cfg = {
            "use_dow_reweight": True,
            "dow_weight_clip": [0.5, 2.0],
            "use_pre_issue_term": True,
            "use_bt_split": True,
            "min_bt_samples": 350,  # LSP_0006 passes (>=350 per bt), small LSP_0001 falls back (<350)
            "use_asymmetric_tiers": True,
        }
        cal = fit_v5_calibrator(dfc, mc, mm, metric_cfg, cal_cfg, v5_dec_cfg)
        # Small carrier LSP_0001 must not have bt_params due to min_bt_samples=350
        self.assertFalse(cal["carriers"]["LSP_0001"]["bt_params"])

        t_fit = apply_v5_calibrator(dfc, mc, cal)
        t_tgt = apply_v5_calibrator(dfm, mm, cal)
        self.assertTrue(np.all(np.isfinite(t_tgt)))
        self.assertTrue(np.all(t_tgt >= dfm["pre_issue_hours"].to_numpy() + 1.0 - 1e-9))
        self.assertTrue(np.all(t_tgt <= 2160.0))

        # Verify weighted empirical constraints on dfc
        w_dow = compute_dow_importance_weights(mc["pay_time"], mm["pay_time"], clip_bounds=(0.5, 2.0))
        yc = dfc["y_total_hours"].to_numpy()
        lgsc = dfc["lgs_company_nm"].to_numpy()
        for g, c_info in cal["carriers"].items():
            mg = lgsc == g
            r_w = float(np.sum((yc[mg] <= t_fit[mg]) * w_dow[mg]) / np.sum(w_dow[mg]))
            s_w = float(np.sum(((yc[mg] - t_fit[mg]) > 24.0) * w_dow[mg]) / np.sum(w_dow[mg]))
            self.assertGreaterEqual(r_w, c_info["target"]["r_star"] - 1e-4)
            self.assertLessEqual(s_w, c_info["target"]["s_star"] + 1e-4)

    def test_dual_boundary_risk_reshaper_1_and_2_rounds_and_noise_gate(self) -> None:
        fe, me = _make_window(1200, datetime(2026, 8, 25), seed=505, with_signal=True)
        fc, mc = _make_window(1800, datetime(2026, 9, 3), seed=606, with_signal=True)
        fm, mm = _make_window(1000, datetime(2026, 9, 12), seed=707, with_signal=True)
        spec = fit_multi_window_carrier_blend_weights([fe, fc], [me["pay_time"], mc["pay_time"]], min_carrier_samples=300)
        dfe = apply_carrier_blend_weights(fe, spec)
        dfc = apply_carrier_blend_weights(fc, spec)
        dfm = apply_carrier_blend_weights(fm, spec)

        metric_cfg = {"ontime_target": 0.90, "severe_hours": 24.0, "severe_limit": 0.03, "penalty_weight_per_pct": 5.0}
        cal_cfg = {
            "z_score": 3.0, "max_target_ontime": 0.945, "min_target_severe": 0.012,
            "min_ontime_margin": 0.015, "min_severe_margin": 0.010, "min_rem_hours": 1.0, "max_pred_hours": 2160.0,
        }
        v5_dec_cfg = {"use_dow_reweight": False, "use_pre_issue_term": True, "use_bt_split": False, "use_asymmetric_tiers": True}
        cal = fit_v5_calibrator(dfc, mc, mm, metric_cfg, cal_cfg, v5_dec_cfg)
        t0_e = apply_v5_calibrator(dfe, me, cal)
        t0_c = apply_v5_calibrator(dfc, mc, cal)
        t0_m = apply_v5_calibrator(dfm, mm, cal)

        for n_rounds in (1, 2):
            reshaper, t_fit_out = fit_dual_boundary_risk_reshaper(
                df_fit=dfc, frames_fit=fc, meta_fit=mc, t0_fit=t0_c, targets=cal["targets"],
                v5_risk_cfg={"n_rounds": n_rounds, "max_iter": 40, "min_samples_leaf": 50, "gain_req_hours": 0.15},
                aux_hist={"df": dfe, "frames": fe, "meta": me, "t0": t0_e},
            )
            self.assertEqual(len(reshaper["rounds"]), n_rounds)
            t_tgt_out = apply_dual_boundary_risk_reshaper(dfm, fm, mm, t0_m, reshaper)
            self.assertEqual(len(t_tgt_out), dfm.height)
            self.assertTrue(np.all(np.isfinite(t_tgt_out)))
            self.assertTrue(np.all(t_tgt_out >= dfm["pre_issue_hours"].to_numpy() + 1.0 - 1e-9))
            self.assertTrue(np.all(t_fit_out >= dfc["pre_issue_hours"].to_numpy() + 1.0 - 1e-9))

        # Pure noise + strict high gain_req_hours must safely fall back to (0, 0)
        fc_n, mc_n = _make_window(900, datetime(2026, 9, 3), seed=808, with_signal=False)
        dfc_n = apply_carrier_blend_weights(fc_n, spec)
        t0_n = apply_v5_calibrator(dfc_n, mc_n, cal)
        reshaper_n, _ = fit_dual_boundary_risk_reshaper(
            df_fit=dfc_n, frames_fit=fc_n, meta_fit=mc_n, t0_fit=t0_n, targets=cal["targets"],
            v5_risk_cfg={"n_rounds": 1, "max_iter": 30, "min_samples_leaf": 50, "gain_req_hours": 10.0},
        )
        for g, cp in reshaper_n["rounds"][0]["carrier_params"].items():
            self.assertEqual(cp["gamma_r"], 0.0, f"{g} failed fallback")
            self.assertEqual(cp["gamma_s"], 0.0, f"{g} failed fallback")


if __name__ == "__main__":
    unittest.main()
