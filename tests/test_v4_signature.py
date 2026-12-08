"""CPU-only regression for V4 production's full calibration fingerprint gate."""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


def load_function(path: Path, name: str, namespace: dict) -> object:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class V4SignatureTest(unittest.TestCase):
    def test_full_binding_and_legacy_path(self) -> None:
        root = Path(__file__).resolve().parents[1]
        def sha(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        namespace: dict[str, Any] = {"Path": Path, "Any": Any, "json": json,
            "subprocess": subprocess, "sys": sys, "compute_sha256": sha,
            "__file__": str(root / "src/calibrate.py"),
            "QUANTILE_COL_NAMES_V3": (),
            "CAUSAL_PROFILE_VERSION": "causal-test", "resolve_runtime_paths": lambda cfg: {"score_script": Path(cfg["score_path"] )}}
        helper = load_function(root / "src/calibrate.py", "calibration_signature", namespace)
        load_function(root / "src/calibrate.py", "v4_release_allowed", namespace)
        official_score = load_function(root / "src/evaluate_detail.py", "call_official_score_py", namespace)
        loader = load_function(root / "src/predict_and_check.py", "_load_winner_spec", namespace)
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            namespace["__file__"] = str(art / "calibrate.py")
            for name in ("calibrate.py", "train_opt_suite.py", "spatial_oof.py", "predict_and_check.py"):
                (art / name).write_text(name, encoding="utf-8")
            scorer = art / "score.py"
            shutil.copyfile(root / "tools/score.py", scorer)
            for split in ("val_clean", "val_main"):
                (art / f"opt_blend_oof_{split}.parquet").write_text(split, encoding="utf-8")
            cfg = {"score_path": str(scorer), "calibration": {"require_full_signature": True,
                   "allow_oot_drift": False, "max_oot_a": 92.0},
                   "metric": {"ontime_target": .9}, "data_contract": {"max_pred_hours": 2160}}
            digests = {split: sha(art / f"opt_blend_oof_{split}.parquet") for split in ("val_clean", "val_main")}
            (art / "opt_blend_weights.json").write_text(json.dumps({"profile_version": "causal-test",
                "families": ["xgb"], "weights_fit_on_val_clean": {"pred_mean": {"xgb": 1}},
                "oof_sha256": digests}), encoding="utf-8")
            pred = art / "pred_v10_emp_val_main.csv"
            pred.write_text("pkg_no,pred_hours\nA,100\n", encoding="utf-8")
            truth = art / "val_main_truth.csv"
            truth.write_text("pkg_no,lgs_company_nm,y_total_hours\nA,LSP_0001,100\n", encoding="utf-8")
            actual_metrics = official_score(scorer, truth, pred)
            verdict = {"approved": True, "effective_allow_oot_drift": False,
                       "oot_pred_file": pred.name, "oot_pred_sha256": sha(pred),
                       "oot_metrics": actual_metrics}
            cal = {"fit_split": "val_main",
                "oof_prefix": "opt_blend_oof", "oof_sha256": digests["val_main"],
                "calibration_signature": helper(cfg, digests, scorer), "v4_release_verdict": verdict}
            cal_path = art / "calibration_params_prod.json"
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            self.assertEqual(loader(art, cfg)["families"], ["xgb"])
            self.assertIn("train_opt_suite.py", cal["calibration_signature"]["v4_core_code_sha256"])
            cal.pop("v4_release_verdict")
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "缺少冻结"):
                loader(art, cfg)
            cal["v4_release_verdict"] = verdict
            verdict["oot_metrics"] = {**actual_metrics, "A": actual_metrics["A"] - 1.0}
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "官方分数"):
                loader(art, cfg)
            verdict["oot_metrics"] = actual_metrics
            verdict["effective_allow_oot_drift"] = True
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "YAML 发布策略"):
                loader(art, cfg)
            verdict["effective_allow_oot_drift"] = False
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            core = art / "train_opt_suite.py"
            core.write_text("changed core", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "代码/官方评分脚本"):
                loader(art, cfg)
            core.write_text("train_opt_suite.py", encoding="utf-8")
            changed_cfg = {**cfg, "calibration": {**cfg["calibration"], "max_oot_a": 91.5}}
            with self.assertRaisesRegex(ValueError, "代码/官方评分脚本"):
                loader(art, changed_cfg)
            clean = art / "opt_blend_oof_val_clean.parquet"
            clean.write_text("changed clean", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "双窗 OOF"):
                loader(art, cfg)
            clean.write_text("val_clean", encoding="utf-8")
            scorer.write_text("changed scorer", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "代码/官方评分脚本"):
                loader(art, cfg)
            # Old root artifacts retain their established val_main-only path.
            self.assertEqual(loader(art)["families"], ["xgb"])

    def test_strict_runtime_override_rejected(self) -> None:
        root = Path(__file__).resolve().parents[1]
        namespace: dict[str, Any] = {
            "Any": Any, "Path": Path,
            "resolve_runtime_paths": lambda cfg: {"artifacts_dir": Path("unused"), "score_script": Path("unused")},
            "validate_scoring_contract": lambda *args: None,
        }
        run = load_function(root / "src/calibrate.py", "run_phase4_calibration", namespace)
        cfg = {"metric": {}, "data_contract": {}, "calibration": {
            "require_full_signature": True, "allow_oot_drift": False}}
        with self.assertRaisesRegex(ValueError, "禁止 --allow-oot-drift"):
            run(cfg, allow_oot_drift=True)


if __name__ == "__main__":
    unittest.main()
