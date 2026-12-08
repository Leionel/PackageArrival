#!/usr/bin/env bash
# ==============================================================================
# 2026 SHEIN AI 创新挑战赛 · B 赛道 F4「包裹何时到？」一键端到端复现脚本
#
# 用法：
#   1. 全量正式复现（自动探测 GPU/CPU，有 GPU 自动启用 CUDA，纯 CPU 零报错降级）：
#        bash scripts/run_all.sh --config configs/default.yaml
#   2. 考试周 12-16~21 新数据延展一键重跑（零代码修改，仅切换配置）：
#        bash scripts/run_all.sh --config configs/extension.yaml
#   3. 评委纯 CPU 快速冒烟验收（使用原始数据的小样本，运行防泄漏单测与官方评分）：
#        CUDA_VISIBLE_DEVICES="" bash scripts/run_all.sh --config configs/default.yaml --smoke
# ==============================================================================
set -euo pipefail

CONFIG="configs/default.yaml"
SMOKE=0
SEEDS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --seeds)
      SEEDS="$2"
      shift 2
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

PY="${PYTHON_BIN:-python3}"
echo "========================================================================"
echo "[SHEIN F4 RUN_ALL] config=${CONFIG} | smoke=${SMOKE} | seeds=${SEEDS}"
echo "========================================================================"

if [[ "${SMOKE}" -eq 1 ]]; then
  echo "[1/3] Running zero-leakage & cold-start unit tests..."
  "${PY}" -m tests.test_no_leakage --config "${CONFIG}" --regression-only
  echo "[2/3] Running a cache-free CPU training and scoring smoke test..."
  CUDA_VISIBLE_DEVICES="" "${PY}" -u -m tests.cpu_smoke --config "${CONFIG}"
  echo "[3/3] SMOKE_REPRO_PASS"
  exit 0
fi

echo "[1/7] Workspace & schema guard..."
"${PY}" -u -m src.sync_checkpoint --config "${CONFIG}" --init
"${PY}" -u -m src.schema_guard --config "${CONFIG}"

echo "[2/7] Core preprocessing & dual time-split + IPCW..."
"${PY}" -u -m src.preprocess --config "${CONFIG}"
"${PY}" -u -m src.split_and_ipcw --config "${CONFIG}"

echo "[3/7] 43-column 4-stage clean aggregation & causal features + zero-leakage tests..."
"${PY}" -u -m src.stage_agg --config "${CONFIG}"
"${PY}" -u -m src.features --config "${CONFIG}"
"${PY}" -m tests.test_no_leakage --config "${CONFIG}"

SEED_ARGS=()
if [[ -n "${SEEDS}" ]]; then
  SEED_ARGS=(--seeds "${SEEDS}")
fi
echo "[4/7] Configured models, forward spatial profiles and frozen blend..."
"${PY}" -u -m src.train_opt_suite --config "${CONFIG}" "${SEED_ARGS[@]}" --do-blend

echo "[5/7] Frozen out-of-time calibration and official scoring..."
"${PY}" -u -m src.calibrate --config "${CONFIG}" --oof-prefix opt_blend_oof

echo "[6/7] Full-data multi-seed retraining, frozen OOF calibration & 7-item submission audit..."
"${PY}" -u -m src.predict_and_check --config "${CONFIG}" "${SEED_ARGS[@]}" --verify-determinism

echo "[7/7] ALL PIPELINE STAGES COMPLETED SUCCESSFULLY."
