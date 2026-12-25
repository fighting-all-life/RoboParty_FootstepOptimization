#!/usr/bin/env bash
# 阶段二（ExplicitBEV）：重力对齐 2.5D BEV + 显式楼梯几何监督 + SafeStair 双机制 从头训练脚本
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${GPU_ID:-6}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-20000}"
LOG_DIR="${REPO_ROOT}/repro_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/g1_parkour_explicit_bev_$(date +%Y%m%d_%H%M%S).log"

echo "[INFO] Launching G1_29DoF-Parkour-ExplicitBEV on GPU=${GPU_ID}, num_envs=${NUM_ENVS}, max_iterations=${MAX_ITERS}"
echo "[INFO] Log file: ${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-ExplicitBEV \
  --viz=none \
  --logger=tensorboard \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERS}" 2>&1 | tee -a "${LOG_FILE}"
