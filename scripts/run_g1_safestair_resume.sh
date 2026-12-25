#!/usr/bin/env bash
# 阶段一（SafeStair）：防踏空 + CBF-RL 防摆动磕碰 无缝续训启动脚本
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${GPU_ID:-2}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-6000}"
CHECKPOINT="${CHECKPOINT:-}"

if [[ -z "${CHECKPOINT}" ]]; then
  echo "[ERROR] 请先指定基线权重路径，例如："
  echo "  GPU_ID=2 CHECKPOINT=/path/to/logs/rsl_rl/g1_29dof_parkour_gemini335/<run_dir>/model_10000.pt bash scripts/run_g1_safestair_resume.sh"
  exit 1
fi

LOG_DIR="${REPO_ROOT}/repro_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/g1_parkour_safestair_$(date +%Y%m%d_%H%M%S).log"

echo "[INFO] Launching G1_29DoF-Parkour-SafeStair on GPU=${GPU_ID}, num_envs=${NUM_ENVS}, delta_iters=${MAX_ITERS}"
echo "[INFO] Resume checkpoint: ${CHECKPOINT}"
echo "[INFO] Log file: ${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-SafeStair \
  --checkpoint="${CHECKPOINT}" \
  --no-resume_optimizer_state \
  --viz=none \
  --logger=tensorboard \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERS}" 2>&1 | tee -a "${LOG_FILE}"
