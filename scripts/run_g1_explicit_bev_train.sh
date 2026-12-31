#!/usr/bin/env bash
# Stage 2 (ExplicitBEV v3.3 FINAL): Spatially Rolling 2.5D BEV + Decoupled Dual-Branch Explicit Stair Head
# Supports both from-scratch (default 20000 iters) and checkpoint resume (CHECKPOINT=/path/to/model.pt).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${GPU_ID:-0}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-20000}"
EXP_NAME="${EXP_NAME:-g1_29dof_parkour_gemini335_explicit_bev_v33}"
CHECKPOINT="${CHECKPOINT:-}"
RESET_OPT="${RESET_OPT:-1}"

LOG_DIR="${REPO_ROOT}/repro_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"

EXTRA_ARGS=()
if [[ -n "${CHECKPOINT}" ]]; then
  EXTRA_ARGS+=(--checkpoint="${CHECKPOINT}")
  if [[ "${RESET_OPT}" == "1" ]]; then
    EXTRA_ARGS+=(--no-resume_optimizer_state)
  fi
fi

echo "[INFO] Launching G1_29DoF-Parkour-ExplicitBEV (v3.3 FINAL) on GPU=${GPU_ID}, num_envs=${NUM_ENVS}, iters=${MAX_ITERS}"
echo "[INFO] Log file: ${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-ExplicitBEV \
  --experiment_name="${EXP_NAME}" \
  "${EXTRA_ARGS[@]}" \
  --viz=none \
  --logger=tensorboard \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERS}" 2>&1 | tee -a "${LOG_FILE}"
