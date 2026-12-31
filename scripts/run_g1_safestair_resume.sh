#!/usr/bin/env bash
# Stage 1 (SafeStair v2.2 FINAL): Minimal Sim2Real drop-in ONNX policy
# (Zero extra deployment nodes; fixes overhang, toe-riser kiss, flat leg lift, catwalk & sway)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${GPU_ID:-0}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-5000}"
EXP_NAME="${EXP_NAME:-g1_29dof_parkour_gemini335_safestair_v22}"
CHECKPOINT="${CHECKPOINT:-}"
RESET_OPT="${RESET_OPT:-1}"  # 1: --no-resume_optimizer_state (recommended when resuming from Baseline)

if [[ -z "${CHECKPOINT}" ]]; then
  echo "[ERROR] Please specify a Baseline or SafeStair checkpoint, e.g.:"
  echo "  GPU_ID=0 CHECKPOINT=/path/to/logs/rsl_rl/g1_29dof_parkour_gemini335/<run>/model_21500.pt bash scripts/run_g1_safestair_resume.sh"
  exit 1
fi

LOG_DIR="${REPO_ROOT}/repro_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"

OPT_FLAG=()
if [[ "${RESET_OPT}" == "1" ]]; then
  OPT_FLAG+=(--no-resume_optimizer_state)
fi

echo "[INFO] Launching G1_29DoF-Parkour-SafeStair (v2.2 FINAL) on GPU=${GPU_ID}, num_envs=${NUM_ENVS}, iters=${MAX_ITERS}"
echo "[INFO] Resume checkpoint: ${CHECKPOINT}"
echo "[INFO] Log file: ${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-SafeStair \
  --experiment_name="${EXP_NAME}" \
  --checkpoint="${CHECKPOINT}" \
  "${OPT_FLAG[@]}" \
  --viz=none \
  --logger=tensorboard \
  --num_envs="${NUM_ENVS}" \
  --max_iterations="${MAX_ITERS}" 2>&1 | tee -a "${LOG_FILE}"
