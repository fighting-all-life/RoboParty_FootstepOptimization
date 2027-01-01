#!/usr/bin/env bash
# Stage 1 (SafeStair v2.4 NaturalWalk): Minimal Sim2Real drop-in ONNX policy
# (Zero extra deployment nodes; v2.3 100% full-support / 0-riser-hit stair safety + v2.4 natural flat-ground gait)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${GPU_ID:-0}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-2000}"
EXP_NAME="${EXP_NAME:-g1_29dof_parkour_gemini335_safestair_v24_naturalwalk}"
CHECKPOINT="${CHECKPOINT:-}"
RESET_OPT="${RESET_OPT:-1}"  # 1: --no-resume_optimizer_state (recommended when switching reward config)

if [[ -z "${CHECKPOINT}" ]]; then
  echo "[ERROR] Please specify a Baseline or SafeStair checkpoint, e.g.:"
  echo "  GPU_ID=0 CHECKPOINT=/path/to/model_29998.pt MAX_ITERS=2000 bash scripts/run_g1_safestair_resume.sh"
  exit 1
fi

LOG_DIR="${REPO_ROOT}/repro_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"

OPT_FLAG=()
if [[ "${RESET_OPT}" == "1" ]]; then
  OPT_FLAG+=(--no-resume_optimizer_state)
fi

echo "[INFO] Launching G1_29DoF-Parkour-SafeStair (v2.4 NaturalWalk) on GPU=${GPU_ID}, num_envs=${NUM_ENVS}, iters=${MAX_ITERS}"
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
