# RoboParty_FootstepOptimization

[English](README.md) | [中文](README_CN.md)

**Unitree G1 (29-DoF) + Orbbec Gemini 335 Safe Stair-Climbing & Footstep Optimization** built on [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train) (Isaac Lab 3.0.0 + MJWarp/Newton 1.6.1 + RSL-RL 5.5.1).

> Current branch: **`footstep-optimization`**

---

## 1. Branch Layout & Version Overview

This repository maintains **5 clean branches**, separating the two optimization tracks for standalone reproduction, ablation, and Sim2Real deployment:

| Branch | Version | Key Highlights | Recommended Use |
| :--- | :--- | :--- | :--- |
| **`original`** | Upstream | Original `Roboparty/roboparty_train` (`robolab` + `rsl_rl`) for RPO / RP1 | Upstream baseline & diff |
| **`g1-gemini335`** | Stage 0 · G1 Baseline | Unitree G1 29-DoF (`unitree_sdk2` joint order) + 35° head-mounted Orbbec Gemini 335 calibration & MJCF housing + AMP + symmetry | Train baseline `G1_29DoF-Parkour` |
| **`stage1-safestair`** | **Version 1 · Stage 1 SafeStair `v2.4 NaturalWalk` (Standalone)** | **Zero extra deployment nodes** (100% drop-in ONNX with Stage 0): 189-ray bidirectional safe tread (`+6 cm` front toe-to-riser guard + rear ankle guard) + 6-layer toe/sole volume points + reward-only CBF-RL + `v2.4` natural flat-ground walking gait | **Recommended first Sim2Real deployment**: `v2.3` achieved **100% full support / 0 riser hits / 7.41 cm swing clearance** on 8-step stairs; `v2.4` refines natural flat walking |
| **`stage2-explicit-bev`** | **Version 2 · Stage 2 ExplicitBEV `v3.5 BiasFold` (Standalone)** | Builds on Stage 1 `v2.4` with **6-channel spatially rolling 2.5D BEV** (`2 mm` freeze gate, `nearest` shift, distance decay, terrain-only + 2-zone self-mask, `[-0.20, +0.72] m` blind-zone reset seeding) + **decoupled dual-branch `ExplicitBEVEncoderMoEModel`** + **`v3.5` Bias-Folded Cross-Modal Warm-Start (`PPOAMP.load`)** + standalone Leg Odometry preprocessor | **High-ceiling perception route**: explicit stair geometry (`class`, `h`, `d`, `riser_x`, `yaw`) + long-horizon blind-spot memory |
| **`footstep-optimization`** | Full Integrated | Mirrors `stage2-explicit-bev` (Stage 0 + Stage 1 `v2.4` + Stage 2 `v3.5` unified) | Default integrated branch |

Inspect code diffs between adjacent branches:
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..stage1-safestair --stat
git diff stage1-safestair..stage2-explicit-bev --stat
```

---

## 2. Benchmarks & Algorithmic Highlights

### 2.1 200 Hz MuJoCo 8-Step 14 cm × 30 cm Stair Benchmarks

| Version | Climbed / Steps | Mean / Min Support | Worst Ankle / Heel Overhang | Riser Hits (>5 N) / Peak Force | Min Swing Clear | Flat CoM Sway / Stance Width |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0 · Baseline (`model_21500`) | `8/8` | `86.6%` / low | frequent overhang | `7` / `293 N` | graze | `5.09 cm` / `23.4 cm` |
| Stage 1 · SafeStair `v2.2` (`model_26499`) | `8/8` (`12` steps) | `90.6%` / `37.3%` | `-3.8 cm` / `7.4 cm` | `8` / `216.8 N` | `0.02 cm` | `10.53 cm` / `27.1 cm` |
| **Stage 1 · SafeStair `v2.3 FINAL` (`model_29998`)** | **`8/8` (`8` crisp steps)** | **`100.0%` / `100.0%`** | **`+9.4 cm` / `0.0 cm`** | **`0` / `0.0 N`** | **`7.41 cm`** | **`5.68 cm` / `23.5 cm`** |
| Stage 1 · SafeStair `v2.4 NaturalWalk` | Retains all `v2.3` stair safety terms unchanged while restoring natural flat-ground clearance (`0.085 m`), double-support transition (`threshold=0.32 s`), ankle toe-off roll (`swing_foot_orientation_l2=-0.20`), and stronger AMP style (`3.2`) |

### 2.2 Stage 2 `v3.5 BiasFold` Cross-Modal Warm-Start (`PPOAMP.load`)
- **Problem Solved**: Naively loading pretrained Stage 1 depth MoE experts (trained on non-negative ReLU depth latents, `norm ≈ 11.31`) onto a freshly initialized zero-centered BEV CNN (`norm ≈ 2.63`) causes an immediate step 0→2 action explosion (`2.84 → 34.45`) and 3-step self-collision termination.
- **Zero-Architecture-Change Fix**: `PPOAMP.load()` automatically reconstructs the teacher depth CNN from the checkpoint, computes flat-ground reference latents `z_flat` and `z_bev0`, gently damps initial visual weights (`×0.20` on 8-D explicit head, `×0.35` on 248-D spatial head), and folds `W_vis_old @ z_flat - W_vis_new @ z_bev0` into the biases of `mlp.gate[0]` and all 4 `mlp.experts[k][0]` — 100% ONNX-compatible, enabling stable walking from iteration 0 (`ep_len = 463.5`, `Mean reward = +21.8`, `cls_acc = 85.6%` by iteration 87).

---

## 3. Quick Start

```bash
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

git checkout stage1-safestair      # Version 1: Stage 1 SafeStair v2.4 NaturalWalk (minimal ONNX)
# git checkout stage2-explicit-bev # Version 2: Stage 2 ExplicitBEV v3.5 BiasFold (rolling BEV + explicit head)

git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0
uv sync --locked && source .venv/bin/activate
isaaclab list_envs --keyword G1_29DoF
```

**Stage 1 (`stage1-safestair`)**:
```bash
GPU_ID=0 CHECKPOINT=/path/to/model_29998.pt MAX_ITERS=2000 bash scripts/run_g1_safestair_resume.sh
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-SafeStair-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

**Stage 2 (`stage2-explicit-bev`, recommended BiasFold warm-start from Stage 1 checkpoint)**:
```bash
GPU_ID=0 CHECKPOINT=/path/to/stage1_model_29998.pt MAX_ITERS=8000 bash scripts/run_g1_explicit_bev_train.sh
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-ExplicitBEV-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

---

## 4. Documentation (`docs/`)
- [docs/CHANGELOG.md](docs/CHANGELOG.md) — Full engineering evolution & benchmark metrics
- [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md) — Two-stage technical blueprint
- [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md) — Orbbec Gemini 335 35° head bracket calibration
- [README_UPSTREAM.md](README_UPSTREAM.md) — Original upstream README
