# RoboParty_FootstepOptimization

[English](README.md) | [中文](README_CN.md)

**Unitree G1 (29-DoF) + Orbbec Gemini 335 Safe Stair-Climbing & Footstep Optimization** built on [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train) (Isaac Lab 3.0.0 + MJWarp/Newton 1.6.1 + RSL-RL 5.5.1).

> Current branch: **`footstep-optimization`**

---

## 1. Branch Layout & Version Comparison

This repository is organized into **5 clean branches**, placing the two final optimization versions on their own dedicated branches for standalone reproduction, ablation, and real-robot deployment:

| Branch | Version | Key Highlights | Recommended Use |
| :--- | :--- | :--- | :--- |
| **`original`** | Upstream | Original `Roboparty/roboparty_train` (`robolab` + `rsl_rl`) for RPO / RP1 | Upstream reference & diff |
| **`g1-gemini335`** | Stage 0 · G1 Baseline | Unitree G1 29-DoF (`unitree_sdk2` joint order) + 35° head-mounted Orbbec Gemini 335 calibration & MJCF housing + 16 AMP motions + left-right symmetry | Train baseline `G1_29DoF-Parkour` |
| **`stage1-safestair`** | **Version 1 · Stage 1 SafeStair v2.2 FINAL (Standalone)** | **Zero extra deployment nodes** (drop-in ONNX compatible with Stage 0): terrain-relative safe tread margin + **`+5 cm` front toe-to-riser guard** + 6-layer toe/sole volume points + reward-only CBF-RL + flat-ground velocity-weighted foot lift & toe-droop guard + anti-catwalk/anti-sway locks + cleaned 13-clip AMP | **Recommended first Sim2Real deployment**: drop-in ONNX replacement with centered stair footing & crisp upright flat gait |
| **`stage2-explicit-bev`** | **Version 2 · Stage 2 ExplicitBEV v3.3 FINAL (Standalone)** | Builds on `stage1-safestair` v2.2 with **6-channel spatially rolling 2.5D BEV** (`2 mm` stationary freeze gate, `nearest` shift, distance-decaying blind-spot memory, terrain-only depth + 2-zone self-body mask + reset foot-sole seeding) + **decoupled dual-branch `ExplicitBEVEncoderMoEModel`** (`8-D` detached explicit stair head + `248-D` PPO spatial branch, strictly disjoint optimizers) + standalone Leg Odometry preprocessor | **High-ceiling perception route**: explicit stair geometry estimation (`h`, `d`, `riser_x`, `yaw`) and long-horizon blind-spot memory |
| **`footstep-optimization`** | Full Integrated | Mirrors `stage2-explicit-bev` (Stage 0 + Stage 1 v2.2 + Stage 2 v3.3 unified) | Default integrated landing branch |

Inspect exact code diffs between adjacent branches:
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..stage1-safestair --stat
git diff stage1-safestair..stage2-explicit-bev --stat
```

---

## 2. Core Algorithmic Highlights

### 2.1 Version 1 (`stage1-safestair` · v2.2 FINAL)
- **Bidirectional Safe Footing (`feet_tread_safe_margin`)**: Asymmetric `26 × 7 = 182`-ray foot scanner (`x ∈ [-7.5, +17.5] cm`, `feet_at_plane` ray-count normalized via `ref_num_rays=95.0`) with clamped-slope terrain plane fitting (`max_walkable_slope=0.35`) and **`+5 cm` front toe-to-riser clearance guard** (`toe_riser_guard_x=(0.125, 0.175)`). Exact `0.0000` penalty on flat ground (even at 25° toe-off), 12° ramps, and centered stair landings (`ank = +8..+11 cm`); strong pushback on ankle cliff overhang (`1.50`) and overly deep riser-kissing landings (`1.09`).
- **Reward-Only CBF-RL Swing Clearance**: 6-layer toe+sole volume points (`z ∈ [-3.5, +2.0] cm`), `8 cm` virtual edge envelope, `apply_action_filter=False, min_terrain_level=2` (eliminates training-time crutch gap while internalizing stair edge clearance).
- **Crisp Upright Flat-Ground Gait**:
  - `flat_swing_foot_clearance` (`+1.2`, velocity-weighted target `11.5 cm` sole / `15.0 cm` ankle lift, auto-disabled on stairs up/down) + `swing_foot_orientation_l2` (`-0.8`, `±10.3°` deadband eliminating toe-droop);
  - Anti-catwalk & anti-twist: `feet_close_y_gauss / knee_close_y_gauss` raised to `0.21 / 0.20 m` (matching G1 nominal `23.7 cm` standing width), `leg_yaw_deviation = -0.35`, `ankle_roll_deviation = -0.25`;
  - Anti-sway & AMP revival: `base_lin_vel_y_sway_l2 (-1.5)`, dual pelvis/torso orientation (`-2.5 / -4.0`) & angular velocity (`-0.30`) damping, waist/hip-roll locks, cleaned 13-clip `g1_amp` (3× `neutral_walk`, 2× `stairs_up`, jog clips removed), softened LSGAN discriminator (`disc_lr=2.5e-5, gp=10.0, style_reward_scale=2.5`).

### 2.2 Version 2 (`stage2-explicit-bev` · v3.3 FINAL)
Inherits all Stage 1 v2.2 rewards and adds:
- **3-Cache Spatially Rolling 2.5D BEV** (`bev_exteroception.py`, `6 × 50 × 25 @ 4 cm`): stationary `2 mm` freeze gate, `grid_sample(..., mode="nearest")`, `exp(-ds / 1.5)` distance decay, terrain-only depth + 2-zone physical self-body mask, reset foot-sole seeding (`foot_seed_conf=0.65`), `3×3` median denoising + morphological erosion safe-tread channel.
- **Decoupled Dual-Branch `ExplicitBEVEncoderMoEModel` & Disjoint Optimizers** (`encoder_model.py`, `ppo_amp.py`): `8-D` detached explicit stair head + `248-D` PPO spatial branch = `256-D` (`GroupNorm(8)`), with `terrain_aux_optimizer` strictly disjoint from PPO actor updates (`97.52%` terrain cls acc, `0.89 cm` step height MAE, `1.36 cm` tread depth MAE at 9k iters).
- **Standalone Sim2Real Preprocessor** (`scripts/deploy_g1_bev_rolling_preprocess.py`): zero Isaac Lab dependency, exact G1 FK + stance-foot anchor Leg Odometry matching training BEV semantics bit-for-bit.

---

## 3. Quick Start

```bash
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

# Pick your branch:
git checkout stage1-safestair      # Version 1: Stage 1 SafeStair v2.2 FINAL (minimal ONNX)
# git checkout stage2-explicit-bev # Version 2: Stage 2 ExplicitBEV v3.3 FINAL (rolling BEV + explicit head)

git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0
uv sync --locked && source .venv/bin/activate
isaaclab list_envs --keyword G1_29DoF
```

**Stage 1 (`stage1-safestair`)**:
```bash
GPU_ID=0 CHECKPOINT=/path/to/model_21500.pt MAX_ITERS=5000 bash scripts/run_g1_safestair_resume.sh
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-SafeStair-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

**Stage 2 (`stage2-explicit-bev`)**:
```bash
GPU_ID=0 MAX_ITERS=20000 bash scripts/run_g1_explicit_bev_train.sh
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-ExplicitBEV-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

---

## 4. Documentation (`docs/`)
- [docs/CHANGELOG.md](docs/CHANGELOG.md) — Full engineering evolution & benchmark metrics
- [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md) — Two-stage technical blueprint
- [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md) — Orbbec Gemini 335 35° head bracket calibration
- [README_UPSTREAM.md](README_UPSTREAM.md) — Original upstream README
