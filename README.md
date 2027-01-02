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
| **`stage1-safestair`** | **Version 1 · Stage 1 SafeStair `v2.4 NaturalWalk` (Standalone)** | Drop-in ONNX (`depth_parkour.onnx` + `parkour.onnx`) with 189-ray bidirectional safe tread + 6-layer toe/sole volume points + reward-only CBF-RL + `v2.4` natural flat gait + **new `scripts/deploy_g1_depth_preprocess.py` (5-step radius-2 bg-priority `fill_holes`, slashing riser-shadow drift `5.6×`)** | **Recommended first Sim2Real deployment**: `model_31997` passed **19/20 real-robot-grade Sim2Sim tests** (4 stair specs, 8-step downstairs, 1.0 m walled narrow corridor 0 wall hits / 86.8% peak torque, noise + 40 ms delay) |
| **`stage2-explicit-bev`** | **Version 2 · Stage 2 ExplicitBEV `v3.6 NaturalBEV` (Standalone)** | Builds on Stage 1 with **6-channel spatially rolling 2.5D BEV** (`2 mm` freeze gate, `nearest` shift, distance decay, 2-zone self-mask, `[-0.20, +0.72] m` blind-zone seeding, `hole_fill_radius=2`) + **decoupled dual-branch `ExplicitBEVEncoderMoEModel`** + **`v3.5` BiasFold Cross-Modal Warm-Start** + **`v3.6 NaturalBEV` natural flat gait & waist camera-stability fine-tuning** | **High-ceiling perception route**: `v3.5 model_7999` achieved **98.33% explicit stair accuracy / 1.06 cm height MAE / autonomous back-cliff emergency braking / 97.6% support**; `v3.6` polishes flat gait & 0-hit clearance |
| **`footstep-optimization`** | Full Integrated | Mirrors `stage2-explicit-bev` (Stage 0 + Stage 1 `v2.4` + Stage 2 `v3.6` unified) | Default integrated branch |

Inspect code diffs between adjacent branches:
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..stage1-safestair --stat
git diff stage1-safestair..stage2-explicit-bev --stat
```

---

## 2. 200 Hz MuJoCo Benchmarks & Highlights

| Version | Climbed / Steps | Mean / Min Support | Worst Ankle / Heel Overhang | Riser Hits / Peak Force | Min Swing Clear | Key Validation Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 0 · Baseline (`model_21500`) | `8/8` | `86.6%` / low | frequent overhang | `7` / `293 N` | graze | Baseline reference |
| Stage 1 · SafeStair `v2.3 FINAL` (`model_29998`) | **`8/8` (`8` steps)** | **`100.0%` / `100.0%`** | **`+9.4 cm` / `0.0 cm`** | **`0` / `0.0 N`** | **`7.41 cm`** | Perfect 14×30 cm stair climbing |
| **Stage 1 · SafeStair `v2.4 NaturalWalk` (`model_31997`)** | **`8/8` zero-fall** | **`95.7%–100%` (4 specs + downstairs)** | **`0.0 cm`** | **`0` (1.0 m walled: 0 hits)** | **high** | **19/20 Sim2Sim stress tests passed; 86.8% peak torque (0% sat); `fill_holes(r=2)` cuts drift `5.6×`** |
| **Stage 2 · ExplicitBEV `v3.5 BiasFold` (`model_7999`)** | **`8/8` + cliff auto-brake** | **`97.6%` / `78.1%`** | **`+10.1 cm` / `0.0 cm`** | `3` light grazes | `0.81 cm` | **`terrain_levels=6.02`, `cls_acc=98.33%`, `hMAE=1.06 cm`, flat roll std `2.92°`** |
| Stage 2 · ExplicitBEV `v3.6 NaturalBEV` | 3000-iter resume from `model_7999` | target `100%` | centered | target `0` | target `4+ cm` | Flat clearance `0.075 m / 0.25`, double-support `0.30 s / 0.8`, waist `-6.0 / -3.0`, AMP `3.5` |

---

## 3. Quick Start

```bash
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

git checkout stage1-safestair      # Version 1: Stage 1 SafeStair v2.4 + 5-step fill_holes preprocessor
# git checkout stage2-explicit-bev # Version 2: Stage 2 ExplicitBEV v3.6 NaturalBEV

git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0
uv sync --locked && source .venv/bin/activate
isaaclab list_envs --keyword G1_29DoF
```

**Stage 1 (`stage1-safestair`)**:
```bash
GPU_ID=0 CHECKPOINT=/path/to/model_29998.pt MAX_ITERS=2000 bash scripts/run_g1_safestair_resume.sh
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-SafeStair-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

**Stage 2 (`stage2-explicit-bev`, v3.6 NaturalBEV fine-tuning from `model_7999.pt` or BiasFold warm-start from Stage 1)**:
```bash
GPU_ID=0 CHECKPOINT=/path/to/stage2_v35_model_7999.pt MAX_ITERS=3000 bash scripts/run_g1_explicit_bev_train.sh
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-ExplicitBEV-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

---

## 4. Documentation (`docs/`)
- [docs/CHANGELOG.md](docs/CHANGELOG.md) — Full engineering evolution & benchmark metrics
- [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md) — Two-stage technical blueprint
- [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md) — Orbbec Gemini 335 35° head bracket calibration
- [README_UPSTREAM.md](README_UPSTREAM.md) — Original upstream README
