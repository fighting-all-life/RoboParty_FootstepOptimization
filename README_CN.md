# RoboParty_FootstepOptimization

[中文](README_CN.md) | [English](README.md)

基于 [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train)（Isaac Lab 3.0.0 + MJWarp/Newton 1.6.1 + RSL-RL 5.5.1）构建的 **Unitree G1 (29-DoF) + Orbbec Gemini 335 安全爬楼梯与落脚优化仓库**。

> 当前所在分支：**`footstep-optimization`**

---

## 一、分支结构与版本总览

本仓库维护 **5 条清晰演进分支**（核心优化拆分为两条独立路线分支，支持单独拉取复现、消融对比或直接真机部署）：

| 分支名称 | 版本定位 | 核心特性 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`original`** | 上游原版 | `Roboparty/roboparty_train`（含 `robolab` + `rsl_rl`），面向 RPO / RP1 | 基线对照、核对原始实现 |
| **`g1-gemini335`** | Stage 0 · G1 基线版 | Unitree G1 29-DoF（锁死 `unitree_sdk2` 顺序）+ 头部 35° Orbbec Gemini 335 标定与外壳建模 + AMP 动作 + 左右对称 | 训练基线 `G1_29DoF-Parkour` |
| **`stage1-safestair`** | **版本一 · Stage 1 SafeStair `v2.4 NaturalWalk`（独立极简版）** | **零额外感知模型变更**（100% 共用 `depth_parkour.onnx` + `parkour.onnx`）：189 射线纯地形双向安全踏面 + 6 层脚尖虚拟点阵 + 纯奖励版 CBF-RL + `v2.4` 自然平地步态 + **新增 `scripts/deploy_g1_depth_preprocess.py`（半径 2 背景优先补洞 5 步真机前处理，空洞横漂降 `5.6×`）** | **推荐优先上真机**：`model_31997` 通过 **19/20 真机级 Sim2Sim 压力测试**（含 4 规格变阶梯、下 8 级楼梯、1.0 m 带墙窄梯 0 擦墙 / 86.8% 峰值力矩、噪点+40 ms 延迟） |
| **`stage2-explicit-bev`** | **版本二 · Stage 2 ExplicitBEV `v3.6 NaturalBEV`（独立完整版）** | 在 Stage 1 基础上引入 **6 通道空间滚动 2.5D BEV**（`2 mm` 静止冻结门控 + `nearest` 防糊搬移 + 距离衰减记忆 + 2 区自遮挡掩码 + `[-0.20, +0.72] m` 全盲区复位播撒 + `hole_fill_radius=2` 补洞）+ **解耦双分支 `ExplicitBEVEncoderMoEModel`**（`8-D` 显式楼梯几何头 + `248-D` PPO 空间分支）+ **`v3.5` BiasFold 跨模态热启动** + **`v3.6 NaturalBEV` 自然平地/稳腰/满护栏续训配置** | **高精度感知上限路线**：`v3.5 model_7999` 实测 **98.33% 显式识别 / 1.06 cm 阶高误差 / 悬崖自主急停 / 97.6% 支撑率**，`v3.6` 进一步收平地步态与稳腰 |
| **`footstep-optimization`** | 全量汇总分支 | 与 `stage2-explicit-bev` 同步，包含 Stage 0 / Stage 1 `v2.4` / Stage 2 `v3.6` 全量代码 | 默认汇总入口 |

快速查看任意相邻版本代码差异：
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..stage1-safestair --stat
git diff stage1-safestair..stage2-explicit-bev --stat
```

---

## 二、核心算法与 200 Hz MuJoCo 实测对比

### 2.1 八级 14 cm × 30 cm 楼梯与全场景实测演进

| 版本 | 登顶 / 步数 | 踏面平均 / 最低支撑率 | 最差脚踝落点 / 脚跟悬空 | 撞立面次数 / 峰值力 | 最小摆动净空 | 核心特征与亮点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 0 · Baseline (`model_21500`) | `8/8` | `86.6%` / 低 | 多次悬空 | `7` 次 / `293 N` | 擦边 | 基线对比 |
| Stage 1 · SafeStair `v2.2` (`model_26499`) | `8/8` (`12` 步) | `90.6%` / `37.3%` | `-3.8 cm` / `7.4 cm` | `8` 次 / `216.8 N` | `0.02 cm` | 初版居中优化 |
| Stage 1 · SafeStair `v2.3 FINAL` (`model_29998`) | **`8/8`（`8` 步）** | **`100.0%` / `100.0%`** | **`+9.4 cm` / `0.0 cm`** | **`0` 次 / `0.0 N`** | **`7.41 cm`** | 楼梯全项满分 |
| **Stage 1 · SafeStair `v2.4 NaturalWalk` (`model_31997`)** | **`8/8` 零摔倒** | **`95.7%–100%`（4 规格梯 + 下楼）** | **`0.0 cm` 悬空** | **`0` 次（1.0 m 窄梯 0 擦墙）** | **高净空** | **19/20 真机级 Sim2Sim 过关；峰值力矩 86.8%（0% 饱和）；补洞横漂降 5.6×** |
| **Stage 2 · ExplicitBEV `v3.5 BiasFold` (`model_7999`)** | **`8/8` + 悬崖自主急停** | **`97.6%` / `78.1%`** | **`+10.1 cm` / `0.0 cm`** | `3` 次轻擦 | `0.81 cm` | **`terrain_levels=6.02`、`cls_acc=98.33%`、`hMAE=1.06 cm`、平地横滚仅 `2.92°`** |
| Stage 2 · ExplicitBEV `v3.6 NaturalBEV` | 基于 `model_7999` 续训 3000 iter | 目标 `100%` | 居中无悬空 | 目标 `0` 次 | 目标 `4+ cm` | 平地抬脚 `7.5 cm` + 双支撑释放 + 稳腰（`-6.0 / -3.0`）+ AMP `3.5` |

### 2.2 版本一（`stage1-safestair` · `v2.4 NaturalWalk` + 5 步真机补洞）
1. **双向锁定黄金踏面区**：189 射线纯地形斜率限幅平面拟合（`x ∈ [-7.5, +18.5] cm`）+ `+6 cm` 前方脚尖护栏（`toe_riser_penalty_scale = 6.0`）+ 6 层脚尖/脚底虚拟点阵 + 纯奖励版 CBF-RL；
2. **自然平地步态（`v2.4`）**：`flat_swing_foot_clearance(0.085 m, w=0.35)`、`feet_air_time_positive_biped(0.32 s, w=1.0)`、`swing_foot_orientation_l2(-0.20)` + 清洗 13 条 AMP（`style = 3.2`）；
3. **真机 5 步深度预处理（`scripts/deploy_g1_depth_preprocess.py`）**：针对 Gemini 335 在台阶垂直立面处的 `depth = 0` 空洞阴影，引入半径 2 最远背景优先补洞（`fill_holes_bg_priority`）+ `3×3` 中值去噪，纯 NumPy 零依赖，将空洞横漂从 `28.5 cm` 降至 `5.1 cm`（降 `5.6×`）。

### 2.3 版本二（`stage2-explicit-bev` · `v3.6 NaturalBEV`）
在继承 Stage 1 奖励与 `v3.5 BiasFold` 跨模态热启动（`PPOAMP.load`）基础上，引入：
1. **3 缓存空间滚动 2.5D BEV（`bev_exteroception.py` + `scripts/deploy_g1_bev_rolling_preprocess.py`）**：`6 × 50 × 25`（`4 cm/格`），含 `2 mm` 静止冻结门控、`nearest` 防糊搬移、`exp(-ds/1.5)` 距离衰减、纯地形光追 + 2 区自遮挡掩码、`[-0.20, +0.72] m` 全盲区复位播撒及 `hole_fill_radius = 2` 实机补洞；
2. **解耦双分支 `ExplicitBEVEncoderMoEModel`**：`8-D` 显式楼梯几何头（独立监督优化器，实测 `98.33%` 分类、`1.06 cm` 阶高 MAE）+ `248-D` PPO 空间分支；
3. **`v3.6 NaturalBEV` 续训精调**：平地清障目标 `0.075 m / 0.25`、双支撑 `threshold = 0.30 s / 0.8`、AMP `3.5`、腰部 `waist_roll_yaw = -6.0` & `waist_pitch = -3.0` 稳住头部 35° 相机，并保持满强度续训楼梯护栏（`-0.80 / 0.45 / -8.0`）。

---

## 三、环境搭建与分支启动指南

> 环境要求：Ubuntu 22.04 x64、Python 3.12、NVIDIA GPU（Stage 1 推荐 ≥24 GB，Stage 2 `num_envs=2048` 推荐 ≥32 GB）、同级目录准备 `../IsaacLab-3.0.0`。

```bash
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

# 按需切换分支：
git checkout stage1-safestair      # 版本一：Stage 1 SafeStair v2.4 + 5步补洞脚本（极简 ONNX）
# git checkout stage2-explicit-bev # 版本二：Stage 2 ExplicitBEV v3.6 NaturalBEV（滚动 BEV + 显式头）
# git checkout g1-gemini335        # Stage 0：Unitree G1 + Gemini 335 基线
# git checkout original            # 上游原版 RPO / RP1

git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0
uv sync --locked && source .venv/bin/activate
isaaclab list_envs --keyword G1_29DoF
```

### 3.1 版本一启动（`stage1-safestair` · `v2.4 NaturalWalk`）
```bash
# 从 Stage 1 v2.3（或 Stage 0 Baseline）无缝微调
GPU_ID=0 CHECKPOINT=/path/to/model_29998.pt MAX_ITERS=2000 bash scripts/run_g1_safestair_resume.sh

# 回放并导出 ONNX（depth_parkour.onnx + parkour.onnx，真机配 scripts/deploy_g1_depth_preprocess.py）
python robolab/scripts/rsl_rl/play.py   --task=G1_29DoF-Parkour-SafeStair-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

### 3.2 版本二启动（`stage2-explicit-bev` · `v3.6 NaturalBEV`）
```bash
# 方式 A：基于已完训的 Stage 2 v3.5 model_7999.pt 续训 3000 iter 精调平地步态与稳腰（推荐）
GPU_ID=0 CHECKPOINT=/path/to/stage2_v35_model_7999.pt MAX_ITERS=3000 bash scripts/run_g1_explicit_bev_train.sh

# 方式 B：从 Stage 1 深度权重触发 v3.5 BiasFold 跨模态热启动（8000 iter）
GPU_ID=0 CHECKPOINT=/path/to/stage1_model_31997.pt MAX_ITERS=8000 bash scripts/run_g1_explicit_bev_train.sh

# 回放并导出 ONNX（bev_explicit_encoder.onnx + parkour.onnx，真机配 scripts/deploy_g1_bev_rolling_preprocess.py）
python robolab/scripts/rsl_rl/play.py   --task=G1_29DoF-Parkour-ExplicitBEV-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

---

## 四、文档索引（`docs/`）
- [docs/CHANGELOG.md](docs/CHANGELOG.md)：全阶段演进日志与量化对比
- [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md)：两阶段架构设计与文献融合方案
- [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md)：Gemini 335 头部 35° 支架实机标定参数
- [docs/roboparty_train_G1_Parkour_路线B执行方案.md](docs/roboparty_train_G1_Parkour_路线B执行方案.md)：G1 29-DoF 端到端复现执行手册
- [README_UPSTREAM.md](README_UPSTREAM.md)：上游 `Roboparty/roboparty_train` 原始说明
