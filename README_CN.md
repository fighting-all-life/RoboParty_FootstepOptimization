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
| **`stage1-safestair`** | **版本一 · Stage 1 SafeStair `v2.4 NaturalWalk`（独立极简版）** | **零额外真机前处理节点**（与原版 100% 共用 `depth_parkour.onnx` + `parkour.onnx`）：189 射线纯地形双向安全踏面（`+6 cm` 前方脚尖防顶立面护栏 + 后方防脚踝悬空）+ 6 层虚拟点阵 + 纯奖励版 CBF-RL + `v2.4` 自然平地步态（双支撑恢复、8.5 cm 柔和抬脚、自然脚掌滚转与 AMP 3.2 风格牵引） | **推荐优先上真机**：直接替换 ONNX，`v2.3` 实测八级楼梯 **100% 满支撑 / 0 磕碰 / 7.41 cm 净空**，`v2.4` 补齐真人自然平地步态 |
| **`stage2-explicit-bev`** | **版本二 · Stage 2 ExplicitBEV `v3.5 BiasFold`（独立完整版）** | 在 Stage 1 `v2.4` 基础上引入 **6 通道空间滚动 2.5D BEV**（`2 mm` 静止冻结门控 + `nearest` 防糊搬移 + 距离衰减记忆 + 2 区自遮挡掩码 + `[-0.20, +0.72] m` 全盲区复位播撒）+ **解耦双分支 `ExplicitBEVEncoderMoEModel`**（`8-D` 显式楼梯几何头 + `248-D` PPO 空间分支，严隔离双优化器）+ **`v3.5` 首层线性偏置对齐跨模态热启动（`PPOAMP.load`）** + 零依赖实机 Leg Odometry 前处理节点 | **高精度感知上限路线**：显式输出楼梯类型/台阶高/踏深/立面距/偏航角，应对长盲区与复杂变阶楼梯 |
| **`footstep-optimization`** | 全量汇总分支 | 与 `stage2-explicit-bev` 同步，包含 Stage 0 / Stage 1 `v2.4` / Stage 2 `v3.5` 全量代码 | 默认汇总入口 |

快速查看任意相邻版本代码差异：
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..stage1-safestair --stat
git diff stage1-safestair..stage2-explicit-bev --stat
```

---

## 二、核心算法与实测对比

### 2.1 200 Hz MuJoCo 14 cm × 30 cm 八级楼梯实测演进

| 版本 | 登顶 / 步数 | 踏面平均 / 最低支撑率 | 最差脚踝落点 / 脚跟悬空 | 撞立面次数 / 峰值力 | 最小摆动净空 | 平地横摆 / 步宽 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0 · Baseline (`model_21500`) | `8/8` | `86.6%` / 低 | 多次悬空 | `7` 次 / `293 N` | 擦边 | `5.09 cm` / `23.4 cm` |
| Stage 1 · SafeStair `v2.2` (`model_26499`) | `8/8` (`12` 步) | `90.6%` / `37.3%` | `-3.8 cm` / `7.4 cm` | `8` 次 / `216.8 N` | `0.02 cm` | `10.53 cm` / `27.1 cm` |
| **Stage 1 · SafeStair `v2.3 FINAL` (`model_29998`)** | **`8/8`（一步一阶 `8` 步）** | **`100.0%` / `100.0%`** | **`+9.4 cm` / `0.0 cm`** | **`0` 次 / `0.0 N`** | **`7.41 cm`** | **`5.68 cm` / `23.5 cm`** |
| Stage 1 · SafeStair `v2.4 NaturalWalk` | 继承 `v2.3` 全套楼梯满分奖励，专修平地高抬腿（`16.1 → ~8.5 cm`）、双支撑过渡（`0% → 15–25%`）与踝关节自然滚转蹬地 |

### 2.2 版本一（`stage1-safestair` · `v2.4 NaturalWalk`）核心设计
1. **双向锁定黄金踏面区（防踏空 + 防顶立面）**：
   - 足底扫描仪前扩至 `x ∈ [-7.5, +18.5] cm`（`27 × 7 = 189` 射线，`feet_at_plane` 按 `ref_num_rays=95.0` 等价归一化）；
   - `feet_tread_safe_margin` 纯地形斜率限幅平面拟合（`max_walkable_slope = 0.35`）+ `+6 cm` 前方脚尖护栏（`toe_riser_guard_x = (0.125, 0.185)`, `toe_riser_penalty_scale = 6.0`），课程 `init = -0.45 → final = -1.50`（`lin_vel_threshold = (0.55, 0.72)`）：平地 25° 蹬地、12° 斜坡与居中落脚（`ank = +8..+11.5 cm`）惩罚严格 `0.0000`，深踏（`+18 cm → 2.65`）与悬空（`-2 cm → 2.39`）双向强推回。
2. **纯奖励版 CBF-RL 零磕碰过棱**：6 层脚尖/脚底虚拟点阵（`z ∈ [-3.5, +2.0] cm`, `stairs_weight_min = 0.50`）+ `apply_action_filter = False, min_terrain_level = 2`，完全内化 `>7 cm` 过棱净空。
3. **自然平地真人步态（`v2.4`）**：`flat_swing_foot_clearance(target=0.085 m, w=0.35)`、`feet_air_time_positive_biped(threshold=0.32 s, w=1.0)`、`swing_foot_orientation_l2(-0.20)`、`feet/knee_close_y_gauss(0.18 m)`、`waist_roll_yaw / sway(-3.0)` + 清洗 13 条 AMP（`style_reward_scale = 3.2`）。

### 2.3 版本二（`stage2-explicit-bev` · `v3.5 BiasFold`）核心设计
在完整继承 Stage 1 `v2.4` 全部奖励的基础上升级感知与跨模态迁移机制：
1. **3 缓存空间滚动 2.5D BEV（`bev_exteroception.py`）**：`6 × 50 × 25`（`4 cm/格`），含 `ds < 2 mm` 静止冻结门控、`nearest` 防糊搬移、`exp(-ds/1.5)` 距离衰减、纯地形光追 + 2 区物理自遮挡掩码、**`x ∈ [-0.20, +0.72] m` 全盲区复位播撒（`foot_seed_conf = 0.50`）**、3×3 中值去噪与形态学腐蚀安全踏面通道；配套零依赖实机节点 `scripts/deploy_g1_bev_rolling_preprocess.py`。
2. **解耦双分支 `ExplicitBEVEncoderMoEModel` + 严隔离双优化器**：`8-D` 截断显式楼梯几何头（`terrain_aux_optimizer` 独立训练）+ `248-D` PPO 空间分支 = `256-D`（与 Stage 1 深度潜空间 1:1 等宽）。
3. **`v3.5` 首层线性偏置对齐跨模态热启动（`PPOAMP.load`）**：直接传 Stage 1 权重（如 `model_29998.pt`）启动 Stage 2 时，自动重建教师深度 CNN 计算平地流形 `z_flat` 与初始 `z_bev0`，对 5 个 MoE 首层（gate + 4 experts）做温和视觉权重初始化并把精确偏移 `W_vis_old @ z_flat - W_vis_new @ z_bev0` 折叠进 bias——零网络结构改动、100% 兼容 ONNX，**训练第 87 轮即达 `ep_len = 463.5`、`Mean reward = +21.8`、`cls_acc = 85.6%`**。

---

## 三、环境搭建与分支启动指南

> 环境要求：Ubuntu 22.04 x64、Python 3.12、NVIDIA GPU（Stage 1 推荐 ≥24 GB，Stage 2 `num_envs=2048` 推荐 ≥32 GB）、同级目录准备 `../IsaacLab-3.0.0`。

```bash
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

# 按需切换分支：
git checkout stage1-safestair      # 版本一：Stage 1 SafeStair v2.4 NaturalWalk（极简 ONNX）
# git checkout stage2-explicit-bev # 版本二：Stage 2 ExplicitBEV v3.5 BiasFold（滚动 BEV + 显式头）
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

# 回放并导出 ONNX（depth_parkour.onnx + parkour.onnx，零额外节点直上真机）
python robolab/scripts/rsl_rl/play.py   --task=G1_29DoF-Parkour-SafeStair-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

### 3.2 版本二启动（`stage2-explicit-bev` · `v3.5 BiasFold`）
```bash
# 强烈推荐：传入 Stage 1 深度权重触发 v3.5 BiasFold 跨模态热启动（第 0 轮即稳健行走，8000 iter 即可收敛）
GPU_ID=0 CHECKPOINT=/path/to/stage1_model_29998.pt MAX_ITERS=8000 bash scripts/run_g1_explicit_bev_train.sh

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
