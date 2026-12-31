# RoboParty_FootstepOptimization

[中文](README_CN.md) | [English](README.md)

基于 [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train)（Isaac Lab 3.0.0 + MJWarp/Newton 1.6.1 + RSL-RL 5.5.1）构建的 **Unitree G1 (29-DoF) + Orbbec Gemini 335 安全爬楼梯与落脚优化仓库**。

> 当前所在分支：**`footstep-optimization`**

---

## 一、分支结构与版本总览

本仓库按清晰演进关系维护 **5 条独立分支**，其中两个最终优化版本各自独立成支，方便直接拉取复现、消融对比或真机部署：

| 分支名称 | 版本定位 | 核心特性 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`original`** | 上游原版 | `Roboparty/roboparty_train`（含 `robolab` + `rsl_rl`），面向 RPO / RP1 | 基线对照、核对原始实现 |
| **`g1-gemini335`** | Stage 0 · G1 基线版 | Unitree G1 29-DoF（锁死 `unitree_sdk2` 顺序）+ 头部 35° Orbbec Gemini 335 标定与外壳建模 + 16 条 AMP 动作 + 左右对称 | 训练基线 `G1_29DoF-Parkour` |
| **`stage1-safestair`** | **版本一 · Stage 1 SafeStair v2.2 FINAL（独立干净版）** | **零额外真机前处理节点**（与 Stage 0 完全共用 `depth_parkour.onnx` + `parkour.onnx`）：纯地形相对安全踏面 + **`+5 cm` 前方脚尖防顶立面护栏** + 6 层脚尖/脚底虚拟点阵 + 纯奖励版 CBF-RL + 平地速度加权抬脚/防脚尖下垂 + 防猫步内扣/外八扭胯/左右横摆 + 清洗 13 条 AMP 激活 | **推荐优先上真机**：直接替换 ONNX 即可获得居中防踏空、防磕立面与舒展直立平地步态 |
| **`stage2-explicit-bev`** | **版本二 · Stage 2 ExplicitBEV v3.3 FINAL（独立完整版）** | 在 `stage1-safestair` v2.2 基础上引入 **6 通道空间滚动 2.5D BEV**（`2 mm` 静止冻结门控 + `nearest` 防糊搬移 + 距离衰减记忆 + 2 区自遮挡掩码 + 复位足底播撒）+ **解耦双分支 `ExplicitBEVEncoderMoEModel`**（`8-D` 截断显式楼梯几何头 + `248-D` PPO 空间分支，严隔离双优化器）+ 零依赖实机 Leg Odometry 前处理节点 | **高精度上限路线**：显式估计台阶高/踏深/立面距离/偏航角，应对复杂楼梯与长时间盲区 |
| **`footstep-optimization`** | 全量汇总分支 | 与 `stage2-explicit-bev` 同步，包含 Stage 0 / Stage 1 v2.2 / Stage 2 v3.3 全量代码 | 默认汇总入口（兼容历史链接） |

快速查看任意相邻版本代码差异：
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..stage1-safestair --stat
git diff stage1-safestair..stage2-explicit-bev --stat
```

---

## 二、核心算法与技术优化说明

### 2.1 整体训练框架
- **物理引擎**：Isaac Lab 3.0.0 + Newton 1.6.1 / MJWarp（200 Hz 物理步长 `dt = 0.005 s`，50 Hz 策略控制 `decimation = 4`）。
- **核心算法**：`PPO + LSGAN AMP（对抗运动先验，R_mix = 0.3·R_task + 0.7·R_style）+ 左右镜像数据增强/镜像损失 + 地形/安全双课程学习`。
- **网络结构**：`768-D` 本体历史（8 帧 × 96-D）+ `256-D` 视觉潜特征 → 4 专家 MoE Actor（`256-128-64`）→ 29-DoF 关节目标；Critic 采用 `2640-D` 特权高度场 MLP。

### 2.2 版本一（`stage1-safestair` · v2.2 FINAL）核心改进
1. **双向锁定安全落脚（防踏空 + 防顶立面）**：
   - 将足底高度扫描仪向前不对称拓展至 `x ∈ [-7.5, +17.5] cm`（`26 × 7 = 182` 射线，`feet_at_plane` 通过 `ref_num_rays=95.0` 保持与 Baseline 严格同尺度）；
   - `feet_tread_safe_margin` 采用**纯地形斜率限幅平面拟合**（`max_walkable_slope = 0.35`）+ **`+5 cm` 前方脚尖防顶立面护栏**（`toe_riser_guard_x = (0.125, 0.175)`）：平地 25° 蹬地、12° 光滑斜坡、30 cm 标准梯居中（`ank = +10 cm`）与 26 cm 窄梯居中（`ank = +8 cm`）惩罚严格 **`0.0000`**；脚踝悬空 `-2 cm`（`1.50`）或踏深至 `ank = +16.7 cm`（`1.09`）均触发强推回。
2. **防摆动磕碰（纯奖励版 CBF-RL，零 Sim2Sim 落差）**：
   - 6 层足部点阵（`z ∈ [-3.5, +2.0] cm` 覆盖脚尖与脚背）、`8 cm` 虚拟棱边前瞻圆柱；
   - `apply_action_filter = False, min_terrain_level = 2`，通过有界平滑 CBF 奖励（`swing_toe_riser_cbf`）与阶梯自适应抬脚（`swing_foot_clearance_stair`）完全内化净空，杜绝训练期滤器拐杖依赖。
3. **平地舒展直立步态（根治抬腿低、猫步内扣与左右晃动）**：
   - **平地抬脚 + 消脚尖下垂**：新增速度加权 `flat_swing_foot_clearance`（目标脚底 `11.5 cm` / 踝高 `15.0 cm`，上下楼自动关闭）与 `±10.3°` 死区 `swing_foot_orientation_l2`；
   - **消猫步内扣与外八扭胯**：按 G1 实测站姿脚宽 `23.70 cm` / 膝宽 `23.72 cm`，提升 `feet_close_y_gauss / knee_close_y_gauss` 阈值至 `0.21 / 0.20 m`（`-1.5`），强化 `leg_yaw_deviation (-0.35, scale=2.0)` 并新增 `ankle_roll_deviation (-0.25)`；
   - **压低左右横摆 + 激活 AMP**：新增直行横向阻尼 `base_lin_vel_y_sway_l2 (-1.5)`、骨盆本体锁 `pelvis_base_orientation_l2 (-2.5)`、躯干锁 `-4.0`、骨盆+躯干双角速度阻尼 `-0.30`、腰部/髋外展约束；剔除 3 条高摆腰 `stairs_climbing_jog_*`（保留 13 条干净动作，`neutral_walk` ×3），软化判别器（`disc_lr=2.5e-5, gp=10.0, style_reward_scale=2.5`）。

### 2.3 版本二（`stage2-explicit-bev` · v3.3 FINAL）核心改进
在完整继承 `stage1-safestair` v2.2 全部楼梯安全与平地步态奖励的基础上，升级视觉感知与网络架构：
1. **3 缓存空间滚动 2.5D BEV（`bev_exteroception.py`）**：`6 × 50 × 25`（`4 cm/格`，覆盖 `x ∈ [-0.30, +1.70] m, y ∈ [-0.50, +0.50] m`），内置 `ds < 2 mm` 静止冻结门控、`grid_sample(mode="nearest")` 防糊搬移、`exp(-ds/1.5)` 距离衰减、`3×3` 中值去噪与 `3×3` 形态学腐蚀安全踏面通道、纯地形光追 + 2 区物理自遮挡掩码 + 复位足底播撒（`foot_seed_conf=0.65`）。
2. **解耦双分支 `ExplicitBEVEncoderMoEModel` + 严隔离双优化器（`encoder_model.py`, `ppo_amp.py`）**：`8-D` 显式楼梯几何头（`detach_explicit=True`）+ `248-D` PPO 空间分支 = `256-D`（`GroupNorm(8)` 批不变）；主 PPO 优化器与 `terrain_aux_optimizer` 严格不相交，彻底消除梯度冲突与 KL 尖峰。
3. **独立实机前处理节点（`scripts/deploy_g1_bev_rolling_preprocess.py`）**：零 Isaac Lab 依赖，内置精确 G1 正运动学与最大支撑力脚锚点 Leg Odometry，与训练侧 5 项核心逻辑严格对齐，可直接喂给 `bev_explicit_encoder.onnx` + `parkour.onnx`。

---

## 三、阶段性实测数据参考

| 版本 | 关键指标（200 Hz MuJoCo 14 cm × 30 cm 八级楼梯 / 训练收敛） |
| :--- | :--- |
| Stage 0 · Baseline (`model_21500`) | 8/8 登顶，平均支撑率 `86.6%`，存在多次脚踝悬空与立面撞击；平地抬脚 `14.2 cm`，脚间距 `23.4 cm`，重心横摆 `5.09 cm` |
| Stage 1 · SafeStair v2 (`model_27499`) | `terrain_levels = 5.18`、`time_out = 81.95%`；8/8 登顶零摔倒，平均支撑率 **`99.6%`**（最低 `98.1%`），脚踝悬空 **`0`**，脚跟悬空 **`0.0 cm`**（推动了 v2.2 补齐前方脚尖护栏与平地步态约束） |
| Stage 1 · SafeStair v2.2 FINAL | 6 项物理与配置核验全过（平地/斜坡/居中落脚严格 `0.0000`）；续训前 832 轮 `AMP/style_reward` 即升至 **`0.0137`**（历史最高），`terrain_levels = 4.89` |
| Stage 2 · ExplicitBEV v3.x | 9000 轮显式几何头达 **`cls_acc = 97.52%`**、阶高误差 **`0.89 cm`**、踏深误差 **`1.36 cm`**、立面距离误差 `4.57 cm`、偏航角误差 `2.98°` |

---

## 四、环境搭建与分支启动指南

> 环境要求：Ubuntu 22.04 x64、Python 3.12、NVIDIA GPU（推荐 24 GB / 48 GB）、同级目录准备 `../IsaacLab-3.0.0`。

```bash
# 1. 克隆仓库并切换所需版本分支
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

# 按需选择分支：
git checkout stage1-safestair      # 版本一：极简真机零额外节点优化版 (v2.2 FINAL)
# git checkout stage2-explicit-bev # 版本二：空间滚动 2.5D BEV + 显式几何解耦双分支版 (v3.3 FINAL)
# git checkout g1-gemini335        # Stage 0：Unitree G1 + Gemini 335 基线
# git checkout original            # 上游原版 RPO / RP1

# 2. 准备同级 Isaac Lab 3.0.0
git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0

# 3. 安装并激活 MJWarp (Newton) 环境
uv sync --locked
source .venv/bin/activate
isaaclab list_envs --keyword G1_29DoF
```

### 4.1 版本一启动（`stage1-safestair` 分支 · v2.2 FINAL）
```bash
# 基于 Baseline model_21500.pt 无缝续训（推荐 5000 iter，首次切换奖励加 --no-resume_optimizer_state）
GPU_ID=0 CHECKPOINT=/path/to/logs/rsl_rl/g1_29dof_parkour_gemini335/<run>/model_21500.pt   MAX_ITERS=5000 bash scripts/run_g1_safestair_resume.sh

# 回放并导出 ONNX（输出 depth_parkour.onnx + parkour.onnx，零额外节点直上真机）
python robolab/scripts/rsl_rl/play.py   --task=G1_29DoF-Parkour-SafeStair-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

### 4.2 版本二启动（`stage2-explicit-bev` 分支 · v3.3 FINAL）
```bash
# 从头训练（20000 iter）
GPU_ID=0 MAX_ITERS=20000 bash scripts/run_g1_explicit_bev_train.sh

# 或从已有 Stage 2 权重断点续训
GPU_ID=0 CHECKPOINT=/path/to/logs/rsl_rl/g1_29dof_parkour_gemini335_explicit_bev/<run>/model_9000.pt   MAX_ITERS=11000 bash scripts/run_g1_explicit_bev_train.sh

# 回放并导出 ONNX（输出 bev_explicit_encoder.onnx + parkour.onnx，部署配 scripts/deploy_g1_bev_rolling_preprocess.py）
python robolab/scripts/rsl_rl/play.py   --task=G1_29DoF-Parkour-ExplicitBEV-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

---

## 五、文档索引（`docs/`）
- [docs/CHANGELOG.md](docs/CHANGELOG.md)：全阶段演进日志与量化对比
- [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md)：两阶段架构设计与文献融合方案
- [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md)：Gemini 335 头部 35° 支架实机标定参数
- [docs/roboparty_train_G1_Parkour_路线B执行方案.md](docs/roboparty_train_G1_Parkour_路线B执行方案.md)：G1 29-DoF 端到端复现执行手册
- [README_UPSTREAM.md](README_UPSTREAM.md)：上游 `Roboparty/roboparty_train` 原始说明
