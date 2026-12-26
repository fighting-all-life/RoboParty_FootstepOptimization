# RoboParty_FootstepOptimization

基于 [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train)（Isaac Lab 3.0.0 + MJWarp/Newton + RSL-RL 5.5.1）构建的 **Unitree G1 (29-DoF) + Orbbec Gemini 335 安全爬楼梯与落脚优化仓库**。

本仓库将全部代码（含 `robolab` 与 `rsl_rl` 源码）、执行方案、硬件标定参数、改进日志与启动脚本整理为**三个清晰演进的分支**，可直接浏览差异、按阶段复现与对比消融。

---

## 一、三分支结构与版本对比

| 分支名称 | 对应版本 | 核心内容 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`original`** | 原版 | 上游 `Roboparty/roboparty_train`（含 `robolab`、`rsl_rl`），支持 RPO / RP1 | 对照原版基线、核对代码 diff |
| **`g1-gemini335`** | 替换 Unitree G1 + Gemini 335 版 | 完成 Unitree G1 29-DoF 建模、16 条 AMP 动作重定向、头部 35° Gemini 335 深度相机标定与外壳惯量建模、左右对称增强、独立 MuJoCo Sim2Sim 脚本 | 从零训练 G1 Parkour 基线（`G1_29DoF-Parkour`） |
| **`footstep-optimization`** *(默认分支)* | **台阶踏空与摆动碰撞优化版（阶段一 + 阶段二 v2 全量代码）** | 在 `g1-gemini335` 基础上同时落地**阶段一（SafeStair）**与**阶段二 v2（ExplicitBEV + 空间滚动局部高程图）**完整代码：Cipriano R1 膨胀脚印安全踏面（含脚踝中心防后翻红线）、PolygMap 形态学腐蚀安全踏面、CBF-RL 训练期摆动腿 6-DoF 闭式双机制、RSS 动态安全裕量、3 缓存空间滚动局部高程图（`ds < 2 mm` 静止冻结 + `nearest` 搬移 + `3×3` 中值去噪 + 实机 Leg Odometry 前处理节点）与 `GroupNorm` 显式楼梯几何监督头（后置 LR 耦合 `PPOAMP` + 安全课程化 + ONNX 导出） | 阶段一无缝续训（`G1_29DoF-Parkour-SafeStair`）、阶段二从头训练（`G1_29DoF-Parkour-ExplicitBEV`）与实机前处理部署 |

快速查看相邻版本完整代码改动：
```bash
git diff original..g1-gemini335 --stat
git diff g1-gemini335..footstep-optimization --stat
```

---

## 二、文档与方案索引（`docs/`）

| 文档路径 | 内容简介 |
| :--- | :--- |
| [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md) | **最新核心方案**：融合 6 篇文献（CBF-RL / Explicit Stair Geometry / PolygMap / Cipriano 等）的阶段一（SafeStair）与阶段二（ExplicitBEV）完整设计、RSS 动态裕量推导与双卡排期 |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | 从原版 → G1+Gemini 335 → 阶段一安全优化的完整改进日志与 200 Hz 体检数据对比 |
| [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md) | Unitree G1 EDU U8 头部 35° 支架 Orbbec Gemini 335 实机标定内参、畸变系数、`T_torso_color` 外参与双流实测记录 |
| [docs/roboparty_train_G1_Parkour_路线B执行方案.md](docs/roboparty_train_G1_Parkour_路线B执行方案.md) | G1 29-DoF Parkour + Gemini 335 路线 B 从环境搭建、重定向到训练部署的端到端执行手册 |
| [docs/roboparty_train_Unitree_G1_复现执行方案.md](docs/roboparty_train_Unitree_G1_复现执行方案.md) | Unitree G1 适配 `roboparty_train` 总体复现技术方案 |
| [docs/RoboParty_repro_log.md](docs/RoboParty_repro_log.md) | 服务器真实复现与 `cuda:4` 正式训练过程流水记录 |
| [README_UPSTREAM.md](README_UPSTREAM.md) | 上游 `Roboparty/roboparty_train` 原版英文 README |

---

## 三、核心改动与优化说明

### 3.1 `original` → `g1-gemini335`（替换 Unitree G1 + Orbbec Gemini 335）

1. **Unitree G1 29-DoF 资产与执行器建模**
   - `robolab/robolab/assets/robots/unitree_g1.py`：29-DoF 关节顺序与 `unitree_sdk2` `motor_state[0..28]` 严格 1:1 对齐，配置官方转子惯量、额定力矩/转速、刚度阻尼及通信延迟（`0–2` 步）。
   - `robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml`：集成足底碰撞优化及头部 35° 支架 + Orbbec Gemini 335 外壳（`90×25×25 mm`，`contype="0" conaffinity="0"` 零自遮挡）与 `+0.20 kg` 负载惯量。
2. **Orbbec Gemini 335 深度视觉适配**
   - `robolab/robolab/tasks/manager_based/parkour/g1_parkour_env_cfg.py`：按实机标定参数实现 `raw_depth`（`FOV 91.72° × 60.51°`，近场盲区 `0.67 m`）与 `d2c_depth`（`FOV 85.36° × 55.10°`）双配置；深度历史采样扩展至 `10 帧间隔 × 8 帧 = 1.40 s`（`depth_history_offsets = (70, 60, ..., 0)`）以跨越近身盲区。
3. **AMP 动作库与对称增强**
   - `robolab/data/motions/g1_amp/`：16 条 120 Hz G1 重定向动作（含 8 条上下楼梯/跑楼梯）；
   - `robolab/robolab/tasks/manager_based/parkour/mdp/symmetry/g1.py`：G1 左右镜像数据增强与对称损失。
4. **独立 MuJoCo Sim2Sim 验证脚本**
   - `scripts/sim2sim_g1_parkour_mujoco.py`：加载导出的 `0-depth_encoder.onnx` + `actor.onnx`，在独立 200 Hz MuJoCo 楼梯场景中实时渲染 Gemini 335 深度流并验证零样本迁移。

### 3.2 `g1-gemini335` → `footstep-optimization`（台阶踏空与摆动碰撞优化）

针对 `G1_29DoF-Parkour`（`model_9000`）在 200 Hz MuJoCo 体检中暴露的 **踏空率 `21.1%–45.8%`** 与 **摆动踢台阶立面 `7–9` 次（峰值 `222 N`）**，本分支落地了**阶段一（SafeStair）**全套优化（保持观测/动作维度与基线 100% 一致，支持无缝 `--checkpoint` 续训）：

1. **防踏空（Stance 安全踏面）**：
   - **修复静态踩棱逃逸 bug**（`rewards.py`）：`volume_points_penetration_feet` 增加 `static_vel_floor=0.35` 与 `subtract_tolerance=True`，脚静止踩死在棱边上不再因速度归零逃避惩罚；
   - **Cipriano R1 膨胀脚印安全踏面与脚踝中心防后翻红线**（`feet_tread_safe_margin`）：将足底 `1 cm` 射线扩至 `0.22 × 0.06 m`（前后各外扩 `2 cm`），死守 G1 脚踝转轴中心（`x = 0.0 cm`，后跟 `-5.5 cm` / 足心 `+3.5 cm` / 脚尖 `+12.5 cm`）落入踏面内 `≥ 1.5–2 cm`；标准 `28–30 cm` 楼梯默认 `core_x_bounds=(-0.055, +0.065), min_flat_ratio=0.85`，窄梯（`22–24 cm`）可选收紧至 `(-0.02, +0.08), 0.78`。
2. **防摆动磕碰（Swing 过棱净空 — CBF-RL 双机制）**：
   - **补齐脚尖上表面检测体素**：`SAFE_FEET_VOLUME_POINTS_GRID` 的 Z 范围从 `[-0.035, -0.015] m` 扩至 `[-0.035, +0.020] m`（6 层），完整包络脚尖前上缘与脚背；
   - **8 cm 前瞻棱边包络**：`edges.cylinder_radius = 0.08 m`（脚底惩罚 `tolerance=0.045` → 有效半径 `3.5 cm`，膝部 `tolerance=0.060` → 有效半径 `2.0 cm`），使 CBF 屏障在距棱 `8 cm` 处即可提前生效；
   - **训练期闭式 6-DoF 摆动腿 CBF-QP 滤波 + 有界奖励**（`parkour_env.py` + `swing_toe_riser_cbf_reward`）：利用纯 PyTorch 几何雅可比（兼容 MJWarp/PhysX）仅对**摆动相单腿 6 关节**施加 CBF-RL Eq. (20) 闭式最小修正（限幅 `0.12 rad`，绝不干扰支撑腿平衡），同时克隆动作保护 PPO buffer 中原始策略输出，并以 Eq. (22)-(23) 有界平滑奖励内化安全约束。**Play / ONNX 导出自动关闭滤波器，实机零在线开销**；
   - **自适应阶梯抬脚高 + 收紧立面撞击**：新增 `swing_foot_clearance_stair`，并将 `feet_stumble` 阈值从 `4.0` 收紧至 `1.5` 并叠加连续水平撞击力项。
3. **RSS 动态安全裕量与 Gemini 335 真实域随机化**：
   - 采用 35° 俯角分解 + 独立误差 RSS 合成 + 本体运动学补偿后的残余延迟 $\tau_{\text{res}} = 15\text{ ms}$（水平防踢裕量 `3.2–5.6 cm` 动态调节、竖直 `2.6 cm`、踏面内缩 `~3.0 cm`）；
   - 升级相机噪声管道：`noise_std=0.015` + `PixelFailureNoiseCfg` 丢点 + `delayed_frame_ranges=(1, 3)`（`20–60 ms`）+ 标定支架外参扰动（`±1.5 cm`, `roll/yaw ±2°`, `pitch ±3°`）。
4. **阶段二 v2（ExplicitBEV + 空间滚动局部高程图 + 实机 Leg Odometry 节点，已实机 GPU 验证稳定起飞）**：
   - **空间滚动局部高程图（替代旧版固定 `0.8 s` 时间窗）**（`bev_exteroception.py`）：仅维护 `bev_z_mem` / `bev_conf` / `prev_odom` 3 个轻量化缓存（`50×25 @ 4 cm`），覆盖 `x ∈ [-0.30, +1.70] m, y ∈ [-0.50, +0.50] m`；支持训练期 `1.5%` 比例平移漂移 + `±0.2°` 航向抖动、`ds < 2 mm` 静止冻结门控（站立 3 秒盲区零衰减/棱边零模糊）、`grid_sample(..., mode="nearest", padding_mode="zeros")` 防糊搬移与脚后跟越界自然清零、`3 cm` 防重影融合（`< 3 cm` 按 `0.7/0.3` 平滑，`≥ 3 cm` 立刻覆写）、`exp(-ds / 1.5)` 距离衰减、有效掩码 `3×3` 中值去噪与 `|Δz| ≤ 1.8 cm` 平坦 + `3×3` 形态学腐蚀；
   - **独立实机 / Sim2Sim 前处理节点**（`scripts/deploy_g1_bev_rolling_preprocess.py`）：零 IsaacLab 依赖，内置与 `g1_29dof.xml` 误差 `< 4e-16 m` 的双腿/腰部精确正运动学 + **IMU yaw + 最大支撑力脚锚点 Leg Odometry**，CPU 单步仅 `2.50 ms`，直接输出 `6 × 50 × 25` float32 喂给 `bev_explicit_encoder.onnx`；
   - **自动特权楼梯真值提取**（`stair_gt.py`）：从前向高程走廊自动提取 6 维真值 `[state_cls, h_step, d_step, theta_yaw, d_next_riser, sigma_gt]`；
   - **批不变 `GroupNorm` 双头编码器 + 后置 LR 耦合监督 + 安全课程化**（`encoder_model.py` + `ppo_amp.py` + `parkour_env.py`）：用 `GroupNorm(8)` + `LayerNorm` 替代 `BatchNorm2d`（`B=8/B=1/eval` 一致性 `max_diff = 2.03e-6`），残差特征扩至 `48` 维（总输出 `56` 维）；将 `_update_terrain_aux` 移至 PPO `super().update()` 之后并耦合适应性学习率，彻底消除 epoch-0 伪 KL 尖峰（`ep0_KL = 0.0`）；从头训练初始安全权重对齐 Baseline 温和起步，`tracking_exp_vel_xy > 0.75` 后课程拉升，且 `Stage2SafeStairCbfCfg(min_terrain_level=1)` 仅在晋级楼梯后激活摆动腿 CBF 滤波。

---

## 四、环境配置指南

> 系统要求：Ubuntu 22.04 x64、Python 3.12、NVIDIA GPU（推荐 24GB/48GB 显存）、Isaac Lab 3.0.0 源码置于同级目录 `../IsaacLab-3.0.0`。

```bash
# 1. 克隆本仓库（robolab 与 rsl_rl 已直接内置，无需额外 submodule 拉取）
git clone https://github.com/fighting-all-life/RoboParty_FootstepOptimization.git
cd RoboParty_FootstepOptimization

# 切换所需版本分支（默认已处于 footstep-optimization）
# git checkout original               # 原版 RPO / RP1
# git checkout g1-gemini335           # G1 + Gemini 335 基线版
# git checkout footstep-optimization  # 台阶防踏空 + 摆动防碰撞优化版

# 2. 准备同级 Isaac Lab 3.0.0（已有源码可直接建软链 ln -s /path/to/IsaacLab ../IsaacLab-3.0.0）
git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0.0

# 3. 创建并激活 MJWarp (Newton) 训练环境
uv sync --locked
source .venv/bin/activate

# 4. 验证全部 G1 任务注册成功
isaaclab list_envs --keyword G1_29DoF
```

预期可看到以下 6 个 G1 任务：
- `G1_29DoF-Parkour` / `G1_29DoF-Parkour-Play`
- `G1_29DoF-Parkour-SafeStair` / `G1_29DoF-Parkour-SafeStair-Play`（`footstep-optimization` 分支）
- `G1_29DoF-Parkour-ExplicitBEV` / `G1_29DoF-Parkour-ExplicitBEV-Play`（`footstep-optimization` 分支）

---

## 五、不同版本 / 不同阶段的脚本启动指南

### 5.1 原版分支（`original`）— RPO / RP1 基线

```bash
# 训练 RP1 平地策略
python robolab/scripts/rsl_rl/train.py --task=RP1-Flat --viz=none --logger=tensorboard --num_envs=4096

# 训练 RPO Parkour 策略
python robolab/scripts/rsl_rl/train.py --task=RPO-Parkour --viz=none --logger=tensorboard --num_envs=2048

# 回放并导出 ONNX
python robolab/scripts/rsl_rl/play.py --task=RPO-Parkour-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
```

---

### 5.2 G1 + Gemini 335 基线版（`g1-gemini335` 或 `footstep-optimization` 均可运行）

#### ① 准备 G1 120 Hz AMP 动作（仓库已预置 `robolab/data/motions/g1_amp/*.pkl`，仅重做重定向时执行）
```bash
python robolab/scripts/tools/hhtools/convert_motion.py \
  --robot g1 --output_fps 120 \
  -f /path/to/hhtools/walk.csv \
  -o robolab/data/motions/g1_amp/walk.pkl
```

#### ② 从零训练 `G1_29DoF-Parkour` 基线（阶段零 / 基线卡）
```bash
# 直接命令（24GB 显存推荐 num_envs=2048，48GB 可用 3072–4096）
CUDA_VISIBLE_DEVICES=4 PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour \
  --viz=none --logger=tensorboard \
  --num_envs=2048 --max_iterations=30000

# 或使用封装脚本（支持环境变量覆盖 GPU_ID / NUM_ENVS / MAX_ITERS）
GPU_ID=4 NUM_ENVS=2048 MAX_ITERS=30000 bash scripts/run_g1_parkour_train.sh
```
训练日志与权重落盘在：`logs/rsl_rl/g1_29dof_parkour_gemini335/<timestamp>/model_*.pt`。

#### ③ 导出 ONNX（无界面 Play，自动导出 `0-depth_encoder.onnx` 与 `actor.onnx`）
```bash
CUDA_VISIBLE_DEVICES=4 PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/play.py \
  --task=G1_29DoF-Parkour-Play \
  --num_envs=1 --checkpoint=latest --viz=none --deterministic
```
导出产物位于 `<run_dir>/exported/`（部署时务必同时保留配套 `.onnx.data` 文件）。

---

### 5.3 阶段一：台阶防踏空 + CBF-RL 防磕碰续训（`footstep-optimization` 分支）

> **说明**：`G1_29DoF-Parkour-SafeStair` 观测与动作维度与基线 100% 一致，推荐直接从基线已训好的 checkpoint（如 `model_10000.pt`）无缝续训 `6000` 轮（注意 RSL-RL 的 `--max_iterations` 为**续训增量轮数**，且建议加 `--no-resume_optimizer_state` 重置 Adam 动量）。

#### ① 一键启动阶段一续训（第一张新空卡）
```bash
# 方式 A：使用封装脚本（推荐）
GPU_ID=2 \
CHECKPOINT=/abs/path/to/logs/rsl_rl/g1_29dof_parkour_gemini335/<run_dir>/model_10000.pt \
NUM_ENVS=2048 \
MAX_ITERS=6000 \
bash scripts/run_g1_safestair_resume.sh

# 方式 B：直接命令行启动
CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-SafeStair \
  --checkpoint=/abs/path/to/logs/rsl_rl/g1_29dof_parkour_gemini335/<run_dir>/model_10000.pt \
  --no-resume_optimizer_state \
  --viz=none --logger=tensorboard \
  --num_envs=2048 --max_iterations=6000
```
训练日志与权重独立落盘在：`logs/rsl_rl/g1_29dof_parkour_gemini335_safestair/<timestamp>/`。

#### ② 阶段一回放与无滤波器 ONNX 导出
```bash
# G1_29DoF-Parkour-SafeStair-Play 自动关闭训练期 CBF 滤波器（纯策略零开销推理）
CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/play.py \
  --task=G1_29DoF-Parkour-SafeStair-Play \
  --num_envs=1 --checkpoint=latest --viz=none --deterministic
```

---

### 5.4 独立 200 Hz MuJoCo Sim2Sim 验证（基线与阶段一通用）

加载导出目录下的深度编码器与策略 ONNX（脚本默认读取 `<exported_dir>/depth_parkour.onnx` 与 `<exported_dir>/parkour.onnx`，若导出文件名为 `0-depth_encoder.onnx` / `actor.onnx`，请先建立软链或同步文件名），在独立 MuJoCo 楼梯场景测试实机迁移表现：

```bash
# 带交互窗口运行（默认 raw_depth 模式，14 cm 高台阶，0.6 m/s 前进指令）
.venv/bin/python scripts/sim2sim_g1_parkour_mujoco.py \
  --exported_dir logs/rsl_rl/g1_29dof_parkour_gemini335_safestair/<run_dir>/exported \
  --camera_mode raw_depth \
  --xml robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml \
  --step_height 0.14 \
  --vx 0.6

# 切换 16 cm 高台阶或 D2C 相机流测试
.venv/bin/python scripts/sim2sim_g1_parkour_mujoco.py \
  --exported_dir logs/rsl_rl/g1_29dof_parkour_gemini335_safestair/<run_dir>/exported \
  --camera_mode d2c_depth \
  --xml robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml \
  --step_height 0.16 \
  --vx 0.55
```

---

### 5.5 阶段二 v2：空间滚动局部高程图 + 显式楼梯几何监督（`footstep-optimization` 分支，第二张空卡从头训练）

> **说明**：`G1_29DoF-Parkour-ExplicitBEV` 将视觉输入升级为 `6 × 50 × 25` 空间滚动局部高程图（`bev_z_mem / bev_conf / prev_odom` + `2 mm` 静止冻结 + `nearest` 搬移 + `3×3` 中值去噪），配合 `GroupNorm` 双头显式几何编码器（56 维）、后置 LR 耦合 `terrain_aux` 监督以及温和起步的安全课程化 + `min_terrain_level=1` CBF 门控（梯高课程 `0.05–0.22 m`），在第二张空卡上**从头训练**。

#### ① 一键启动阶段二训练（以 GPU 6 为例）
```bash
# 方式 A：使用封装脚本（推荐）
GPU_ID=6 NUM_ENVS=2048 MAX_ITERS=20000 bash scripts/run_g1_explicit_bev_train.sh

# 方式 B：配合 trainreg 在 tmux 中启动（替换 <GPU_ID> 为空卡编号，例如 6）
trainreg run -- env \
  CUDA_VISIBLE_DEVICES=6 \
  PYTHONUNBUFFERED=1 \
  .venv/bin/python robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-ExplicitBEV \
  --viz=none --logger=tensorboard \
  --num_envs=2048 --max_iterations=20000 \
  2>&1 | tee -a repro_logs/g1_parkour_explicit_bev_v2_trainreg.log
```
训练日志与权重独立落盘在：`logs/rsl_rl/g1_29dof_parkour_gemini335_explicit_bev/<timestamp>/`，TensorBoard 可实时监控 `Loss/learning_rate`、`terrain/cls_acc`、`terrain/mae_h_cm`、`terrain/mae_d_cm`、`terrain/mae_riser_cm`、`terrain/mae_yaw_deg` 及 7 项安全课程权重。

#### ② 阶段二回放与 ONNX 导出（自动导出 `bev_explicit_encoder.onnx` 与 `parkour.onnx`）
```bash
CUDA_VISIBLE_DEVICES=6 PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/play.py \
  --task=G1_29DoF-Parkour-ExplicitBEV-Play \
  --num_envs=1 --checkpoint=latest --viz=none --deterministic
```

#### ③ 实机 / Sim2Sim 空间滚动高程图前处理节点自检（零 IsaacLab 依赖）
```bash
# 运行独立 Leg Odometry + 空间滚动局部高程图前处理自测（CPU 单步 ~2.5 ms）
.venv/bin/python scripts/deploy_g1_bev_rolling_preprocess.py
```

完整架构与推导详见：[docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md)。

---

## 六、量化验收目标汇总

| 评估指标（200 Hz MuJoCo 8 级连续楼梯） | 基线 `model_9000`（`g1-gemini335`） | 阶段一验收线（`SafeStair`） | 阶段二验收线（`ExplicitBEV`） |
| :--- | :-: | :-: | :-: |
| `14/16 cm × 30 cm` 足心踏入 `< 6 cm`（踏空/踩浅） | `21.1% / 45.8%` | **`0% / 0%`** | **`0% / 0%`** |
| 脚跟悬空 `> 3 cm` 步数 | `4 / 11` 步 | **`0 / 0` 步** | **`0 / 0` 步** |
| 摆动踢台阶立面（`F_xy > 5 N`） | `7 / 9` 次 | **`0 / 0` 次** | **`0 / 0` 次** |
| 摆动过棱最小净空 | `< 1.0 cm` | **`≥ 3.0 cm`** | **`≥ 3.5 cm`** |
| 域外泛化（未见 `20–22 cm` 高台阶） | — | `≥ 60%` | **`≥ 85%`** |
| 实机端到端推理耗时（无在线 QP 滤波） | `< 5 ms` | `< 5 ms` | `< 8 ms` |

---

## 七、致谢与参考

- [Roboparty/roboparty_train](https://github.com/Roboparty/roboparty_train) / [IsaacLab](https://github.com/isaac-sim/IsaacLab) / [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- **CBF-RL**: *Safety Filtering Reinforcement Learning in Training with Control Barrier Functions* (`arXiv:2510.14959v6`)
- **Explicit Stair Geometry Conditioning**: *Explicit Stair Geometry Conditioning for Robust Humanoid Locomotion* (`arXiv:2605.09944`)
- **PolygMap**: *A Perceptive Locomotion Framework for Humanoid Robot Stair Climbing* (`arXiv:2510.12346v2`)
- **World of Stairs**: Cipriano et al., *Humanoid motion generation in a world of stairs*, RAS 2023
