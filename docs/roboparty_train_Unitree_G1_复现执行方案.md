# `roboparty_train`（Isaac Lab 3.0 + MJWarp/PhysX）替换为 Unitree G1 完整复现执行方案

> **目标平台**：**Unitree G1（推荐 29-DoF 标准版 `g1_29dof.xml`，文末附 23-DoF 裁剪说明）**  
> **适用路线**：`Isaac Lab 3.0 + MJWarp 底座搭建` → `G1 29-DoF 建模与执行器接入` → `Direct Flat/Rough 跑通` → `HHTools 动作重定向（AMP / BeyondMimic）` → `深度视觉 Parkour 适配` → `MuJoCo Sim2Sim 闭环验证` → `G1 Sim2Real 部署`  
> **官方仓库**：`https://github.com/Roboparty/roboparty_train`（含子模块 `robolab`、`rsl_rl`）  
> **配套工具**：`https://github.com/Roboparty/human-humanoid-tools`（HHTools，已内置 Unitree G1 预标定配置）、`https://github.com/unitreerobotics/unitree_mujoco`、`https://github.com/unitreerobotics/unitree_rl_lab`

---

## 一、核心结论与可行性评估

**结论：完全可行，且 `robolab` 的底层架构（按关节名/连杆名动态索引、跨后端 `joint_ordering`/`body_ordering`、独立 `RobopartyActuatorCfg`）对替换成 Unitree G1 非常友好；但切勿直接套用 Isaac Lab 内置的 `G1_CFG` / `G1_29DOF_CFG` 或盲目复制 `RP1` 配置，否则会在执行器接口、左右对称翻转符号、足底摩擦随机化与相机四元数约定等 7 处触发静默错误或崩溃。**

### 1.1 分模块复现可行性矩阵

| 复现阶段 / 任务族 | 目标任务 ID（新增） | 可行性 | 工程难度 | 关键前提 / 核心改动点 |
| :--- | :--- | :---: | :---: | :--- |
| **L1：基础底座与资产接入** | `G1_29DoF` 资产 + `convert_motion.py` | **✅ 100%** | 低 | 使用官方 `g1_29dof.xml`（本地 MJCF，同时兼容 MJWarp/PhysX 与 MuJoCo FK），封装为单组 `"all_joints": RobopartyActuatorCfg`。 |
| **L2：Direct 盲走运控** | `G1_29DoF-Flat` / `G1_29DoF-Rough` | **✅ 100%** | 低–中 | 重写 G1 专用对称性函数（**pitch 轴不反向**）、修正 `pelvis`/`torso_link` 路径与 `foot_body_names`、Rough 地形补足底盒碰撞体。 |
| **L3：AMP 风格化行走** | `G1_29DoF-AMP` | **✅ 100%** | 中 | 通过 HHTools 重定向（或 G1 开源 LAFAN1 数据）生成 120 Hz `.pkl`；`motion_data_manager` 会自动按关节名重排并用 Newton FK 计算关键点。 |
| **L4：BeyondMimic 全身模仿** | `G1_29DoF-BeyondMimic` | **✅ 100%** | 中 | 使用 `convert_motion.py --robot g1_29dof --output_fps 50` 导出 `.npz`，锚点改为 `torso_link`，可选切换 10 Hz 自然频率低刚度 PD 增益。 |
| **L5：视觉深度 Parkour** | `G1_29DoF-Parkour` | **✅ 可复现** | **中–高** | 覆盖 `height_scanner`（`pelvis`）、G1 头部 D435i 外参（`xyzw` 四元数）、G1 足部/膝部 `VolumePoints` 网格、Parkour 对称性与爬楼梯 AMP 数据集。 |
| **L6：Sim2Sim & Sim2Real** | MuJoCo 闭环 + G1 实机 | **✅ 可复现** | 中 | `G1_29DOF_JOINT_ORDER` 与 `unitree_sdk2` 的 `motor_state[0..28]` **1:1 完全对齐，零重排**；可直接复用 `unitree_rl_lab` C++ 部署栈。 |

### 1.2 为什么不能直接用 Isaac Lab 内置的 `G1_CFG` 或 `G1_29DOF_CFG`？

核对 `IsaacLab v3.0.0` 源码 `source/isaaclab_assets/isaaclab_assets/robots/unitree.py` 与 `robolab` 源码后，存在 4 个硬性不兼容：

1. **关节拓扑不匹配**：Isaac Lab 的 `G1_CFG` 是早期 37-DoF 三指灵巧手版（含 `torso_joint`、`*_elbow_pitch/roll_joint`、`*_one/two/three/four/five/six_joint`），与主流实机 Unitree G1 29-DoF 完全不同；`G1_29DOF_CFG` 则带手部手指关节且默认 `activate_contact_sensors=False`、手臂刚度高达 `3000.0`（面向固定基座抓取，不可直接用于动态强化学习行走）。
2. **远程 USD 破坏动作转换脚本**：`robolab/scripts/tools/hhtools/convert_motion.py` 第 28 行直接调用 `mujoco.MjSpec.from_file(cfg.spawn.asset_path)` 对训练资产做 MuJoCo 前向运动学（FK），**要求 `asset_path` 必须是本地 `.xml`（MJCF）或 `.urdf`**，不支持远程 Nucleus `.usd`。
3. **奖励函数硬依赖 `"all_joints"` 的 `RobopartyActuator`**：`robolab/tasks/direct/base/mdp/rewards.py` 中的 `joint_rated_velocity_limit` 与 `joint_rated_effort_limit`（Direct、AMP、BeyondMimic 均调用）直接访问 `robot.actuators["all_joints"].rated_velocity` 和 `.rated_effort`。若沿用多组 `ImplicitActuatorCfg` / `DCMotorCfg` 会直接报 `KeyError: 'all_joints'` 或 `AttributeError`。
4. **为什么优先选 `g1_29dof.xml` 而不是 `unitree_mujoco/g1_23dof.xml`？**：解析 `unitree_mujoco/g1_23dof.xml` 源码可知，其末尾残留了 6 个质量 `1e-3`、无轴向定义的哑连杆（`waist_roll`、`waist_pitch`、`*_wrist_pitch/yaw`）占位 29 电机槽位，会导致 Isaac Lab 关节导入与 `convert_motion.py` 的 `mjJNT_HINGE` 校验报错。**若实机为 23-DoF G1**，应使用 `unitree_ros` 中干净的 `g1_23dof_rev_1_0.urdf`（或从 `g1_29dof.xml` 中锁死/移除对应 6 关节），详见第 9 节。

---

## 二、源码级差异核对：RP1 / RPO vs Unitree G1 29-DoF

动手改代码前，必须把以下 **7 项核心差异** 彻底对齐（全部核对自 `robolab` commit `c8ad7439`、`IsaacLab v3.0.0` 与 `unitree_mujoco/g1_29dof.xml`）：

### 2.1 关键结构与命名对照表

| 维度 | `RP1_24DOF`（原仓库默认） | `Unitree G1 29-DoF`（目标） | 影响范围 |
| :--- | :--- | :--- | :--- |
| **总自由度 / 刚体数** | 24 DoF / 25 Links | **29 DoF / 30 Links** | 动作空间、观测维度、AMP 判别器、SMP 特征维度 |
| **根连杆（Root Body）** | `base_link` | **`pelvis`**（质量 `3.813 kg`，初始高度 `z = 0.793 m`） | `SceneCfg`、射线高度扫描、Parkour `height_scanner`、COM 随机化 |
| **主躯干连杆（Torso）** | `waist_yaw_link` | **`torso_link`**（质量 `9.598 kg`，`waist_pitch_joint` 子连杆） | 质量随机化、`BeyondMimic` 锚点、Parkour 相机挂载、摔倒终止 |
| **腰部关节链** | `waist_roll` → `waist_yaw`（2 DoF） | `waist_yaw` → `waist_roll` → `waist_pitch`（3 DoF） | `prim_path` 层级路径、腰部偏差惩罚正则 |
| **末端手腕连杆** | `left/right_wrist_link` | **`left/right_wrist_yaw_link`** | AMP / Parkour `KEY_BODY_NAMES`、BeyondMimic 跟踪连杆 |
| **足底连杆与踝高** | `left/right_ankle_roll_link`，`ankle_height = 0.04 m` | `left/right_ankle_roll_link`，**`ankle_height = 0.035 m`** | `feet_height` 奖励、Parkour 足部 `VolumePoints` |
| **左右对称翻转符号** | 仅 `ankle_pitch` 为 `+1`，**其余全部取 `-1`** | **所有 `pitch`/`knee`/`elbow` 均为 `+1`，仅 `roll`/`yaw` 取 `-1`** | **致命坑！**Direct / AMP / Parkour / SMP 全部对称模块 |
| **足底碰撞体命名** | MJCF 含 `/left_foot_*`、`/right_foot_*` | `g1_29dof.xml` 为**无名 4 个 5mm 小球** | `randomize_foot_torsional_friction` 必须显式传 `foot_body_names` |

### 2.2 Unitree G1 29-DoF 精确关节/连杆顺序（与 `unitree_sdk2` 1:1 对齐）

在 Isaac Lab 3.0 中，`ArticulationCfg.joint_ordering` 和 `body_ordering` 会强制 **Newton MJWarp 与 PhysX 使用完全一致的索引顺序**。我们将 `G1_29DOF_JOINT_ORDER` 直接设为 Unitree SDK2 的原生电机顺序（`0..28`），Sim2Sim 与实机部署完全免重排：

| 索引 | 关节名（`G1_29DOF_JOINT_ORDER`） | 子连杆名（`G1_29DOF_BODY_ORDER[1:]`） | 旋转轴 | 限位（rad） | 峰值力矩（N·m） | 对称镜像目标 | 对称符号 |
| :-: | :--- | :--- | :-: | :-: | :-: | :--- | :-: |
| 0 | `left_hip_pitch_joint` | `left_hip_pitch_link` | `+Y` | `[-2.531, 2.880]` | 88 | `right_hip_pitch_joint` | **+1** |
| 1 | `left_hip_roll_joint` | `left_hip_roll_link` | `+X` | `[-0.524, 2.967]` | 88 / 139* | `right_hip_roll_joint` | **-1** |
| 2 | `left_hip_yaw_joint` | `left_hip_yaw_link` | `+Z` | `[-2.758, 2.758]` | 88 | `right_hip_yaw_joint` | **-1** |
| 3 | `left_knee_joint` | `left_knee_link` | `+Y` | `[-0.087, 2.880]` | 139 | `right_knee_joint` | **+1** |
| 4 | `left_ankle_pitch_joint` | `left_ankle_pitch_link` | `+Y` | `[-0.873, 0.524]` | 50 | `right_ankle_pitch_joint` | **+1** |
| 5 | `left_ankle_roll_joint` | `left_ankle_roll_link` | `+X` | `[-0.262, 0.262]` | 50 | `right_ankle_roll_joint` | **-1** |
| 6–11 | `right_hip_pitch` … `right_ankle_roll` | 同左腿镜像 | 同左 | roll 限位镜像 | 同左 | 对应 `left_*` | pitch/knee `+1`，roll/yaw `-1` |
| 12 | `waist_yaw_joint` | `waist_yaw_link` | `+Z` | `[-2.618, 2.618]` | 88 | `waist_yaw_joint` | **-1** |
| 13 | `waist_roll_joint` | `waist_roll_link` | `+X` | `[-0.520, 0.520]` | 50 | `waist_roll_joint` | **-1** |
| 14 | `waist_pitch_joint` | **`torso_link`**（⚠️非 `waist_pitch_link`） | `+Y` | `[-0.520, 0.520]` | 50 | `waist_pitch_joint` | **+1** |
| 15 | `left_shoulder_pitch_joint` | `left_shoulder_pitch_link` | `+Y` | `[-3.089, 2.670]` | 25 | `right_shoulder_pitch_joint` | **+1** |
| 16 | `left_shoulder_roll_joint` | `left_shoulder_roll_link` | `+X` | `[-1.588, 2.252]` | 25 | `right_shoulder_roll_joint` | **-1** |
| 17 | `left_shoulder_yaw_joint` | `left_shoulder_yaw_link` | `+Z` | `[-2.618, 2.618]` | 25 | `right_shoulder_yaw_joint` | **-1** |
| 18 | `left_elbow_joint` | `left_elbow_link` | `+Y` | `[-1.047, 2.094]` | 25 | `right_elbow_joint` | **+1** |
| 19 | `left_wrist_roll_joint` | `left_wrist_roll_link` | `+X` | `[-1.972, 1.972]` | 25 | `right_wrist_roll_joint` | **-1** |
| 20 | `left_wrist_pitch_joint` | `left_wrist_pitch_link` | `+Y` | `[-1.614, 1.614]` | 5 | `right_wrist_pitch_joint` | **+1** |
| 21 | `left_wrist_yaw_joint` | `left_wrist_yaw_link` | `+Z` | `[-1.614, 1.614]` | 5 | `right_wrist_yaw_joint` | **-1** |
| 22–28 | `right_shoulder_pitch` … `right_wrist_yaw` | 同左臂镜像 | 同左 | roll 限位镜像 | 同左 | 对应 `left_*` | pitch/elbow `+1`，roll/yaw `-1` |

> \* **硬件版本说明**：官方 `unitree_mujoco/g1_29dof.xml` 中 `hip_roll` 标称峰值力矩为 `88 N·m`，而 `unitree_rl_lab`（N7520-22.5 电机配置）标称为 `139 N·m`。为保证 Sim2Real 保守安全，下文 `G1_29DOF_CFG` 默认采用与 `g1_29dof.xml` 一致的 `88.0 N·m`（若确认你的实机为 139 N·m 减速比批次，可按需放宽至 `139.0`）。

### 2.3 `RobopartyActuatorCfg` 执行器参数表（满足全部断言约束）

`RobopartyActuator.__init__` 强制要求三组不等式：`0 < keep_velocity < actuator_velocity_limit`、`0 < rated_effort <= actuator_effort_limit`、`0 < rated_velocity <= actuator_velocity_limit`。以下基于 Unitree G1 真实电机参数（`N7520-14.3`、`N7520-22.5`、`N5020-16`、`W4010-25`）精确标定：

| 关节分组 | 电机型号 | `actuator_effort_limit` | `rated_effort` | `actuator_velocity_limit` | `keep_velocity` | `rated_velocity` | `armature`（kg·m²） | Locomotion `Kp / Kd` | BeyondMimic `Kp / Kd` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `hip_pitch`, `hip_yaw`, `waist_yaw` | N7520-14.3 | `88.0` | `35.0` | `32.0` | `18.0` | `16.0` | `0.01017752` | `100.0 / 2.5` | `40.18 / 2.56` |
| `hip_roll` | N7520-14.3/22.5 | `88.0` | `35.0` | `20.0` | `12.0` | `10.0` | `0.02510193` | `100.0 / 2.5` | `99.10 / 6.31` |
| `knee` | N7520-22.5 | `139.0` | `50.0` | `20.0` | `12.0` | `10.0` | `0.02510193` | `150.0 / 4.0` | `99.10 / 6.31` |
| `ankle_pitch`, `ankle_roll` | 2×N5020-16 并联 | `50.0` | `18.0` | `37.0` | `20.0` | `18.0` | `0.00721945` | `40.0 / 2.0` | `28.50 / 1.81` |
| `waist_roll`, `waist_pitch` | 2×N5020-16 并联 | `50.0` | `18.0` | `37.0` | `20.0` | `18.0` | `0.00721945` | `100.0 / 4.0` | `28.50 / 1.81` |
| `shoulder_*`, `elbow`, `wrist_roll` | N5020-16 | `25.0` | `9.0` | `37.0` | `20.0` | `18.0` | `0.00360973` | `40.0 / 1.0` | `14.25 / 0.91` |
| `wrist_pitch`, `wrist_yaw` | W4010-25 | `5.0` | `2.0` | `22.0` | `12.0` | `10.0` | `0.00425000` | `40.0 / 1.0` | `16.78 / 1.07` |

---

## 三、整体执行路线图

```mermaid
flowchart TD
    S0["Step 0: 硬件与系统核查<br/>Ubuntu 22.04 x64 + RTX GPU + CUDA 12.8 驱动 + uv"]
    S1["Step 1: 搭建 roboparty_train + Isaac Lab 3.0.0<br/>clone 同级仓库 + uv sync (MJWarp 默认) + 原生冒烟验证"]
    S2["Step 2: 准备 Unitree G1 29-DoF MJCF 资产<br/>拉取 g1_29dof.xml + meshes + 补强足底盒碰撞体<br/>MuJoCo 运动学与自碰撞校验"]
    S3["Step 3: 编写 G1 机器人资产配置与动作转换器<br/>robolab/assets/robots/unitree_g1.py<br/>扩展 convert_motion.py 支持 --robot g1_29dof"]
    S4["Step 4: 适配 Direct Flat / Rough 运控任务<br/>编写 G1 专用对称模块 (pitch 不反向!)<br/>注册 G1_29DoF-Flat / Rough → 训练 & 导出"]
    S5["Step 5: HHTools 准备 G1 动作数据集<br/>Human→G1 或 RP1→G1 (R2R) 重定向<br/>生成 120Hz AMP .pkl & 50Hz BeyondMimic .npz"]
    S6["Step 6: 适配 AMP / BeyondMimic / Parkour<br/>G1_29DoF-AMP + BeyondMimic + Parkour (D435i外参)<br/>分阶段训练 & 导出 ONNX"]
    S7["Step 7: MuJoCo Sim2Sim 闭环验证<br/>50Hz 策略 + 200Hz 物理步进<br/>核验零重排关节、term_major 历史与抗推扰"]
    S8["Step 8: Unitree G1 实机部署<br/>对接 unitree_sdk2 / unitree_rl_lab C++ 部署栈<br/>Parkour 接 D435i 深度预处理 + 吊装测试"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
```

---

## Step 0：前置硬件与系统检查

1. **操作系统**：**Ubuntu 22.04 x86_64**（`pyproject.toml` 锁死了 `environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]`，Windows 无法直接 `uv sync --locked`）。
2. **GPU 与驱动**：
   - 推荐 **NVIDIA RTX 4090 / 3090 / L40S / RTX 5090（≥ 24 GB 显存）**；跑 `G1_29DoF-Flat` 4096 并行环境约占 8–12 GB 显存，`G1_29DoF-Rough`（8192 envs）或 `G1_29DoF-Parkour`（含深度渲染）建议 24 GB+ 显存（16 GB 卡可将 `--num_envs` 降为 `2048`）。
   - **驱动版本**：`pyproject.toml` 绑定 `torch==2.11.0`（CUDA 12.8 栈），请确保宿主机 NVIDIA 驱动 **≥ 570.x**（执行 `nvidia-smi` 检查 CUDA Version ≥ 12.8）。
3. **磁盘与工具**：
   - 预留 **≥ 80 GB**（Isaac Lab 3.0 + MJWarp `.venv` 约 15 GB；如再装 `.venv-physx` / Isaac Sim 6.2 需额外 40 GB）。
   - 安装 `uv`（Python 包管理器）与 `git-lfs`：
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     sudo apt-get update && sudo apt-get install -y git git-lfs build-essential libgl1-mesa-glx libglfw3
     git lfs install
     ```

---

## Step 1：拉取仓库与搭建 Isaac Lab 3.0.0（MJWarp 优先）

> [!TIP]
> **后端选择建议**：默认使用 **MJWarp（Newton 1.6.1）**！原因有三：① 安装轻量且无 Isaac Sim 6.2 庞大体积；② 与下游 MuJoCo Sim2Sim 物理特性最接近；③ `README` 明确提示 PhysX 在部分场景可能异常变慢，且 AMP 关键点 FK 基于 Newton 实现。

### 1.1 克隆同级目录结构

```bash
mkdir -p ~/humanoid_ws && cd ~/humanoid_ws

# 1. 克隆 roboparty_train 及子模块 (robolab + rsl_rl)
git clone --recursive https://github.com/Roboparty/roboparty_train.git

# 2. 按 README 要求在同级目录克隆 IsaacLab v3.0.0（路径必须严格为 ../IsaacLab-3.0.0）
git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git IsaacLab-3.0.0
```

### 1.2 同步 MJWarp Python 环境并做原生冒烟测试

```bash
cd ~/humanoid_ws/roboparty_train

# 创建并同步默认 MJWarp 环境（自动下载 Python 3.12 + CUDA 12.8 PyTorch + Newton/MJWarp）
uv sync --locked
# 如需 W&B 或录屏，改为：
# uv sync --locked --extra wandb --extra video

source .venv/bin/activate

# 验证 1：确认 robolab 与 Isaac Lab 3.0 扩展已注册
isaaclab list_envs --keyword RP
```

应能看到 `RPO-Flat`、`RP1-Flat`、`RP1_24DoF-AMP`、`RP1_24DoF-BeyondMimic`、`RP1_24DoF-Parkour` 等任务。

```bash
# 验证 2：用原版 RP1-Flat 跑 20 步无界面冒烟测试，确认 MJWarp + Warp 编译链正常
python robolab/scripts/rsl_rl/train.py --task=RP1-Flat --viz=none --logger=tensorboard \
    --num_envs=64 --max_iterations=20
```

> **仅当必须用 Isaac Sim 6.2 PhysX 或 Kit 视口时**再执行：
> ```bash
> UV_PROJECT_ENVIRONMENT=.venv-physx uv sync --locked --no-default-groups \
>     --extra physx --no-install-package usd-exchange
> ```

---

## Step 2：准备并校准 Unitree G1 29-DoF 物理模型资产

### 2.1 获取官方 G1 29-DoF MJCF 与 STL 网格

```bash
cd ~/humanoid_ws
git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco.git

# 拷贝到 robolab 标准资产目录
mkdir -p ~/humanoid_ws/roboparty_train/robolab/data/robots/unitree/g1/mjcf
cp -r ~/humanoid_ws/unitree_mujoco/unitree_robots/g1/meshes \
      ~/humanoid_ws/roboparty_train/robolab/data/robots/unitree/g1/mjcf/
cp ~/humanoid_ws/unitree_mujoco/unitree_robots/g1/g1_29dof.xml \
   ~/humanoid_ws/roboparty_train/robolab/data/robots/unitree/g1/mjcf/g1_29dof_raw.xml
```

### 2.2 修正足底碰撞几何（从 4 点小球升级为防卡梯足底盒）

> [!WARNING]
> **源码级关键修正**：官方 `unitree_mujoco/g1_29dof.xml` 的 `left_ankle_roll_link` / `right_ankle_roll_link` 仅用 **4 个半径 `0.005 m` 的角落小球**（`pos = (-0.05/0.12, ±0.025/0.03, -0.03)`）做地面接触。平地可行，但进入 **Rough 台阶 / Parkour 跳台与沟壑** 时，足底中段镂空极易穿模卡在台阶棱边上！

运行以下脚本生成训练专用 `g1_29dof.xml`（在保留原始尺寸 `x ∈ [-0.055, +0.125]`、`y ∈ [-0.035, +0.035]`、底面 `z = -0.035 m` 的前提下，将 4 个角点小球替换为**具名平滑足底盒碰撞体**，同时解决接触穿模与几何命名一致性）：

```bash
cd ~/humanoid_ws/roboparty_train
python - <<'EOF'
import xml.etree.ElementTree as ET
from pathlib import Path

src = Path("robolab/data/robots/unitree/g1/mjcf/g1_29dof_raw.xml")
dst = Path("robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
tree = ET.parse(src)
root = tree.getroot()

for side in ("left", "right"):
    body = root.find(f".//body[@name='{side}_ankle_roll_link']")
    assert body is not None, f"Missing {side}_ankle_roll_link"
    # 移除原有 4 个无名 5mm 球体碰撞体，保留 visual mesh
    for g in list(body.findall("geom")):
        if g.get("type", "sphere") == "sphere" and g.get("size") == "0.005":
            body.remove(g)
    # 添加与原 4 球外包络完全等价的足底盒碰撞体：
    # x: [-0.055, 0.125] -> center=0.035, half=0.090
    # y: [-0.035, 0.035] -> center=0.000, half=0.035
    # z: [-0.035, -0.021] -> center=-0.028, half=0.007 (底面严格保持 z=-0.035 m)
    sole = ET.Element("geom", {
        "name": f"{side}_foot_sole",
        "type": "box",
        "pos": "0.035 0.0 -0.028",
        "size": "0.090 0.035 0.007",
        "rgba": "0.2 0.2 0.2 0.0",
    })
    body.append(sole)

ET.indent(tree, space="  ")
tree.write(dst, encoding="utf-8", xml_declaration=False)
print(f"[OK] Generated {dst}")
EOF
```

### 2.3 MuJoCo 静态编译与零位自检脚本

```bash
python - <<'EOF'
import mujoco
m = mujoco.MjModel.from_xml_path("robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print(f"nq={m.nq}, nv={m.nv}, nu={m.nu}, nbody={m.nbody}, total_mass={m.body_mass.sum():.3f} kg")
assert m.nq == 36 and m.nv == 35 and m.nu == 29, "Expected 7+29 qpos, 6+29 qvel, 29 actuators"
print("Left sole z in world (init):", d.xpos[m.body("left_ankle_roll_link").id][2] - 0.035)
EOF
```

预期输出：`nq=36, nv=35, nu=29, nbody=31, total_mass=35.012 kg`，且脚底接近 `z ≈ 0.0` m。

---

## Step 3：接入 G1 机器人配置与动作转换工具

### 3.1 新建 `robolab/robolab/assets/robots/unitree_g1.py`

创建该文件，并在 `robolab/robolab/assets/robots/__init__.py` 中导出 `G1_29DOF_CFG`、`G1_29DOF_MIMIC_CFG`、`G1_29DOF_JOINT_ORDER`、`G1_29DOF_BODY_ORDER`：

```python
# robolab/robolab/assets/robots/unitree_g1.py
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import preset

from robolab.assets import ISAAC_DATA_DIR
from robolab.assets.robots.roboparty_actuators import RobopartyActuatorCfg

# 与 Unitree SDK2 motor_state[0..28] 完全一致（Sim2Sim / Sim2Real 零重排）
G1_29DOF_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# 注意：根连杆是 pelvis，waist_pitch_joint 的子连杆是 torso_link（不可用统一后缀推导）
G1_29DOF_BODY_ORDER = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)

# 官方 Unitree G1 电机转子折算惯量 (kg·m^2)
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

G1_29DOF_CFG = ArticulationCfg(
    spawn=sim_utils.MjcfFileCfg(
        asset_path=f"{ISAAC_DATA_DIR}/robots/unitree/g1/mjcf/g1_29dof.xml",
        usd_dir=preset(
            default=f"{ISAAC_DATA_DIR}/generated/g1_29dof/mujoco",
            isaacsim_physx=f"{ISAAC_DATA_DIR}/generated/g1_29dof/physx",
            newton_mjwarp=f"{ISAAC_DATA_DIR}/generated/g1_29dof/mujoco",
        ),
        physics_variant=preset(
            default="mujoco",
            isaacsim_physx="physx",
            newton_mjwarp="mujoco",
        ),
        self_collision=True,
        fix_base=False,
        activate_contact_sensors=True,
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            **dict.fromkeys(G1_29DOF_JOINT_ORDER, 0.0),
            "left_hip_pitch_joint": -0.10,
            "right_hip_pitch_joint": -0.10,
            "left_knee_joint": 0.30,
            "right_knee_joint": 0.30,
            "left_ankle_pitch_joint": -0.20,
            "right_ankle_pitch_joint": -0.20,
            "left_shoulder_pitch_joint": 0.30,
            "right_shoulder_pitch_joint": 0.30,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            "left_elbow_joint": 0.97,
            "right_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    joint_ordering=G1_29DOF_JOINT_ORDER,
    body_ordering=G1_29DOF_BODY_ORDER,
    actuators={
        # 必须命名为 "all_joints" 并使用 RobopartyActuatorCfg，以兼容 rated_velocity / rated_effort 奖励
        "all_joints": RobopartyActuatorCfg(
            joint_names_expr=[".*"],
            actuator_effort_limit={
                ".*_hip_(pitch|roll|yaw)_joint": 88.0,
                ".*_knee_joint": 139.0,
                ".*_ankle_(pitch|roll)_joint": 50.0,
                "waist_yaw_joint": 88.0,
                "waist_(roll|pitch)_joint": 50.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 25.0,
                ".*_wrist_(pitch|yaw)_joint": 5.0,
            },
            actuator_velocity_limit={
                ".*_hip_(pitch|yaw)_joint": 32.0,
                "waist_yaw_joint": 32.0,
                ".*_(hip_roll|knee)_joint": 20.0,
                ".*_ankle_(pitch|roll)_joint": 37.0,
                "waist_(roll|pitch)_joint": 37.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 37.0,
                ".*_wrist_(pitch|yaw)_joint": 22.0,
            },
            joint_effort_limit={
                ".*_hip_(pitch|roll|yaw)_joint": 88.0,
                ".*_knee_joint": 139.0,
                ".*_ankle_(pitch|roll)_joint": 50.0,
                "waist_yaw_joint": 88.0,
                "waist_(roll|pitch)_joint": 50.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 25.0,
                ".*_wrist_(pitch|yaw)_joint": 5.0,
            },
            joint_velocity_limit={
                ".*_hip_(pitch|yaw)_joint": 32.0,
                "waist_yaw_joint": 32.0,
                ".*_(hip_roll|knee)_joint": 20.0,
                ".*_ankle_(pitch|roll)_joint": 37.0,
                "waist_(roll|pitch)_joint": 37.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 37.0,
                ".*_wrist_(pitch|yaw)_joint": 22.0,
            },
            keep_velocity={
                ".*_hip_(pitch|yaw)_joint": 18.0,
                "waist_yaw_joint": 18.0,
                ".*_(hip_roll|knee)_joint": 12.0,
                ".*_ankle_(pitch|roll)_joint": 20.0,
                "waist_(roll|pitch)_joint": 20.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 20.0,
                ".*_wrist_(pitch|yaw)_joint": 12.0,
            },
            rated_effort={
                ".*_hip_(pitch|roll|yaw)_joint": 35.0,
                ".*_knee_joint": 50.0,
                ".*_ankle_(pitch|roll)_joint": 18.0,
                "waist_yaw_joint": 35.0,
                "waist_(roll|pitch)_joint": 18.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 9.0,
                ".*_wrist_(pitch|yaw)_joint": 2.0,
            },
            rated_velocity={
                ".*_hip_(pitch|yaw)_joint": 16.0,
                "waist_yaw_joint": 16.0,
                ".*_(hip_roll|knee)_joint": 10.0,
                ".*_ankle_(pitch|roll)_joint": 18.0,
                "waist_(roll|pitch)_joint": 18.0,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": 18.0,
                ".*_wrist_(pitch|yaw)_joint": 10.0,
            },
            stiffness={
                ".*_hip_(pitch|roll|yaw)_joint": 100.0,
                ".*_knee_joint": 150.0,
                ".*_ankle_(pitch|roll)_joint": 40.0,
                "waist_yaw_joint": 200.0,
                "waist_(roll|pitch)_joint": 100.0,
                ".*_(shoulder_.*|elbow|wrist_.*)_joint": 40.0,
            },
            damping={
                ".*_hip_(pitch|roll|yaw)_joint": 2.5,
                ".*_knee_joint": 4.0,
                ".*_ankle_(pitch|roll)_joint": 2.0,
                "waist_yaw_joint": 5.0,
                "waist_(roll|pitch)_joint": 4.0,
                ".*_(shoulder_.*|elbow|wrist_.*)_joint": 1.0,
            },
            armature={
                ".*_hip_(pitch|yaw)_joint": ARMATURE_7520_14,
                "waist_yaw_joint": ARMATURE_7520_14,
                ".*_(hip_roll|knee)_joint": ARMATURE_7520_22,
                ".*_ankle_(pitch|roll)_joint": 2.0 * ARMATURE_5020,
                "waist_(roll|pitch)_joint": 2.0 * ARMATURE_5020,
                ".*_(shoulder_.*|elbow|wrist_roll)_joint": ARMATURE_5020,
                ".*_wrist_(pitch|yaw)_joint": ARMATURE_4010,
            },
            min_delay=0,
            max_delay=2,
            friction=0.05,
            dynamic_friction=0.05,
            viscous_friction=0.01,
        ),
    },
)

# BeyondMimic 推荐低刚度配置（与 BeyondMimic / unitree_rl_lab 的 10 Hz 自然频率一致）
_BM_ACT = G1_29DOF_CFG.actuators["all_joints"].copy()
_BM_ACT.stiffness = {
    ".*_hip_(pitch|yaw)_joint": 40.18,
    "waist_yaw_joint": 40.18,
    ".*_(hip_roll|knee)_joint": 99.10,
    ".*_ankle_(pitch|roll)_joint": 28.50,
    "waist_(roll|pitch)_joint": 28.50,
    ".*_(shoulder_.*|elbow|wrist_roll)_joint": 14.25,
    ".*_wrist_(pitch|yaw)_joint": 16.78,
}
_BM_ACT.damping = {
    ".*_hip_(pitch|yaw)_joint": 2.56,
    "waist_yaw_joint": 2.56,
    ".*_(hip_roll|knee)_joint": 6.31,
    ".*_ankle_(pitch|roll)_joint": 1.81,
    "waist_(roll|pitch)_joint": 1.81,
    ".*_(shoulder_.*|elbow|wrist_roll)_joint": 0.91,
    ".*_wrist_(pitch|yaw)_joint": 1.07,
}
G1_29DOF_MIMIC_CFG = G1_29DOF_CFG.replace(actuators={"all_joints": _BM_ACT})
```

### 3.2 扩展 `robolab/scripts/tools/hhtools/convert_motion.py`

仅需修改两处（第 24–26 行与第 192 行），即可让官方动作转换工具原生支持 `--robot g1_29dof`：

```python
# 1. load_robot() 中新增导入与映射：
from robolab.assets.robots.roboparty import RP1_24DOF_CFG, RP1_CFG, RPO_CFG
from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG

cfg = {
    "rpo": RPO_CFG,
    "rp1": RP1_CFG,
    "rp1_24dof": RP1_24DOF_CFG,
    "g1_29dof": G1_29DOF_CFG,
}[robot]

# 2. main() 中参数 choices 新增 "g1_29dof"：
parser.add_argument("--robot", choices=("rpo", "rp1", "rp1_24dof", "g1_29dof"), required=True)
```

---

## Step 4：适配 Direct 盲走任务（`G1_29DoF-Flat` & `G1_29DoF-Rough`）

先跑通最干净的 `Direct` 速度跟踪任务，用于验证模型物理、执行器、自碰撞、对称性增强与导出流程全部无误。

### 4.1 编写 Unitree G1 专用对称性模块（`robolab/robolab/tasks/direct/base/mdp/symmetry/g1.py`）

> [!CAUTION]
> **切勿复用 `symmetry/rp1.py`！** `rp1.py` 中写死了 `1.0 if name.endswith("ankle_pitch_joint") else -1.0`（因 RP1 左右 pitch 电机安装方向相反）。Unitree G1 所有绕 `+Y` 旋转的俯仰/屈伸关节（`hip_pitch`、`knee`、`ankle_pitch`、`waist_pitch`、`shoulder_pitch`、`elbow`、`wrist_pitch`）镜像后均保持 **`+1.0`**，仅 `roll` 和 `yaw` 取 **`-1.0`**！

```python
# robolab/robolab/tasks/direct/base/mdp/symmetry/g1.py
# SPDX-License-Identifier: BSD-3-Clause

from functools import lru_cache
import torch

from .rp1 import _base_env, _feet_indices, _mirror_height_scan

_G1_POSITIVE_MIRROR_SUFFIXES = (
    "_hip_pitch_joint",
    "_knee_joint",
    "_ankle_pitch_joint",
    "waist_pitch_joint",
    "_shoulder_pitch_joint",
    "_elbow_joint",
    "_wrist_pitch_joint",
)

@lru_cache(maxsize=None)
def joint_mirror_spec(joint_names: tuple[str, ...]):
    indices_by_name = {name: i for i, name in enumerate(joint_names)}
    if len(joint_names) not in (23, 29) or len(indices_by_name) != len(joint_names):
        raise ValueError(f"G1 symmetry requires 23 or 29 unique joints, got {len(joint_names)}.")
    indices, signs = [], []
    for name in joint_names:
        if name.startswith("left_"):
            other = "right_" + name.removeprefix("left_")
        elif name.startswith("right_"):
            other = "left_" + name.removeprefix("right_")
        elif name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
            other = name
        else:
            raise ValueError(f"Unsupported G1 joint: {name!r}")
        indices.append(indices_by_name[other])
        # Y-axis (pitch/knee/elbow) keeps +1.0; X-axis (roll) & Z-axis (yaw) negate (-1.0)
        signs.append(1.0 if name.endswith(_G1_POSITIVE_MIRROR_SUFFIXES) else -1.0)
    return tuple(indices), tuple(signs)


def mirror_joints(values: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    indices, signs = joint_mirror_spec(tuple(joint_names))
    return values[..., list(indices)] * values.new_tensor(signs)


def mirror_observation(env, values: torch.Tensor, *, critic: bool = False) -> torch.Tensor:
    env = _base_env(env)
    joint_names = tuple(env.robot.joint_names)
    joint_count = len(joint_names)
    has_interrupt = getattr(getattr(env.cfg, "interrupt", None), "use_interrupt", False)
    actor_width = 9 + 3 * joint_count + int(has_interrupt)
    frame_width = actor_width + 15 + 2 * joint_count if critic else actor_width
    has_scan = env.cfg.scene_context.height_scanner.enable_height_scan
    if has_scan and (critic or env.cfg.scene_context.height_scanner.enable_height_scan_actor):
        pat = env.cfg.scene.height_scanner.pattern_cfg
        frame_width += (int(round(pat.size[0] / pat.resolution)) + 1) * (
            int(round(pat.size[1] / pat.resolution)) + 1
        )
    history_length = env.cfg.robot.critic_obs_history_length if critic else env.cfg.robot.actor_obs_history_length
    layout = getattr(env.cfg.robot, "observation_history_layout", "frame_major")
    term_widths = [3, 3, 3, joint_count, joint_count, joint_count]
    if has_interrupt:
        term_widths.append(1)
    if critic:
        term_widths.extend((3, 2, 6, 2, 2, joint_count, joint_count))
    if has_scan and (critic or env.cfg.scene_context.height_scanner.enable_height_scan_actor):
        term_widths.append(frame_width - sum(term_widths))
    if layout == "term_major":
        offset, terms = 0, []
        for width in term_widths:
            end = offset + history_length * width
            terms.append(values[..., offset:end].reshape(*values.shape[:-1], history_length, width))
            offset = end
        frames = torch.cat(terms, dim=-1)
    else:
        frames = values.reshape(*values.shape[:-1], history_length, frame_width)

    mirrored = frames.clone()
    # base_ang_vel(-1,1,-1), projected_gravity(1,-1,1), commands(1,-1,-1)
    mirrored[..., :9] *= values.new_tensor((-1, 1, -1, 1, -1, 1, 1, -1, -1))
    for offset in range(9, 9 + 3 * joint_count, joint_count):
        mirrored[..., offset : offset + joint_count] = mirror_joints(
            frames[..., offset : offset + joint_count], joint_names
        )
    offset = actor_width
    if critic:
        feet = _feet_indices(env)
        mirrored[..., offset : offset + 3] *= values.new_tensor((1, -1, 1))
        offset += 3
        mirrored[..., offset : offset + 2] = frames[..., offset : offset + 2][..., list(feet)]
        offset += 2
        forces = frames[..., offset : offset + 6].reshape(*frames.shape[:-1], 2, 3)
        mirrored[..., offset : offset + 6] = (
            forces[..., list(feet), :] * values.new_tensor((1, -1, 1))
        ).reshape(*frames.shape[:-1], 6)
        offset += 6
        for _ in range(2):
            mirrored[..., offset : offset + 2] = frames[..., offset : offset + 2][..., list(feet)]
            offset += 2
        for _ in range(2):
            mirrored[..., offset : offset + joint_count] = mirror_joints(
                frames[..., offset : offset + joint_count], joint_names
            )
            offset += joint_count
    if has_scan and (critic or env.cfg.scene_context.height_scanner.enable_height_scan_actor):
        mirrored[..., offset:] = _mirror_height_scan(env, frames[..., offset:])
    if layout == "term_major":
        offset, terms = 0, []
        for width in term_widths:
            terms.append(mirrored[..., offset : offset + width].reshape(*values.shape[:-1], history_length * width))
            offset += width
        return torch.cat(terms, dim=-1)
    return mirrored.reshape(values.shape)


@torch.no_grad()
def data_augmentation_func(env, obs, actions):
    if obs is None:
        obs_aug = None
    else:
        mirrored = obs.clone()
        if "policy" in obs.keys():
            mirrored["policy"] = mirror_observation(env, obs["policy"])
        if "critic" in obs.keys():
            mirrored["critic"] = mirror_observation(env, obs["critic"], critic=True)
        obs_aug = torch.cat((obs, mirrored), dim=0)
    if actions is None:
        actions_aug = None
    else:
        env = _base_env(env)
        actions_aug = torch.cat((actions, mirror_joints(actions, tuple(env.robot.joint_names))), dim=0)
    return obs_aug, actions_aug
```

**对称性必做单元测试（10 秒跑完）**：

```bash
python - <<'EOF'
import torch
from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG, G1_29DOF_JOINT_ORDER
from robolab.tasks.direct.base.mdp.symmetry.g1 import mirror_joints

q0 = torch.tensor([G1_29DOF_CFG.init_state.joint_pos[n] for n in G1_29DOF_JOINT_ORDER])
q_mir = mirror_joints(q0, G1_29DOF_JOINT_ORDER)
assert torch.allclose(q0, q_mir, atol=1e-6), f"Init pose not symmetric! diff={q0 - q_mir}"
q_rand = torch.randn(16, 29)
assert torch.allclose(q_rand, mirror_joints(mirror_joints(q_rand, G1_29DOF_JOINT_ORDER), G1_29DOF_JOINT_ORDER))
print("[OK] G1 29-DoF symmetry involution & init-pose invariance verified!")
EOF
```

### 4.2 新建 `g1_env_cfg.py` 与 `g1_agent_cfg.py` 并注册任务

1. 新建 `robolab/robolab/tasks/direct/base/g1_env_cfg.py`（继承 `RP1RewardCfg` / `BaseEnvCfg`，精准修正 `pelvis`、`torso_link`、`ankle_height=0.035`、`foot_body_names`）：

```python
# robolab/robolab/tasks/direct/base/g1_env_cfg.py
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG
from . import mdp
from .base_config import BaseEnvCfg
from .rp1_env_cfg import RP1RewardCfg
from .scene_cfg import SceneCfg, configure_self_contact_sensors
from .terrain_generator_cfg import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG


@configclass
class G1SceneCfg(SceneCfg):
    def __init__(self, config, physics_dt, step_dt):
        super().__init__(config=config, physics_dt=physics_dt, step_dt=step_dt)
        configure_self_contact_sensors(self, "contact_sensor", physics_dt, config.robot.body_ordering)
        if config.terrain_type == "generator" or config.height_scanner.enable_height_scan:
            base_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"
            for side in ("left", "right"):
                scanner = getattr(self, f"{side}_feet_scanner")
                scanner.prim_path = (
                    f"{base_path}/{side}_hip_pitch_link/{side}_hip_roll_link/{side}_hip_yaw_link/"
                    f"{side}_knee_link/{side}_ankle_pitch_link/{side}_ankle_roll_link"
                )
                scanner.offset.pos = (0.035, 0.0, 20.0)
                scanner.debug_vis = False
        else:
            self.left_feet_scanner = None
            self.right_feet_scanner = None
        if config.height_scanner.enable_height_scan:
            self.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"


@configclass
class G1RewardCfg(RP1RewardCfg):
    def __post_init__(self):
        super().__post_init__()
        self.feet_height.params["ankle_height"] = 0.035
        self.feet_distance.params["min"] = 0.14
        self.feet_distance.params["max"] = 0.45
        self.knee_distance.params["min"] = 0.14
        self.knee_distance.params["max"] = 0.35


@configclass
class G1_29DoFFlatEnvCfg(BaseEnvCfg):
    reward = G1RewardCfg()

    def _robot_asset(self) -> ArticulationCfg:
        return G1_29DOF_CFG

    def __post_init__(self):
        super().__post_init__()
        asset = self._robot_asset()
        self.noise.noise_scales.joint_vel = 0.5
        self.robot.actor_obs_history_length = 3
        self.robot.critic_obs_history_length = 3
        self.action_space = len(asset.joint_ordering)               # 29
        actor_width = 9 + 3 * self.action_space                     # 96
        critic_width = actor_width + 15 + 2 * self.action_space     # 169
        self.observation_space = actor_width * self.robot.actor_obs_history_length  # 288
        self.state_space = critic_width * self.robot.critic_obs_history_length      # 507
        self.robot.observation_history_layout = "term_major"
        self.robot.preserve_feet_order = True
        self.robot.contact_force_type = "total"
        self.robot.replace_invalid_height_hits = True
        self.normalization.height_scan_invalid_value = 0.0
        self.noise.add_height_scan_noise = False
        self.normalization.clip_observations = float("inf")
        self.normalization.clip_actions = float("inf")
        self.scene_context.terrain_type = "generator"
        self.scene_context.terrain_generator = GRAVEL_TERRAINS_CFG
        self.scene_context.robot = asset.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.reward.undesired_contacts.params["ground_sensor_names"] = tuple(
            "self_contact_" + body for body in asset.body_ordering
        )
        self.scene_context.height_scanner.prim_body_name = "pelvis"
        self.robot.terminate_contacts_body_names = [r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$).+$"]
        self.robot.feet_body_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.events.add_base_mass.params["asset_cfg"].body_names = ["torso_link"]
        self.events.add_base_mass.params["mass_distribution_params"] = (-2.0, 3.0)
        self.events.randomize_rigid_body_com.params["asset_cfg"].body_names = ["torso_link"]
        self.events.randomize_rigid_body_com.params["com_range"] = {a: (-0.04, 0.04) for a in ("x", "y", "z")}
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.physics_material.params["make_consistent"] = False
        # 必须显式传 foot_body_names，防止无名 geom 报错
        self.events.foot_torsional_friction = EventTerm(
            func=mdp.randomize_foot_torsional_friction,
            mode="startup",
            params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")},
        )
        self.events.randomize_joint_default_pos = EventTerm(func=mdp.randomize_default_joint_pos, mode="startup")
        self.events.push_robot.interval_range_s = (1.0, 3.0)
        self.events.scale_link_mass.params["asset_cfg"].body_names = ["left_.*_link", "right_.*_link"]
        self.events.scale_link_mass.params["mass_distribution_params"] = (0.8, 1.2)
        self.events.scale_actuator_gains.params["asset_cfg"].joint_names = [".*_joint"]
        self.events.scale_actuator_gains.params["stiffness_distribution_params"] = (0.8, 1.2)
        self.events.scale_actuator_gains.params["damping_distribution_params"] = (0.8, 1.2)
        self.events.scale_joint_parameters.params["asset_cfg"].joint_names = [".*_joint"]
        self.events.scale_joint_parameters.params["friction_distribution_params"] = (0.8, 1.2)
        self.scene = G1SceneCfg(config=self.scene_context, physics_dt=self.sim.dt, step_dt=self.decimation * self.sim.dt)


@configclass
class G1_29DoFRoughEnvCfg(G1_29DoFFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene_context.num_envs = 4096
        scanner = self.scene_context.height_scanner
        scanner.enable_height_scan = True
        x_count = round(scanner.size[0] / scanner.resolution) + 1
        y_count = round(scanner.size[1] / scanner.resolution) + 1
        self.state_space += x_count * y_count * self.robot.critic_obs_history_length
        self.scene_context.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene = G1SceneCfg(config=self.scene_context, physics_dt=self.sim.dt, step_dt=self.decimation * self.sim.dt)
```

2. 新建 `robolab/robolab/tasks/direct/base/agents/g1_agent_cfg.py`：复制 `rp1_agent_cfg.py`，将 `from ..mdp.symmetry import rp1` 改为 `from ..mdp.symmetry import g1`，`data_augmentation_func=g1.data_augmentation_func`，类名为 `G1_29DoFFlatAgentCfg` / `G1_29DoFRoughAgentCfg`（`experiment_name = "g1_29dof_flat"` / `"g1_29dof_rough"`）。
3. 在 `robolab/robolab/tasks/direct/base/__init__.py` 中追加注册 `G1_29DoF-Flat` 与 `G1_29DoF-Rough`。

### 4.3 运行训练与回放导出

```bash
# 确认新任务已注册
isaaclab list_envs --keyword G1

# 1. 训练 G1 Flat（RTX 4090 上约 30–60 分钟收敛）
python robolab/scripts/rsl_rl/train.py --task=G1_29DoF-Flat --viz=none \
    --logger=tensorboard --num_envs=4096 --max_iterations=5000

# 2. Newton GL 回放并自动导出 exported/policy.pt 与 exported/policy.onnx
python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Flat --num_envs=1 \
    --checkpoint=latest --viz=newton_gl

# 3. 进阶：Rough 复杂地形盲走训练
python robolab/scripts/rsl_rl/train.py --task=G1_29DoF-Rough --viz=none \
    --logger=tensorboard --num_envs=4096 --max_iterations=9000
```

**验收标准**：`episode_length` 稳定达到满步长、`track_lin_vel_xy_exp > 0.75`、Newton GL 中双足自然交替迈步且无脚尖拖地或自碰撞抽搐。

---

## Step 5：通过 HHTools 准备 G1 动作数据（AMP & BeyondMimic）

`robolab/data/motions/` 自带的 `rp1_amp`/`rpo_amp` 是 RP1/RPO 关节空间数据，**不能直接喂给 G1**（会触发 `Missing robot joints`）。推荐两条最快数据来源：

### 路线 A（推荐）：用 `Roboparty/human-humanoid-tools`（HHTools）重定向

HHTools 已原生预标定 **Unitree G1 29-DoF**，支持 **Human → G1**（AMASS / LAFAN1 / BVH / SMPL）与 **Robot → Robot（R2R）** 两种模式：

```bash
# 独立安装 HHTools（另建目录，避免污染 roboparty_train 的 .venv）
cd ~/humanoid_ws
git clone https://github.com/Roboparty/human-humanoid-tools.git
cd human-humanoid-tools
uv sync && source .venv/bin/activate

# 启动 Web Studio（选择目标机器人 Unitree G1 29-DoF，导出时务必勾选 CSV 注释头+列名 或 Robot PKL）
hhtools web
```

### 路线 B：直接复用开源 G1 29-DoF 数据集（如 LAFAN1_Retargeting_Dataset）

若你手头已有 Unitree 官方 / GMR / LAFAN1 的 G1 29-DoF 30 Hz CSV（列序为 `root_xyz, root_qxyzw, 29 joints`），只需补上 HHTools 表头即可无缝喂给 `convert_motion.py`：
- 注释行：`# sample_rate: 30.0`
- 列名行：`time,root_x,root_y,root_z,root_qx,root_qy,root_qz,root_qw,dof_left_hip_pitch_joint,...,dof_right_wrist_yaw_joint`

### 转换生成 AMP（`.pkl`）与 BeyondMimic（`.npz`）训练文件

回到 `roboparty_train` 并激活 `.venv`：

```bash
cd ~/humanoid_ws/roboparty_train && source .venv/bin/activate

# 1. AMP 动作库（120 Hz .pkl）：建议准备走/跑/侧移/原地转/后退/站立（及 Parkour 所需的上下楼梯）
for f in /path/to/g1_hhtools_amp/*.csv; do
    stem=$(basename "$f" .csv)
    python robolab/scripts/tools/hhtools/convert_motion.py \
        --robot g1_29dof --output_fps 120 \
        -f "$f" -o "robolab/data/motions/g1_amp/${stem}.pkl"
done

# 2. BeyondMimic 动作片段（50 Hz .npz）：例如舞蹈、挥手、起立等单段高动态动作
python robolab/scripts/tools/hhtools/convert_motion.py \
    --robot g1_29dof --output_fps 50 \
    -f /path/to/g1_hhtools_bm/dance1.csv \
    -o robolab/data/motions/g1_bm/dance1.npz
```

---

## Step 6：适配 AMP、BeyondMimic 与视觉深度 Parkour

### 6.1 `G1_29DoF-AMP`（风格化自然行走）

1. **对称性模块**：新建 `robolab/robolab/tasks/manager_based/amp/mdp/symmetry/g1.py`，直接复制同目录 `rp1.py`，**仅修改第 14 行导入**：
   ```python
   from robolab.tasks.direct.base.mdp.symmetry.g1 import mirror_joints
   ```
   （其余观测切片按 `_num_actions(env)` 动态计算为 29，自动适配。）
2. **环境配置**：新建 `robolab/robolab/tasks/manager_based/amp/g1_amp_env_cfg.py`，复制 `rp1_amp_env_cfg.py` 并做以下替换：
   - 资产与顺序：`RP1_24DOF_CFG` / `JOINT_ORDER` / `BODY_ORDER` → `G1_29DOF_CFG` / `G1_29DOF_JOINT_ORDER` / `G1_29DOF_BODY_ORDER`
   - `KEY_BODY_NAMES` → `["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]`
   - `feet_height.params["ankle_height"] = 0.035`
   - `motion_data_dir` → `os.path.join(ROBOLAB_ROOT_DIR, "data", "motions", "g1_amp")`，`motion_data_weights` 改为你的 G1 `.pkl` 文件名（不含 `.pkl` 后缀）
   - `add_base_mass` / `base_external_force_torque` 的 `body_names = ["torso_link"]`；`randomize_rigid_body_com` 的 `body_names = ["pelvis", "torso_link"]`
   - `foot_torsional_friction` 显式加 `params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")}`
   - `terminations.base_contact.params["sensor_cfg"].body_names` 中的 `"waist_yaw_link"` 改为 `"torso_link"`、`".*_wrist.*"` 保留
3. **Agent 与注册**：复制 `rp1_amp_agent_cfg.py` 为 `g1_amp_agent_cfg.py`（改导入 `symmetry.g1`，`experiment_name = "g1_29dof_amp"`），在 `amp/__init__.py` 注册 `G1_29DoF-AMP` 和 `G1_29DoF-AMP-Play`。
4. **运行命令**：
   ```bash
   python robolab/scripts/rsl_rl/train.py --task=G1_29DoF-AMP --viz=none --logger=tensorboard --num_envs=4096
   python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-AMP-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
   ```

---

### 6.2 `G1_29DoF-BeyondMimic`（全身高动态动作追踪）

1. **环境配置**：新建 `robolab/robolab/tasks/manager_based/beyondmimic/g1_beyondmimic_env_cfg.py`，复制 `rp1_beyondmimic_env_cfg.py` 并修改以下 6 处：
   - 机器人资产选用低刚度 **`G1_29DOF_MIMIC_CFG`**（更利于动态动作柔顺追踪与实机迁移）
   - 14 个全身跟踪连杆：
     ```python
     G1_TRACKING_BODY_NAMES = (
         "pelvis", "torso_link",
         "left_hip_roll_link", "right_hip_roll_link",
         "left_knee_link", "right_knee_link",
         "left_ankle_roll_link", "right_ankle_roll_link",
         "left_shoulder_roll_link", "right_shoulder_roll_link",
         "left_elbow_link", "right_elbow_link",
         "left_wrist_yaw_link", "right_wrist_yaw_link",
     )
     ```
   - `self.commands.motion.motion_file = os.path.join(ROBOLAB_ROOT_DIR, "data", "motions", "g1_bm", "dance1.npz")`
   - `self.commands.motion.anchor_body_name = "torso_link"`
   - `self.terminations.ee_body_pos.params["body_names"] = ["left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link"]`
   - `add_base_mass` / `base_com` 目标改为 `"torso_link"`，`foot_torsional_friction` 补 `params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")}`
2. **Agent 与注册**：复制 `rp1_beyondmimic_agent_cfg.py` 为 `g1_beyondmimic_agent_cfg.py`（BeyondMimic 默认 `symmetry_cfg=None`，无需对称模块），在 `beyondmimic/__init__.py` 注册 `G1_29DoF-BeyondMimic`。
3. **运行命令**：
   ```bash
   python robolab/scripts/rsl_rl/train.py --task=G1_29DoF-BeyondMimic --viz=none --logger=tensorboard --num_envs=4096
   python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-BeyondMimic --num_envs=1 --checkpoint=latest --viz=newton_gl
   ```

---

### 6.3 `G1_29DoF-Parkour`（深度相机 + MoE + AMP 复杂越障）

> [!NOTE]
> **硬件变更提示（Orbbec Gemini 335 头部 35° 支架）**：如果你的 G1 EDU U8 头部加装了 **Orbbec Gemini 335（35° 支架，遮挡原内置 D435i）**，请直接采用已按实测内外参（`848×480`、`T_torso_color`、`T_color_depth`、`1.40 s` 深度记忆窗与 `pyorbbecsdk` 对接）升级好的独立专项方案：[roboparty_train_G1_Parkour_路线B执行方案.md](file:///d:/Lenovo/OneDrive/桌面/GO2调试/GO2/roboparty_train_G1_Parkour_路线B执行方案.md)。下方保留为原厂 D435i 参考基线。

> [!IMPORTANT]
> **Isaac Lab 3.0 相机四元数与硬编码基座路径双陷阱**：
> 1. 经源码核对 `IsaacLab v3.0.0` `RayCasterCameraCfg.OffsetCfg`，`rot` 约定为 **`(x, y, z, w)`**（不是 2.x 的 `wxyz`！）。
> 2. 根据 Unitree 官方 `g1_29dof_rev_1_0.urdf` 中的 `d435_joint` 外参，G1 头部 RealSense D435i 相对 `torso_link` 位于 `xyz = (0.0576235, 0.01753, 0.42987)`、下倾角 `pitch = +0.8307767 rad (47.6°)`，换算为 `convention="world"` 下的 `xyzw` 四元数为 **`(0.0, 0.403534, 0.0, 0.914965)`**。
> 3. 基类 `ParkourEnvCfg` 在第 157 行硬编码了 `height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/base_link"`，**必须在 `G1ParkourEnvCfg` 中显式覆盖为 `pelvis`**！

1. **Parkour 对称模块**：新建 `robolab/robolab/tasks/manager_based/parkour/mdp/symmetry/g1.py`，复制 `parkour/mdp/symmetry/rp1.py`，仅将 `_switch_joints_left_right` 替换为直接调用 `robolab.tasks.direct.base.mdp.symmetry.g1.mirror_joints(joint_data, tuple(joint_names))`（其余深度图 `torch.flip(..., dims=(-1,))` 与 `height_scan` 翻转已按关节数动态泛化）。
2. **环境配置核心覆盖项（`robolab/robolab/tasks/manager_based/parkour/g1_parkour_env_cfg.py`）**：

```python
KEY_BODY_NAMES = [
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_knee_link", "right_knee_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
]

# 按 G1 实际脚掌包络 [-0.055, 0.125] x [-0.035, 0.035] x [-0.035, -0.015] 校准
FEET_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.055, x_max=0.125, x_num=19,
    y_min=-0.035, y_max=0.035, y_num=8,
    z_min=-0.035, z_max=-0.015, z_num=3,
)
KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.03, x_max=0.08, x_num=12,
    y_min=-0.04, y_max=0.04, y_num=9,
    z_min=-0.28, z_max=0.0, z_num=29,
)

# 在 G1ParkourEnvCfg.__post_init__() 中必须覆盖的关键项：
self.scene.robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
self.scene.robot.init_state.pos = (0.0, 0.0, 0.82)
self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"
self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link"
self.scene.camera.offset.pos = (0.0576235, 0.01753, 0.42987)
self.scene.camera.offset.rot = (0.0, 0.403534, 0.0, 0.914965)  # xyzw, +47.6 deg downward
self.scene.camera.mesh_prim_paths.extend(get_link_prim_targets(list(G1_29DOF_BODY_ORDER)))
self.events.foot_torsional_friction = EventTerm(
    func=locomotion_mdp.randomize_foot_torsional_friction,
    mode="startup",
    params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")},
)
self.rewards.rewards.pelvis_orientation_l2.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_link")
self.rewards.rewards.pelvis_ang_vel_xy_l2.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_link")
self.rewards.rewards.joint_deviation_upper_body.params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
)
self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=["torso_link"])
self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_link")
self.events.randomize_rigid_body_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names=["pelvis", "torso_link"])
```

3. **训练与双 ONNX 导出**：
   ```bash
   python robolab/scripts/rsl_rl/train.py --task=G1_29DoF-Parkour --viz=none --logger=tensorboard --num_envs=2048
   python robolab/scripts/rsl_rl/play.py --task=G1_29DoF-Parkour-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
   ```
   > **注意导出文件名**：核对 `robolab/tasks/manager_based/parkour/agents/exporter.py` 第 49/58 行，实际导出文件名为 **`depth_parkour.onnx`**（输入 float32 `[0, 1]` 归一化深度历史帧，图内自动 `uint8` 量化）与 **`parkour.onnx`**（本体观测 + 256D 深度潜变量 → 29D 动作），部署时务必同时保留同目录的 `.onnx.data` 外部权重文件！

---

## Step 7：MuJoCo Sim2Sim 独立闭环验证

在上实机前，**必须用独立标准 CPU MuJoCo 对导出策略做 Sim2Sim 闭环验证**，确认观测顺序、历史拼接方式、缩放系数与 PD 增益 100% 无误。

### 7.1 `G1_29DoF-Flat / Rough` 精确观测布局（288D，`term_major`，源码核对自 `base_env.py` & `base_config.py`）

核对 `G1_29DoFFlatEnvCfg`（`observation_history_layout = "term_major"`，`history_length = 3`，`sim.dt = 0.005`，`decimation = 4`）：
- **注意缩放系数**：Direct 任务的 `ObsScalesCfg` 各项均为 **`1.0`**（在线经验归一化 `obs_normalization=True` 已内置于导出的 `policy.onnx` 图中）；而 Parkour 任务的 `base_ang_vel` 缩放为 `0.25`、`joint_vel` 缩放为 `0.05`（`history_length = 8`），切勿混淆！
- 每个观测项先拼 3 帧历史 `[t-2, t-1, t]`，再按以下顺序拼接：
  1. `root_ang_vel_b`（`3 × 3 = 9D`，scale `1.0`，取自 `pelvis` 局部角速度）
  2. `projected_gravity_b`（`3 × 3 = 9D`，重力 `[0, 0, -1]` 投影到 `pelvis` 局部系）
  3. `velocity_commands`（`3 × 3 = 9D`，`(vx, vy, wz)`，scale `1.0`）
  4. `joint_pos_rel`（`29 × 3 = 87D`，`q - q_default`，scale `1.0`）
  5. `joint_vel_rel`（`29 × 3 = 87D`，`dq`，scale `1.0`）
  6. `last_action`（`29 × 3 = 87D`，上一控制步原始网络输出，scale `1.0`）
- 总维度：`9 + 9 + 9 + 87 + 87 + 87 = 288D` → 输出 `action (29D)` → `q_des = q_default + 0.25 * action`。

### 7.2 最小可运行 Sim2Sim 校验脚本

将以下脚本保存为 `scripts/sim2sim_g1_mujoco.py`（直接加载 `G1_29DoF-Flat` / `G1_29DoF-Rough` 导出的 `policy.onnx`）：

```python
import argparse
from collections import deque
import re
import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG, G1_29DOF_JOINT_ORDER

def get_param_vec(mapping: dict[str, float], names: tuple[str, ...]) -> np.ndarray:
    out = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        for pat, val in mapping.items():
            if re.fullmatch(pat, name):
                out[i] = val
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True, help="Path to exported/policy.onnx")
    parser.add_argument("--xml", default="robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
    parser.add_argument("--vx", type=float, default=0.6)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--history", type=int, default=3)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    model.opt.timestep = 0.005  # 200 Hz 物理步进，decimation=4 -> 50 Hz 策略
    data = mujoco.MjData(model)

    act_cfg = G1_29DOF_CFG.actuators["all_joints"]
    q_default = np.array([G1_29DOF_CFG.init_state.joint_pos[n] for n in G1_29DOF_JOINT_ORDER], dtype=np.float32)
    kp = get_param_vec(act_cfg.stiffness, G1_29DOF_JOINT_ORDER)
    kd = get_param_vec(act_cfg.damping, G1_29DOF_JOINT_ORDER)
    tau_lim = get_param_vec(act_cfg.actuator_effort_limit, G1_29DOF_JOINT_ORDER)

    # 初始化到默认站立姿态
    data.qpos[0:3] = [0.0, 0.0, 0.78]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:36] = q_default
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    hist = {k: deque([np.zeros(d, dtype=np.float32)] * args.history, maxlen=args.history)
            for k, d in [("ang", 3), ("grav", 3), ("cmd", 3), ("q", 29), ("dq", 29), ("act", 29)]}
    action = np.zeros(29, dtype=np.float32)
    cmd = np.array([args.vx, args.vy, args.wz], dtype=np.float32)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            if step % 4 == 0:
                quat_xyzw = data.qpos[[4, 5, 6, 3]]
                rot = Rotation.from_quat(quat_xyzw)
                grav_b = rot.inv().apply([0.0, 0.0, -1.0]).astype(np.float32)
                ang_b = data.qvel[3:6].astype(np.float32)
                q_rel = data.qpos[7:36].astype(np.float32) - q_default
                dq = data.qvel[6:35].astype(np.float32)

                # Direct 任务 ObsScalesCfg 各项均为 1.0（obs_normalization 已内置在 ONNX 中）
                hist["ang"].append(ang_b)
                hist["grav"].append(grav_b)
                hist["cmd"].append(cmd)
                hist["q"].append(q_rel)
                hist["dq"].append(dq)
                hist["act"].append(action.copy())

                # term_major 拼接：每项 [t-H+1 .. t] 展平后再串联
                obs = np.concatenate([np.concatenate(list(hist[k])) for k in ("ang", "grav", "cmd", "q", "dq", "act")])
                action = sess.run(None, {in_name: obs[None, :]})[0][0].astype(np.float32)

            q_target = q_default + 0.25 * action
            tau = kp * (q_target - data.qpos[7:36]) - kd * data.qvel[6:35]
            data.ctrl[:] = np.clip(tau, -tau_lim, tau_lim)
            mujoco.mj_step(model, data)
            step += 1
            if step % 4 == 0:
                viewer.sync()

if __name__ == "__main__":
    main()
```

> [!TIP]
> **Sim2Sim 交叉核验**：若是验证 **`G1_29DoF-AMP`** 或 **`G1_29DoF-Parkour`** 策略，请在脚本中按对应 `env_cfg.py` 对齐 `history_length`（AMP 默认 5 / Parkour 为 8）与 `obs` 缩放项（Parkour 中 `ang_b *= 0.25`、`dq *= 0.05`）。建议与 `play.py` 首帧观测逐元素比对，误差应 `< 1e-3`。

---

## Step 8：Unitree G1 实机部署路线（Sim2Real）

因为 `G1_29DOF_JOINT_ORDER` 与 Unitree SDK2（`rt/lowstate` / `rt/lowcmd`）完全一致，实机部署有两条成熟路径：

1. **首选路径（零硬件驱动开发）：复用官方 `unitree_rl_lab` 的 C++ ONNX 部署栈**
   - `https://github.com/unitreerobotics/unitree_rl_lab/tree/main/deploy/robots/g1_29dof` 已提供现成的 50 Hz `unitree_sdk2` 实时 C++ 状态机（阻尼模式 → 站立平滑插值 → ONNX 策略模式 → 遥控器急停）。
   - 仅需将 `exported/policy.onnx` 拷贝过去，并在其 `deploy.yaml` 中写入 `G1_29DOF_CFG` 的 `default_joint_pos`、`stiffness`、`damping`、`action_scale = 0.25` 与观测历史配置（注意 `term_major` 历史拼装）。
2. **Parkour 视觉部署路径（双 ONNX 异步管线）**：
   - 深度线程（~15–30 Hz）：读取 G1 头部 RealSense D435i 深度图 → 与 `parkour_env_cfg.py` 第 135–143 行严格一致的裁剪/缩放（`crop_region=(18, 0, 16, 16)`、截断 `[0.1, 2.5]` m 并归一化到 `[0, 1]`）→ 按 5 帧间隔采样 8 帧组成 `(1, 8, H, W)` → 运行 `depth_parkour.onnx` 输出 256D 潜变量。
   - 控制线程（50 Hz）：拼接本体 8 帧历史观测 + 最新 256D 潜变量 → 运行 `parkour.onnx` 输出 29D 动作 → 下发 `rt/lowcmd`。
3. **实机安全底线**：
   - 首次真机上电务必使用**龙门吊装保护绳**，先执行 3 秒阻尼站立插值，再切入策略模式；
   - 首次测试先将 `Kp` 乘以 `0.8` 试跑原地踏步，确认脚踝无高频啸叫再恢复全增益并给速度指令。

---

## 九、附：如果你用的是 Unitree G1 23-DoF 与 SMP 扩展说明

### 9.1 Unitree G1 23-DoF 适配要点

若你的实机是 **23-DoF G1**（仅有 `waist_yaw_joint` 1 自由度腰部 + 每侧 5 自由度手臂到 `wrist_roll`）：
- **切勿直接使用 `unitree_mujoco/g1_23dof.xml`**（内含 6 个无轴向哑连杆）。
- 改用 `unitree_ros/robots/g1_description/g1_23dof_rev_1_0.urdf` 配合 `sim_utils.UrdfFileCfg`（参考 `RPO_CFG` 写法），或在 `g1_29dof.xml` 中删除 `waist_roll/pitch` 与左右 `wrist_pitch/yaw` 关节并合并其质量到父连杆。
- 关节数改为 23，`G1_23DOF_BODY_ORDER` 末端手腕连杆改为 `left_wrist_roll_rubber_hand` / `right_wrist_roll_rubber_hand`；`symmetry/g1.py` 已内置支持 `len(joint_names) in (23, 29)`，无需再改。

### 9.2 若需额外复现 SMP（`robolab/tasks/manager_based/smp`）

`smp` 在仓库中高度绑定 `RP1 24-DoF`，若后续要迁到 G1 29-DoF，需同步改 4 处：
1. `robolab/scripts/smp/prepare_data.py`：特征维度从 `54`（`3+6+24+15+3+3`）改为 **`59`**（`3+6+29+15+3+3`），`SMP_EE_BODY_NAMES` 中 `waist_yaw_link` → `torso_link`、`*_wrist_link` → `*_wrist_yaw_link`，并替换为 G1 对称符号；
2. 重新运行 `scripts/smp/pretrain.py` 训练 G1 的先验权重 `g1_prior.pt`；
3. `smp_env_cfg.py` 中 `base_link` → `pelvis`、`waist_yaw_link` → `torso_link`；
4. `smp/mdp/symmetry/g1.py`：`ACTOR_FRAME_DIM = 96`、`CRITIC_FRAME_DIM = 99`。

---

## 十、排错速查表（高频踩坑与定位）

| 报错 / 异常现象 | 根本原因 | 解决方案 |
| :--- | :--- | :--- |
| `RuntimeError: No foot collision geometries found for torsional friction randomization` | G1 碰撞体未命名 `/left_foot_*` 或未传 `foot_body_names` | 在所有 G1 任务的 `foot_torsional_friction` 事件中加 `params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")}` |
| `KeyError: 'all_joints'` 或 `AttributeError: ... has no attribute 'rated_velocity'` | 使用了 Isaac Lab 默认多组 `ImplicitActuatorCfg` | 必须统一封装在 `"all_joints": RobopartyActuatorCfg(...)` 下 |
| 机器人训练初期疯狂劈叉 / 膝盖反折 / 无法站稳 | 误用 `symmetry/rp1.py` 导致 G1 左右 `pitch`/`knee` 被反向 | 切换到 `symmetry/g1.py` 并运行第 4.1 节单元测试确认 `q0 == mirror(q0)` |
| `ValueError: Failed to find a prim at path ... base_link` | 未覆盖基类写死的 `base_link` 或 `waist_yaw_link` | 全局替换为 `pelvis`（根）与 `torso_link`（躯干） |
| Parkour 深度图全黑或拍向天空 | 相机 `offset.rot` 错填 `wxyz` 或坐标系反了 | Isaac Lab 3.0 强制 `xyzw`，G1 D435i 使用 `(0.0, 0.403534, 0.0, 0.914965)`，开启 `camera.debug_vis = True` 肉眼确认视锥朝向地面 |
| Rough/Parkour 台阶处脚底穿模卡死 | 直接使用了原始 `g1_29dof.xml` 的 4 个 5 mm 角落小球 | 执行 Step 2.2 脚本替换为实体足底盒碰撞体 `size="0.090 0.035 0.007"` |
| `uv sync --locked` 解析失败或 CUDA 版本不匹配 | 宿主机非 Ubuntu x64、未克隆 `../IsaacLab-3.0.0` 或驱动过旧 | 确保 `../IsaacLab-3.0.0` 路径准确、驱动支持 CUDA 12.8（≥ 570.x） |
