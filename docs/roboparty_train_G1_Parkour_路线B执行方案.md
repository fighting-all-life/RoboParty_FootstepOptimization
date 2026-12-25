# Unitree G1（29-DoF）深度视觉 Parkour / 上下楼梯完整复现执行方案（路线 B · Orbbec Gemini 335 35° 头部支架版）

> **文档定位**：本方案为**从零开始的完全独立可执行手册**（涵盖环境搭建、仓库参考、G1 资产改造、**Orbbec Gemini 335 实机标定内外参精确对齐**、8 份全量落地代码、16 条爬楼动作重定向、正式训练、MuJoCo 深度相机 Sim2Sim 与 G1 EDU U8 机载 `pyorbbecsdk` 部署）。  
> **目标硬件**：**Unitree G1 EDU U8（29-DoF）+ 头部 35° 支架 Orbbec Gemini 335**（USB 3.2 `2bc5:0800`，固件 `1.4.60`；原内置 D435i 被支架/机身部分遮挡，**本方案完全停用原 D435i，统一以 Gemini 335 作为唯一深度相机**）  
> **相机参数来源**：实测标定文档 `G1_EDU_Gemini335_相机参数(1).md`  
> **核心任务**：`G1_29DoF-Parkour` & `G1_29DoF-Parkour-Play`（Gemini 335 深度 CNN + 4 专家 MoE Actor + AMP 爬楼风格模仿 + 虚拟边沿防踢奖励）  
> **覆盖地形**：`5 → 20 cm` 上/下楼梯（20%）、`5 → 30 cm` 高台（10%）、`10 → 35 cm` 沟壑（10%）、斜坡与 Perlin 起伏路（10 级课程）

---

## 一、全套参考仓库与本地目录规划

### 1.1 参考仓库清单

| 仓库 / 项目 | 官方地址 | 推荐版本 / 分支 | 本方案中的具体用途 |
| :--- | :--- | :--- | :--- |
| **`roboparty_train`** | `https://github.com/Roboparty/roboparty_train` | `main`（含子模块 `robolab` + `rsl_rl`） | 主训练工作区，`uv` 锁定 Python 3.12 + CUDA 12.8 + MJWarp 环境 |
| **`robolab`**（子模块） | `https://github.com/Roboparty/robolab` | 随主仓库检出 | Isaac Lab 3.0 扩展、Parkour 地形/深度相机/防撞点阵、`convert_motion.py` 与 `rp1_amp` 原始 16 条爬楼动作 |
| **`rsl_rl`**（子模块） | `https://github.com/Roboparty/rsl_rl` | `5.5.1` fork（随主仓库检出） | 支持 `PPOAMP`、`EncoderMoEModel`（深度 CNN + MoE）、紧凑深度历史缓冲与左右对称增强 |
| **`IsaacLab`** | `https://github.com/isaac-sim/IsaacLab` | **`v3.0.0`**（严格匹配） | Isaac Lab 3.0.0 GA 源码，必须放在同级目录 `../IsaacLab-3.0.0` |
| **`human-humanoid-tools`**（HHTools） | `https://github.com/Roboparty/human-humanoid-tools` | `main` | 原生预标定 `rp1` 与 `g1_29dof`，批量将 16 条爬楼/行走动作 R2R 重定向到 G1 |
| **`unitree_mujoco`** | `https://github.com/unitreerobotics/unitree_mujoco` | `main` | 提供标准官方 `g1_29dof.xml` 与 STL 网格（训练建模 + Sim2Sim 底座） |
| **`unitree_rl_lab`**（实机参考） | `https://github.com/unitreerobotics/unitree_rl_lab` | `main` | 提供 G1 真实电机惯量/PD 参考与实机 `deploy/robots/g1_29dof` `unitree_sdk2` 框架 |
| **`pyorbbecsdk` v2**（实机已装） | `https://github.com/orbbec/pyorbbecsdk` | 机载已装 `2.1.3`（`g1-sdk311`） | 机载 Orbbec Gemini 335 `Y16` 深度流采集（`import pyorbbecsdk as ob`，V4L2） |

### 1.2 推荐本地工作目录结构（严格保持同级关系）

```text
~/g1_parkour_ws/
├── IsaacLab-3.0.0/                  # 必须精确命名为 IsaacLab-3.0.0（pyproject.toml 相对路径硬依赖）
├── roboparty_train/                 # 主训练仓库（含 .venv 默认 MJWarp 环境）
│   ├── robolab/
│   │   ├── data/
│   │   │   ├── robots/unitree/g1/mjcf/{g1_29dof.xml, meshes/}   # Step 2 放入
│   │   │   └── motions/g1_amp/*.pkl                              # Step 4 生成（16 条 G1 爬楼/行走 AMP 动作）
│   │   ├── robolab/assets/robots/unitree_g1.py                   # Step 3 新增
│   │   └── robolab/tasks/manager_based/parkour/                  # Step 3 新增 G1 Parkour 配置
│   ├── rsl_rl/
│   └── scripts/sim2sim_g1_parkour_mujoco.py                      # Step 7 Sim2Sim 闭环验证脚本
├── human-humanoid-tools/            # 独立 uv 环境，专门负责 R2R 动作重定向
└── unitree_mujoco/                  # 提取官方 G1 29-DoF MJCF 与 STL 网格
```

---

## 二、Orbbec Gemini 335（35° 支架）光学几何分析与关键改造

> [!IMPORTANT]
> **为什么换用 35° 支架的 Gemini 335 不能只改个 `pos`/`rot` 就直接训？**  
> 经过对标定矩阵 `T_torso_color`、`T_color_depth` 及内参的严格几何推算，35° 下倾角比原 G1 D435i（47.6°）仰角平了 **12.6°**、比原版 RP1（60°）平了 **25°**，由此带来 **3 个决定爬楼成败的硬改动**：

### 2.1 两种采集流对比：原始深度 `848×480`（推荐） vs 机载 D2C 对齐深度 `848×480`

由实测内参、出厂外参（`R`, `t_mm = [-14.053, 0.026, -1.867] mm`）与安装外参 `T_torso_color` 精确换算到 `torso_link`（相机离地高约 `1.237 m`，保留下半幅裁剪 `crop_region=(18, 0, 16, 16)`）：

| 对比维度 | **模式 A：原始深度 `848×480`（推荐主配）** | **模式 B：D2C 对齐深度 `848×480`（复用机载服务）** | ❌ `640×480` D2C（不推荐） |
| :--- | :--- | :--- | :--- |
| **原始内参 `(fx, fy)`** | `(411.457367, 411.457367)` | `(459.826782, 460.041077)` | `(459.826782, 460.041077)` |
| **整幅 FOV（H × V）** | **`91.72° × 60.51°`**（视野最广） | `85.36° × 55.10°`（损失 6.4° H / 5.4° V） | `69.67° × 55.10°`（水平过窄） |
| **相对 `torso_link` 位置 (m)** | `(0.100088, 0.014053, 0.403949)` | `(0.101633, 0.000000, 0.402900)` | 同模式 B |
| **Isaac Lab 3.0 `rot_xyzw`** | `(0.000168, 0.300111, 0.001929, 0.953902)` | `(0.0, 0.300706, 0.0, 0.953717)` | 同模式 B |
| **MuJoCo `xyaxes` + `fovy`** | `0.003579 -0.999992 -0.001479 0.572554 0.000837 0.819866`，`fovy=60.51` | `0.0 -1.0 0.0 0.573576 0.0 0.819152`，`fovy=55.10` | 不推荐 |
| **平地可见范围 `x`（裁剪后）** | **`0.67 m ~ 1.86 m`**（上 20cm 楼梯近距缩至 `0.57 m`） | `0.74 m ~ 1.86 m`（近场盲区大 7 cm） | `0.74 m ~ 1.86 m`，1m 处仅宽 `0.70 m` |
| **优缺点与适用场景** | **最优爬楼性能**：盲区最小、无 D2C 软件对齐延迟与边缘黑边；适合运控程序独占打开相机直采原始 `Y16` 深度 | **零抢占无缝复用**：若机载已有视觉服务开启 `ob.AlignFilter(COLOR_STREAM)` 并发布 D2C 深度流，直接复用服务输出 | 转向与侧向台阶视野严重不足，请勿选用 |

> [!CAUTION]
> **训练、Sim2Sim 与实机必须锁定同一模式（二选一：`CAMERA_MODE = "raw_depth"` 或 `"d2c_depth"`）**！不要用模式 A 训练却在真机喂模式 B 的 D2C 图（FOV 差 6° 会造成落脚距离系统性偏远/偏近）。

### 2.2 针对 35° 下倾角近场盲区的 3 项必做算法改造

1. **拉长深度历史记忆窗口（`0.70 s → 1.40 s`，零增加网络算力！）**：
   - 35° 支架在平地最近只能看到脚前 **`0.67 m`**（模式 A）/ **`0.74 m`**（模式 B）；当台阶棱边滑出画面底边后，G1 脚尖（`x ≈ 0.12 m`）以 `0.4–0.6 m/s` 慢速爬楼需要走过 `0.55–0.62 m`，耗时 **`0.92 ~ 1.55 s`**。
   - 原版 `history_skip_frames = 5`（8 帧仅覆盖 `0.70 s`）会导致机器人**还没踩上台阶就已从历史帧里遗忘了台阶高度**！
   - **本方案改进**：保持 8 帧输出张量 `(1, 8, 18, 32)` 不变，将跳帧间隔改为 **`history_skip_frames = 10`**（每 `0.20 s` 一帧，覆盖 **`[t-1.40s, t-1.20s, ..., t]`**），同步配置：
     - `camera.data_histories = {"distance_to_image_plane_noised": 72}`（`7 × 10 + 1 + max_delay(1) = 72`）
     - `g1_parkour_agent_cfg.py`: `depth_history_offsets = (70, 60, 50, 40, 30, 20, 10, 0)`（已核对 `rsl_rl/storage/rollout_storage.py` 原生动态支持）
2. **扩宽光学平面深度归一化区间（`[0.1, 2.5] m → [0.15, 3.0] m`）**：
   - 经投影计算，35° 下倾时 `x ∈ [0.67, 2.50] m` 地面对应的 `distance_to_image_plane` 为 `1.18 ~ 2.68 m`（上 20 cm 楼梯最近 `0.97 m`），同时 Gemini 335 实测近距有效下限约 `0.15–0.20 m`。将 `depth_range` 设为 **`(0.15, 3.0)` m** 既避开近距盲区噪点，又能提前看清前方 `2.5 m` 处的台阶与沟壑。
3. **机载额外重量与原 D435i 遮挡处理**：
   - Gemini 335（~99 g）+ 35° 支架/线束（~80–120 g）在头部增加约 `0.2 kg` 负载；本方案将 `torso_link` 质量随机化调整为 `(-0.8, +1.5)` kg、COM 随机化 `±3 cm`，并保留相机俯仰随机化 `pitch ∈ [-10°, +10°]`（覆盖 `25°–45°`），吸收支架安装公差。
   - 相机位于 `torso_link` 前方 `x = 0.101 m`（比原 D435i 的 `0.058 m` 更靠前 4.3 cm），位于 `head_link` 外侧；Step 5 仍保留肉眼 `debug_vis=True` 体检，确保零自身头部遮挡。

### 2.3 路线 B 完整闭环架构图

```mermaid
flowchart LR
    CAM["Orbbec Gemini 335 (35° 头部支架)<br/>848×480 Y16 (1mm/unit, 0=无效, 30fps)<br/>模式A Raw: 91.72°×60.51° / 模式B D2C: 85.36°×55.10°"]
    PRE["深度预处理管线<br/>Resize→64×36 → Crop(18,0,16,16)→18×32<br/>0值填3.0m, Clip [0.15, 3.0]m → [0, 1] float32<br/>每 10 步(0.2s)采 1 帧 × 8 帧 [t-1.4s..t]"]
    ENC["depth_parkour.onnx<br/>图内 uint8 量化 + 3层 CNN [16,32,64]<br/>输入 (1, 8, 18, 32) → 输出 256D 潜变量"]

    PROP["本体感知 (50 Hz, term_major 8帧历史)<br/>ang_vel×0.25(3) + grav(3) + cmd(3)<br/>+ q_rel(29) + dq×0.05(29) + last_act(29)<br/>= 96 × 8 = 768D"]
    ACT["parkour.onnx (Actor MoE)<br/>4 专家 MoE MLP [256, 128, 64] ELU<br/>输入 768 + 256 = 1024D → 输出 29D"]
    PD["Unitree G1 29-DoF PD 控制 (200 Hz)<br/>q_des = q_default + 0.25 × action<br/>与 unitree_sdk2 motor_state[0..28] 零重排"]

    AMP["训练期 AMP 判别器 (LSGAN)<br/>3 步 × 85D ↔ 16条 G1 爬楼/行走动作"]
    CRITIC["训练期特权 Critic<br/>8 帧 × (lin_vel 3 + 本体 96 + 高度图 21×11)"]

    CAM --> PRE --> ENC
    ENC -- "256D depth latent" --> ACT
    PROP -- "768D proprio history" --> ACT
    ACT -- "29D action" --> PD
    AMP -. "风格奖励 (lerp=0.3)" .-> ACT
    CRITIC -. "价值估计 (不导出)" .-> ACT
```

---

## Step 0：训练服务器硬件、驱动与系统前置配置

1. **操作系统**：**Ubuntu 22.04 x86_64**（`pyproject.toml` 锁死 Linux x86_64）。
2. **GPU 与驱动**：NVIDIA RTX 3090 / 4090（**≥ 24 GB 显存**跑 `num_envs=2048`；48 GB+ 可跑 `4096`）；驱动版本 **≥ 570.x**（`nvidia-smi` 右上角显示 `CUDA Version >= 12.8`，匹配 `torch==2.11.0+cu128`）。
3. **内存 / 磁盘**：≥ 32 GB RAM，**≥ 100 GB 可用磁盘**。
4. **安装系统基础库、`git-lfs` 与 `uv`**：
   ```bash
   sudo apt-get update && sudo apt-get install -y \
       git git-lfs curl wget build-essential cmake pkg-config \
       libgl1-mesa-glx libgl1-mesa-dev libglu1-mesa libglfw3 libglfw3-dev \
       libglew-dev libosmesa6-dev patchelf ffmpeg
   git lfs install

   curl -LsSf https://astral.sh/uv/install.sh | sh
   source "$HOME/.local/bin/env"
   uv --version
   ```

---

## Step 1：克隆全部仓库与搭建双隔离环境

### 1.1 一次性克隆 4 个仓库（严格同级目录）

```bash
mkdir -p ~/g1_parkour_ws && cd ~/g1_parkour_ws

# 1. 主训练仓库 + 子模块 (robolab + rsl_rl)
git clone --recursive https://github.com/Roboparty/roboparty_train.git

# 2. Isaac Lab v3.0.0（必须精确命名为 IsaacLab-3.0.0）
git clone --branch v3.0.0 --recursive https://github.com/isaac-sim/IsaacLab.git IsaacLab-3.0.0

# 3. 官方 unitree_mujoco（获取 G1 29-DoF MJCF 与 STL 网格）
git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco.git

# 4. HHTools（用于 16 条爬楼/行走动作 R2R 重定向到 G1）
git clone https://github.com/Roboparty/human-humanoid-tools.git
```

检查子模块非空：
```bash
ls ~/g1_parkour_ws/roboparty_train/robolab/robolab \
   ~/g1_parkour_ws/roboparty_train/rsl_rl/rsl_rl
# 若为空则补执行：cd ~/g1_parkour_ws/roboparty_train && git submodule update --init --recursive
```

### 1.2 搭建训练环境（`roboparty_train/.venv`，MJWarp 默认）

```bash
cd ~/g1_parkour_ws/roboparty_train
uv sync --locked                     # 如需录屏或 W&B 追加 --extra video --extra wandb
source .venv/bin/activate
uv pip install onnxruntime opencv-python

# 验证 1：环境注册正常
isaaclab list_envs --keyword RP

# 验证 2：原生 RP1-Flat 20 步无界面冒烟，验证 GPU + Warp + MJWarp 全链正常
python robolab/scripts/rsl_rl/train.py \
    --task=RP1-Flat --viz=none --logger=tensorboard \
    --num_envs=64 --max_iterations=20
```

> **（可选）仅需 PhysX / Isaac Sim 6.2 Kit 视口时**才另建独立环境：
> ```bash
> UV_PROJECT_ENVIRONMENT=.venv-physx uv sync --locked --no-default-groups \
>     --extra physx --no-install-package usd-exchange
> ```

### 1.3 搭建动作重定向环境（`human-humanoid-tools/.venv`，与训练环境完全隔离）

```bash
cd ~/g1_parkour_ws/human-humanoid-tools
uv sync
uv run python scripts/install_builtin_robots.py
uv run hhtools robot list            # 确认列表中包含 rp1 与 g1_29dof
```

---

## Step 2：准备并改造 Unitree G1 29-DoF 物理模型

### 2.1 拷贝官方 G1 29-DoF 模型并升级防卡梯足底碰撞盒

> **为什么必改足底？** 官方 `g1_29dof.xml` 足底仅用 4 个半径 5 mm 的角落小球，在 `20 cm` 楼梯棱边极易穿模卡死。下面脚本将其替换为外包络完全等价的实体足底盒（`x ∈ [-0.055, +0.125]`，`y ∈ [-0.035, +0.035]`，底面严格保持 `z = -0.035 m`）。

```bash
mkdir -p ~/g1_parkour_ws/roboparty_train/robolab/data/robots/unitree/g1/mjcf
cp -r ~/g1_parkour_ws/unitree_mujoco/unitree_robots/g1/meshes \
      ~/g1_parkour_ws/roboparty_train/robolab/data/robots/unitree/g1/mjcf/
cp ~/g1_parkour_ws/unitree_mujoco/unitree_robots/g1/g1_29dof.xml \
   ~/g1_parkour_ws/roboparty_train/robolab/data/robots/unitree/g1/mjcf/g1_29dof_raw.xml

cd ~/g1_parkour_ws/roboparty_train && source .venv/bin/activate
python - <<'EOF'
import xml.etree.ElementTree as ET
from pathlib import Path

src = Path("robolab/data/robots/unitree/g1/mjcf/g1_29dof_raw.xml")
dst = Path("robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
tree = ET.parse(src)
root = tree.getroot()

for side in ("left", "right"):
    body = root.find(f".//body[@name='{side}_ankle_roll_link']")
    assert body is not None
    for g in list(body.findall("geom")):
        if g.get("type", "sphere") == "sphere" and g.get("size") == "0.005":
            body.remove(g)
    ET.SubElement(body, "geom", {
        "name": f"{side}_foot_sole",
        "type": "box",
        "pos": "0.035 0.0 -0.028",
        "size": "0.090 0.035 0.007",
        "rgba": "0.2 0.2 0.2 0.0",
    })

ET.indent(tree, space="  ")
tree.write(dst, encoding="utf-8", xml_declaration=False)
print(f"[OK] Saved stairs-safe MJCF: {dst}")
EOF
```

### 2.2 MuJoCo 编译自检

```bash
python - <<'EOF'
import mujoco
m = mujoco.MjModel.from_xml_path("robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print(f"nq={m.nq}, nv={m.nv}, nu={m.nu}, nbody={m.nbody}, mass={m.body_mass.sum():.3f} kg")
assert m.nq == 36 and m.nv == 35 and m.nu == 29
print("Left sole z:", round(d.xpos[m.body("left_ankle_roll_link").id][2] - 0.035, 4), "m")
EOF
```

---

## Step 3：接入 Unitree G1 + Gemini 335 全部 8 处代码（全量即拷即用）

以下均在 `~/g1_parkour_ws/roboparty_train/` 目录操作，**不改动 `IsaacLab-3.0.0` 和 `rsl_rl` 任何一行源码**。

### 3.1 文件 1（新增）：`robolab/robolab/assets/robots/unitree_g1.py`

```python
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 29-DoF articulation and delayed DC-motor actuator configuration."""

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import preset

from robolab.assets import ISAAC_DATA_DIR
from robolab.assets.robots.roboparty_actuators import RobopartyActuatorCfg

# 与 Unitree SDK2 rt/lowstate.motor_state[0..28] 1:1 完全对齐（零重排）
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

# 根连杆为 pelvis，waist_pitch_joint 子连杆为 torso_link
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
```

### 3.2 文件 2（追加 1 行）：`robolab/robolab/assets/robots/__init__.py`

```python
from .roboparty import *
from .unitree_g1 import *
```

### 3.3 文件 3（修改 2 处）：`robolab/scripts/tools/hhtools/convert_motion.py`

```python
# 1. load_robot() 中加入 G1_29DOF_CFG：
def load_robot(robot: str):
    from robolab.assets.robots.roboparty import RP1_24DOF_CFG, RP1_CFG, RPO_CFG
    from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG

    cfg = {
        "rpo": RPO_CFG,
        "rp1": RP1_CFG,
        "rp1_24dof": RP1_24DOF_CFG,
        "g1_29dof": G1_29DOF_CFG,
    }[robot]

# 2. main() 参数 choices 加入 "g1_29dof"：
parser.add_argument("--robot", choices=("rpo", "rp1", "rp1_24dof", "g1_29dof"), required=True)
```

### 3.4 文件 4（新增）：`robolab/robolab/tasks/direct/base/mdp/symmetry/g1.py`

```python
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 left-right joint mirroring (pitch/knee/elbow keep +1; roll/yaw negate)."""

from functools import lru_cache
import torch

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
        signs.append(1.0 if name.endswith(_G1_POSITIVE_MIRROR_SUFFIXES) else -1.0)
    return tuple(indices), tuple(signs)


def mirror_joints(values: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    indices, signs = joint_mirror_spec(tuple(joint_names))
    return values[..., list(indices)] * values.new_tensor(signs)
```

### 3.5 文件 5（新增）：`robolab/robolab/tasks/manager_based/parkour/mdp/symmetry/g1.py`

```python
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry for Unitree G1 29-DoF Parkour (proprio + depth flip + height scan + actions)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from robolab.tasks.direct.base.mdp.symmetry.g1 import mirror_joints

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    joint_names = _joint_names(env)
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2, *([1] * (obs.batch_dims - 1)))
        obs_aug["policy"][:batch_size] = obs["policy"][:]
        obs_aug["policy"][batch_size : 2 * batch_size] = _transform_policy_obs_left_right(
            env, obs["policy"], joint_names
        )
        obs_aug["critic"][:batch_size] = obs["critic"][:]
        obs_aug["critic"][batch_size : 2 * batch_size] = _transform_critic_obs_left_right(
            env, obs["critic"], joint_names
        )
        obs_aug["depth"][:batch_size] = obs["depth"][:]
        obs_aug["depth"][batch_size : 2 * batch_size] = torch.flip(obs["depth"], dims=(-1,))
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = torch.empty((batch_size * 2, *actions.shape[1:]), device=actions.device, dtype=actions.dtype)
        actions_aug[:batch_size] = actions[:]
        actions_aug[batch_size : 2 * batch_size] = mirror_joints(actions, joint_names)
    else:
        actions_aug = None

    return obs_aug, actions_aug


def _joint_names(env: ManagerBasedRLEnv) -> tuple[str, ...]:
    return tuple(getattr(env, "unwrapped", env).scene["robot"].joint_names)


def _history_length(env: ManagerBasedRLEnv, group_name: str) -> int:
    cfg = getattr(env, "unwrapped", env).cfg
    return getattr(cfg.observations, group_name).base_ang_vel.history_length


def _apply_xyz_sign(obs: torch.Tensor, signs: list[int]) -> torch.Tensor:
    shape = obs.shape
    out = obs.reshape(*shape[:-1], -1, 3) * obs.new_tensor(signs)
    return out.reshape(shape)


def _mirror_joints_flat(joint_data: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    shape = joint_data.shape
    out = mirror_joints(joint_data.reshape(*shape[:-1], -1, len(joint_names)), joint_names)
    return out.reshape(shape)


def _transform_height_scan_left_right(env: ManagerBasedRLEnv, hs: torch.Tensor) -> torch.Tensor:
    cfg = getattr(env, "unwrapped", env).cfg
    pat = cfg.scene.height_scanner.pattern_cfg
    if pat.ordering != "xy":
        raise NotImplementedError(f"Unsupported height_scan ordering: {pat.ordering!r}")
    hist = cfg.observations.critic.height_scan.history_length
    res = float(pat.resolution)
    s0, s1 = float(pat.size[0]), float(pat.size[1])
    nx = int(torch.arange(-s0 / 2, s0 / 2 + 1.0e-9, res).numel())
    ny = int(torch.arange(-s1 / 2, s1 / 2 + 1.0e-9, res).numel())
    return hs.reshape(*hs.shape[:-1], hist, ny, nx).flip(dims=[-2]).reshape(hs.shape)


def _transform_policy_obs_left_right(
    env: ManagerBasedRLEnv, obs: torch.Tensor, joint_names: tuple[str, ...]
) -> torch.Tensor:
    history = _history_length(env, "policy")
    n = len(joint_names)
    out = obs.clone()
    offset = 0
    for signs in ([-1, 1, -1], [1, -1, 1], [1, -1, -1]):
        w = history * 3
        out[..., offset : offset + w] = _apply_xyz_sign(out[..., offset : offset + w], signs)
        offset += w
    for _ in range(3):
        w = history * n
        out[..., offset : offset + w] = _mirror_joints_flat(out[..., offset : offset + w], joint_names)
        offset += w
    return out


def _transform_critic_obs_left_right(
    env: ManagerBasedRLEnv, obs: torch.Tensor, joint_names: tuple[str, ...]
) -> torch.Tensor:
    history = _history_length(env, "critic")
    n = len(joint_names)
    out = obs.clone()
    offset = 0
    for signs in ([1, -1, 1], [-1, 1, -1], [1, -1, 1], [1, -1, -1]):
        w = history * 3
        out[..., offset : offset + w] = _apply_xyz_sign(out[..., offset : offset + w], signs)
        offset += w
    for _ in range(3):
        w = history * n
        out[..., offset : offset + w] = _mirror_joints_flat(out[..., offset : offset + w], joint_names)
        offset += w
    out[..., offset:] = _transform_height_scan_left_right(env, out[..., offset:])
    return out
```

### 3.6 文件 6（新增）：`robolab/robolab/tasks/manager_based/parkour/g1_parkour_env_cfg.py`

> 通过顶部 `GEMINI335_MODE` 一键切换 `"raw_depth"`（默认推荐，91.72°×60.51°）或 `"d2c_depth"`（复用机载 D2C 服务，85.36°×55.10°），同时已配置 `history_skip_frames = 10`（1.40 s 记忆窗口）与 `depth_range = (0.15, 3.0)` m：

```python
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 EDU (29-DoF) + Orbbec Gemini 335 (35 deg head bracket) Parkour configuration."""

import copy
import os

from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.utils import configclass

from robolab import ROBOLAB_ROOT_DIR
from robolab.assets.robots.unitree_g1 import (
    G1_29DOF_BODY_ORDER,
    G1_29DOF_CFG,
    G1_29DOF_JOINT_ORDER,
)
from robolab.sensors import Grid3dPointsGeneratorCfg, get_link_prim_targets
from robolab.tasks.direct.base import mdp as locomotion_mdp
from robolab.tasks.manager_based.parkour.parkour_env_cfg import ParkourEnvCfg
from robolab.tasks.manager_based.parkour.terrain_generator_cfg import ROUGH_TERRAINS_CFG

# ==============================================================================
# 相机模式开关（训练 / Sim2Sim / 实机必须保持严格一致！）
# - "raw_depth": 原始深度流 848x480 (推荐：FOV 91.72°x60.51°，近场盲区最小 0.67m，无 D2C 黑边)
# - "d2c_depth": 机载 D2C 对齐深度流 848x480 (复用已有视觉服务时选用：FOV 85.36°x55.10°)
# ==============================================================================
GEMINI335_MODE = "raw_depth"

GEMINI335_PROFILES = {
    "raw_depth": {
        # T_torso_depth = T_torso_color @ T_color_depth（来自本机标定文档）
        "pos": (0.100088, 0.014053, 0.403949),
        "rot_xyzw": (0.000168, 0.300111, 0.001929, 0.953902),
        # focal_length=1.0 -> aperture = width/fx, height/fy (848/411.457367, 480/411.457367)
        "h_aperture": 848.0 / 411.457367,  # 2.060967 -> fovx = 91.72°
        "v_aperture": 480.0 / 411.457367,  # 1.166585 -> fovy = 60.51°
    },
    "d2c_depth": {
        # 直接采用 T_torso_color（光心 (101.633, 0, 402.900) mm，下倾 35.0°）
        "pos": (0.101633, 0.0, 0.402900),
        "rot_xyzw": (0.0, 0.300706, 0.0, 0.953717),
        # 848/459.826782, 480/460.041077
        "h_aperture": 848.0 / 459.826782,  # 1.844173 -> fovx = 85.36°
        "v_aperture": 480.0 / 460.041077,  # 1.043385 -> fovy = 55.10°
    },
}

# 35° 下倾角适配：跳 10 帧 (0.20s/帧) × 8 帧 = 1.40s 记忆，完整跨越 0.67m 近场盲区
DEPTH_HISTORY_SKIP_FRAMES = 10
DEPTH_NUM_OUTPUT_FRAMES = 8
DEPTH_RING_CAPACITY = (DEPTH_NUM_OUTPUT_FRAMES - 1) * DEPTH_HISTORY_SKIP_FRAMES + 2  # 72 (含 max_delay=1)
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 3.0

KEY_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]

AMP_NUM_STEPS = 3

FEET_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.055,
    x_max=0.125,
    x_num=19,
    y_min=-0.035,
    y_max=0.035,
    y_num=8,
    z_min=-0.035,
    z_max=-0.015,
    z_num=3,
)

FOOT_HEIGHT_SCAN_RESOLUTION = 0.01
FOOT_HEIGHT_SCAN_RAY_START_HEIGHT = 20.0
FOOT_HEIGHT_SCAN_CENTER = (
    0.5 * (FEET_VOLUME_POINTS_GRID.x_min + FEET_VOLUME_POINTS_GRID.x_max),
    0.5 * (FEET_VOLUME_POINTS_GRID.y_min + FEET_VOLUME_POINTS_GRID.y_max),
)
FOOT_HEIGHT_SCAN_SIZE = (
    FEET_VOLUME_POINTS_GRID.x_max - FEET_VOLUME_POINTS_GRID.x_min,
    0.04,
)

KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.03,
    x_max=0.08,
    x_num=12,
    y_min=-0.04,
    y_max=0.04,
    y_num=9,
    z_min=-0.28,
    z_max=0.0,
    z_num=29,
)

ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(ROUGH_TERRAINS_CFG)
for _name, _sub_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.items():
    _sub_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class G1ParkourEnvCfg(ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        cam_profile = GEMINI335_PROFILES[GEMINI335_MODE]

        self.scene.num_envs = 2048  # 24GB 显存推荐 2048；48GB+ 可用 CLI --num_envs=4096
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene.robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.82)

        # 锁定 29-DoF 动作顺序与 unitree_sdk2 一致
        self.actions.joint_pos.joint_names = list(G1_29DOF_JOINT_ORDER)
        self.actions.joint_pos.preserve_order = True

        # 覆盖基类硬编码的 base_link -> pelvis
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"

        # 足部/膝部虚拟防撞点阵 + 足底高度扫描仪
        self.scene.leg_volume_points.points_generator = FEET_VOLUME_POINTS_GRID
        self.scene.knee_volume_points.points_generator = KNEE_VOLUME_POINTS_GRID
        for scanner_cfg in (self.scene.left_height_scanner, self.scene.right_height_scanner):
            scanner_cfg.offset.pos = (*FOOT_HEIGHT_SCAN_CENTER, FOOT_HEIGHT_SCAN_RAY_START_HEIGHT)
            scanner_cfg.pattern_cfg.size = FOOT_HEIGHT_SCAN_SIZE
            scanner_cfg.pattern_cfg.resolution = FOOT_HEIGHT_SCAN_RESOLUTION

        # ======================================================================
        # Orbbec Gemini 335 头部 35° 支架相机配置（完全替代被遮挡的原 D435i）
        # ======================================================================
        self.scene.camera.prim_path = (
            "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link"
        )
        self.scene.camera.pattern_cfg = PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=cam_profile["h_aperture"],
            vertical_aperture=cam_profile["v_aperture"],
            width=64,
            height=36,
        )
        self.scene.camera.offset.pos = cam_profile["pos"]
        self.scene.camera.offset.rot = cam_profile["rot_xyzw"]
        self.scene.camera.min_distance = DEPTH_MIN_M
        self.scene.camera.max_distance = DEPTH_MAX_M
        self.scene.camera.noise_pipeline["gaussian_noise"].min_value = DEPTH_MIN_M
        self.scene.camera.noise_pipeline["gaussian_noise"].max_value = DEPTH_MAX_M
        self.scene.camera.noise_pipeline["depth_normalization"].depth_range = (DEPTH_MIN_M, DEPTH_MAX_M)
        self.scene.camera.data_histories = {"distance_to_image_plane_noised": DEPTH_RING_CAPACITY}
        self.scene.camera.mesh_prim_paths.extend(get_link_prim_targets(list(G1_29DOF_BODY_ORDER)))

        # 同步调整深度历史采样步距为 10 帧（0.20 s 间隔 × 8 帧 = 1.40 s）
        self.observations.depth.depth_image.params["history_skip_frames"] = DEPTH_HISTORY_SKIP_FRAMES
        self.observations.depth.depth_image.params["num_output_frames"] = DEPTH_NUM_OUTPUT_FRAMES

        # 16 条 G1 AMP 参考动作（平地行走 + 8 条上下楼梯/跑楼梯）
        self.motion_data.motion_dataset.motion_data_dir = os.path.join(
            ROBOLAB_ROOT_DIR, "data", "motions", "g1_amp"
        )
        self.motion_data.motion_dataset.key_body_names = KEY_BODY_NAMES
        self.motion_data.motion_dataset.quaternion_order = "xyzw"
        self.motion_data.motion_dataset.target_fps = 120
        self.motion_data.motion_dataset.motion_data_weights = {
            "neutral_walk_ff_180_R_002__A534": 1,
            "neutral_walk_ff_180_R_002__A534_M": 1,
            "move_l": 1,
            "move_r": 1,
            "stand_still": 1,
            "turn_l": 1,
            "turn_r": 1,
            "move_back": 1,
            "stairs_climbing_down_loop_R_102__A301_M": 1,
            "stairs_climbing_down_stop_R_103__A301": 1,
            "stairs_climbing_up_start_R_001__A300": 1,
            "stairs_climbing_down_loop_R_001__A300": 1,
            "stairs_climbing_down_stop_R_001__A300": 1,
            "stairs_climbing_jog_down_loop_R_001__A300": 1,
            "stairs_climbing_jog_down_stop_R_001__A300": 1,
            "stairs_climbing_jog_up_start_R_001__A300": 1,
        }
        self.animation.animation.num_steps_to_use = AMP_NUM_STEPS
        self.observations.disc.history_length = AMP_NUM_STEPS
        self.observations.disc.key_body_pos_b.params = {
            "asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=KEY_BODY_NAMES,
                preserve_order=True,
            )
        }

        # 奖励项对齐 G1 29-DoF 关节与连杆名
        self.rewards.rewards.leg_yaw_deviation.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_yaw_joint"]
        )
        self.rewards.rewards.pelvis_orientation_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names="torso_link"
        )
        self.rewards.rewards.pelvis_ang_vel_xy_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names="torso_link"
        )
        self.rewards.rewards.feet_at_plane.params["height_offset"] = 0.035
        self.rewards.rewards.feet_at_plane.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )
        self.rewards.rewards.joint_deviation_upper_body.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        )

        # 终止条件与域随机化对齐 G1（含头部支架额外负载裕度）
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["torso_link"]
        )
        self.terminations.root_height.params["minimum_height"] = 0.45
        self.events.foot_torsional_friction = EventTerm(
            func=locomotion_mdp.randomize_foot_torsional_friction,
            mode="startup",
            params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")},
        )
        if getattr(self.events, "add_base_mass", None) is not None:
            self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_link")
            self.events.add_base_mass.params["mass_distribution_params"] = (-0.8, 1.5)
        if getattr(self.events, "randomize_rigid_body_com", None) is not None:
            self.events.randomize_rigid_body_com.params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names=["pelvis", "torso_link"]
            )
            self.events.randomize_rigid_body_com.params["com_range"] = {a: (-0.03, 0.03) for a in ("x", "y", "z")}


@configclass
class G1ParkourEnvCfg_PLAY(G1ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.episode_length_s = 15.0
        self.terminations.root_height = None
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 1
            self.scene.terrain.terrain_generator.num_cols = 1
        self.scene.leg_volume_points.debug_vis = True
        self.scene.knee_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }
```

### 3.7 文件 7（新增）：`robolab/robolab/tasks/manager_based/parkour/agents/g1_parkour_agent_cfg.py`

> 注意 `depth_history_offsets` 已与 `DEPTH_HISTORY_SKIP_FRAMES = 10` 严格同步为 **`(70, 60, 50, 40, 30, 20, 10, 0)`**：

```python
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from robolab.tasks.manager_based.parkour.agents.rp1_parkour_agent_cfg import RP1ParkourAmpRunnerCfg
from robolab.tasks.manager_based.parkour.mdp.symmetry import g1


@configclass
class G1ParkourAmpRunnerCfg(RP1ParkourAmpRunnerCfg):
    experiment_name = "g1_29dof_parkour_gemini335"
    wandb_project = "g1_29dof_parkour_gemini335"
    # 与 g1_parkour_env_cfg.py 中 DEPTH_HISTORY_SKIP_FRAMES=10, NUM_OUTPUT_FRAMES=8 严格对齐
    depth_history_offsets = (70, 60, 50, 40, 30, 20, 10, 0)

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=g1.compute_symmetric_states,
        )
```

### 3.8 文件 8（末尾追加）：`robolab/robolab/tasks/manager_based/parkour/__init__.py`

```python
gym.register(
    id="G1_29DoF-Parkour",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_env_cfg:G1ParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour-Play",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_env_cfg:G1ParkourEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourAmpRunnerCfg",
    },
)
```

---

## Step 4：15 分钟配齐全部 16 条 G1 爬楼梯 + 行走 AMP 动作数据

### 4.1 导出仓库自带 16 条 `rp1_amp/*.pkl`（含 8 条 `stairs_climbing_*`）为 HHTools R2R CSV

```bash
cd ~/g1_parkour_ws/roboparty_train && source .venv/bin/activate

python - <<'EOF'
import csv, pickle
from pathlib import Path
import numpy as np
from robolab.assets.robots.roboparty import RP1_24DOF_JOINT_ORDER, RP1_JOINT_ORDER

src_dir = Path("robolab/data/motions/rp1_amp")
out_dir = Path("/tmp/rp1_amp_for_r2r")
out_dir.mkdir(parents=True, exist_ok=True)

for pkl_path in sorted(src_dir.glob("*.pkl")):
    with pkl_path.open("rb") as f:
        m = pickle.load(f)
    fps = float(m["fps"])
    root_pos = np.asarray(m["root_pos"], dtype=np.float64)
    root_rot = np.asarray(m["root_rot"], dtype=np.float64)
    q_order = str(np.asarray(m.get("quaternion_order", "wxyz")).item())
    if q_order == "wxyz":
        root_rot = root_rot[:, [1, 2, 3, 0]]
    dof_pos = np.asarray(m["dof_pos"], dtype=np.float64)
    src_names = list(m.get("joint_names", RP1_24DOF_JOINT_ORDER))
    name_to_col = {n: i for i, n in enumerate(src_names)}

    alias = {"left_wrist_roll_joint": "left_wrist_joint", "right_wrist_roll_joint": "right_wrist_joint"}
    cols_28 = []
    for n in RP1_JOINT_ORDER:
        key = n if n in name_to_col else alias.get(n)
        cols_28.append(dof_pos[:, name_to_col[key]] if key in name_to_col else np.zeros(len(dof_pos)))
    q_28 = np.stack(cols_28, axis=1)

    header = ["time", "root_x", "root_y", "root_z", "root_qx", "root_qy", "root_qz", "root_qw"] + [
        f"dof_{n}" for n in RP1_JOINT_ORDER
    ]
    out_csv = out_dir / f"{pkl_path.stem}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        f.write(f"# sample_rate: {fps}\n")
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(dof_pos)):
            w.writerow([f"{i / fps:.6f}", *root_pos[i], *root_rot[i], *q_28[i]])
    print(f"Exported {out_csv.name} ({len(dof_pos)} frames @ {fps} Hz)")
EOF
```

### 4.2 HHTools 批量 R2R 重定向（`rp1 → g1_29dof`）

```bash
cd ~/g1_parkour_ws/human-humanoid-tools

uv run python scripts/batch_r2r_retarget.py \
    --source-robot rp1 \
    --target-robot g1_29dof \
    --in /tmp/rp1_amp_for_r2r \
    --out /tmp/g1_amp_r2r_csv \
    --profile auto \
    --init-zero-calibration \
    --skip-existing
```

> 跑完建议 `uv run hhtools web`（`http://127.0.0.1:8009`）抽查 `stairs_climbing_up_start_R_001__A300.csv` 与 `neutral_walk_ff_180_R_002__A534.csv`；若有轻微悬空/穿地，在 WebUI 存一份 `r2r_calibration_rp1.yaml` 后去掉 `--init-zero-calibration` 重跑。

### 4.3 转换生成 120 Hz `g1_amp/*.pkl` 并自动校验

```bash
cd ~/g1_parkour_ws/roboparty_train && source .venv/bin/activate

for f in /tmp/g1_amp_r2r_csv/*.csv; do
    stem=$(basename "$f" .csv)
    python robolab/scripts/tools/hhtools/convert_motion.py \
        --robot g1_29dof --output_fps 120 \
        -f "$f" -o "robolab/data/motions/g1_amp/${stem}.pkl"
done

python - <<'EOF'
import pickle
from pathlib import Path
import numpy as np

files = sorted(Path("robolab/data/motions/g1_amp").glob("*.pkl"))
assert len(files) == 16, f"Expected 16 pkl files, got {len(files)}"
for p in files:
    d = pickle.load(p.open("rb"))
    assert d["dof_pos"].shape[1] == 29 and np.isfinite(d["dof_pos"]).all(), f"Invalid {p.name}"
print(f"[PASS] All {len(files)} G1 29-DoF AMP motion files verified!")
EOF
```

---

## Step 5：开训前 5 分钟 3 项硬性体检（重点核查 Gemini 335 视角！）

1. **任务注册与对称性单元测试**：
   ```bash
   cd ~/g1_parkour_ws/roboparty_train && source .venv/bin/activate
   isaaclab list_envs --keyword G1_29DoF-Parkour

   python - <<'EOF'
   import torch
   from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG, G1_29DOF_JOINT_ORDER
   from robolab.tasks.direct.base.mdp.symmetry.g1 import mirror_joints
   q0 = torch.tensor([G1_29DOF_CFG.init_state.joint_pos[n] for n in G1_29DOF_JOINT_ORDER])
   assert torch.allclose(q0, mirror_joints(q0, G1_29DOF_JOINT_ORDER), atol=1e-6)
   print("[PASS] G1 29-DoF symmetry check passed.")
   EOF
   ```
2. **64 环境 30 步冒烟训练**（验证 `depth_history_offsets=(70,60,...,0)`、AMP 加载与显存）：
   ```bash
   python robolab/scripts/rsl_rl/train.py \
       --task=G1_29DoF-Parkour --viz=none --logger=tensorboard \
       --num_envs=64 --max_iterations=30
   ```
3. **肉眼核验 Gemini 335 35° 深度视角与防撞点阵**：
   - 临时在 `G1ParkourEnvCfg_PLAY.__post_init__` 中加 `self.observations.depth.depth_image.params["debug_vis"] = True`；
   - 运行回放：
     ```bash
     python robolab/scripts/rsl_rl/play.py \
         --task=G1_29DoF-Parkour-Play --num_envs=1 --checkpoint=latest --viz=newton_gl
     ```
   - 确认 3 件事：① OpenCV 深度图中能清晰看到**前方 `0.7 ~ 2.5 m` 的楼梯台阶**，且画面边缘没有被 `head_link` 自己挡住；② `leg_volume_points` 绿点紧贴脚掌、`knee_volume_points` 紧贴小腿前侧；③ 确认无误后将 `debug_vis` 改回 `False`。

---

## Step 6：正式训练、课程监控与双 ONNX 导出

```bash
cd ~/g1_parkour_ws/roboparty_train && source .venv/bin/activate

# 24 GB 显存推荐 2048；48 GB+ 可改 --num_envs=4096
python robolab/scripts/rsl_rl/train.py \
    --task=G1_29DoF-Parkour \
    --viz=none \
    --logger=tensorboard \
    --num_envs=2048 \
    --max_iterations=30000
```

> **仅楼梯速通技巧（可选）**：若第一轮只想先把上下楼梯跑极稳，可临时将 `G1ParkourEnvCfg` 中 `pyramid_stairs` 与 `pyramid_stairs_inv` 权重各提至 `0.35`、`perlin_rough_x/y/z` 合计 `0.30`、其余置 `0.0`，等 `terrain_levels` 升到 `8–9`（18–20 cm 楼梯）后再恢复全地形并加 `--resume` 续训。

另开终端监控：`tensorboard --logdir logs/rsl_rl/g1_29dof_parkour_gemini335 --port 6006`。收敛后回放并自动导出双 ONNX：

```bash
python robolab/scripts/rsl_rl/play.py \
    --task=G1_29DoF-Parkour-Play \
    --num_envs=4 --checkpoint=latest --viz=newton_gl
```

确认 `logs/rsl_rl/g1_29dof_parkour_gemini335/<run_dir>/exported/` 下同时存在：
- `depth_parkour.onnx` + **`depth_parkour.onnx.data`**
- `parkour.onnx` + **`parkour.onnx.data`**

---

## Step 7：MuJoCo 虚拟 Gemini 335 深度相机爬楼梯 Sim2Sim 验证

将以下完整脚本保存为 `scripts/sim2sim_g1_parkour_mujoco.py`（自动按 `--camera_mode raw_depth|d2c_depth` 注入精确 Gemini 335 外参/FOV、构建 6 级测试楼梯，并以 `1.40 s` 深度环形缓冲闭环运行导出双 ONNX）：

```python
# scripts/sim2sim_g1_parkour_mujoco.py
"""Standalone MuJoCo Sim2Sim for G1_29DoF-Parkour with Orbbec Gemini 335 (35 deg) & stairs."""

import argparse
from collections import deque
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from robolab.assets.robots.unitree_g1 import G1_29DOF_CFG, G1_29DOF_JOINT_ORDER

MJ_GEMINI335_PROFILES = {
    "raw_depth": {
        "pos": "0.100088 0.014053 0.403949",
        "xyaxes": "0.003579 -0.999992 -0.001479 0.572554 0.000837 0.819866",
        "fovy": "60.51",
    },
    "d2c_depth": {
        "pos": "0.101633 0.0 0.402900",
        "xyaxes": "0.0 -1.0 0.0 0.573576 0.0 0.819152",
        "fovy": "55.10",
    },
}


def get_param_vec(mapping: dict[str, float], names: tuple[str, ...]) -> np.ndarray:
    out = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        for pat, val in mapping.items():
            if re.fullmatch(pat, name):
                out[i] = val
    return out


def build_stairs_scene_xml(
    robot_xml: Path, out_xml: Path, camera_mode: str = "raw_depth", step_height: float = 0.14, step_depth: float = 0.30
) -> Path:
    tree = ET.parse(robot_xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        compiler.set("meshdir", str((robot_xml.parent / compiler.get("meshdir")).resolve()))

    prof = MJ_GEMINI335_PROFILES[camera_mode]
    torso = root.find(".//body[@name='torso_link']")
    assert torso is not None
    ET.SubElement(torso, "camera", {
        "name": "gemini335_depth",
        "pos": prof["pos"],
        "xyaxes": prof["xyaxes"],
        "fovy": prof["fovy"],
    })

    worldbody = root.find("worldbody")
    assert worldbody is not None
    ET.SubElement(worldbody, "light", {"pos": "0 0 4", "dir": "0 0 -1", "directional": "true"})
    ET.SubElement(worldbody, "geom", {
        "name": "floor", "type": "plane", "size": "20 20 0.1", "rgba": "0.75 0.75 0.75 1",
    })
    for k in range(6):
        h = (k + 1) * step_height
        x_center = 1.4 + k * step_depth + 0.5 * step_depth
        ET.SubElement(worldbody, "geom", {
            "name": f"stair_{k}",
            "type": "box",
            "pos": f"{x_center:.3f} 0.0 {0.5 * h:.3f}",
            "size": f"{0.5 * step_depth:.3f} 1.2 {0.5 * h:.3f}",
            "rgba": "0.55 0.62 0.70 1",
        })
    top_h = 6 * step_height
    ET.SubElement(worldbody, "geom", {
        "name": "stair_top",
        "type": "box",
        "pos": f"{1.4 + 6 * step_depth + 1.0:.3f} 0.0 {0.5 * top_h:.3f}",
        "size": f"1.0 1.2 {0.5 * top_h:.3f}",
        "rgba": "0.50 0.58 0.66 1",
    })

    ET.indent(tree, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=False)
    return out_xml


class G1Gemini335ParkourPolicy:
    """严格对齐 Gemini 335 35° 配置（depth_range=[0.15,3.0], 8帧×0.2s=1.40s）的双 ONNX 推理类"""

    def __init__(self, depth_onnx: str, actor_onnx: str, q_default: np.ndarray, depth_min=0.15, depth_max=3.0):
        self.depth_sess = ort.InferenceSession(depth_onnx, providers=["CPUExecutionProvider"])
        self.actor_sess = ort.InferenceSession(actor_onnx, providers=["CPUExecutionProvider"])
        self.depth_in = self.depth_sess.get_inputs()[0].name
        self.actor_in = self.actor_sess.get_inputs()[0].name
        self.q_default = q_default.astype(np.float32)
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)

        # 50 Hz 环形缓冲：72 帧，按 (70, 60, 50, 40, 30, 20, 10, 0) 采出 1.40 s 历史
        self.depth_ring = deque([np.ones((18, 32), dtype=np.float32)] * 72, maxlen=72)
        self.depth_latent = np.zeros(256, dtype=np.float32)
        self.depth_offsets = (70, 60, 50, 40, 30, 20, 10, 0)

        self.hist = {
            k: deque([np.zeros(d, dtype=np.float32)] * 8, maxlen=8)
            for k, d in [("ang", 3), ("grav", 3), ("cmd", 3), ("q", 29), ("dq", 29), ("act", 29)]
        }
        self.last_action = np.zeros(29, dtype=np.float32)

    def preprocess_depth_meters(self, raw_depth_m: np.ndarray) -> np.ndarray:
        """输入原始 848×480 (或 64×36) 米制深度图，输出 (18, 32) float32 ∈ [0, 1]"""
        d = cv2.resize(raw_depth_m.astype(np.float32), (64, 36), interpolation=cv2.INTER_NEAREST)
        d = d[18:36, 16:48]  # CropAndResizeCfg(18, 0, 16, 16) -> (18, 32)
        d = np.where((d <= 0.0) | (~np.isfinite(d)), self.depth_max, d)
        d = np.clip(d, self.depth_min, self.depth_max)
        return ((d - self.depth_min) / (self.depth_max - self.depth_min)).astype(np.float32)

    def push_depth_frame(self, raw_depth_m: np.ndarray, run_encoder: bool = True) -> None:
        self.depth_ring.append(self.preprocess_depth_meters(raw_depth_m))
        if run_encoder:
            ring = list(self.depth_ring)
            stack = np.stack([ring[-1 - off] for off in self.depth_offsets], axis=0)  # (8, 18, 32)
            self.depth_latent = self.depth_sess.run(None, {self.depth_in: stack[None, ...]})[0][0]

    def step_50hz(self, ang_vel_b, proj_grav_b, cmd_vx_vy_wz, q_29, dq_29) -> np.ndarray:
        self.hist["ang"].append(np.asarray(ang_vel_b, dtype=np.float32) * 0.25)
        self.hist["grav"].append(np.asarray(proj_grav_b, dtype=np.float32))
        self.hist["cmd"].append(np.asarray(cmd_vx_vy_wz, dtype=np.float32))
        self.hist["q"].append(np.asarray(q_29, dtype=np.float32) - self.q_default)
        self.hist["dq"].append(np.asarray(dq_29, dtype=np.float32) * 0.05)
        self.hist["act"].append(self.last_action.copy())

        proprio = np.concatenate([np.concatenate(list(self.hist[k])) for k in ("ang", "grav", "cmd", "q", "dq", "act")])
        actor_in = np.concatenate([proprio, self.depth_latent], axis=-1)[None, :]
        self.last_action = self.actor_sess.run(None, {self.actor_in: actor_in})[0][0].astype(np.float32)
        return self.q_default + 0.25 * self.last_action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exported_dir", required=True)
    parser.add_argument("--camera_mode", choices=("raw_depth", "d2c_depth"), default="raw_depth")
    parser.add_argument("--xml", default="robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml")
    parser.add_argument("--step_height", type=float, default=0.14)
    parser.add_argument("--vx", type=float, default=0.6)
    args = parser.parse_args()

    scene_xml = build_stairs_scene_xml(
        Path(args.xml), Path("/tmp/g1_gemini335_stairs_scene.xml"), args.camera_mode, args.step_height
    )
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)

    act_cfg = G1_29DOF_CFG.actuators["all_joints"]
    q_default = np.array([G1_29DOF_CFG.init_state.joint_pos[n] for n in G1_29DOF_JOINT_ORDER], dtype=np.float32)
    kp = get_param_vec(act_cfg.stiffness, G1_29DOF_JOINT_ORDER)
    kd = get_param_vec(act_cfg.damping, G1_29DOF_JOINT_ORDER)
    tau_lim = get_param_vec(act_cfg.actuator_effort_limit, G1_29DOF_JOINT_ORDER)

    data.qpos[0:3] = [0.0, 0.0, 0.78]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:36] = q_default
    mujoco.mj_forward(model, data)

    exp = Path(args.exported_dir)
    policy = G1Gemini335ParkourPolicy(str(exp / "depth_parkour.onnx"), str(exp / "parkour.onnx"), q_default)
    renderer = mujoco.Renderer(model, height=36, width=64)
    renderer.enable_depth_rendering()

    cmd = np.array([args.vx, 0.0, 0.0], dtype=np.float32)
    q_target = q_default.copy()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            if step % 4 == 0:
                renderer.update_scene(data, camera="gemini335_depth")
                policy.push_depth_frame(renderer.render(), run_encoder=True)

                rot = Rotation.from_quat(data.qpos[[4, 5, 6, 3]])
                grav_b = rot.inv().apply([0.0, 0.0, -1.0])
                q_target = policy.step_50hz(data.qvel[3:6], grav_b, cmd, data.qpos[7:36], data.qvel[6:35])

            tau = kp * (q_target - data.qpos[7:36]) - kd * data.qvel[6:35]
            data.ctrl[:] = np.clip(tau, -tau_lim, tau_lim)
            mujoco.mj_step(model, data)
            step += 1
            if step % 4 == 0:
                viewer.sync()


if __name__ == "__main__":
    main()
```

运行验证：
```bash
python scripts/sim2sim_g1_parkour_mujoco.py \
    --exported_dir logs/rsl_rl/g1_29dof_parkour_gemini335/<你的run目录>/exported \
    --camera_mode raw_depth --step_height 0.14 --vx 0.6
```

---

## Step 8：G1 EDU U8 实机部署（`g1-sdk311` + `pyorbbecsdk2==2.1.3`）

### 8.1 机载 Gemini 335 采集对接（严禁重复打开被服务占用的设备！）

机载 Python 环境：`/home/unitree/miniconda3/envs/g1-sdk311/bin/python`（已装 `pyorbbecsdk2==2.1.3`，USB `2bc5:0800`，按序列号选相机，**不写死 `/dev/videoN`**）。

1. **情况 1：运控进程独占相机（推荐，匹配 `GEMINI335_MODE = "raw_depth"`）**：
   只开单路原始深度 `848×480 Y16 @ 30 fps`（关闭彩色流与 `AlignFilter`，最低 USB 带宽与延迟）：
   ```python
   import numpy as np
   import pyorbbecsdk as ob

   def open_gemini335_raw_depth(target_serial: str | None = None):
       ctx = ob.Context()
       dev_list = ctx.query_devices()
       assert dev_list.get_count() > 0, "No Orbbec Gemini 335 found (VID:PID 2bc5:0800)"
       device = None
       for i in range(dev_list.get_count()):
           dev = dev_list.get_device_by_index(i)
           sn = dev.get_device_info().get_serial_number()
           if target_serial is None or sn == target_serial:
               device = dev
               break
       assert device is not None, f"Gemini 335 serial={target_serial} not found"

       pipeline = ob.Pipeline(device)
       cfg = ob.Config()
       profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
       depth_profile = profiles.get_video_stream_profile(848, 480, ob.OBFormat.Y16, 30)
       cfg.enable_stream(depth_profile)
       pipeline.start(cfg)
       return pipeline

   # 视觉线程主循环（30 Hz -> 共享最新帧，50 Hz 主控线程按 50 Hz 推入 depth_ring 保持时间轴严格对齐）
   def read_depth_meters(pipeline) -> np.ndarray | None:
       frames = pipeline.wait_for_frames(50)
       if frames is None:
           return None
       df = frames.get_depth_frame()
       if df is None:
           return None
       # 实测比例 1 mm/单位 (0.001 m)，0 为无效值
       u16 = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(df.get_height(), df.get_width())
       scale = df.get_depth_scale()  # 预期 1.0 (mm)
       return u16.astype(np.float32) * (scale * 1e-3)
   ```
2. **情况 2：机载已有常驻视觉服务占用相机（匹配 `GEMINI335_MODE = "d2c_depth"`）**：
   - **禁止**在运控进程中再次 `ob.Pipeline(device).start()`；
   - 直接订阅现有服务输出的 `848×480` D2C 对齐 `uint16` 深度帧，乘以 `0.001` 转米后直接喂给 `G1Gemini335ParkourPolicy.push_depth_frame()`。

### 8.2 实机 30 Hz 相机 ↔ 50 Hz 运控时间轴对齐铁律（极关键！）

> [!WARNING]
> **必须注意 30 Hz 采样与 50 Hz 历史槽位的时间对齐！**  
> 训练时 `depth_ring` 每步（`0.02 s`，50 Hz）推入 1 帧，因此 `offsets = (70, 60, 50, 40, 30, 20, 10, 0)` 代表 **`1.40s, 1.20s, ..., 0.00s` 前**的画面！  
> 若真机视觉线程按 **30 Hz** 直接向 `depth_ring` append，则 70 格会变成 `70 / 30 = 2.33 s`（时间尺度错乱 1.67 倍！）。  
> **正确做法**：视觉线程 30 Hz 仅更新一个无锁变量 `latest_depth_m`；**50 Hz 主控线程每 20 ms 将 `latest_depth_m` 推入 `depth_ring`**（仅当新帧到来或每 2 步以 25 Hz 触发 `depth_parkour.onnx` 刷新 `depth_latent`，耗时 ~2 ms），即可与仿真 `50 Hz` 时间轴 100% 等价！

### 8.3 真机安全联调 5 步走

1. **吊装保护**：龙门架保护绳 + 专人握遥控器急停；
2. **相机热检**：在 `g1-sdk311` 环境中确认 `848×480 Y16` 实时帧率稳在 `30 fps`、裁剪后的 `18×32` 图能看清前方 `1 m` 处的测试台阶且无大片 0 值黑洞（如地面反光严重可打开 Gemini 335 硬件 `Spatial/HoleFilling` 滤波或垫哑光垫测试）；
3. **悬空电机核验**：验证 29 关节顺序与方向零错误；
4. **平地低增益起走**：`Kp × 0.8` 试走平地前进与转向；
5. **渐进爬楼**：单级 `10 cm` 木板/泡沫台 → 连续 3 级 `15 cm` 台阶 → 正式挑战 `18–20 cm` 标准楼道楼梯。

---

## 附录：高频报错与排错速查表

| 报错 / 异常现象 | 根本原因 | 解决方案 |
| :--- | :--- | :--- |
| `uv sync --locked` 找不到 `../IsaacLab-3.0.0` | 目录名不匹配或未放在同级目录 | 确认路径为 `~/g1_parkour_ws/IsaacLab-3.0.0` 且分支为 `v3.0.0` |
| CUDA 驱动报错 `driver version is insufficient` | 宿主机驱动低于 CUDA 12.8 要求 | 升级 NVIDIA 驱动至 `≥ 570.x` |
| `ValueError: Compact rollout requires depth ... matching offsets` | `g1_parkour_env_cfg.py` 与 `g1_parkour_agent_cfg.py` 帧偏移不一致 | 确认 `DEPTH_HISTORY_SKIP_FRAMES=10`、`DEPTH_RING_CAPACITY=72` 与 `depth_history_offsets=(70,60,50,40,30,20,10,0)` 三者同步 |
| `RuntimeError: No foot collision geometries found for torsional friction randomization` | 未传 `foot_body_names` | 确认 `g1_parkour_env_cfg.py` 已传 `params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")}` |
| 训练中爬楼梯频繁踢到最近一级台阶 | ① 选错 `CAMERA_MODE` 导致视野缩小；② 未用 `1.40 s` 深度记忆 | 优先采用 `GEMINI335_MODE = "raw_depth"`（`91.72°×60.51°`）并保持 `skip=10`（1.40 s 历史） |
| 实机启动 `pyorbbecsdk` 报设备忙 / 打开失败 | 机载常驻视觉服务已占用 `2bc5:0800` | 切到 `d2c_depth` 模式直接复用机载服务深度流，或先停止常驻服务再独占运行 `raw_depth` |
| 实机下楼梯/上楼梯步幅判断偏早或偏晚 | 30 Hz 视觉线程直接 `append` 进了 50 Hz 环形缓冲 | 严格按 Step 8.2 由 50 Hz 主控线程以 `0.02 s` 节拍推入 `depth_ring` |
| 爬楼梯时脚底穿模卡死在台阶棱边 | 仍在使用原始 4 个 5 mm 小球足底 | 重跑 Step 2.1 生成实体盒足底 `g1_29dof.xml` 并删除 `robolab/data/generated/g1_29dof/` 缓存 |
| 加载 ONNX 报外部权重缺失 | 漏拷 `.onnx.data` | 必须将 `depth_parkour.onnx(.data)` 与 `parkour.onnx(.data)` 四个文件同目录拷贝 |
