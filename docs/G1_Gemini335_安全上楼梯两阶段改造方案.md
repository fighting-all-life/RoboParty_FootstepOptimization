# Unitree G1 (29-DoF) + Orbbec Gemini 335 安全上楼梯两阶段改造方案

> **适用仓库**：`RoboParty/roboparty_train`（`robolab` + `rsl_rl` 5.5.1 + Isaac Lab 3.0.0 / MJWarp）  
> **硬件平台**：Unitree G1 EDU U8（29-DoF）+ 头部 35° 支架 Orbbec Gemini 335（USB 3.2, `pyorbbecsdk2==2.1.3`）  
> **核心目标**：系统解决当前基线 `G1_29DoF-Parkour`（`model_9000`）在 200 Hz MuJoCo 体检中暴露的**踩浅踏空 / 脚跟悬空（`21%–46%`）**与**摆动踢台阶立面（`7–9` 次，峰值 `222 N`）**两大实机高风险问题，并在第二阶段升级感知表示实现跨梯高与户外长楼梯泛化。

---

## 一、背景诊断与理论依据

### 1.1 当前基线（`G1_29DoF-Parkour` `model_9000`）量化体检短板

在 `14 cm × 30 cm` 与 `16 cm × 30 cm` 连续 8 级楼梯 200 Hz MuJoCo 独立物理体检中：

| 指标 | `14 cm × 30 cm` | `16 cm × 30 cm` | 实机安全验收目标 |
| :--- | :-: | :-: | :-: |
| 脚心踏入深度 `< 6 cm`（踩浅/踏空） | `4 / 19` 步（`21.1%`，最差 `-3.6 cm`） | `11 / 24` 步（`45.8%`，最差 `-8.2 cm`） | **`0%`（每步 `≥ 6 cm`）** |
| 脚后跟悬空 `> 3 cm` | `4 / 19` 步（最大 `11.4 cm`） | `11 / 24` 步（最大 `16.8 cm`） | **`0` 步（`≤ 2 cm`）** |
| 脚底有效支撑面积均值（最低值） | `69.1%`（`23.0%`） | `56.2%`（`2.3%`） | **`≥ 85%`（最低 `≥ 75%`）** |
| 摆动踢台阶立面（水平撞击 `> 5 N`） | `7` 次（峰值 `222.0 N`） | `9` 次（峰值 `94.5 N`） | **`0` 次** |
| 摆动过棱最小净空 | `< 1 cm`（频繁擦碰） | `< 1 cm`（频繁擦碰） | **`≥ 3.0 cm`** |

**源码根因定位**：
1. `robolab/tasks/manager_based/parkour/mdp/rewards.py` 中 `volume_points_penetration_feet` 将穿透深度乘以瞬时点速度 `(points_vel_norm + 1e-6)`，导致**脚静止踩死在台阶棱边上时 `-40` 权重瞬间失效**；
2. `FEET_VOLUME_POINTS_GRID` 的 Z 范围仅为 `[-0.035, -0.015] m`，**漏掉脚尖前上缘与脚背**（`z ∈ [-0.015, +0.020] m`）；
3. `feet_at_plane` 权重仅 `-0.1`，且未实施膨胀脚印平坦度判据与足心重权约束；
4. `feet_stumble` 阈值 `F_xy > 4 * F_z` 偏宽松且为二值信号，斜擦立面不触发惩罚；
5. `camera.noise_pipeline` 仅加 `1 cm` 固定高斯噪声与 `0–1` 帧延迟（`0–20 ms`），低于 Gemini 335 实机双目深度误差、边缘掉点与 `40–80 ms` 端到端链路延迟；
6. 单帧低分辨率 `18×32` 裸深度图与躯干俯仰晃动强耦合，缺乏显式楼梯几何（梯高/踏深/朝向/距前沿相位）与脚下 `0.67 m` 盲区的显式局部建图记忆。

### 1.2 六篇参考论文的技术吸收矩阵

| 论文 | 核心吸收机制 | 对应阶段 |
| :--- | :--- | :-: |
| **CBF-RL** (`arXiv:2510.14959v6`, Caltech / Unitree G1) | 训练期**闭式单约束 CBF-QP 安全过滤** + **有界平滑 CBF 奖励**（Eq. 20–23）双机制内化过棱防踢行为，**实机推理零在线滤波器**；配套自适应阶梯抬脚高与摆动碰撞惩罚 | 阶段一 + 二 |
| **World of Stairs** (Cipriano et al., RAS 2023) | **R1 膨胀脚印平坦度判据**（脚心与外扩脚印内栅格覆盖 `>85%` 且高差 `≤1.5 cm`）与边缘反净空代价 | 阶段一 + 二 |
| **PolygMap** (`arXiv:2510.12346v2`, AIRS / KUAVO) | **高度分层 + 形态学向内腐蚀**提取安全踏面核（滤除棱边飞点）；以实机单步连续走 `33.4 mm` 误差和 `40 mm` 跟踪峰值为裕量校核基准 | 阶段一 + 二 |
| **Explicit Stair Geometry Conditioning** (`arXiv:2605.09944`, AIRS / Unitree G1 连爬 33 级) | 机器人中心局部 `2.5D` BEV（`max/min/mean/range/std/density`）→ 显式回归紧凑几何 token `[state, h_step, d_step, yaw]` + 补充相位 `d_next_riser` 与置信度 `sigma_conf`，联合损失 `L_PPO + α L_terrain` | 阶段二 |
| **Geometric Footstep Planning** (KAIST IROS 2020 WS) | 脚印多测试点按距边缘距离加权的安全评分思想 | 阶段一 |
| **Spiral Staircases** (Oßwald et al., IROS 2011) | 头部向下视场存在脚下近身盲区，需靠短时滑动窗口递推补盲 | 阶段一 + 二 |

---

## 二、Orbbec Gemini 335 硬件标定与动态安全裕量建模

### 2.1 本机实测标定参数（与 `G1_EDU_Gemini335_相机参数(1).md` 严格对齐）

- **安装位姿**：G1 头部 35° 下倾支架，6 号 USB 3.2 接口（5 Gbit/s），固件 `1.4.60`，VID:PID `2bc5:0800`，双流 `30 fps` 帧同步，`Y16` 深度 `1 mm/单位`（`0` 为无效值）。
- **相机内参（848×480）**：
  - 原始深度流 `raw_depth`（推荐，近场盲区 `0.67 m` 最小、无 D2C 黑边）：`fx = fy = 411.457367`, `cx = 423.006256`, `cy = 239.337524`，FOV `91.72° × 60.51°`。
  - 彩色 / D2C 对齐流 `d2c_depth`：`fx = 459.826782`, `fy = 460.041077`, `cx = 425.798218`, `cy = 239.922607`，FOV `85.36° × 55.10°`（D2C 后畸变系数取零）。
- **外参变换**：
  - `T_torso_color`（彩色光心相对 `torso_link`）：平移 `(101.633, 0, 402.900) mm`，光轴下倾 `35.0°`；
  - `T_torso_depth = T_torso_color @ T_color_depth`（原始深度光心相对 `torso_link`）：平移 `(100.088, 14.053, 403.949) mm`，四元数 `xyzw = (0.000168, 0.300111, 0.001929, 0.953902)`。
- **物理惯量**：Gemini 335 + 35° 支架与线束共 `+0.20 kg`，已合入 `g1_29dof.xml` 的 `torso_link`（`9.798 kg`）并建零碰撞可视外壳。

### 2.2 动态安全裕量公式（RSS 修正版，防止可行空间归零）

直接对 $3\sigma_{\text{depth}} + e_{\text{extrinsic}} + v_{\text{toe}}\tau_{\text{latency}} + e_{\text{tracking}}$ 做最坏情况线性叠加会得到 `10–15 cm`，而 `30 cm` 标准踏面减去 G1 脚长（`~20 cm`）总余量仅 `10 cm`，会导致踏面腐蚀无解或逼出夸张后仰高抬腿。工程上必须做三项修正：

1. **落地踏面裕量与摆动过棱裕量解耦**：落地瞬间 $v_{\text{toe}} \approx 0$，不叠加延迟速度项；
2. **独立随机误差改用 RSS（均方根）合成**，且按 35° 俯角分解到水平（$\cos 35^\circ \approx 0.82$）与竖直（$\sin 35^\circ \approx 0.57$）轴；
3. **采用局部多像素拟合标准差 $\sigma_{\text{eff}}(z)$**（`1.3–1.6 m` 斜距下约 `0.5–0.8 cm`）并用 500 Hz 本体运动学前向补偿大部分感知延迟，仅计入残余延迟 $\tau_{\text{res}} \approx 15\text{–}20\text{ ms}$：

$$\Delta_{\text{swing}, x} = \sqrt{\big(k\,\sigma_{\text{eff}}\cos 35^\circ\big)^2 + e_{\text{ext}, x}^2 + e_{\text{track}, x}^2} + \max(0, v_{\text{toe},\perp})\,\tau_{\text{res}}$$

$$\Delta_{\text{swing}, z} = \sqrt{\big(k\,\sigma_{\text{eff}}\sin 35^\circ\big)^2 + e_{\text{ext}, z}^2 + e_{\text{track}, z}^2} + \max(0, -v_{\text{toe}, z})\,\tau_{\text{res}}$$

$$\Delta_{\text{land}} = \sqrt{\big(k\,\sigma_{\text{eff}}\cos 35^\circ\big)^2 + e_{\text{ext}, x}^2 + e_{\text{track}, x}^2}$$

取 $k = 2.0$，代入 G1 + Gemini 335 实测误差得到落地的安全设计基准：
- **水平防踢立面净空 $\Delta_{\text{swing}, x} \approx 3.5\text{–}4.5\text{ cm}$**（静止/慢速 `3.5 cm`，高速摆动自适应拉升至 `4.5–5.5 cm`）；
- **竖直过棱净空 $\Delta_{\text{swing}, z} \approx 2.5\text{–}3.5\text{ cm}$**；
- **踏面单侧安全内缩 $\Delta_{\text{land}} \approx 2.5\text{–}3.0\text{ cm}$**（`30 cm` 踏面内缩后仍保留 `24–25 cm` 安全核，完整包住 G1 `20 cm` 脚掌）。

---

## 三、阶段一改造方案：防踏空 + CBF-RL 防磕碰（单卡无缝 `--resume` 续训）

> **核心定位**：**100% 保持观测/动作维度与 `G1_29DoF-Parkour` 一致**，不修改正在跑的基线任务，通过新建独立任务 `G1_29DoF-Parkour-SafeStair` 从最新 checkpoint（如 `model_10000.pt` / `model_12000.pt`）无缝续训 `4000–6000` 轮（单张 RTX 4090 约 `8–11` 小时），快速把踏空与踢立面压到 `0`。

### 3.1 代码架构与文件清单（全部已实现于 `roboparty_train`）

| 文件路径（相对 `roboparty_train/`） | 改动性质 | 核心内容 |
| :--- | :---: | :--- |
| `robolab/robolab/tasks/manager_based/parkour/mdp/rewards.py` | 向后兼容增强 | ① `volume_points_penetration` & `volume_points_penetration_feet` 增加 `static_vel_floor` 与 `subtract_tolerance`；② 新增 `feet_tread_safe_margin`（Cipriano R1 膨胀脚印平坦度 + 足心/脚跟加权）；③ 新增 `swing_toe_riser_cbf_reward`（CBF-RL Eq. 22–23 有界屏障奖励）；④ 新增 `swing_foot_clearance_stair`（自适应前方阶梯抬脚高）；⑤ 增强 `feet_stumble`（可配 `force_ratio` + 连续水平撞击力项） |
| `robolab/robolab/tasks/manager_based/parkour/parkour_env.py` | 开关式增强 | 新增 `enable_train_cbf_filter` 开关（默认 `False`，原任务零变化）。开启后在 `step()` 前**仅对处于摆动相的腿的 6 个关节**执行纯 PyTorch 几何雅可比 + CBF-RL Eq. (20) 闭式安全投影（限幅 `0.12 rad`，绝不干扰支撑腿平衡），并缓存 `(cbf_violation, delta_q_cbf)` 供奖励读取 |
| `robolab/robolab/tasks/manager_based/parkour/g1_parkour_safe_env_cfg.py` | **全新文件** | 定义 `G1ParkourSafeEnvCfg` 与 `G1ParkourSafeEnvCfg_PLAY`：扩展脚尖上表面体素点、将虚拟棱边检测半径设 `8.0 cm`（使 CBF 在距棱 `8 cm` 处即提前感知）、对齐 Gemini 335 真实噪声/丢点/延迟/外参抖动、配置安全踏面与 CBF 精调权重 |
| `robolab/robolab/tasks/manager_based/parkour/agents/g1_parkour_agent_cfg.py` | 新增子类 | 新增 `G1ParkourSafeAmpRunnerCfg`（独立实验目录 `g1_29dof_parkour_gemini335_safestair`，避免覆盖基线日志） |
| `robolab/robolab/tasks/manager_based/parkour/__init__.py` | 注册新任务 | 注册 `G1_29DoF-Parkour-SafeStair` 与 `G1_29DoF-Parkour-SafeStair-Play` |

### 3.2 关键技术细节（避免常见坑）

1. **为什么把 `edges.cylinder_radius` 设为 `0.08 m`（`8 cm`）而不是 `0.035 m`？**
   - `VolumePoints` 仅在点进入圆柱半径内时输出非零 `penetration_offset`（方向由点指向棱线，模长 $d = r_{\text{cyl}} - \text{dist}$）。
   - 设 $r_{\text{cyl}} = 0.08\text{ m}$ 后：
     - **CBF 屏障**从距棱 `8 cm` 起即可精确读出 $\text{dist} = 0.08 - \|\text{offset}\|$ 和安全外法向 $\hat{n}_{\text{safe}} = -\text{offset}/\|\text{offset}\|$，从而在进入 `3.5–4.5 cm` 警戒边界前就产生连续的 $h(q) > 0$ 前向不变性约束；
     - **`volume_points_penetration_feet`** 设置 `tolerance = 0.045, subtract_tolerance = True`，等价于保留 **`3.5 cm`** 的有效棱边惩罚半径（对应 $\Delta_{\text{land}} \approx 3.0\text{ cm}$），并叠加 `static_vel_floor = 0.35` 彻底堵死静态踩棱逃逸；
     - **`volume_points_penetration_knee`** 设置 `tolerance = 0.060, subtract_tolerance = True`，保持原有 `2.0 cm` 膝部棱边半径。
2. **摆动腿 6-DoF 纯 PyTorch 几何雅可比（兼容 MJWarp 与 PhysX）**：
   - G1 29-DoF 左右腿 6 个关节在 `g1_29dof.xml` 中均位于各自子连杆原点 `pos="0 0 0"`，局部转轴严格为 `[Y, X, Z, Y, Y, X]`；
   - 每个关节在世界系的旋转轴 $\hat{\omega}_j = R(q_{b_j})\,\hat{a}_j$，脚尖最危点 $p_{\text{crit}}$ 的雅可比列即 $J_j = \hat{\omega}_j \times (p_{\text{crit}} - p_{b_j}) \in \mathbb{R}^3$；
   - 仅当某侧脚处于**摆动相**（`contact_force < 1.0 N`）且 `dist < 0.08 m` 时才激活该侧 6 关节闭式投影，支撑腿、腰、双臂零改动；
   - **部署/导出时自动关闭滤波器**（`G1ParkourSafeEnvCfg_PLAY` 中 `enable_train_cbf_filter = False`），保证 Sim2Sim 与实机 `actor.onnx` 零运行开销。
3. **脚底几何与“脚踝中心防后翻生死线”（标准楼梯 vs 窄楼梯预设）**：
   - Unitree G1 真实脚底尺寸（以脚踝转轴 `ankle_roll_link` 为原点 `x = 0`）：脚后跟端 `-5.5 cm`、**脚踝中心 `0.0 cm`（防后翻生死线）**、脚掌几何中心 `+3.5 cm`、脚尖端 `+12.5 cm`。
   - 仅保“脚掌心（`+3.5 cm`）进棱边 1 cm”会导致脚踝中心悬空在台阶外 `2.5 cm`（脚后跟悬空 `8 cm`），上阶质心前移时 ZMP 位于脚踝附近，仅 `50 N·m` 峰值的 G1 踝关节极易后仰摔倒；工程底线必须是**脚踝中心伸入台阶内 `≥ 1.5–2.0 cm`**（允许脚后跟末端轻微悬空 `2–3.5 cm`）。
   - 参数对应关系（已写入 `g1_parkour_safe_env_cfg.py`）：
     - **标准 `28–30 cm` 楼梯（默认）**：`core_x_bounds = (-0.055, +0.065)`、`min_flat_ratio = 0.85`（逼出最稳的全脚掌落脚）；
     - **户外窄楼梯（`22–24 cm` 踏深可选预设）**：将 `core_x_bounds` 收紧至 `(-0.02, +0.08)`（死守脚踝中心到前掌核心）、`min_flat_ratio` 放宽至 `0.78`，保脚踝绝不悬空且允许脚跟末端微露 `2–3 cm`。
4. **精调超参建议**：
   - 使用 `--no-resume_optimizer_state` 重置 Adam 动量，避免旧任务 Critic/Actor 一阶矩造成初期剧烈震荡；
   - 已实测确认 RSL-RL 的 `--max_iterations` 为**续训增量轮数**（如从 `model_10000.pt` 启动 `--max_iterations=6000` 会跑 `10000 → 16000` 轮）。

### 3.3 阶段一启动命令（独立空卡直接运行）

```bash
cd /path/to/RoboParty/roboparty_train

# 假设你申请到的第一张空卡为 GPU_ID（例如 2）
CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 .venv/bin/python \
  robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-SafeStair \
  --checkpoint=/path/to/RoboParty/roboparty_train/logs/rsl_rl/g1_29dof_parkour_gemini335/2026-12-24_18-59-27/model_10000.pt \
  --no-resume_optimizer_state \
  --viz=none --logger=tensorboard \
  --num_envs=2048 --max_iterations=6000
```

> 若新卡为 48 GB 显存（如 RTX 4090 48G），可将 `--num_envs` 提升至 `3072` 或 `4096` 加速收敛。

---

## 四、阶段二改造方案：重力对齐局部 2.5D BEV + 显式楼梯几何条件化（独立新卡从头训练）

> **核心定位**：突破单帧低分辨率 `18×32` 裸深度图的视角耦合与跨梯高泛化瓶颈，将 `2605.09944`（Explicit Stair Geometry Conditioning）与 `2510.12346`（PolygMap 局部形态学腐蚀）融入 `robolab` + `rsl_rl`，并在阶段一的 **安全踏面 + CBF-RL 双机制** 之上从头训练，面向实机室内外复杂/跨梯高长楼梯部署。

### 4.1 感知管线升级：深度图 → 重力对齐局部 2.5D BEV + 形态学腐蚀通道

不直接使用无序 3D 点云网络（PointNet 吞吐低、对实机深度边缘飞点敏感），而是基于标定内参和 `T_torso_color` / `T_torso_depth` 构建轻量 GPU/NumPy 向量化管线（机载 Orin 耗时 `< 2 ms`）：

1. **反投影与重力对齐（消除躯干晃动）**：
   - 取 Gemini 335 深度图（训练中降采样至 `80×45` 或 `64×36`，实机从 `848×480` 中心裁切降采样，**与 `raw_depth` 标定内参严格对齐**）；
   - 按 `xyz_torso = T_torso_depth @ [(u-cx)z/fx, (v-cy)z/fy, z, 1]` 变到躯干系；
   - 乘以仅含 `roll/pitch`（剥离 `yaw`）的机载 IMU 旋转矩阵 $R_{\text{rp}}$，得到**重力对齐的机器人中心水平坐标系**下的局部点集。
2. **空间滚动局部高程图补齐 `0.67 m` 脚下盲区（替代旧版固定 `0.8 s` 时间窗，零 LiDAR 依赖）**：
   - 仅维护 3 个轻量化缓存（`50 × 25`，`4 cm/格`，覆盖 `x ∈ [-0.30, +1.70] m, y ∈ [-0.50, +0.50] m`）：`bev_z_mem`（融合局部高程）、`bev_conf`（每格置信度 `[0, 1]`）、`prev_odom`（上一帧重力对齐骨盆位姿 `(x, y, z, yaw)`）；
   - **Step 1 位姿增量**：仿真训练直接取骨盆真实增量并叠加 `1.5%` 比例平移漂移 + `±0.2°` 航向抖动；实机部署节点（`scripts/deploy_g1_bev_rolling_preprocess.py`）采用 **IMU yaw + 支撑脚 FK 里程计（Leg Odometry）**，选触地力最大的支撑脚为临时固定锚点反推 $\Delta p = -(p_{\text{foot}, t} - p_{\text{foot}, t-1})$（带切换滞回防跳变）；
   - **Step 2 静止冻结门控（防反复插值糊棱 & 防原地忘台阶）**：计算 $ds = \sqrt{\Delta x^2 + \Delta y^2 + \Delta z^2} + 0.3|\Delta\text{yaw}|$；当 $ds < 2\text{ mm}$ 时跳过整图搬移重采样、锚定 `prev_odom` 且冻结盲区 `bev_conf` 不衰减（原地站立 3 秒仍保持 `1.00` 置信度与 `14.0 cm` 锐利棱边），仅刷新当前可见前方格；
   - **Step 3 空间滚动搬移与防重影融合（$ds \ge 2\text{ mm}$）**：使用 `F.grid_sample(..., mode="nearest", padding_mode="zeros")` 按 `(-Δx, -Δy, -Δyaw)` 反向搬移并统一减去 $\Delta z$（严禁 bilinear 防止将陡崖糊成假半阶；移出 `x < -0.30 m` 脚后跟后方的格子自然清零淘汰）。当前帧有效格若与旧值差 `< 3 cm` 按 `0.7*新 + 0.3*旧` 平滑、差 `≥ 3 cm` 立刻覆写防重影且 `bev_conf = 1.0`；盲区格完整保留历史高度并按移动距离缓慢衰减 `bev_conf *= exp(-ds / 1.5)`（走完 `0.75 m` 仍保留 `~0.61` 高置信度）；
   - **Step 4 后处理生成 6 通道 BEV**：对 `bev_z_mem` 做有效掩码感知的 `3×3` 中值滤波（抹除孤立单点坏点且不腐蚀视野边界）→ 计算局部高差并生成平坦度掩码（`|Δz| ≤ 1.8 cm` 且 `bev_conf > 0.15`）→ `3×3` 形态学腐蚀输出安全踏面核心通道；
   - *可选扩展*：若实机启用 Livox Mid-360，可通过 `external_odom` 参数无缝注入 `Point-LIO + FK` 融合位姿。
3. **6 通道机器人中心局部 BEV 张量 $F_{\text{BEV}} \in \mathbb{R}^{6 \times 50 \times 25}$**（输出端统一按最低支撑脚底归零 `z = 0`）：
   - `Ch 0`：`z_local_max`（`3×3` 有效邻域局部最高高程）
   - `Ch 1`：`z_local_min`（`3×3` 有效邻域局部最低高程）
   - `Ch 2`：`z_median`（`3×3` 中值滤波去噪后的局部高程面）
   - `Ch 3`：`local_dz = z_local_max - z_local_min`（立面陡崖/棱边强特征，平踏面趋近 `0`）
   - `Ch 4`：`bev_conf`（空间滚动置信度 `[0, 1]`，视野内 `1.0`、盲区 `exp(-ds / 1.5)`、越界清 `0`）
   - `Ch 5`：`eroded_safe`（`|Δz| ≤ 1.8 cm` 平坦掩码经 `3×3` 形态学腐蚀后的安全踏面核心）。

### 4.2 网络架构与显式楼梯几何监督头（`2605.09944` 增强版）

在 `rsl_rl` 的视觉编码分支（`depth_encoder` → 替换为 `bev_encoder`）后分出**显式几何头 + 低维残差特征头**：

```text
F_BEV (6 × 50 × 25)
  └─► Lightweight Conv2D + GroupNorm(8) + ELU Backbone (3层下采样) ──► Trunk + LayerNorm (128)
        ├─► [显式楼梯几何监督头 MLP] ──► z_hat = [s_t(3类probs), h_step, d_step, theta_yaw, d_next_riser, sigma_conf]  (8维)
        └─► [局部非结构残差头 + LN]  ──► e_res (48维，兼容斜坡/平台/沟壑等非标准楼梯)
                                              │
        Proprioception (8帧历史) ─────────────┼──► 4-Expert MoE Actor [256, 128, 64] ──► 29-DoF 关节目标
```

- **相较 `2605.09944` 原文及 v1 的关键增强（v2 稳定起飞版）**：
  - 保留原 4 维周期参数 `[s_t ∈ {flat, up, down}, h_step, d_step, theta_yaw]`，并新增 `d_next_riser`（最近立面相位）与 `sigma_conf`（前向走廊置信度）；
  - **用 `GroupNorm(8)` + `LayerNorm` 替代 `BatchNorm2d`**，消除 rollout (`B=2048`)、对称增广 PPO (`B=24576`) 与 ONNX 实机 (`B=1`) 的批统计漂移（实测 `max_diff = 2.03e-6`），并将 `e_res` 扩至 `48` 维（总输出 `56` 维）；
  - **将 `terrain_aux` 辅助监督移至 PPO `super().update()` 之后执行并耦合适应性学习率**（`eff_aux_lr = min(1.5e-4, max(3*ppo_lr, 3e-5))`, `alpha=0.5`, `num_epochs=1`），确保 PPO epoch-0 零额外 KL 尖峰；
  - **从头训练安全课程化 + `min_terrain_level=1` CBF 门控**：初始安全权重对齐 Baseline 温和起步，`tracking_exp_vel_xy > 0.75` 后平滑拉升至完整 SafeStair 强度，单个环境晋级楼梯（`terrain_levels >= 1`）后才激活 6-DoF 摆动腿 CBF 滤波。

### 4.3 特权真值自动标注与三阶段联合训练策略

- **零手工标注特权真值（仿真内自动提取）**：
  - 从仿真地形的 `height_scanner`（高密 `2.0 m × 1.0 m`, `0.02 m`）及 `edges` 虚拟棱线在机器人正前方走廊自动提取：
    - 前方连续台阶棱线的高度差均值 → $h_{\text{step}}$、间距均值 → $d_{\text{step}}$；
    - 棱线方向与机器人航向夹角 → $\theta_{\text{yaw}}$；
    - 前方最近一条抬升/下降棱线的局部 $x$ 坐标 → $d_{\text{next\_riser}}$；
    - 地形状态标签 $s_t \in \{\text{flat}, \text{stairs-up}, \text{stairs-down}\}$。
- **训练损失与三阶段课程（对齐 `2605.09944` Sec III-C）**：
  $$\mathcal{L}_{\text{terrain}} = 0.6\,\mathcal{L}_{\text{CE}}(\hat{s}_t, s_t) + 1.0\,\text{SmoothL1}(\hat{h}, h) + 1.0\,\text{SmoothL1}(\hat{d}, d) + 1.0\,\text{SmoothL1}(\hat{d}_{\text{riser}}, d_{\text{riser}}) + 0.5\,\text{SmoothL1}(\hat{\theta}, \theta)$$
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO}} + \alpha\,\mathcal{L}_{\text{terrain}} \quad (\alpha = 1.0)$$
  1. **Phase 2.1（特权教师预热，`0–5000` 轮）**：Actor 直接输入真值 $z_t$ + 真值特权局部高程，在开启阶段一 **安全踏面 + CBF-RL 双机制** 的环境中快速练出极稳健的跨梯高步态（覆盖 `0.08–0.20 m` 梯高、`0.24–0.36 m` 踏深）；
  2. **Phase 2.2（BEV 编码器监督蒸馏，`5000–7000` 轮）**：冻结或低学习率微调 Actor，开启完整 Gemini 335 噪声/丢点/延迟/外参扰动，单独监督训练 `bev_encoder` 使实测估计误差达到 `MAE(h) < 0.8 cm, MAE(d) < 1.0 cm, MAE(d_riser) < 1.2 cm`；
  3. **Phase 2.3（端到端联合微调，`7000–18000` 轮）**：放开全网络按 $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO}} + \mathcal{L}_{\text{terrain}}$ 联合优化，并逐步撤除仿真特权，导出 `0-bev_encoder.onnx` + `actor.onnx`。

### 4.4 阶段二代码改造清单（全部已实现并通过 MuJoCo FK + MJWarp + ONNX 验证）

1. `robolab/robolab/tasks/manager_based/parkour/mdp/observations/bev_exteroception.py`（已升级为空间滚动局部高程图）：维护 `bev_z_mem` / `bev_conf` / `prev_odom` 3 个轻量缓存，支持 `1.5%` 比例平移漂移 + `±0.2°` 航向噪声、`ds < 2 mm` 静止冻结门控、`nearest` 搬移与出界清零、`3 cm` 防重影融合、`exp(-ds / 1.5)` 距离衰减、有效掩码 `3×3` 中值去噪与 `1.8 cm` 平坦腐蚀；
2. `scripts/deploy_g1_bev_rolling_preprocess.py`（已实现，零 IsaacLab 依赖）：实机/Sim2Sim 独立前处理节点，内置与 `g1_29dof.xml` 误差 `< 4e-16 m` 的双腿 + 腰部精确正运动学、IMU yaw + 最大支撑力脚锚点 Leg Odometry（带防跳变滞回），单步 CPU 耗时 `2.50 ms`，直接输出 `6 × 50 × 25` float32 给 `bev_explicit_encoder.onnx`；
3. `robolab/robolab/tasks/manager_based/parkour/mdp/observations/stair_gt.py`（已实现）：从前向 `1.50 × 0.60 m @ 0.05 m` 特权走廊自动提取 6 维楼梯几何真值 `[state_cls, h_step, d_step, theta_yaw, d_next_riser, sigma_gt]`；
4. `rsl_rl/rsl_rl/models/encoder_model.py` & `rsl_rl/rsl_rl/algorithms/ppo_amp.py`（已升级 v2）：`ExplicitBEVHeadModel`（`GroupNorm(8)` + `LayerNorm`，8 维显式几何 + 48 维残差，共 `56` 维）+ `PPOAMP` 后置 LR 耦合 `terrain_aux_cfg`（PPO epoch-0 零额外 KL 污染）；
5. `robolab/robolab/tasks/manager_based/parkour/g1_parkour_explicit_bev_env_cfg.py`、`parkour_env.py`、`mdp/symmetry/g1.py`、`agents/g1_parkour_agent_cfg.py`、`agents/exporter.py`、`__init__.py`、`scripts/run_g1_explicit_bev_train.sh`（已升级 v2）：安全奖励从零温和起步课程化 + `min_terrain_level=1` 摆动腿 CBF 门控，支持 BEV 左右镜像增强与 `bev_explicit_encoder.onnx` + `parkour.onnx` 导出。

### 4.5 阶段二启动命令（第二张空卡直接从头训练）

```bash
cd /path/to/RoboParty/roboparty_train

trainreg run -- env \
  CUDA_VISIBLE_DEVICES=<GPU_ID> \
  PYTHONUNBUFFERED=1 \
  .venv/bin/python robolab/scripts/rsl_rl/train.py \
  --task=G1_29DoF-Parkour-ExplicitBEV \
  --viz=none --logger=tensorboard \
  --num_envs=2048 --max_iterations=20000 \
  2>&1 | tee -a repro_logs/g1_parkour_explicit_bev_trainreg.log
```

---

## 五、双卡并行排期与统一验收闭环

### 5.1 两张新卡并行策略

- **GPU-A（阶段一续训卡，立即可跑）**：跑 `G1_29DoF-Parkour-SafeStair`，从现有 `model_10000.pt` 续训 `5000–6000` 轮。目标：最快拿到**0 踏空 + 0 踢阶 + 适配当前实机部署管线（无需改实机 C++/Python 推理前端）**的可上机安全策略。
- **GPU-B（阶段二研发卡，并行推进）**：实现并训练 `G1_29DoF-Parkour-ExplicitBEV`，冲击**未见高台阶（`20–22 cm`）与户外不规则长楼梯**泛化上限。

### 5.2 统一量化验收指标（200 Hz MuJoCo 双视角体检 + 实机阶梯测试）

| 评估维度 | 基线 `model_9000` | 阶段一验收线（SafeStair） | 阶段二验收线（ExplicitBEV） |
| :--- | :-: | :-: | :-: |
| `14/16 cm × 30 cm` 8 级楼梯踏空率（足心 `< 6 cm`） | `21.1% / 45.8%` | **`0% / 0%`** | **`0% / 0%`** |
| 脚跟悬空 `> 3 cm` 步数 | `4 / 11` 步 | **`0 / 0` 步** | **`0 / 0` 步** |
| 摆动踢台阶立面（`F_xy > 5 N`） | `7 / 9` 次 | **`0 / 0` 次** | **`0 / 0` 次** |
| 摆动过棱最小净空 | `< 1.0 cm` | **`≥ 3.0 cm`** | **`≥ 3.5 cm`** |
| 域外泛化（未见 `20–22 cm` 高台阶成功率） | — | `≥ 60%` | **`≥ 85%`** |
| 不规则踏深（`26–34 cm` 混合阶）零摔倒 | — | `≥ 85%` | **`≥ 95%`** |
| 实机在线推理耗时（Orin NX / G1 机载） | `< 5 ms` | `< 5 ms`（无在线滤波） | `< 8 ms`（BEV + 显式头 + Actor） |
