# 改进与演进日志（CHANGELOG）

本文档记录 `RoboParty_FootstepOptimization` 从原版 `Roboparty/roboparty_train` 演进到 **Unitree G1 (29-DoF) + Orbbec Gemini 335 适配版**，再演进到 **台阶防踏空与摆动防碰撞优化版（Stage 1 + Stage 2 蓝图）** 的全部工程改动、实测数据与问题修复记录。

---

## Branch 1：`original`（上游原版基线）

- 对应上游仓库 `Roboparty/roboparty_train`（commit `8db5215a`），内置 `robolab`（`c8ad7439`）与 `rsl_rl`（5.5.1 fork）完整源码。
- 默认机器人为 Roboparty `RPO` 与 `RP1`（28-DoF / 24-DoF），头部深度相机默认面向 D435i 参数配置。
- 任务前缀：`RPO-*`、`RP1-*`、`RP1_24DoF-*`。

---

## Branch 2：`g1-gemini335`（Unitree G1 29-DoF + Orbbec Gemini 335 适配版）

### 2026-12-24：Unitree G1 29-DoF 建模、AMP 动作库与 Gemini 335 接入
1. **Unitree G1 29-DoF 资产与电机模型（`robolab/robolab/assets/robots/unitree_g1.py`）**
   - 锁定 `G1_29DOF_JOINT_ORDER`（29-DoF）与 `unitree_sdk2` `rt/lowstate.motor_state[0..28]` 1:1 完全对齐，Sim2Sim / 实机零重排；
   - 按官方转子折算惯量（`ARMATURE_5020/7520_14/7520_22/4010`）、额定力矩/转速、PD 刚度阻尼及 `min_delay=0, max_delay=2` 配置 `RobopartyActuatorCfg`；
   - 接入 Unitree G1 29-DoF MJCF 资产与网格（`robolab/data/robots/unitree/g1/`），并在 `g1_29dof.xml` 修正足底接触盒体几何。
2. **Orbbec Gemini 335 头部 35° 支架深度感知适配（`robolab/robolab/tasks/manager_based/parkour/g1_parkour_env_cfg.py`）**
   - 严格按实机标定文档 [docs/G1_EDU_Gemini335_相机参数.md](docs/G1_EDU_Gemini335_相机参数.md) 接入两套可切换配置：`raw_depth`（推荐：848×480 `FOV 91.72° × 60.51°`，近场盲区 `0.67 m` 最小、无 D2C 黑边）与 `d2c_depth`（`FOV 85.36° × 55.10°`）；
   - 将深度历史缓冲步距从 5 帧扩至 `DEPTH_HISTORY_SKIP_FRAMES = 10`（`0.20 s × 8 帧 = 1.40 s` 记忆窗口），跨越 35° 支架下的 `0.67 m` 近场盲区；同步对齐 `G1ParkourAmpRunnerCfg.depth_history_offsets = (70, 60, 50, 40, 30, 20, 10, 0)`；
   - 深度裁剪范围 `0.15–3.0 m`，匹配 Gemini 335 实机有效量程。
3. **16 条 G1 120 Hz AMP 动作重定向（`robolab/data/motions/g1_amp/`）**
   - 扩展 `robolab/scripts/tools/hhtools/convert_motion.py` 支持 `--robot g1`；
   - 通过 HHTools 重定向并导出 16 条动作（平地行走、侧移、转向、静止及 8 条上下楼梯/跑楼梯 `.pkl`）。
4. **左右对称增强与 MuJoCo Sim2Sim 验证链**
   - 新增 `robolab/robolab/tasks/manager_based/parkour/mdp/symmetry/g1.py`（镜像数据增强 + `mirror_loss_coeff=0.2`）；
   - 新增独立 200 Hz MuJoCo Sim2Sim 脚本 `scripts/sim2sim_g1_parkour_mujoco.py`；
   - 注册任务 `G1_29DoF-Parkour` 与 `G1_29DoF-Parkour-Play`，并在 `cuda:4`（RTX 4090 48G, `num_envs=2048`）启动正式训练。

### 2026-12-25：导出器修复、头部 Gemini 335 实体建模与 200 Hz 上楼梯物理体检
1. **ONNX 导出修复（`robolab/robolab/tasks/manager_based/parkour/agents/exporter.py`）**：确保 `G1_29DoF-Parkour-Play` 正常导出 `0-depth_encoder.onnx` + `actor.onnx` 及其 `.onnx.data`。
2. **Gemini 335 物理外壳与 `+0.20 kg` 惯量补齐（`robolab/data/robots/unitree/g1/mjcf/g1_29dof.xml`）**：
   - 在 `torso_link` 严格按标定外参挂载 `90 × 25 × 25 mm` Gemini 335 机身与 35° 支架（`contype="0" conaffinity="0"` 零自遮挡），并将 `+0.20 kg` 负载合入 `torso_link`（`9.598 → 9.798 kg`，质心同步偏移）。
3. **阶段基线体检发现的核心风险（`model_9000.pt`, 200 Hz MuJoCo 8 级连续楼梯）**：
   - `14 cm × 30 cm`：脚心踏入深度 `< 6 cm`（踏空/踩浅）占 **`21.1%`（4/19 步，最差 `-3.6 cm`）**，脚跟悬空 `> 3 cm` `4` 步（最大 `11.4 cm`），摆动踢台阶立面（`F_xy > 5 N`）**`7` 次（峰值 `222.0 N`）**；
   - `16 cm × 30 cm`：脚心踏入深度 `< 6 cm` 占 **`45.8%`（11/24 步，最差 `-8.2 cm`）**，脚跟悬空 `> 3 cm` `11` 步（最大 `16.8 cm`），有效支撑最低仅 **`2.3%`**，踢立面 **`9` 次（峰值 `94.5 N`）**。
   - **定位出源码 5 大根因**：`volume_points_penetration_feet` 乘瞬时速度导致静态踩棱惩罚归零；`FEET_VOLUME_POINTS_GRID` 缺脚尖上表面；`feet_at_plane` 权重过弱且无膨胀脚印平坦度判据；`feet_stumble` 比例阈值 `4.0` 过松；相机延迟与噪声低于 Gemini 335 实机水平。

---

## Branch 3：`footstep-optimization`（台阶踏空与摆动碰撞优化版）

### 2026-12-25：阶段一（SafeStair）完整实现与 MJWarp 续训冒烟通过 + 阶段二（ExplicitBEV）方案定稿
融合 6 篇文献（**CBF-RL `2510.14959v6`**、**Explicit Stair Geometry `2605.09944`**、**PolygMap `2510.12346v2`**、**Cipriano RAS 2023**、**KAIST IROS 2020 WS**、**Oßwald IROS 2011**）与 Gemini 335 实机误差模型，设计并落地两阶段方案（详见 [docs/G1_Gemini335_安全上楼梯两阶段改造方案.md](docs/G1_Gemini335_安全上楼梯两阶段改造方案.md)）：

1. **防踏空（Stance 安全踏面）**：
   - 修复 `volume_points_penetration` / `volume_points_penetration_feet`：新增 `static_vel_floor=0.35` 与 `subtract_tolerance=True`，静态踩棱不再逃避惩罚；
   - 新增 **`feet_tread_safe_margin`**（`rewards.py`）：基于 Cipriano R1 膨胀脚印（`0.22 × 0.06 m`, `1 cm` 射线）实施中心/脚跟重权平坦度惩罚（`|z_ray - z_sole| > 1.8 cm`）+ 物理脚底平坦支撑覆盖率 `< 85%` 惩罚。
2. **防摆动磕碰（Swing 过棱净空 — CBF-RL 双机制）**：
   - 扩充 `SAFE_FEET_VOLUME_POINTS_GRID` 至 `z ∈ [-0.035, +0.020] m`（6 层，完整覆盖脚尖前上缘与脚背）；
   - 将虚拟棱边圆柱检测包络设为 `r_cyl = 0.08 m`（脚底惩罚有效半径 `3.5 cm`，膝部保持 `2.0 cm`），使 CBF 屏障在距棱 `8 cm` 处即可前瞻感知；
   - 在 `parkour_env.py` 实现**训练期摆动腿 6-DoF 闭式 CBF-QP 安全滤波**（纯 PyTorch 几何雅可比，单步限幅 `0.12 rad`，绝不干扰支撑腿平衡；克隆动作保护 PPO 原始策略缓冲；Play/ONNX 导出自动关闭实现零运行开销）；
   - 新增 **`swing_toe_riser_cbf_reward`**（严格实现 CBF-RL Eq. 22–23 有界平滑奖励）与 **`swing_foot_clearance_stair`**（前方阶梯自适应抬脚高引导），并收紧 `feet_stumble`（`force_ratio=1.5` + 连续水平撞击力项）。
3. **RSS 修正动态安全裕量 & Gemini 335 真实域随机化**：
   - 修正最坏情况线性叠加导致可行空间归零的问题，采用 35° 俯角分解 + 独立误差 RSS 合成 + 本体前向预测残余延迟（$\Delta_{\text{swing},x} \approx 3.5\text{–}4.5\text{ cm}, \Delta_{\text{swing},z} \approx 2.5\text{–}3.5\text{ cm}, \Delta_{\text{land}} \approx 2.5\text{–}3.0\text{ cm}$）；
   - `camera.noise_pipeline` 升级为 `noise_std=0.015` + `PixelFailureNoiseCfg` 丢点 + `delayed_frame_ranges=(1, 3)`（`20–60 ms`）+ 标定支架合理外参抖动（`±1.5 cm`, `roll/yaw ±2°`, `pitch ±3°`）。
4. **独立任务注册与端到端冒烟验证**：
   - 注册 `G1_29DoF-Parkour-SafeStair` / `G1_29DoF-Parkour-SafeStair-Play`（独立日志目录 `g1_29dof_parkour_gemini335_safestair`，100% 兼容 `G1_29DoF-Parkour` checkpoint 无缝 `--checkpoint` 续训）；
   - 实测通过 2 轮 MJWarp GPU 续训冒烟（从 `model_10000.pt` 加载 + `--no-resume_optimizer_state`，`10000 → 10002` 轮，`EXIT_CODE: 0`，零 NaN，CBF-RL 滤波与全部 3 项新奖励正常生效）。
5. **阶段二（ExplicitBEV）全量代码落地与端到端冒烟通过**：
   - 新增 `robolab/robolab/tasks/manager_based/parkour/mdp/observations/bev_exteroception.py`（GPU 向量化 Gemini 335 深度反投影 → IMU 重力对齐 + 最低脚底归零 → `0.8 s` `F.grid_sample` 短时滑动窗口补盲 → `6 × 50 × 25` BEV 含 PolygMap 3×3 形态学腐蚀安全踏面通道）；
   - 新增 `robolab/robolab/tasks/manager_based/parkour/mdp/observations/stair_gt.py`（从前向 `1.50 × 0.60 m @ 0.05 m` 走廊自动提取 6 维特权楼梯真值 `[state_cls, h_step, d_step, theta_yaw, d_next_riser, sigma_gt]`）；
   - 在 `rsl_rl/rsl_rl/models/encoder_model.py` 新增 `ExplicitBEVHeadModel` 与 `ExplicitBEVEncoderMoEModel`（8 维显式几何头 + 16 维残差头，总输出 `24` 维）；
   - 在 `rsl_rl/rsl_rl/algorithms/ppo_amp.py` 新增可选 `terrain_aux_cfg` 监督分支（向后兼容阶段零/一），实现 `2605.09944` Eq. 8–9 联合损失并实时上报 `terrain/loss, cls_acc, mae_h_cm, mae_d_cm, mae_riser_cm, mae_yaw_deg`；
   - 扩展 `symmetry/g1.py`（新增 `compute_symmetric_states_bev` 翻转 BEV y 轴并取反 `theta_yaw`）与 `exporter.py`（支持导出 `bev_explicit_encoder.onnx` + `parkour.onnx`）；
   - 新增 `g1_parkour_explicit_bev_env_cfg.py`（继承阶段一全部安全踏面与 CBF-RL 机制，梯高课程扩至 `0.05–0.22 m`）、注册 `G1_29DoF-Parkour-ExplicitBEV` / `-Play` 与启动脚本 `scripts/run_g1_explicit_bev_train.sh`；
   - **实测验证通过**：MJWarp 2 轮训练冒烟零报错（`terrain/cls_acc: 0.602 → 0.711`，`mae_h_cm: 16.6 → 7.49 cm`，CBF-RL 滤波正常激活），且 `ExplicitBEVHeadModel` 通过 ONNX opset-18 导出测试（`37.3 KB`, 输出 `(1, 24)`）。
