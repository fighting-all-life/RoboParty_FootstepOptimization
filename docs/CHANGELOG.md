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


### 2026-12-26：阶段二 v2 稳定性重构 + 空间滚动局部高程图 + 实机 Leg Odometry 前处理节点
针对阶段二 v1 长训至 `7,100` 轮暴露的运动学步停滞问题（感知头达 `cls_acc=95.6%, mae_h=0.82 cm`，但运动策略卡在 `ep_len=31.4`、`lr=1.5e-5` 触底）以及固定 `0.8 s` 时间窗在原地停顿/慢走时遗忘脚下台阶与重复插值糊棱问题，实施全面重构并完成实机 GPU 核验：

1. **彻底根治阶段二 PPO 自适应学习率坍缩（`encoder_model.py`, `ppo_amp.py`, `g1_parkour_agent_cfg.py`）**：
   - 将 `ExplicitBEVHeadModel` 的 `BatchNorm2d` 替换为 **`GroupNorm(8, out_ch)`** 并在 `trunk` / `residual_head` 加 **`LayerNorm`**，消除 rollout (`B=2048`)、对称增广 PPO (`B=24576`) 与 ONNX 部署 (`B=1`) 间的批统计漂移（`max_diff = 2.03e-6`，opset-18 ONNX 导出 `65 KB`）；残差头扩至 `48` 维（总输出 `56` 维）；
   - 将 `PPOAMP._update_terrain_aux()` 从 `super().update()` 之前移至**之后**执行，并增加自适应学习率耦合（`eff_aux_lr = min(1.5e-4, max(3*ppo_lr, 3e-5))`, `alpha=0.5`, `num_epochs=1`, `max_grad_norm=0.5`），将 PPO epoch-0 伪 KL 尖峰从 `4.15e-3` 降至精确 **`0.000000`**。
2. **从头训练安全课程化与 CBF 地形等级门控（`g1_parkour_explicit_bev_env_cfg.py`, `parkour_env.py`）**：
   - 7 项安全惩罚在 `iter 0` 全部对齐 Baseline 温和起步（`feet_at_plane=-0.08`, `feet_tread_safe_margin=-0.05`, `swing_toe_riser_cbf=0.0`, `volume_points=-1.0`, `feet_stumble=-1.0`），通过 `G1ExplicitBEVCurriculumCfg` 在 `tracking_exp_vel_xy > 0.75` 后平滑拉升至完整 SafeStair 强度；
   - 新增 `Stage2SafeStairCbfCfg(min_terrain_level=1)`，仅当单个环境晋级至楼梯（`terrain_levels >= 1`）时启用摆动腿 6-DoF CBF 滤波。
3. **固定 `0.8 s` 时间窗 → 3 缓存空间滚动局部高程图 + 实机 Leg Odometry 节点（`bev_exteroception.py`, `scripts/deploy_g1_bev_rolling_preprocess.py`）**：
   - 仅维护 `bev_z_mem`、`bev_conf`、`prev_odom` 3 个轻量缓存（`50×25 @ 4 cm`）；仿真训练注入 `1.5%` 比例平移漂移 + `±0.2°` 航向噪声；
   - 增加 `ds < 2 mm` 静止冻结门控（站立 `3.0 s` 盲区 `bev_conf = 1.0000`、`14.00 cm` 陡崖零模糊）；运动时以 `grid_sample(..., mode="nearest", padding_mode="zeros")` 搬移并自动淘汰 `x < -0.30 m` 越界格，盲区按 `exp(-ds / 1.5)` 随距离衰减（走 `0.75 m` 仍保留 `~0.61`），可见格按 `< 3 cm`（`0.7/0.3` 融合）/`≥ 3 cm`（立刻覆写防重影）更新；
   - 后端引入有效掩码 `3×3` 中值去噪 + `|Δz| ≤ 1.8 cm` 平坦掩码 + `3×3` 形态学腐蚀；
   - 新增零 IsaacLab 依赖的实机前处理节点 `scripts/deploy_g1_bev_rolling_preprocess.py`，内置与 `g1_29dof.xml` 误差 `< 4e-16 m` 的双腿/腰部精确 FK 与 IMU yaw + 最大支撑力脚锚点 Leg Odometry，CPU 单步仅 `2.50 ms`。
4. **脚踝中心防后翻红线标注（`g1_parkour_safe_env_cfg.py`, `docs/G1_Gemini335_安全上楼梯两阶段改造方案.md`）**：
   - 明确标准 `28–30 cm` 楼梯（`core_x_bounds=(-0.055, +0.065), min_flat_ratio=0.85`）与户外 `22–24 cm` 窄梯可选预设（`(-0.02, +0.08), 0.78`）的生物力学依据。
5. **实机长训核验**：
   - 阶段一（SafeStair）圆满完成全部 6,000 轮续训（`model_16499.pt`）；
   - 阶段二 v2 已启动正式 20,000 轮训练，前 70 轮 `Loss/learning_rate` 稳居 `2.56e-4`（对齐 Baseline，彻底解决 v1 在 `iter 20` 跌至 `1e-5` 的问题），`feet_stumble` 下降 6.5×，`terrain/cls_acc` 70 轮即达 `87.3%`。
### 2026-12-29 ~ 2026-12-31：SafeStair v2 → v2.2 FINAL 与 ExplicitBEV v3.1 → v3.3 FINAL 全面重构与分分支整理

针对早期 SafeStair v1 与 ExplicitBEV v2 在 200 Hz MuJoCo 双视角评测中暴露的**平地拖步/小碎步、训练期 CBF 拐杖依赖、自遮挡假墙、梯面踏深过高顶立面、平地抬腿偏低与左右晃动**五大核心问题，完成彻底重构并经全套物理单测与真机级仿真验证：

#### 1. Stage 1 · SafeStair v2 → v2.2 FINAL（独立分支 `stage1-safestair`，零额外实机部署节点）
- **纯地形相对安全踏面（零平地误伤）**（`rewards.py`）：将 `feet_tread_safe_margin` 改写为**纯地形斜率限幅平面拟合**（`max_walkable_slope=0.35`, `flat_tolerance=0.025`, `contact_threshold=15.0`），彻底解耦踝关节蹬地俯仰——平地 25° 蹬地抬踵与 12° 光滑斜坡惩罚严格为 **`0.0000`**，仅在台阶棱悬空或深沟时产生强梯度；
- **前方 `+5 cm` 脚尖防顶立面护栏**（`rewards.py`, `g1_parkour_safe_env_cfg.py`）：将足底高度扫描仪向前不对称拓展至 `x ∈ [-7.5, +17.5] cm`（`182` 射线，`feet_at_plane` 通过 `ref_num_rays=95.0` 自动对齐 Baseline 尺度），新增 `toe_riser_guard_x=(0.125, 0.175), toe_riser_penalty_scale=2.5`，将最优落脚位双向锁定在 **`ank = +8~+11 cm` 黄金居中区**（`30 cm` 标准梯居中与 `26 cm` 窄梯居中均严格 `0.0000`，踏深至 `ank=+16.7 cm` 施加 `1.0936` 强推回）；
- **纯奖励版 CBF-RL（消除 Sim2Sim 拐杖落差）**：设 `apply_action_filter=False, min_terrain_level=2`，策略完全内化摆动腿过棱净空；配合 `feet_stumble(force_ratio=3.0, continuous_xy_threshold=35.0)`，v2 完训版（`model_27499.pt`）在 14 cm × 30 cm 八级楼梯实测达 **`8/8` 登顶零摔倒、平均支撑率 `99.6%`（最低 `98.1%`）、`0` 次脚踝悬空、`0.0 cm` 脚后跟悬空、`terrain_levels = 5.18`**；
- **平地舒展步态与防晃动全套升级（v2.2 FINAL）**：
  - 治“腿平地抬不动 + 脚尖下垂”：新增速度加权平地抬脚奖励 `flat_swing_foot_clearance`（`weight=+1.2`, 目标脚底 `11.5 cm` / 踝高 `15.0 cm`，上下楼自动关闭）与 `±10.3°` 免费死区的 `swing_foot_orientation_l2`（`weight=-0.8`）；
  - 治“猫步内扣 + 外八扭胯”：按 G1 实测站姿脚宽 `23.70 cm` / 膝宽 `23.72 cm`，将 `feet_close_y_gauss` / `knee_close_y_gauss` 阈值提至 `0.21 / 0.20 m`（`-1.5`），`leg_yaw_deviation` 强化至 `-0.35`（`scale=2.0`），新增 `ankle_roll_deviation (-0.25)`；
  - 治“左右横摆”：新增直行横向速度阻尼 `base_lin_vel_y_sway_l2 (-1.5)`、骨盆本体姿态锁 `pelvis_base_orientation_l2 (-2.5)`、躯干姿态锁 `-4.0`、骨盆+躯干双角速度阻尼 `-0.30`、腰部横滚/偏航锁 `-1.5` + 俯仰 `-0.3` + 髋外展 `-0.25`；
  - **AMP 步态风格激活**：清洗 `g1_amp` 剔除 3 条大幅摆腰的 `stairs_climbing_jog_*`（保留 13 条，`neutral_walk` ×3、`stairs_climbing_up_start` ×2），软化判别器（`disc_lr=2.5e-5, gp=10.0, style_reward_scale=2.5`），实训前 832 轮 `AMP/style_reward` 即从 `0.0084` 跃升至 **`0.0137`**（创历史新高）。

#### 2. Stage 2 · ExplicitBEV v3.1 → v3.3 FINAL（独立分支 `stage2-explicit-bev`）
- **纯地形光追 + 2 区物理自遮挡掩码 + 复位足底播撒**（`g1_parkour_explicit_bev_env_cfg.py`, `bev_exteroception.py`, `scripts/deploy_g1_bev_rolling_preprocess.py`）：训练端深度相机仅对 `/World/ground` 求交并叠加近身 2 区自遮挡掩码（彻底消除抬膝/摆臂写入 BEV 的假墙），复位瞬间按足底高度播撒 `foot_seed_conf=0.65` 消除 `0.67 m` 盲区初态陷阱；
- **解耦双分支 `ExplicitBEVEncoderMoEModel` + 严格隔离双优化器**（`encoder_model.py`, `ppo_amp.py`）：`8-D` 显式楼梯几何头（`detach_explicit=True`）+ `248-D` PPO 空间分支 = `256-D`（与 Baseline 潜向量 1:1 等宽），`PPOAMP` 主优化器与 `terrain_aux_optimizer` 严格不相交、零梯度冲突；实测 `9000` 轮显式头达 **`cls_acc = 97.52%`, `mae_h = 0.89 cm`, `mae_d = 1.36 cm`, `mae_riser = 4.57 cm`, `mae_yaw = 2.98°`**；
- **v3.3 FINAL 全量继承**：完整继承 Stage 1 v2.2 全部平地抬脚、防脚尖下垂、防内扣外八、直行横向阻尼、前方 `+5 cm` 脚尖防顶立面护栏及清洗 AMP 配置。
### 2026-12-31 ~ 2027-01-01：Stage 1 SafeStair v2.3 满分验收 + v2.4 NaturalWalk 平地自然步态修复 & Stage 2 ExplicitBEV v3.4/v3.5 BiasFold 跨模态热启动突破

#### 1. Stage 1 · SafeStair v2.3 FINAL（`model_29998.pt`）—— 200 Hz MuJoCo 楼梯全项满分
- **双向强化居中踏面（189 射线）**：足底扫描仪前扩至 `x ∈ [-7.5, +18.5] cm`（`27 × 7 = 189` 射线，`feet_at_plane` 自动按 `ref_num_rays=95.0` 等价归一化），前方脚尖护栏 `toe_riser_guard_x = (0.125, 0.185)`、`toe_riser_penalty_scale: 2.5 → 6.0`（深踏惩罚增强 4.5×，居中 `ank = +8..+11.5 cm` 与平地 25° 蹬地仍严格 `0.0000`），后方 `core_x_bounds = (-0.045, 0.070)`、`min_flat_ratio = 0.85`、`coverage_penalty_scale = 2.5`，课程校准为 `init = -0.45 → final = -1.50`、`lin_vel_threshold = (0.55, 0.72)`，`volume_points_penetration_feet.stairs_weight_min: 0.25 → 0.50`；
- **消除宽步企鹅晃动**：将 `feet_close_y_gauss / knee_close_y_gauss` 从 `0.21 m` 回调至 `0.18 m, std=0.08, weight=-1.0`（对齐 G1 髋宽 `23.7 cm`），加倍 `waist_roll_yaw_deviation` 与 `base_lin_vel_y_sway_l2`（`-1.5 → -3.0`）；
- **完训实测（`model_29998.pt`, `terrain_levels = 5.3503`, `Mean reward = 98.95`）**：14 cm × 30 cm 八级楼梯 **`8/8` 一步一阶登顶（`8` 步上 `8` 阶）、平均/最低支撑率双 `100.0%`、脚踝最差落点 `+9.4 cm`、脚跟悬空 `0.0 cm`、立面撞击 `0` 次（`0.0 N`）、摆动最小过棱净空 `7.41 cm`**；平地重心横摆从 `10.53 cm` 减半至 **`5.68 cm`**，步宽从 `27.1 cm` 收正至 **`23.5 cm`**。

#### 2. Stage 1 · SafeStair v2.4 NaturalWalk —— 修复平地高抬腿与零双支撑僵硬步态
针对 `v2.3` 平地双视角目视核查与运动学定量分析暴露的 3 处平地不自然特征（平地抬脚 `16.1 cm` 像爬隐形楼梯、双脚支撑 `DS = 0.0%` 伴 `4.9%` 腾空蹦跳感、踝俯仰锁在 `[-35.6°, -5.9°]` 缺乏真人 `+7°` 蹬地滚转），在不改动任何楼梯安全奖励的前提下精准修正：
- `flat_swing_foot_clearance`：`target_clearance: 0.145 → 0.085 m`，`std: 0.050 → 0.040`，`weight: 1.2 → 0.35`（保留楼梯专用 `swing_foot_clearance_stair = 1.5`）；
- `feet_air_time_positive_biped`：`threshold: 0.40 → 0.32 s`，`weight: 2.0 → 1.0`（恢复人类 `15–25%` 双支撑过渡）；
- `swing_foot_orientation_l2`：`weight: -0.8 → -0.20`（释放自然脚掌滚转蹬离）；
- `AMP style_reward_scale`：`2.5 → 3.2`。

#### 3. Stage 2 · ExplicitBEV v3.4 → v3.5 BiasFold —— 填平起步盲区黑洞 + 跨模态偏置对齐热启动突破
- **v3.4 填平 `0.25–0.67 m` 起步盲区黑洞**（`bev_exteroception.py`, `scripts/deploy_g1_bev_rolling_preprocess.py`）：复位足底地面播撒从 `x ∈ [-0.15, +0.25] m` 扩至 **`x ∈ [-0.20, +0.72] m, |y| ≤ 0.30 m`**（`foot_seed_conf = 0.50`，实时深度扫到立即以 `conf = 1.0` 覆盖），同步继承 Stage 1 v2.3/v2.4 全套安全踏面与自然平地奖励；
- **v3.5 首层线性偏置对齐跨模态热启动（Bias-Folded Manifold Alignment）**（`rsl_rl/rsl_rl/algorithms/ppo_amp.py`）：
  - **根因定位**：直接把 Stage 1 深度 MoE 专家迁移到未训练的 BEV 编码器时，因教师深度 CNN 输出非负 ReLU 流形（`z_flat norm ≈ 11.31`）而初始 BEV 输出零均值流形（`z_bev0 norm ≈ 2.63`），导致首步即发生动作级联爆炸（`2.84 → 6.99 → 11.59 → 34.45`）并在 3 步内自碰撞触发 `base_contact = 1.0`；
  - **零结构改动解法**：在 `PPOAMP.load()` 加载深度权重时自动重建教师深度 CNN 计算平地基准 `z_flat` 与初始平地 `z_bev0`，对 `mlp.gate[0]` 与全部 4 个 `mlp.experts[k][0]` 的视觉权重做温和缩放（显式 8 维 `×0.20`、空间 248 维 `×0.35`）并将精确线性补偿 `W_vis_old @ z_flat - W_vis_new @ z_bev0` 折叠进首层 bias，100% 兼容现有 ONNX 导出与推理；
  - **实测跃升**：200 Hz MuJoCo 闭环中 `PPOAMP.load(model_29998.pt)` 从第 14 步摔倒变为**第 0 轮一步不调即稳健步行 5.0 秒（`act_max ≈ 1.24`）**；真实训练第 87 轮 `Mean ep_len` 从 `2.98` 飙升至 **`463.47`（>150×）**、`Mean reward` 迅速转正至 **`+21.80`**、显式楼梯分类达 **`85.6%`**。
### 2027-01-02：Stage 1 v2.4 真机级 Sim2Sim 全项压力测试 + 半径 2 背景优先补洞管线 & Stage 2 v3.5 完训验收 + v3.6 NaturalBEV 精调版

#### 1. Stage 1 · SafeStair v2.4 NaturalWalk（`model_31997.pt`）—— 19/20 真机级 Sim2Sim 零摔倒过关
- **完训收敛指标**：`terrain_levels = 5.4821`、`Mean reward = 105.65`、`time_out = 84.64%`、`AMP/style = 0.0208`（历史最高风格分）；
- **5 维真机级 Sim2Sim 压力测试（200 Hz MuJoCo）**：
  - **4 种变阶楼梯全部 `8/8` 零摔倒**：`12×30 cm`、`14×30 cm`、`16×28 cm` 与 `15×25 cm` 窄梯平均支撑率达 **`95.7%–100.0%`**；
  - **实机 Gemini 335 传感器劣化全部 `8/8` 零摔倒**：叠加测距高斯噪点 + 坏点 + `40 ms` 延迟 + `±2°` 支架俯仰偏差，平均支撑率仍保持 **`98.4%–100.0%`**；
  - **全速度域 + 急停 + 抗外推**：原地站立 / 慢走 / 快走 / 侧移+转向 / 急停（制动距 `0.17 m`）与楼梯中途 `80 N × 0.15 s` 推搡均零摔倒（`100%` 支撑 / `0` 磕碰）；`unitree_sdk2` 29 关节顺序逐项对齐；CPU ONNX 单帧推理 `0.35 ms`（4T）/ `0.77 ms`（1T）；
- **实机上机前 3 项补测与实机预处理升级**：
  - **连续 8 级下楼梯（`14×30 cm`）**：`8/8` 零摔倒、`100%` 支撑（仅 `ankle_pitch` 瞬时峰值 `116.8%`、`0.43%` 帧触及力矩上限）；
  - **`1.0 m` 无墙 / 带墙窄走廊梯**：均 `8/8` 零摔倒、`0` 次擦墙、**峰值电机力矩仅 `86.8%`（`0.0%` 饱和）**；
  - **新增半径 2 背景优先补洞 5 步真机前处理（`scripts/deploy_g1_depth_preprocess.py`）**：针对 Gemini 335 在台阶立面处必然出现的 `depth == 0` 立体阴影空洞，采用 `5×5` 邻域最远有效深度（`fill_holes_bg_priority`）+ `3×3` 中值滤波，实测将立面空洞引起的横向漂移**压降 `5.6×`（`28.5 cm → 5.1 cm`）**，纯 NumPy 单帧仅 `~0.3–1.6 ms`；同步为 Stage 2 `scripts/deploy_g1_bev_rolling_preprocess.py` 补齐 `hole_fill_radius = 2`。

#### 2. Stage 2 · ExplicitBEV v3.5 BiasFold（`model_7999.pt`）完训验收 & v3.6 NaturalBEV 精调发布
- **v3.5 BiasFold 完训指标（`8000/8000` iter）**：`terrain_levels = 6.0161`（峰值 `6.21`，全系列最高）、`tracking_exp_vel_xy = 0.8031`（历史最高）、`time_out = 85.66%`、`AMP/style = 0.0195`；显式楼梯头达 **`cls_acc = 98.33%`、`hMAE = 1.06 cm`、`dMAE = 1.29 cm`**；
- **200 Hz MuJoCo 实测亮点**：`14×30 cm` 八级楼梯 **`8/8` 登顶且在后方 `1.12 m` 悬崖边自主识别 `DOWN (26.8–37.8 cm)` 急停保命（`fell = False`）**，`0/9` 浅踏、`worst_ankle = +10.1 cm`、脚跟悬空 `0.0 cm`、平均支撑率 **`97.6%`**（最低 `78.1%`），平地上身横滚抖动仅 `2.92°`（最大 `4.4°`）、真人 `+10.1°` 蹬地滚转、峰值力矩仅 `65.2%`；
- **v3.6 NaturalBEV 精调优化**（仅作用于 Stage 2，不改动 Stage 0/1；供基于 `model_7999.pt` 续训 `3000` iter 收尾）：
  - **平地步态彻底自然化**：`flat_swing_foot_clearance` 收紧至 `target = 0.075 m, std = 0.035, weight = 0.25`，`feet_air_time_positive_biped` 调整为 `threshold = 0.30 s, weight = 0.8`，`AMP style_reward_scale` 提至 `3.5`，彻底消除因 `v3.5` 启动早于 `v2.4` 残留的 `15.3 cm` 平地高抬腿与零双支撑；
  - **29-DoF 稳腰保相机外参**：`waist_roll_yaw_deviation: -3.0 → -6.0`、`waist_pitch_deviation: -0.3 → -3.0`，在不硬锁 6 自由度、不破坏 29-DoF 抗反扭矩平衡的前提下稳住头部 `35°` Gemini 335 外参；
  - **续训即刻满强度楼梯护栏**：上调 Stage 2 续训初始安全权重（`feet_tread_safe_margin: -0.15 → -0.80`、`swing_toe_riser_cbf: 0.05 → 0.45`、`volume_points_penetration: -1.0 → -8.0`、`lin_vel_threshold = (0.55, 0.72)`），把最后 3 次轻微立面擦碰清零、支撑率由 `97.6%` 推向 `100%`。
