# RoboParty G1 Gemini 335 复现实时日志

- 工作区：`/path/to/RoboParty`
- 当前基线：用户最新的 `roboparty_train_G1_Parkour_路线B执行方案.md`，Orbbec Gemini 335、35° 支架版
- 默认相机模式：`raw_depth`。训练、Sim2Sim、实机必须保持同一模式
- 记录约定：每次执行后追加时间、命令、结果、差异和下一步

## 已完成

1. 服务器硬件检查通过，Ubuntu 22.04.5、x86_64、8×RTX 4090、驱动 580.159.03、约 902 GB 可用磁盘。
2. 工作区布局已建立，主仓库源码对应 `roboparty_train` main `8db5215`，子模块源码对应 `robolab` `c8ad743` 和 `rsl_rl` `9fb0cc6`。因 GitHub Git pack TLS 不稳定，使用官方 codeload 归档恢复，目录内容已核验。
3. IsaacLab v3.0.0 已放置为工作区同级目录。
4. `roboparty_train/.venv` 已按 `uv sync --locked` 完成，含 PyTorch 2.11.0+cu128、IsaacLab 3.0、Newton/MJWarp、robolab、rsl_rl。已补装 onnxruntime。
5. `human-humanoid-tools/.venv` 已完成依赖安装。
6. G1 29-DoF 官方 MJCF 和 meshes 已放入 robolab，足底实体盒改造已完成。
7. Step 2.3 MuJoCo 结构校验通过：`nq=36, nv=35, nu=29, nbody=31`，左脚底约 0.0011 m。实测总质量 35.112 kg，比方案预期 35.012 kg 高 0.100 kg，保留方案脚本生成的资产并记录差异。
8. 旧版 G1 Parkour Step 3 代码已接入并通过语法编译，等待按 Gemini 335 新方案更新。
9. `isaaclab list_envs --keyword RP` 已通过，列出 21 个原有 RP 任务。

## 当前更新

- 2026-12-24：用户更新方案。需要把 Gemini 335 `raw_depth|d2c_depth` 模式、精确外参、`depth_range=(0.15,3.0)`、`DEPTH_HISTORY_SKIP_FRAMES=10`、`DEPTH_RING_CAPACITY=72`、agent offsets `(70,60,50,40,30,20,10,0)`、质量/COM 随机化和新版 MuJoCo Sim2Sim 脚本写入远端。
- 当前远端配置核对显示仍为旧 D435i 版，更新未完成。

## 2026-12-24 方案更新核对

- 用户已将路线 B 更新为 Orbbec Gemini 335 35° 支架版。
- 文档要求训练、Sim2Sim、实机统一  或  模式，默认 。
- 当前配置核对发现仍是旧 D435i 版本，已安排更新。
- HHTools 内置机器人安装命令仍在运行。
- 修正说明：相机模式为 raw_depth 或 d2c_depth，默认 raw_depth。

## 2026-12-24 Gemini 335 代码更新完成

- 已更新 g1_parkour_env_cfg.py：GEMINI335_MODE=raw_depth、raw_depth/d2c_depth 外参与 FOV、depth_range 0.15-3.0 m、skip=10、ring=72、torso_link 质量和 COM 随机化。
- 已更新 g1_parkour_agent_cfg.py：depth_history_offsets=70,60,50,40,30,20,10,0，实验名 g1_29dof_parkour_gemini335。
- 已更新 scripts/sim2sim_g1_parkour_mujoco.py：双模式相机参数、72 帧环形缓冲和 camera_mode 参数。
- 相关文件已 python3 -m py_compile 通过。
- list_envs 之前的 D 状态进程已终止，/home 为本地 ext4，约 862 GB 可用。

## 2026-12-24 任务注册与 HHTools 校验

- isaaclab list_envs --keyword G1 通过：G1_29DoF-Parkour 与 G1_29DoF-Parkour-Play 已注册。
- HHTools robot list 通过：g1_29dof（29 DOF）和 rp1 预设已就绪。
- install_builtin_robots 在继续安装其他内置机器人时被终止，但 G1 与 RP1 已安装且满足路线 B。

## 2026-12-24 RP1-Flat 冒烟结果

- 命令已启动并绑定 GPU 4，但 Python 进程在 folio_wait_bit_common 内核 I/O 等待，约 3 分 36 秒无输出。
- 仅终止本次启动的训练/timeout/tee 进程，未触碰其他任务。
- 本次冒烟记为 ⚠️ 服务器磁盘 I/O 阻塞，代码和环境未出现 Python 报错。

## 2026-12-24 Step 4 AMP 动作完成

- RP1 AMP 目录找到 16 个源 P​​KL，已导出为 16 个 CSV。
- HHTools rp1 到 g1_29dof 重定向最终结果：16 ok，0 failed，耗时 486.6 秒。
- 因当前 HHTools API 与仓库脚本不一致，batch_r2r_retarget.py 做了兼容修复：用 scene_scale_ratio 替换 source_model/calibrated_joint_q 导出参数。
- convert_motion.py 使用当前接口 input_file/output_file 转换成功。16 个 PKL 均为 29 关节、120 Hz、无 NaN/Inf。

## 2026-12-24 18:XX Step 5 Gemini 335 Parkour smoke test
- Result: PASS, G1_29DoF-Parkour, raw_depth, 64 envs, 30 iterations, 137.2 s.
- Verified: 8-frame depth CNN input, 29-DoF actor, AMP data/discriminator, terrain generation, Newton simulation and optimizer all initialized and trained.
- Final smoke metrics: mean reward -10.61, mean episode length 27.58, AMP task reward -0.3645, AMP style reward 0.0038.
- Note: values are smoke-test diagnostics and are not a quality claim for the final policy.

## 2026-12-24 18:XX Step 6 formal training started
- Command: CUDA_VISIBLE_DEVICES=4, task G1_29DoF-Parkour, num_envs 2048, max_iterations 30000, viz none.
- GPU selection: physical GPU 4, 32,410 MiB free at launch check.
- Output: repro_logs/g1_parkour_gemini335_formal.log.

## 2026-12-24T10:18:40Z live status
- Step 5 smoke: PASS, 30/30 iterations.
- Step 6 formal: RUNNING, wrapper PID 816314, Python PID 816316, physical GPU 4, 2048 envs, 30000 iterations.
- Current log shows environment creation in progress with task G1_29DoF-Parkour and no Python exception.
- Pending: monitor first formal iterations, then checkpoint, play/export, Sim2Sim, and real-device deployment gate.

## 2026-12-24T10:21:04Z formal training monitor
- Python PID 816316 remains running.
- First formal iterations completed: 0, 1, 2 of 30000.
- Latest reported iteration time: 23.73 s; current estimated completion is about 10 days 5 hours under current shared GPU load.
- GPU 4: 37,943 MiB used, 10,566 MiB free, 99 percent utilization at check.
- No Traceback, CUDA out of memory, or process termination detected.

## 2026-12-24T10:23:21Z formal training monitor
- Python PID 816316 is active.
- Latest observed progress: iteration 13 of 30000.
- Latest iteration time: 19.38 s; current ETA about 5 days 16 hours.
- GPU 4: 38,055 MiB used, 10,454 MiB free, 58 percent utilization at check.
- No Traceback, CUDA out of memory, or Killed marker in the log.
2026-12-24T10:24:54Z monitor | PID 816316 active | Learning iteration 19/30000 |                          Iteration time: 22.32s | GPU4 36562 MiB, 11947 MiB, 99 %
2026-12-24T10:29:03Z post-pipeline | formal process ended without Training time marker; export not started.
2026-12-24T10:30:53Z post-pipeline | formal process ended without Training time marker; export not started.
2026-12-24T10:34:55Z monitor | PID 816316 ended | status STOPPED_OR_FAILED

## 2026-12-24T10:34:57Z formal attempt 1 ended unexpectedly
- Last complete log entry: learning iteration 22/30000, 24.33 s iteration time, elapsed 7:01.
- No Python traceback, CUDA out-of-memory, system OOM or Killed marker was found.
- Only formal attempt checkpoint found: logs/rsl_rl/g1_29dof_parkour_gemini335/2026-12-24_18-16-11/model_0.pt.
- The nohup SSH wrapper was not persistent enough for this server session lifecycle. The retry will run in a detached tmux session.
2026-12-24T10:36:09Z monitor | PID 868090 active | iteration unavailable | iteration time unavailable | GPU4 10365 MiB, 38144 MiB, 66 %

## 2026-12-24T10:36:54Z formal training attempt 2 started
- Persistent tmux session: rp-g1-parkour-formal.
- Python PID 868090, retry log: roboparty_train/repro_logs/g1_parkour_gemini335_formal_retry.log.
- Configuration unchanged from the approved Gemini 335 raw_depth route: G1_29DoF-Parkour, 2048 envs, 30000 iterations, GPU 4.
- Attempt 1 was preserved and marked failed after iteration 22. Attempt 2 is the active run.
2026-12-24T10:46:09Z post-pipeline | formal process ended without Training time marker; export not started.
2026-12-24T10:46:10Z monitor | PID 868090 ended | status STOPPED_OR_FAILED

## 2026-12-24T10:51:39Z trainreg authentication blocker
- Server policy terminated two unregistered formal attempts with SIGTERM, including attempt 2 exit code 143 after iteration 24.
- trainreg is required for persistent training, but it is waiting for Personal training key (hidden).
- SSH login password is not assumed to be the trainreg key. Formal training is paused until the key or an approved alternative is supplied.
2026-12-24T11:00:38Z monitor | PID 926760 active | iteration unavailable | iteration time unavailable | GPU4 10365 MiB, 38144 MiB, 48 %

## 2026-12-24T11:01:07Z formal training attempt 3 registered
- trainreg account accepted and job registered as auth-7978d45b4e8eb9b4e39b3f09e2078c3b.
- User-provided Personal training key was used only interactively and was not stored.
- Python PID 926760 is active in tmux session rp-g1-parkour-formal-reg.
- Log: roboparty_train/repro_logs/g1_parkour_gemini335_formal_trainreg.log.
2026-12-24T11:10:38Z monitor | PID 926760 active | Learning iteration 26/30000 |                          Iteration time: 24.66s | GPU4 19097 MiB, 29412 MiB, 44 %

## 2026-12-24T11:11:18Z trainreg formal monitor
- Registered Python PID 926760 and trainreg PID 911873 remain active in tmux rp-g1-parkour-formal-reg.
- Progress reached iteration 27/30000, beyond both prior unregistered SIGTERM points at iterations 22 and 24.
- Latest iteration time 21.91 s, current ETA about 6 days 17 hours.
- GPU 4 check: 19,095 MiB used, 29,414 MiB free, 71 percent utilization.
- No Traceback, CUDA OOM, Killed marker, or trainreg exit code found.

## 2026-12-24T11:16:26Z trainreg formal monitor
- Python PID 926760 and trainreg PID 911873 remain active.
- Progress reached iteration 44/30000, no failure markers.
- Latest iteration time 13.85 s, current ETA about 6 days 14 hours.
- tmux windows for run, monitor, and post-export are all present.
2026-12-24T11:20:38Z monitor | PID 926760 active | Learning iteration 65/30000 |                          Iteration time: 12.14s | GPU4 19099 MiB, 29410 MiB, 96 %
2026-12-24T11:30:38Z monitor | PID 926760 active | Learning iteration 127/30000 |                          Iteration time: 9.03s | GPU4 19097 MiB, 29412 MiB, 65 %
2026-12-24T11:40:38Z monitor | PID 926760 active | Learning iteration 178/30000 |                          Iteration time: 9.89s | GPU4 34037 MiB, 14472 MiB, 96 %
2026-12-24T11:50:38Z monitor | PID 926760 active | Learning iteration 239/30000 |                          Iteration time: 9.45s | GPU4 35262 MiB, 13247 MiB, 100 %

## 2026-12-24T11:57:08Z G1 Gemini335 model render
- Generated full-body and camera close-up PNGs from the official G1 29DoF MJCF with MuJoCo EGL headless rendering.
- Visual camera uses the current raw_depth calibrated torso_link pose (0.100088, 0.014053, 0.403949), 35 degree bracket, 848x480 and FOV 91.72 x 60.51 degrees.
- Gemini335 housing and bracket are visualization geometry because no manufacturer CAD mesh is present in the repository. Training code was not changed by this render.
- Local outputs: g1_gemini335_model_render.png and g1_gemini335_camera_closeup.png.
2026-12-24T11:57:08Z render archive correction | PNGs stored in roboparty_train/repro_logs/g1_gemini335_model_render.png and g1_gemini335_camera_closeup.png.

2026-12-24T12:00:38Z monitor | PID 926760 active | Learning iteration 302/30000 |                          Iteration time: 8.97s | GPU4 37839 MiB, 10670 MiB, 100 %

## 2026-12-24T12:04:14Z training status query
- trainreg PID 911873 and Python PID 926760 remain active.
- Progress: iteration 320/30000, elapsed 1:01:21, latest iteration time 9.29 s, ETA about 3 days 22 hours.
- Latest diagnostics: mean reward 0.42, mean episode length 6.89, action std 0.56, AMP task reward 0.0584, AMP style reward 0.0035.
- GPU 4: 34,037 MiB used, 14,472 MiB free, 98 percent utilization.
- No exception, OOM, termination, or exported ONNX files yet. Automatic monitor and post-export watcher remain active.
2026-12-24T12:10:39Z monitor | PID 926760 active | Learning iteration 366/30000 |                          Iteration time: 9.03s | GPU4 34037 MiB, 14472 MiB, 100 %
2026-12-24T12:20:39Z monitor | PID 926760 active | Learning iteration 430/30000 |                          Iteration time: 9.19s | GPU4 34037 MiB, 14472 MiB, 99 %
2026-12-24T12:30:39Z monitor | PID 926760 active | Learning iteration 494/30000 |                          Iteration time: 9.24s | GPU4 34037 MiB, 14472 MiB, 98 %
2026-12-24T12:40:39Z monitor | PID 926760 active | Learning iteration 557/30000 |                          Iteration time: 9.08s | GPU4 34037 MiB, 14472 MiB, 100 %
2026-12-24T12:50:39Z monitor | PID 926760 active | Learning iteration 621/30000 |                          Iteration time: 9.47s | GPU4 35335 MiB, 13174 MiB, 100 %
2026-12-24T12:51:31Z | status query | RUNNING | trainreg/Python active, iteration 623/30000, ETA about 3d13h, no error marker.
2026-12-24T13:00:39Z monitor | PID 926760 active | Learning iteration 685/30000 |                          Iteration time: 9.48s | GPU4 35399 MiB, 13110 MiB, 99 %
2026-12-24T13:10:40Z monitor | PID 926760 active | Learning iteration 749/30000 |                          Iteration time: 9.05s | GPU4 37581 MiB, 10928 MiB, 97 %
2026-12-24T13:20:40Z monitor | PID 926760 active | Learning iteration 813/30000 |                          Iteration time: 9.36s | GPU4 21441 MiB, 27068 MiB, 45 %
2026-12-24T13:30:40Z monitor | PID 926760 active | Learning iteration 877/30000 |                          Iteration time: 9.42s | GPU4 37779 MiB, 10730 MiB, 97 %
2026-12-24T13:40:40Z monitor | PID 926760 active | Learning iteration 940/30000 |                          Iteration time: 9.39s | GPU4 37779 MiB, 10730 MiB, 100 %
2026-12-24T13:50:40Z monitor | PID 926760 active | Learning iteration 1003/30000 |                          Iteration time: 9.36s | GPU4 37837 MiB, 10672 MiB, 97 %
2026-12-24T14:00:41Z monitor | PID 926760 active | Learning iteration 1066/30000 |                          Iteration time: 9.52s | GPU4 36760 MiB, 11749 MiB, 94 %
2026-12-24T14:10:41Z monitor | PID 926760 active | Learning iteration 1127/30000 |                          Iteration time: 10.08s | GPU4 36942 MiB, 11567 MiB, 100 %
2026-12-24T14:20:41Z monitor | PID 926760 active | Learning iteration 1187/30000 |                          Iteration time: 9.67s | GPU4 36480 MiB, 12029 MiB, 89 %
2026-12-24T14:30:41Z monitor | PID 926760 active | Learning iteration 1249/30000 |                          Iteration time: 9.72s | GPU4 36874 MiB, 11635 MiB, 99 %
2026-12-24T14:40:42Z monitor | PID 926760 active | Learning iteration 1312/30000 |                          Iteration time: 9.53s | GPU4 35184 MiB, 13325 MiB, 100 %
2026-12-24T14:50:42Z monitor | PID 926760 active | Learning iteration 1375/30000 |                          Iteration time: 9.25s | GPU4 34041 MiB, 14468 MiB, 92 %
2026-12-24T15:00:42Z monitor | PID 926760 active | Learning iteration 1438/30000 |                          Iteration time: 9.17s | GPU4 34041 MiB, 14468 MiB, 99 %
2026-12-24T15:10:42Z monitor | PID 926760 active | Learning iteration 1501/30000 |                          Iteration time: 9.47s | GPU4 34041 MiB, 14468 MiB, 99 %
2026-12-24T15:20:42Z monitor | PID 926760 active | Learning iteration 1564/30000 |                          Iteration time: 9.57s | GPU4 34037 MiB, 14472 MiB, 99 %
2026-12-24T15:30:42Z monitor | PID 926760 active | Learning iteration 1627/30000 |                          Iteration time: 9.67s | GPU4 35335 MiB, 13174 MiB, 97 %
2026-12-24T15:40:43Z monitor | PID 926760 active | Learning iteration 1689/30000 |                          Iteration time: 9.32s | GPU4 21601 MiB, 26908 MiB, 84 %
2026-12-24T15:50:43Z monitor | PID 926760 active | Learning iteration 1748/30000 |                          Iteration time: 9.35s | GPU4 37635 MiB, 10874 MiB, 100 %
2026-12-24T16:00:43Z monitor | PID 926760 active | Learning iteration 1808/30000 |                          Iteration time: 9.48s | GPU4 34039 MiB, 14470 MiB, 100 %
2026-12-24T16:10:43Z monitor | PID 926760 active | Learning iteration 1869/30000 |                          Iteration time: 9.78s | GPU4 35337 MiB, 13172 MiB, 93 %
2026-12-24T16:20:43Z monitor | PID 926760 active | Learning iteration 1930/30000 |                          Iteration time: 9.44s | GPU4 35337 MiB, 13172 MiB, 99 %
2026-12-24T16:30:44Z monitor | PID 926760 active | Learning iteration 1991/30000 |                          Iteration time: 9.22s | GPU4 36285 MiB, 12224 MiB, 99 %
2026-12-24T16:40:44Z monitor | PID 926760 active | Learning iteration 2052/30000 |                          Iteration time: 9.75s | GPU4 37781 MiB, 10728 MiB, 100 %
2026-12-24T16:52:28Z monitor | PID 926760 active | Learning iteration 2093/30000 |                          Iteration time: 9.45s | GPU4 36483 MiB, 12026 MiB, 0 %
2026-12-24T17:05:16Z monitor | PID 926760 active | Learning iteration 2126/30000 |                          Iteration time: 9.56s | GPU4 36591 MiB, 11918 MiB, 98 %
2026-12-24T17:15:16Z monitor | PID 926760 active | Learning iteration 2188/30000 |                          Iteration time: 9.41s | GPU4 36591 MiB, 11918 MiB, 100 %
2026-12-24T17:25:16Z monitor | PID 926760 active | Learning iteration 2251/30000 |                          Iteration time: 11.86s | GPU4 35960 MiB, 12549 MiB, 95 %
2026-12-24T17:35:16Z monitor | PID 926760 active | Learning iteration 2312/30000 |                          Iteration time: 9.13s | GPU4 35360 MiB, 13149 MiB, 98 %
2026-12-24T17:45:16Z monitor | PID 926760 active | Learning iteration 2375/30000 |                          Iteration time: 9.76s | GPU4 36543 MiB, 11966 MiB, 99 %
2026-12-24T17:55:16Z monitor | PID 926760 active | Learning iteration 2438/30000 |                          Iteration time: 9.27s | GPU4 34041 MiB, 14468 MiB, 99 %
2026-12-24T18:05:17Z monitor | PID 926760 active | Learning iteration 2500/30000 |                          Iteration time: 9.35s | GPU4 35339 MiB, 13170 MiB, 99 %
2026-12-24T18:15:17Z monitor | PID 926760 active | Learning iteration 2563/30000 |                          Iteration time: 9.59s | GPU4 35339 MiB, 13170 MiB, 97 %
2026-12-24T18:25:17Z monitor | PID 926760 active | Learning iteration 2626/30000 |                          Iteration time: 9.36s | GPU4 34041 MiB, 14468 MiB, 99 %
2026-12-24T18:35:17Z monitor | PID 926760 active | Learning iteration 2689/30000 |                          Iteration time: 9.55s | GPU4 35339 MiB, 13170 MiB, 99 %
2026-12-24T18:45:17Z monitor | PID 926760 active | Learning iteration 2751/30000 |                          Iteration time: 9.27s | GPU4 35341 MiB, 13168 MiB, 100 %
2026-12-24T18:55:17Z monitor | PID 926760 active | Learning iteration 2815/30000 |                          Iteration time: 9.58s | GPU4 37816 MiB, 10693 MiB, 95 %
2026-12-24T19:05:18Z monitor | PID 926760 active | Learning iteration 2878/30000 |                          Iteration time: 9.69s | GPU4 36545 MiB, 11964 MiB, 98 %
2026-12-24T19:15:18Z monitor | PID 926760 active | Learning iteration 2941/30000 |                          Iteration time: 9.26s | GPU4 36197 MiB, 12312 MiB, 99 %
2026-12-24T19:25:18Z monitor | PID 926760 active | Learning iteration 3005/30000 |                          Iteration time: 9.38s | GPU4 36289 MiB, 12220 MiB, 100 %
2026-12-24T19:35:18Z monitor | PID 926760 active | Learning iteration 3068/30000 |                          Iteration time: 9.56s | GPU4 37587 MiB, 10922 MiB, 99 %
2026-12-24T19:45:19Z monitor | PID 926760 active | Learning iteration 3132/30000 |                          Iteration time: 9.48s | GPU4 37587 MiB, 10922 MiB, 98 %
2026-12-24T19:55:19Z monitor | PID 926760 active | Learning iteration 3195/30000 |                          Iteration time: 9.55s | GPU4 37587 MiB, 10922 MiB, 99 %
2026-12-24T20:05:19Z monitor | PID 926760 active | Learning iteration 3259/30000 |                          Iteration time: 9.21s | GPU4 35341 MiB, 13168 MiB, 100 %
2026-12-24T20:15:19Z monitor | PID 926760 active | Learning iteration 3323/30000 |                          Iteration time: 9.56s | GPU4 37843 MiB, 10666 MiB, 98 %
2026-12-24T20:25:20Z monitor | PID 926760 active | Learning iteration 3387/30000 |                          Iteration time: 9.13s | GPU4 37816 MiB, 10693 MiB, 98 %
2026-12-24T20:35:20Z monitor | PID 926760 active | Learning iteration 3450/30000 |                          Iteration time: 9.54s | GPU4 35341 MiB, 13168 MiB, 100 %
2026-12-24T20:45:20Z monitor | PID 926760 active | Learning iteration 3514/30000 |                          Iteration time: 9.47s | GPU4 39321 MiB, 9188 MiB, 95 %
2026-12-24T20:55:20Z monitor | PID 926760 active | Learning iteration 3577/30000 |                          Iteration time: 14.96s | GPU4 39383 MiB, 9126 MiB, 55 %
2026-12-24T21:05:20Z monitor | PID 926760 active | Learning iteration 3639/30000 |                          Iteration time: 9.08s | GPU4 39321 MiB, 9188 MiB, 99 %
2026-12-24T21:15:21Z monitor | PID 926760 active | Learning iteration 3703/30000 |                          Iteration time: 9.50s | GPU4 38023 MiB, 10486 MiB, 99 %
2026-12-24T21:25:21Z monitor | PID 926760 active | Learning iteration 3767/30000 |                          Iteration time: 9.30s | GPU4 38023 MiB, 10486 MiB, 97 %
2026-12-24T21:35:21Z monitor | PID 926760 active | Learning iteration 3831/30000 |                          Iteration time: 9.48s | GPU4 38023 MiB, 10486 MiB, 92 %
2026-12-24T21:45:21Z monitor | PID 926760 active | Learning iteration 3894/30000 |                          Iteration time: 9.49s | GPU4 38023 MiB, 10486 MiB, 100 %
2026-12-24T21:55:21Z monitor | PID 926760 active | Learning iteration 3958/30000 |                          Iteration time: 9.52s | GPU4 38017 MiB, 10492 MiB, 100 %
2026-12-24T22:05:22Z monitor | PID 926760 active | Learning iteration 4022/30000 |                          Iteration time: 9.19s | GPU4 38017 MiB, 10492 MiB, 98 %
2026-12-24T22:15:22Z monitor | PID 926760 active | Learning iteration 4085/30000 |                          Iteration time: 9.19s | GPU4 38017 MiB, 10492 MiB, 100 %
2026-12-24T22:25:22Z monitor | PID 926760 active | Learning iteration 4149/30000 |                          Iteration time: 9.43s | GPU4 38023 MiB, 10486 MiB, 99 %
2026-12-24T22:35:22Z monitor | PID 926760 active | Learning iteration 4213/30000 |                          Iteration time: 9.07s | GPU4 38023 MiB, 10486 MiB, 100 %
2026-12-24T22:45:23Z monitor | PID 926760 active | Learning iteration 4289/30000 |                          Iteration time: 6.71s | GPU4 28160 MiB, 20349 MiB, 59 %
2026-12-24T22:55:23Z monitor | PID 926760 active | Learning iteration 4376/30000 |                          Iteration time: 6.88s | GPU4 28154 MiB, 20355 MiB, 98 %
2026-12-24T23:05:23Z monitor | PID 926760 active | Learning iteration 4464/30000 |                          Iteration time: 6.78s | GPU4 28154 MiB, 20355 MiB, 95 %
2026-12-24T23:15:23Z monitor | PID 926760 active | Learning iteration 4553/30000 |                          Iteration time: 6.74s | GPU4 28154 MiB, 20355 MiB, 61 %
2026-12-24T23:25:23Z monitor | PID 926760 active | Learning iteration 4641/30000 |                          Iteration time: 6.72s | GPU4 24179 MiB, 24330 MiB, 56 %
2026-12-24T23:35:24Z monitor | PID 926760 active | Learning iteration 4728/30000 |                          Iteration time: 6.80s | GPU4 26366 MiB, 22143 MiB, 78 %
2026-12-24T23:45:24Z monitor | PID 926760 active | Learning iteration 4816/30000 |                          Iteration time: 6.77s | GPU4 26458 MiB, 22051 MiB, 96 %
2026-12-24T23:55:24Z monitor | PID 926760 active | Learning iteration 4904/30000 |                          Iteration time: 6.73s | GPU4 26458 MiB, 22051 MiB, 97 %
2026-12-25T00:05:24Z monitor | PID 926760 active | Learning iteration 4992/30000 |                          Iteration time: 6.78s | GPU4 26458 MiB, 22051 MiB, 96 %
2026-12-25T00:15:24Z monitor | PID 926760 active | Learning iteration 5080/30000 |                          Iteration time: 6.84s | GPU4 26458 MiB, 22051 MiB, 97 %
2026-12-25T00:25:25Z monitor | PID 926760 active | Learning iteration 5168/30000 |                          Iteration time: 6.80s | GPU4 26425 MiB, 22084 MiB, 97 %
2026-12-25T00:35:25Z monitor | PID 926760 active | Learning iteration 5256/30000 |                          Iteration time: 6.78s | GPU4 26425 MiB, 22084 MiB, 97 %
2026-12-25T00:45:25Z monitor | PID 926760 active | Learning iteration 5344/30000 |                          Iteration time: 6.76s | GPU4 26425 MiB, 22084 MiB, 97 %
2026-12-25T00:55:25Z monitor | PID 926760 active | Learning iteration 5433/30000 |                          Iteration time: 6.73s | GPU4 26425 MiB, 22084 MiB, 60 %
2026-12-25T01:05:25Z monitor | PID 926760 active | Learning iteration 5520/30000 |                          Iteration time: 6.89s | GPU4 26425 MiB, 22084 MiB, 92 %
2026-12-25T01:15:26Z monitor | PID 926760 active | Learning iteration 5608/30000 |                          Iteration time: 6.87s | GPU4 24179 MiB, 24330 MiB, 59 %
2026-12-25T01:25:26Z monitor | PID 926760 active | Learning iteration 5695/30000 |                          Iteration time: 6.87s | GPU4 24179 MiB, 24330 MiB, 59 %
2026-12-25T01:35:26Z monitor | PID 926760 active | Learning iteration 5782/30000 |                          Iteration time: 6.78s | GPU4 24179 MiB, 24330 MiB, 71 %
2026-12-25T01:45:26Z monitor | PID 926760 active | Learning iteration 5868/30000 |                          Iteration time: 6.99s | GPU4 24179 MiB, 24330 MiB, 90 %
2026-12-25T01:55:27Z monitor | PID 926760 active | Learning iteration 5955/30000 |                          Iteration time: 6.83s | GPU4 24179 MiB, 24330 MiB, 97 %
2026-12-25T02:05:27Z monitor | PID 926760 active | Learning iteration 6043/30000 |                          Iteration time: 6.84s | GPU4 26334 MiB, 22175 MiB, 71 %
2026-12-25T02:15:27Z monitor | PID 926760 active | Learning iteration 6130/30000 |                          Iteration time: 6.80s | GPU4 26522 MiB, 21987 MiB, 96 %
2026-12-25T02:25:28Z monitor | PID 926760 active | Learning iteration 6218/30000 |                          Iteration time: 6.85s | GPU4 26522 MiB, 21987 MiB, 97 %
2026-12-25T02:35:28Z monitor | PID 926760 active | Learning iteration 6306/30000 |                          Iteration time: 6.83s | GPU4 26624 MiB, 21885 MiB, 97 %
2026-12-25T02:45:29Z monitor | PID 926760 active | Learning iteration 6394/30000 |                          Iteration time: 6.89s | GPU4 26624 MiB, 21885 MiB, 60 %
2026-12-25T02:55:29Z monitor | PID 926760 active | Learning iteration 6480/30000 |                          Iteration time: 6.82s | GPU4 26624 MiB, 21885 MiB, 99 %
2026-12-25T03:05:29Z monitor | PID 926760 active | Learning iteration 6568/30000 |                          Iteration time: 6.82s | GPU4 26426 MiB, 22083 MiB, 100 %
2026-12-25T03:15:29Z monitor | PID 926760 active | Learning iteration 6655/30000 |                          Iteration time: 6.75s | GPU4 26522 MiB, 21987 MiB, 98 %
2026-12-25T03:25:30Z monitor | PID 926760 active | Learning iteration 6743/30000 |                          Iteration time: 6.80s | GPU4 26624 MiB, 21885 MiB, 57 %
2026-12-25T03:35:30Z monitor | PID 926760 active | Learning iteration 6830/30000 |                          Iteration time: 6.81s | GPU4 26624 MiB, 21885 MiB, 58 %
2026-12-25T03:45:30Z monitor | PID 926760 active | Learning iteration 6918/30000 |                          Iteration time: 6.74s | GPU4 26624 MiB, 21885 MiB, 98 %
2026-12-25T03:55:31Z monitor | PID 926760 active | Learning iteration 7006/30000 |                          Iteration time: 6.79s | GPU4 24179 MiB, 24330 MiB, 95 %
2026-12-25T04:05:31Z monitor | PID 926760 active | Learning iteration 7094/30000 |                          Iteration time: 6.83s | GPU4 24179 MiB, 24330 MiB, 93 %
2026-12-25T04:15:31Z monitor | PID 926760 active | Learning iteration 7182/30000 |                          Iteration time: 6.85s | GPU4 24179 MiB, 24330 MiB, 58 %
2026-12-25T04:25:31Z monitor | PID 926760 active | Learning iteration 7269/30000 |                          Iteration time: 6.80s | GPU4 24179 MiB, 24330 MiB, 100 %
2026-12-25T04:35:32Z monitor | PID 926760 active | Learning iteration 7357/30000 |                          Iteration time: 6.84s | GPU4 24179 MiB, 24330 MiB, 28 %
2026-12-25T04:45:32Z monitor | PID 926760 active | Learning iteration 7443/30000 |                          Iteration time: 6.98s | GPU4 24179 MiB, 24330 MiB, 96 %
2026-12-25T04:55:32Z monitor | PID 926760 active | Learning iteration 7531/30000 |                          Iteration time: 6.81s | GPU4 26334 MiB, 22175 MiB, 45 %
2026-12-25T05:05:32Z monitor | PID 926760 active | Learning iteration 7618/30000 |                          Iteration time: 6.90s | GPU4 26522 MiB, 21987 MiB, 96 %
2026-12-25T05:15:33Z monitor | PID 926760 active | Learning iteration 7705/30000 |                          Iteration time: 6.79s | GPU4 26522 MiB, 21987 MiB, 38 %
2026-12-25T05:25:34Z monitor | PID 926760 active | Learning iteration 7793/30000 |                          Iteration time: 6.90s | GPU4 26624 MiB, 21885 MiB, 97 %
2026-12-25T05:35:34Z monitor | PID 926760 active | Learning iteration 7881/30000 |                          Iteration time: 6.86s | GPU4 26624 MiB, 21885 MiB, 59 %
2026-12-25T05:45:34Z monitor | PID 926760 active | Learning iteration 7968/30000 |                          Iteration time: 6.92s | GPU4 26366 MiB, 22143 MiB, 98 %
2026-12-25T05:55:34Z monitor | PID 926760 active | Learning iteration 8055/30000 |                          Iteration time: 6.77s | GPU4 26554 MiB, 21955 MiB, 98 %
2026-12-25T06:05:35Z monitor | PID 926760 active | Learning iteration 8143/30000 |                          Iteration time: 6.76s | GPU4 26554 MiB, 21955 MiB, 96 %
2026-12-25T06:15:35Z monitor | PID 926760 active | Learning iteration 8231/30000 |                          Iteration time: 6.88s | GPU4 26656 MiB, 21853 MiB, 59 %
2026-12-25T06:25:35Z monitor | PID 926760 active | Learning iteration 8317/30000 |                          Iteration time: 6.93s | GPU4 26656 MiB, 21853 MiB, 59 %
2026-12-25T06:35:35Z monitor | PID 926760 active | Learning iteration 8404/30000 |                          Iteration time: 6.80s | GPU4 26656 MiB, 21853 MiB, 94 %
2026-12-25T06:45:36Z monitor | PID 926760 active | Learning iteration 8488/30000 |                          Iteration time: 7.13s | GPU4 24179 MiB, 24330 MiB, 96 %
2026-12-25T06:55:36Z monitor | PID 926760 active | Learning iteration 8575/30000 |                          Iteration time: 6.80s | GPU4 24179 MiB, 24330 MiB, 96 %
2026-12-25T07:05:36Z monitor | PID 926760 active | Learning iteration 8663/30000 |                          Iteration time: 6.76s | GPU4 24179 MiB, 24330 MiB, 95 %
2026-12-25T07:15:37Z monitor | PID 926760 active | Learning iteration 8751/30000 |                          Iteration time: 6.77s | GPU4 24179 MiB, 24330 MiB, 100 %
2026-12-25T07:25:37Z monitor | PID 926760 active | Learning iteration 8839/30000 |                          Iteration time: 6.78s | GPU4 24179 MiB, 24330 MiB, 60 %
2026-12-25T07:35:37Z monitor | PID 926760 active | Learning iteration 8926/30000 |                          Iteration time: 6.80s | GPU4 24179 MiB, 24330 MiB, 95 %
2026-12-25T07:45:37Z monitor | PID 926760 active | Learning iteration 9014/30000 |                          Iteration time: 6.87s | GPU4 24179 MiB, 24330 MiB, 60 %
2026-12-25T07:55:38Z monitor | PID 926760 active | Learning iteration 9101/30000 |                          Iteration time: 6.77s | GPU4 24179 MiB, 24330 MiB, 97 %
2026-12-25T08:05:38Z monitor | PID 926760 active | Learning iteration 9188/30000 |                          Iteration time: 6.81s | GPU4 24179 MiB, 24330 MiB, 52 %
2026-12-25T08:15:38Z monitor | PID 926760 active | Learning iteration 9275/30000 |                          Iteration time: 6.63s | GPU4 24179 MiB, 24330 MiB, 95 %

## 2026-12-25T08:22:06Z training result query
- trainreg PID 911873 and Python PID 926760 remain active.
- Progress: iteration 9307/30000, about 31.0 percent, current ETA about 1 day 23 hours.
- Latest diagnostics: mean reward 87.08, mean episode length 859.51, timeout termination 0.8268, track_lin_vel_xy_exp 3.2102, track_ang_vel_z_exp 1.5444, action std 0.45, AMP task reward 0.0954, AMP style reward 0.0109.
- Checkpoint model_9000.pt is present. Training is not complete and ONNX export has not started.
2026-12-25T08:25:38Z monitor | PID 926760 active | Learning iteration 9363/30000 |                          Iteration time: 6.83s | GPU4 26399 MiB, 22110 MiB, 60 %
2026-12-25T08:35:39Z monitor | PID 926760 active | Learning iteration 9449/30000 |                          Iteration time: 6.82s | GPU4 26495 MiB, 22014 MiB, 93 %
2026-12-25T08:45:39Z monitor | PID 926760 active | Learning iteration 9537/30000 |                          Iteration time: 6.80s | GPU4 26495 MiB, 22014 MiB, 58 %
2026-12-25T08:55:39Z monitor | PID 926760 active | Learning iteration 9624/30000 |                          Iteration time: 6.77s | GPU4 26597 MiB, 21912 MiB, 97 %
2026-12-25T09:05:39Z monitor | PID 926760 active | Learning iteration 9711/30000 |                          Iteration time: 6.83s | GPU4 26597 MiB, 21912 MiB, 100 %
2026-12-25T09:15:40Z monitor | PID 926760 active | Learning iteration 9799/30000 |                          Iteration time: 6.85s | GPU4 26425 MiB, 22084 MiB, 35 %
2026-12-25T09:25:40Z monitor | PID 926760 active | Learning iteration 9886/30000 |                          Iteration time: 6.73s | GPU4 26521 MiB, 21988 MiB, 95 %
2026-12-25T09:35:41Z monitor | PID 926760 active | Learning iteration 9973/30000 |                          Iteration time: 6.87s | GPU4 26521 MiB, 21988 MiB, 96 %
2026-12-25T09:45:41Z monitor | PID 926760 active | Learning iteration 10058/30000 |                          Iteration time: 6.77s | GPU4 26623 MiB, 21886 MiB, 98 %
2026-12-25T09:55:41Z monitor | PID 926760 active | Learning iteration 10146/30000 |                          Iteration time: 6.88s | GPU4 26623 MiB, 21886 MiB, 100 %
2026-12-25T10:05:41Z monitor | PID 926760 active | Learning iteration 10231/30000 |                          Iteration time: 6.81s | GPU4 26611 MiB, 21898 MiB, 100 %
2026-12-25T10:15:41Z monitor | PID 926760 active | Learning iteration 10319/30000 |                          Iteration time: 6.83s | GPU4 27033 MiB, 21476 MiB, 60 %
2026-12-25T10:25:42Z monitor | PID 926760 active | Learning iteration 10406/30000 |                          Iteration time: 6.80s | GPU4 27033 MiB, 21476 MiB, 99 %
2026-12-25T10:35:42Z monitor | PID 926760 active | Learning iteration 10494/30000 |                          Iteration time: 6.88s | GPU4 27033 MiB, 21476 MiB, 97 %
2026-12-25T10:45:42Z monitor | PID 926760 active | Learning iteration 10582/30000 |                          Iteration time: 6.77s | GPU4 27033 MiB, 21476 MiB, 97 %
