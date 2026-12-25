# RoboParty G1 Gemini 335 复现任务清单

状态符号：✅ 已完成，🔄 进行中，⏳ 未完成，⚠️ 有差异或阻塞，⛔ 需要用户/实机条件

| 编号 | 任务 | 状态 | 结果/差异 | 下一步 |
|---|---|---|---|---|
| 0 | 服务器与 GPU 前置检查 | ✅ | Ubuntu 22.04.5，8×RTX 4090，驱动 580.159.03 | 保持记录 |
| 1 | 主仓库、IsaacLab、unitree_mujoco、HHTools | ✅ | 归档恢复，版本 SHA 已记录 | 做最终目录校验 |
| 2 | uv 训练环境与 HHTools 环境 | ✅ | 主环境和 HHTools 环境安装完成，ONNX Runtime 已补装 | 做导入与任务校验 |
| 3 | G1 29-DoF MJCF 与足底盒 | ✅ | MuJoCo 结构通过。总质量比文档预期高 0.100 kg | 保留差异并继续 |
| 4 | G1 机器人/动作转换/对称性代码 | ✅ | G1 对称性检查通过，相关文件已编译 | 保持记录 |
| 5 | Gemini 335 Parkour 配置 | ✅ | raw_depth 默认配置已写入，skip=10、ring=72、深度范围 0.15-3.0 m | 保持 raw_depth 三端一致 |
| 6 | Sim2Sim Gemini 335 脚本 | ✅ | 双模式相机、精确外参和 72 帧缓存已更新并 py_compile 通过 | 待 ONNX 后运行闭环 |
| 7 | 16 条 AMP 动作重定向 | ✅ | 16/16 重定向并转换为 G1 29-DoF PKL，120 Hz，无 NaN/Inf | 保持数据版本 |
| 8 | RP1-Flat 20 步原生冒烟 | ⚠️ | 因服务器 folio_wait_bit_common I/O 阻塞终止，未得到有效训练结果 | 负载允许时重试 |
| 9 | G1 Parkour 任务注册与对称性体检 | ✅ | 两个 G1 Parkour 任务已注册，29 关节对称性误差为 0 | 保持注册唯一 |
| 10 | G1 Parkour 64 环境 30 步冒烟 | ✅ | 30/30 迭代完成，耗时 137.2 s，深度 CNN 和 AMP 正常 | 结果仅作链路验收 |
| 11 | 正式 30000 迭代训练与双 ONNX 导出 | 🔄 | trainreg 已注册 auth-7978d45b4e8eb9b4e39b3f09e2078c3b，当前到 27/30000，双 ONNX 尚未导出 | 继续监控，完成后自动导出 |
| 12 | MuJoCo Sim2Sim 楼梯闭环 | ⏳ | 尚未执行 | 需要双 ONNX 导出文件 |
| 13 | 真机 Gemini 335 部署 | ⛔ | 需要 G1 EDU U8、相机和安全设施 | 仅在实机条件和安全授权具备时执行 |
| 14 | G1 + Gemini 335 建模图 | ✅ | 官方 G1 MJCF + 当前 raw_depth 外参的 MuJoCo 无头渲染已完成，含全身图和相机近景图 | 可继续替换为厂商 CAD 外壳 |

## 执行记录索引

详细命令和输出追加在 `RoboParty_repro_log.md`。本清单在每个里程碑后更新。

## 2026-12-24 状态更新

- 任务 4：✅ G1 机器人、动作转换、对称性和 Parkour 代码已按 Gemini 335 方案复核并编译。
- 任务 5：✅ Gemini 335 Parkour 配置已更新，默认 raw_depth，skip=10，ring=72。
- 任务 6：✅ Gemini 335 Sim2Sim 脚本已更新并编译。
- 任务 7：🔄 HHTools 内置机器人安装命令仍在下载/安装 G1 资产。
- 任务 8-12：⏳ 等 HHTools 命令结束后继续执行注册、动作重定向、冒烟、训练和 Sim2Sim。

- 任务 7：✅ g1_29dof 与 rp1 预设已就绪。
- 任务 9：✅ G1 Parkour 两个任务已注册。
- 任务 10：⏳ 待执行 64 环境 30 步冒烟。

- 任务 8：⚠️ RP1-Flat 冒烟因服务器 I/O 阻塞终止，待磁盘负载缓解后重试。

- 任务 7：✅ 16 条动作重定向和 PKL 校验完成。
- 任务 8：⚠️ RP1-Flat 冒烟仍待服务器 I/O 负载缓解后重试。
2026-12-24 18:XX | Step 5 smoke | PASS | 64 envs x 30 iterations completed in 137.2 s; Gemini raw_depth path and 8-frame depth CNN verified.
2026-12-24 18:XX | Step 6 formal training | RUNNING | 2048 envs, 30000 iterations, GPU 4; monitor repro_logs/g1_parkour_gemini335_formal.log.
2026-12-24T10:18:40Z | status | Step 5 PASS; Step 6 RUNNING (wrapper 816314, Python 816316, GPU 4, 2048 envs, 30000 iterations).
2026-12-24T10:21:04Z | Step 6 monitor | RUNNING | iterations 0-2 completed, 23.73 s/iter at check, no exception; ETA currently about 10 days 5 hours.
2026-12-24T10:23:21Z | Step 6 monitor | RUNNING | iteration 13/30000, 19.38 s/iter, current ETA about 5d16h, no exception.
2026-12-24T10:29:03Z | Step 6 post-pipeline | BLOCKED | formal process ended without completion marker.
2026-12-24T10:30:53Z | Step 6 post-pipeline | BLOCKED | formal process ended without completion marker.
2026-12-24T10:34:57Z | Step 6 formal attempt 1 | FAILED | stopped at iteration 22/30000 without traceback or OOM marker; retrying in persistent tmux.
2026-12-24T10:36:54Z | Step 6 formal attempt 2 | RUNNING | tmux rp-g1-parkour-formal, Python PID 868090, retry log active.
2026-12-24T10:46:09Z | Step 6 post-pipeline | BLOCKED | formal process ended without completion marker.
2026-12-24T10:51:39Z | Step 6 formal | BLOCKED | trainreg requires Personal training key; unregistered attempts receive SIGTERM.

2026-12-24T11:01:07Z | Step 6 formal attempt 3 | RUNNING | trainreg registered auth-7978d45b4e8eb9b4e39b3f09e2078c3b, Python PID 926760, tmux persistent.
2026-12-24T11:11:18Z | Step 6 monitor | RUNNING | trainreg registered run reached 27/30000 and passed prior failure points without error.

2026-12-24T11:16:26Z | Step 6 monitor | RUNNING | registered training 44/30000, 13.85 s/iter, tmux watchers active.


- 视觉建模图：✅ 已生成 G1 29-DoF + Gemini335 raw_depth 35° 支架完整图和相机近景图，临时可视化几何未改训练源码。
2026-12-24T12:04:14Z | Step 6 status query | RUNNING | iteration 320/30000, ETA about 3d22h, latest mean reward 0.42; no error or export yet.
2026-12-24T12:51:31Z | Step 6 status query | RUNNING | iteration 623/30000, trainreg and Python processes active.
2026-12-25T08:22:06Z | Step 6 status query | RUNNING | 9307/30000, model_9000.pt present, mean reward 87.08, episode length 859.51, ONNX pending.
