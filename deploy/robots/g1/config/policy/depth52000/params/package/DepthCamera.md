# Unitree G1 深度相机改动记录

更新于 2026-11-19。项目位于 `/root/gpufree-data/InstinctLab`。

## 从调试相机到策略输入

最初在高程 PPO 的 Play 中挂接前视深度相机，用 `--depth_audit` 导出 PNG、NPZ 和相机参数 JSON，用 `--depth_live` 并排查看原始深度和归一化深度。此时高程 PPO Actor 继续读取 2049 维高程观测。深度 DAgger 接入后，学生 Actor 才开始用相机图像做决策。 [诊断导出](/root/gpufree-data/InstinctLab/scripts/instinct_rl/forward_depth_audit.py) · [实时深度窗口](/root/gpufree-data/InstinctLab/scripts/instinct_rl/depth_live_window.py)

| 项目 | 当前设置 |
|---|---|
| 相机类型 | `NoisyGroupedRayCasterCamera`，射线目标包括地面、机器人网格和箱子 |
| 安装 | `Robot/torso_link`，局部偏移约 `(0.048, 0.015, 0.437)` m，向下俯仰 34° |
| 成像 | `48 × 32`，垂直视场 70°，更新周期 0.02 s |
| 深度处理 | 将图像平面深度裁剪到 0–3 m 再归一化到 `[0, 1]`，去掉原有的裁剪缩放步骤 |
| Actor 输入 | 3 帧深度 `3 × 32 × 48` 加 468 维速度命令和本体历史，共 5076 维 |
| 网络 | 深度 CNN 输出 32 维视觉特征，与 468 维其他输入拼接，交给 Actor MLP 输出 29 维关节动作 |

相机每个策略步更新一次，三帧覆盖约 40 ms。深度 DAgger 和深度 PPO 复用同一相机及输入结构，当前训练关闭相机外参随机化。调试窗口展示最新单帧。`--depth_live_range` 控制左侧原始深度的显示范围，策略归一化上限由 `VAULT_CAMERA_DEPTH_RANGE` 单独配置。 [相机几何和射线配置](/root/gpufree-data/InstinctLab/source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/perceptive_vault_cfg.py:185) · [深度观测和历史](/root/gpufree-data/InstinctLab/source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/transition_depth_env_cfg.py:17)

## 排查并修复箱子残影

播放时把箱子移到 20 m 之外，深度图仍出现近处轮廓，机器人有时会在空气中起跳。箱子的真实位姿由 `reset_transition()` 更新，但旧相机配置用字符串 `VAULT_BOX_RAYCAST_PATH` 注册箱子射线目标。底层将字符串目标当成静态网格，射线仍命中初始化时的位姿。

现在将该路径包装为 `MultiMeshRayCasterCfg.RaycastTargetCfg`，并设 `track_mesh_transforms=True`，让射线网格随物理箱子移动。代码当前使用箱子子网格路径 `VAULT_BOX_RAYCAST_PATH`。固定机器人和相机姿态，仅移动箱子，检查进入深度观测的处理结果。 [修复代码](/root/gpufree-data/InstinctLab/source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/perceptive_vault_cfg.py:224) · [GPU 回归检查](/root/gpufree-data/InstinctLab/scripts/tests/test_transition_depth_camera_motion.py) · [测试结果](/root/gpufree-data/InstinctLab/logs/visual_audit/transition_depth_camera_motion/result.json)

| 对照 | 修复前最大像素差 | 修复后最大像素差 |
|---|---:|---:|
| 箱子根位置 x=1.5 m 与 x=50 m | 0 | 0.54577 |
| x=50 m 与将箱子隐藏到地下 | 0 | 0 |

测试确认了残影和深度输入的修复。旧学生是在错误箱子位置下学习的，因此保留作对照，使用修复后的相机重新训练深度 DAgger。新训练目录的 `model_15000.pt` 已用于播放，也是当前深度 PPO 的初始化权重。

## 播放控制与训练衔接

深度 Play 的键盘问题来自固定前进命令覆盖，以及 `velocity_command` 未写回缓存。现在 `--keyboard` 播放时走键盘命令，并在推理前刷新速度观测，保留训练时的自动指令。当前 Play 箱子概率为 `1.0`、RSI 为 `0`，箱子前沿距离为 `8.0` m。配置该距离或箱子概率后需要重启播放。 [播放脚本](/root/gpufree-data/InstinctLab/scripts/instinct_rl/play.py) · [Play 环境参数](/root/gpufree-data/InstinctLab/source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/transition_depth_env_cfg.py:88)

冻结高程 Teacher 在 DAgger 阶段用高程观测生成 29 维动作标签。深度 PPO 从新 DAgger 的 CNN 和 Actor 起步，2049 维高程通道改供新 Critic 使用。PPO 推理时 Actor 仍读取同样的深度和本体输入。训练和评测进度见 [progress.md](./progress.md)。

