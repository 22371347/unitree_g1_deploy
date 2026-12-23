# G1 Depth PPO 52000 — 最小 Sim2Sim 更新包

这是最新的 highspeed 强视觉随机化训练 checkpoint 导出的策略。直接推理只需 actor.onnx（CNN + Actor 已合并）。不需要 Teacher、Critic、训练优化器或原始 .pt。

将 actor.onnx 替换到你已有 deploy 包的策略路径，或修改其模型文件参数指向本文件。这里不重复打包 SDK、MuJoCo、机器人网格、部署程序或 Python 环境。

接口：float32 observation [batch,5076] → action [batch,29]。不含 policy 归一化器。动作是策略输出，继续由原 deploy 的 action scale、default joint angles 与 PD 执行，不能直接当作绝对关节角。

输入按项拼接：depth_image(3×32×48=4608)、velocity_command(3)、projected_gravity(15)、base_ang_vel(15)、joint_pos(145)、joint_vel(145)、last_action(145)。每项历史顺序/关节顺序必须沿用原有 5076 维 deploy 契约；不要用旧 2049 维高程策略的接线。原部署如果分开加载 depth encoder 和 Actor，需要适配为本包单个合并 ONNX。

深度裁剪并归一化至 [0,1]，量程 0–3 m，无命中按最远值处理。3 帧深度、5 帧本体历史，策略周期 20 ms。实机或 MuJoCo 推理不用主动加入训练噪声。

env.yaml 是本次训练配置原始快照，供核对关节映射、默认姿态、动作缩放、PD、观测缩放和相机外参；不是让本地直接创建训练环境的配置。DepthCamera.md 为既有相机说明，若与 env.yaml 不一致，以本次 env.yaml 为准。

inference_reference.npz 提供8组输入及 PyTorch 参考动作，可在本地 ONNX Runtime 对齐测试。manifest.json 记录来源、哈希和导出误差。本次仅验证 ONNX 与 PyTorch 数值一致，未运行本地 deploy 或完整 MuJoCo 闭环。
