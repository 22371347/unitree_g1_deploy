# G1 深度相机 Sim2Real 排查手册

> 适用对象：Unitree G1（29 DoF / EDU）+ RealSense D435i，或 G1 头部双目/外置深度相机；
> 使用深度图做 locomotion / parkour / 避障的策略部署。
>
> 核心观点：**绝大多数“深度 gap”不是网络不够大，而是训练与部署之间的“深度契约（depth contract）”不一致。**
> 先把契约对齐，再谈噪声建模和重训。顺序错了，会白训很多轮。

---

## 0. 结论先行：按这个顺序排查

| 优先级 | 层 | 典型问题 | 先做什么 |
|---|---|---|---|
| P0 | **观测定义** | 训练用 height_scan / 特权观测，部署直接换成 depth | 确认训练时 policy 到底看的是什么；不是 depth 就必须蒸馏/重训 |
| P0 | **数据链路** | 话题错、编码错、单位错、根本没连上、静默补零 | `ros2 topic hz/info/echo`，打印 policy 输入张量 |
| P1 | **几何契约** | 内参/FOV/crop/外参/安装角/旋转不一致 | 用标定文件和已知目标物核对 |
| P1 | **预处理契约** | mm/m、无效值填充、clip 顺序、resize 方式、归一化 | 用同一份 preprocess 逐级对比 sim/real |
| P2 | **时序契约** | 帧率、延迟、重复帧、历史帧数、时间戳 | 记录 depth age / duplicate ratio，回放注入延迟 |
| P2 | **噪声契约** | sim 深度太干净；真实有洞、飞点、边缘膨胀、失效帧 | 统计真实噪声，再补 sim 噪声模型 |
| P3 | **策略鲁棒性** | 没做域随机化、没有失效降级 | 加噪声/外参/延迟随机化，重训 student |

一句话：**先证明“同一帧深度，sim 和 real 进 policy 之前长得一样”，再证明“policy 在真实深度上还能走”。**

### 0.1 如果你们跑的是 PHP：先查这 5 个

如果你们之前用的是 `amazon-far/php_parkour`（Holosoma 的前身），按下面顺序查，通常 1–2 天能定位：

1. **相机安装位/型号与 PHP 假设不一致**
   PHP 的深度学生是按“特定 D435i 安装位 + 27° 下俯 + 58×87 输入”训练的。你们换成头部相机、不同支架、不同俯仰角，几何就全变了。
   *验证*：量相机相对 torso 的位置/角度，和 PHP/Holosoma 的 `d435i_depth_config` 对照；用 1 m 处已知高度目标测误差。

2. **预处理契约不一致**
   最常见：`z16` 毫米没乘 `0.001`、无效值填了 `near`、`clip` 在 `resize` 之后、旋转 180° 没做/多做了一次。
   *验证*：把 raw 帧和 policy 输入帧都存下来，用第 7 节逐级对比。

3. **延迟/历史帧不匹配**
   PHP 训练时是 `latency_frame=(3,4)`、`buffer_len=6`。真实链路如果延迟 0 帧或 8 帧，步态相位就对不上。
   *验证*：记录 depth age；在 sim2sim 里注入 0/3/6 帧延迟做 A/B。

4. **真实深度的洞/噪声**
   PHP 训练时 `enable_holes=True`，但真实 D435i 在反光地板、白墙、阳光下洞的比例和形态可能完全不同；如果部署端又开了 RealSense 滤波，分布又变一次。
   *验证*：统计 invalid ratio、洞的尺寸分布；对比“开/关 RealSense 滤波”的结果。

5. **depth 根本没接上**
   topic 错、QoS 不匹配、shape 不匹配被静默 resize/补零、buffer 初始化全 0。
   *验证*：打印 policy 输入张量的 min/max/mean；把 depth 换成常量 far 看行为是否变化。

---

## 1. “深度 gap”到底分几种

把模糊的“gap”拆成 5 类，每类都有不同的验证方法：

### 1.1 几何 gap（Geometry）
深度图像素对应的**方向**和**距离**与训练不一致。包括：

- 内参 `fx, fy, cx, cy` 不对，或用了标称值而非实测值；
- FOV 不对（训练 crop 后的有效 FOV 与部署不同）；
- 畸变未校正，或对已经 rectified 的图又去畸变一次；
- 外参（相机相对 torso/base 的位置、俯仰角、yaw）不对；
- 图像旋转/镜像（180°、左右翻转）；
- 分辨率与宽高比不对，非等比 resize 把台阶“压扁”。

**后果**：台阶看起来更远/更近、偏左/偏右、偏高/偏低；策略的落脚点整体偏移。

### 1.2 数值/预处理 gap（Preprocessing）
像素值到网络输入的变换不一致。包括：

- 单位：RealSense `z16` 是毫米，网络要米；
- 无效值：`NaN/0/负值` 填成 `near` 还是 `far`；
- clip 范围：训练 `[0.3, 3.0]`，部署 `[0.1, 10.0]`；
- clip 与 resize 的先后顺序；
- resize 插值：`nearest / bilinear / bicubic / area`；
- 归一化：`[0,1]` vs `[-0.5, 0.5]` vs 不归一化；
- 通道/布局：`(H,W)` / `(H,W,1)` / `(1,H,W)`；
- 数据类型：`uint16` 直接算、溢出、精度丢失。

**后果**：网络输入整体分布偏移，轻则“反应迟钝”，重则“把地板当墙”。

### 1.3 传感器/场景 gap（Sensor & Scene）
仿真深度是理想 ray-cast，真实 D435i 是主动双目立体匹配。包括：

- 无纹理白墙、玻璃、反光地板、黑色物体 → 大面积无效值；
- 阳光中的红外干扰、多台 D435i 互相干扰；
- 深度不连续处的“飞点/边缘膨胀”（stair edge 最致命）；
- 近处小于最小距离（约 0.2–0.3 m）无效；
- 镜头脏污、雨雪、雾气；
- 相机随头部/躯干振动，运动模糊；
- 长时间工作温漂。

**后果**：台阶边缘的深度值不可信；策略看到“洞”或“悬空台阶”。

### 1.4 时序 gap（Timing）
- 深度 30/60/90 Hz，策略 50 Hz；
- 采集→USB→ROS→预处理→policy 的端到端延迟；
- 丢帧、重复帧、时间戳不同步；
- 训练时用了 3–8 帧历史，部署时历史里全是同一帧；
- depth encoder 异步跑 10 Hz，policy 跑 50 Hz，但训练时没建模。

**后果**：按 1 m/s 走，100 ms 延迟 = 10 cm 的位置误差；上台阶时正好踢到边缘。

### 1.5 策略/分布 gap（Policy）
- 训练时 depth 只有干净 sim 分布；
- 训练地形/相机安装/光照与现场不同；
- student 过度依赖 depth 的某些伪影；
- 没有“深度失效”降级策略。

**后果**：在训练集地形上完美，换到真实地板/楼梯就犹豫、侧偏、摔倒。

---

## 2. 先回答一个问题：你的策略训练时真的看 depth 吗？

这是最容易犯、也最容易被忽略的错误。

- 如果训练时 actor 输入是 `height_scan`、`base_lin_vel` 等特权观测，部署时把 `height_scan` 换成 depth 图，**网络权重完全没学过 depth**，行为必然不对。这不是“深度 gap”，是“观测定义变了”。
- 正确做法是 **teacher-student 蒸馏**：teacher 用 height_scan/特权信息，student 用 proprio + depth history；或者直接用 depth 端到端训练。
- PHP、Isaac Lab 的 G1 视觉 locomotion、Hiking in the Wild 都是这个套路。

**快速判断**：把 depth 输入换成常量 `far`（全 3 m）再跑一次。
- 行为几乎不变 → depth 分支没起作用（话题错/全零/被忽略）；
- 行为明显变差但仍能站 → depth 有作用，但当前输入分布不对；
- 直接摔 → depth 参与很重，必须严格对齐。

---

## 3. 开源项目案例：官方与社区

### 3.1 官方/半官方

#### (1) Unitree G1 深度相机文档
- 链接：<https://support.unitree.com/home/en/G1_developer/depth_camera_instruction>
- 作用：先确认你的 G1 到底是哪一版相机（头部 D435i / 头部双目 / 外置），以及官方推荐的取流方式。
- 注意：G1 EDU、G1-D、不同批次的头部相机配置不一样，**不要假设所有 G1 都是同一个 D435i 安装位**。

#### (2) `unitree_sim_isaaclab`：官方仿真的“标定驱动相机”
- 链接：<https://github.com/unitreerobotics/unitree_sim_isaaclab>
- 关键文件：
  - `robots/uniclib_calibration.json`：真实机器人标定结果（内参、畸变、双目外参、手眼）；
  - `tasks/common_config/camera_calibration.py`：把 OpenCV 标定转成 Isaac Lab 相机；
  - `tasks/common_config/camera_configs.py`：G1 头部双目、腕部相机的配置。
- 关键做法：
  - 相机使用 **OpenCV/ROS 光学坐标系**（x 右、y 下、z 前），Isaac Lab 里用 `convention="ros"`；
  - 内参 `fx, fy, cx, cy` 和畸变 `k1,k2,p1,p2,k3` 直接写进 RTX 相机；
  - 标定文件里 `head_left` 是 640×480、`fx≈273`，说明不同 G1 头部相机的视场差异可以很大。
- **可借鉴**：不要手填“D435i 标称内参”，把真实标定 JSON 同时喂给仿真和部署。

#### (3) `uni_calib`：官方相机标定工具
- 链接：<https://github.com/unitreerobotics/uni_calib>
- 输出 `uniclib_calibration` 格式，包含：
  - `intrinsics.<camera>`：OpenCV pinhole/fisheye + 畸变；
  - `extrinsics.head_stereo`：右目相对左目；
  - `handeye.<left_arm|right_arm>`：腕部相机手眼。
- **可借鉴**：先花半天把头部相机标定一遍，比调一周网络参数更有效。

#### (4) Isaac Lab 官方教程：G1 Visual Locomotion
- 链接：<https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/07_g1_sim2real/training_and_deploying_a_g1_visual_locomotion_policy.html>
- 这是目前**最完整的“官方级” G1 + D435i 深度策略部署 recipe**：
  - 29 DoF G1，胸部 D435i；
  - teacher 用 height scan 训练，student 蒸馏；
  - student 输入：5 帧 proprio + 3 帧 `64×38` depth；
  - 训练相机放在与实物 D435i 相同的位置；
  - 部署时深度裁剪到 **87.0° 水平 / 58.8° 垂直 FOV**，缩放到 `64×38`，**clip 3 m**，**旋转 180°**；
  - 真实相机用 `848×480@90`，policy 50 Hz；
  - 通过 Unitree 官方 `ros2_control` 接口下发关节命令。
- **可借鉴**：它把“FOV、crop、resize、clip、rotation、帧数、频率”全部写死在部署脚本里，并在文档中明确说明。你们的部署也应该有这样一份显式契约。

#### (5) `unitree_ros2` + `realsense2_camera`：数据链路
- 链接：<https://github.com/unitreerobotics/unitree_ros2>
- G1 EDU 的常见架构是：D435i 接在机器人内部 PC2（Jetson Orin）上，PC2 跑 `realsense2_camera`，控制 PC 通过 ROS 2/DDS 订阅。
- 实用参考：<https://github.com/zhangyuyu2023/unitree_g1_bridge_navigation>（G1 EDU PC2 上 D435i + MID360 的 ROS 2 bridge、`/cmd_vel` 转 LocoClient、双机网络配置）。

> 说明：截至我查到的公开仓库，宇树官方没有放出“端到端 G1 深度策略”的代码；官方给的是相机文档、标定工具、仿真相机配置和 ros2_control 接口。真正端到端的深度部署 recipe 主要在社区/学术项目里。

### 3.2 社区/学术项目

#### (1) PHP / Holosoma（如果你们跑的是 `php_parkour`，这是最直接的对照）
- PHP：<https://github.com/amazon-far/php_parkour>
- Holosoma：<https://github.com/amazon-far/holosoma>
- 这是你们之前部署的 PHP 的“后继/收敛版”，深度部署细节都在 Holosoma 里：
  - G1 29 DoF + D435i，头部/躯干安装（文档写的是 **27° 下俯**）；
  - 深度输入 `58×87`（H×W），clip **`[0.3, 3.0] m`**；
  - 训练时 `latency_frame=(3,4)`，`buffer_len=6`，`enable_holes=True`；
  - sim2sim 时渲染 `106×60`，crop 到 `98×58`，再 resize 到 `87×58`；
  - 真实部署通过 shared memory 发布**已经预处理好的**深度帧，policy 端只读 `58×87`；
  - `depth.py` 明确要求：模型声明 `raw_shape_hw / resize / near_m / far_m / invalid_fill`，尺寸不对直接拒绝，不会静默补零。
- **可借鉴**：
  - 深度预处理只有一份代码，sim 和 real 共用；
  - 无效值填 `far`（把“没测到”当“远处”，而不是“近处障碍”）；
  - **先 clip 再 resize**，避免超范围像素通过插值污染邻居；
  - 部署端不做额外延迟（真实链路已经够 stale），仿真端反而要模拟延迟。

> 如果你们是在 PHP 的基础上改的，优先逐项对照它的 `depth contract`。很多“gap”其实是你们换了相机/安装位/分辨率，但预处理还是 PHP 的默认值。

#### (2) InstinctLab / Hiking in the Wild / `instinct_onboard`
- 训练：<https://github.com/project-instinct/InstinctLab>（`tasks/parkour`）
- 官网：<https://project-instinct.github.io/hiking-in-the-wild/>
- 机载部署：<https://github.com/project-instinct/instinct_onboard>
- 这是目前**工程细节最完整**的 G1 深度 parkour 开源实现之一：
  - 训练相机：`64×36`，FOV **89.51°×58.29°**，clip 到 **2.5 m**（`min_distance=0.1`），`crop_region=(18,0,16,16)`，3×3 Gaussian blur，`history=37`；
  - depth observation 取 8 帧，`history_skip_frames=5`，`delayed_frame_ranges=(0,1)`，即显式建模延迟；
  - 机载：RealSense `480×270@60`，先做 `disparity → hole filling → spatial → temporal → disparity` 滤波，再 resize/clip/normalize；
  - depth encoder 单独跑 **10 Hz**，通过 ROS topic 发 latent，policy 50 Hz 复用；
  - 共享内存双缓冲 + ARM 内存屏障（Jetson 弱内存序，防止读到半帧）。
- **可借鉴**：
  - 真实深度先滤波再进网络，但**训练时要模拟同样的滤波**，否则分布不匹配；
  - depth encoder 可以低频跑，别硬扛 50 Hz；
  - Jetson 上共享内存/多进程的同步问题会表现为“偶发跳变”，不是模型问题。

#### (3) `rl-wbc-g1-stairs`
- 链接：<https://github.com/mlandergan/rl-wbc-g1-stairs>
- G1 深度 + AMP 奖励的爬楼梯训练（Isaac Lab），有 depth POV 视频和 terrain curriculum。
- 适合看：**深度图在楼梯场景下到底长什么样**、课程学习怎么从 5 cm 过渡到 20 cm。
- 注意：它主要是训练侧，不是完整实机部署栈。

#### (4) `nepyope/g1_sim_to_real`（Depth Dodge）
- 链接：<https://github.com/nepyope/g1_sim_to_real>
- G1 头部深度 + proprio 的实时躲球 sim2real；包含训练、MuJoCo viewer、LeRobot 集成。
- 适合看：**低延迟反应型深度策略**、blank-depth 对照实验（正常深度 vs 全空深度）、以及“仿真结果 ≠ 硬件成功率”的诚实报告。

#### (5) `Nagato-Yukii/hiking-in-the-wild-isaaclab3`
- 链接：<https://github.com/Nagato-Yukii/hiking-in-the-wild-isaaclab3>
- 把 Hiking in the Wild 移植到 Isaac Lab 3.0 / Newton，README 里明确对比了深度预处理顺序：
  - 本实现：**先 clamp 到 2.5 m，再 crop/resize/blur**；
  - 官方 InstinctLab：**先 crop/resize/blur，再 clip**。
- **可借鉴**：连“clip 和 resize 谁先”都会改变策略行为；不要凭感觉，写成配置并做 A/B。

#### (6) `LP-NavOA`
- 链接：<https://github.com/shenqiqishi/LP-NavOA-code>
- G1 局部导航/避障，用短距离距离传感 + proprio，不依赖全局地图；有实机视频。
- 适合看：如果你们的目标是“避障/导航”而不是“上下台阶”，这是更轻量的路线。

#### (7) 其他可扫一眼的
- `mlandergan/rl-wbc-g1-baseline`、`rl-wbc-g1-amp`：同系列的 baseline/AMP，便于对比 depth 到底带来多少收益。
- `tokengeoji/g1-edu-loco`：G1 EDU 深度录制、楼梯几何测量的小工具（分支在 `dev`）。
- `beiketaoerge/footquery`：用深度历史做落脚点预测的研究页面。

---

## 4. 从这些项目里提炼出的 8 条硬经验

1. **标定优先于网络**：先用 `uni_calib` 或 OpenCV 标定 `fx, fy, cx, cy, k1..k3`，再谈训练。标称内参的误差足以让 2 m 处的台阶高度差 5–10 cm。
2. **一份 preprocess，sim/real 共用**：不要在仿真里用一套、部署脚本里再写一套。把 `crop / resize / clip / fill / normalize / rotate` 做成一个纯函数 + 配置。
3. **契约要“fail loud”**：输入尺寸、编码、FOV 不对时直接报错退出，不要 `resize` 一下继续跑，更不要静默补零。
4. **无效值填 `far`**：`NaN/0/负值` 是“没测到”，不是“近处有障碍”。填 `near` 会让机器人对着反光地板不敢走。
5. **先 clip 再 resize**：否则 10 m 的远景会通过双三次插值“渗”到近处，制造假台阶。
6. **训练时就要有噪声和延迟**：holes、飞点、边缘膨胀、模糊、dead frame、3–8 帧延迟、外参抖动。sim 太干净，real 必炸。
7. **时序要显式建模**：记录 depth 的 `age`、`duplicate ratio`、`fps`；训练时随机 delay，部署时监控 stale。
8. **深度失效要有降级**：depth age 超时 / 无效比例过高 → 降速、切盲走、或 damping，不要继续用旧帧。

---

## 5. 建议的“深度契约”配置

把下面这份 YAML 放到你们的部署仓库里，sim 和 real 都读它。任何一项不匹配就报错。

```yaml
depth_contract:
  # --- 数据源 ---
  topic: /camera/camera/depth/image_rect_raw
  encoding: 16UC1          # 16UC1=毫米, 32FC1=米
  unit_scale: 0.001        # 16UC1 -> m
  # --- 几何 ---
  raw_hw: [480, 848]       # 驱动输出 HxW
  rotate_deg: 180          # 0/90/180/270；以“图像上方=机器人上方”为准
  crop: [top, bottom, left, right]   # 在 rotate 之后裁
  out_hw: [58, 87]         # policy 输入 HxW
  resize: area             # area / bilinear / bicubic_antialias
  # --- 数值 ---
  clip_m: [0.3, 3.0]
  invalid_fill: far        # far / near
  normalize: symmetric     # symmetric: (d-near)/(far-near)-0.5；unit: [0,1]
  # --- 时序 ---
  fps: 30
  delay_frames: 3          # 训练时建模的延迟；部署时按这个对齐
  history: 6               # policy 实际用的历史帧数
  # --- 健康检查 ---
  max_age_ms: 150
  max_invalid_ratio: 0.35
```

### 5.1 每个字段错了会怎样

| 字段 | 错误 | 现象 |
|---|---|---|
| `encoding/unit_scale` | 毫米当米 | 全部 clip 到 far → 像瞎了；或全部 near → 不敢动 |
| `raw_hw` | 实际 640×480 写成 848×480 | 非等比缩放，台阶变形、左右偏移 |
| `rotate_deg` | 该 180 没转 | 天花板当地板，直接摔 |
| `crop` | 裁多了/少了 | 有效 FOV 变窄/变宽，台阶出现过早/过晚 |
| `out_hw` | 与训练不一致 | ONNX shape mismatch 或静默 resize |
| `resize` | 训练 bicubic，部署 nearest | 边缘锯齿，台阶边缘深度跳变 |
| `clip_m` | 训练 3 m，部署 10 m | 远处物体进入输入，策略过度反应 |
| `invalid_fill` | 填 near | 反光地板/白墙被当成墙，机器人后退 |
| `normalize` | `[0,1]` vs `[-0.5,0.5]` | 输入整体偏移，行为“迟钝/过激” |
| `delay_frames` | 训练 3，部署 0 或 8 | 步态相位错位，踢台阶/提前抬脚 |
| `history` | 训练 6，部署 1 | 失去速度/趋势信息，抖动 |

---

## 6. 几何核对：用 10 分钟排除最大的坑

### 6.1 打印相机信息

```bash
ros2 topic list | grep -i camera
ros2 topic info /camera/camera/depth/image_rect_raw
ros2 topic hz /camera/camera/depth/image_rect_raw
ros2 topic echo --once /camera/camera/depth/camera_info
```

重点看：

- `encoding`：`16UC1` 还是 `32FC1`；
- `width/height`；
- `K`：`fx, fy, cx, cy`；
- `D`：畸变系数（`image_rect_raw` 通常已经校正，`D` 可能全 0）；
- `frame_id`：`camera_depth_optical_frame` 之类；
- 时间戳是否与 `/joint_states` 同一时钟。

### 6.2 反算 FOV

```
HFOV = 2 * atan(width  / (2 * fx))
VFOV = 2 * atan(height / (2 * fy))
```

与训练配置对比。D435i 深度标称约 **87°×58°**；如果算出来是 70° 或 110°，说明内参/分辨率/裁剪有问题。

### 6.3 外参/安装角

- 从 URDF 或 TF 拿到 `torso_link -> camera_depth_optical_frame`；
- 用已知距离的标定板/纸箱，测“图像中心像素对应的高度/距离”；
- 俯仰角误差 `Δθ` 在距离 `d` 处造成的高度误差约 `d * tan(Δθ)`：
  - `d=2 m`，`Δθ=3°` → 约 **10.5 cm**；
  - `d=2 m`，`Δθ=5°` → 约 **17.5 cm**。
- 对台阶场景，10 cm 的高度误差足以让策略把 15 cm 的台阶当成 5 cm 或 25 cm。

### 6.4 坐标约定

- RealSense/ROS 光学系：**x 右、y 下、z 前**；
- Isaac Lab 的 `convention="ros"` 就是这套；
- 但 Isaac Sim 的相机默认是 OpenGL 风格（看向 -Z，y 上），手写四元数时极易差 180°；
- MuJoCo 的相机轴又不一样。
- **不要靠猜**：放一个左右不对称的箱子，检查图像里箱子的左右/上下是否与实物一致。

---

## 7. 预处理逐级对比：把“黑盒”拆开

建议在部署代码里加一个 debug 开关，把下面每一级都存成 `.npy`：

```python
# 只在 debug 模式下开，别在 50 Hz 主循环里做文件 IO
if debug_depth and step % 50 == 0:
    np.save(f"debug/depth_raw_{step}.npy", raw_depth)        # 驱动原始帧
    np.save(f"debug/depth_input_{step}.npy", policy_depth)   # 真正进网络的张量
    np.save(f"debug/depth_valid_{step}.npy", valid_mask)     # 无效值掩码
    print("depth", raw_depth.shape, policy_depth.shape,
          "raw_invalid", float((~valid_mask).mean()),
          "input_minmax", float(policy_depth.min()), float(policy_depth.max()))
```

```
raw (H,W) 
  -> rotate 
  -> crop 
  -> invalid mask + fill 
  -> clip 
  -> resize 
  -> clip 
  -> normalize 
  -> stack history 
  -> policy input
```

然后对同一场景（sim 和 real 各一帧）逐级比较：

- `raw`：尺寸、encoding、单位、无效值比例；
- `rotate/crop`：有效 FOV、地平线位置、台阶在图像中的行/列；
- `clip`：近/远饱和比例；
- `resize`：边缘是否被抹平、是否出现“假台阶”；
- `normalize`：min/max/mean/std 是否与训练统计一致；
- `history`：是否重复帧、时间跨度是否与训练一致。

### 7.1 三个“5 分钟”检查

1. **地板行**：机器人站平地上，图像中地板消失的地平线大约在图像高度的 40–60%。如果地平线跑到顶部/底部，旋转或俯仰角错了。
2. **左右**：把箱子放在机器人左前方 1 m，图像里箱子应该在左半边。反了就是镜像。
3. **距离**：箱子放在正前方 1 m，图像中心区域的深度中位数应该接近 1 m（±5 cm）。差很多就是单位/scale/内参问题。

### 7.2 离线工具

本仓库提供了 `tools/depth_gap_check.py`，可以对保存下来的 `.npy` 深度帧做：

- 统计（无效比例、分位数、近/远饱和、四象限均值）；
- 按契约生成 policy 视角的可视化 PNG；
- sim/real 两帧对比，并自动测试 8 种旋转/镜像组合，告诉你哪一种最匹配。

```bash
# 统计
python3 tools/depth_gap_check.py stats real_depth.npy --unit-scale 0.001 --near 0.3 --far 3.0

# 生成 policy 视角（58x87）
python3 tools/depth_gap_check.py view real_depth.npy --out real_view.png \
  --height 58 --width 87 --rotate 180 --near 0.3 --far 3.0 --invalid-fill far

# 对比 sim/real（同一场景）
python3 tools/depth_gap_check.py compare sim_depth.npy real_depth.npy \
  --real-unit-scale 0.001 --near 0.3 --far 3.0
```

---

## 8. 症状 → 原因 → 验证

| 症状 | 最可能原因 | 5 分钟验证 |
|---|---|---|
| 平地上不敢走、频繁后退 | 无效值被填成 `near`；反光地板大量 0；单位错 | 看无效比例；把 `invalid_fill` 改 `far` 再试 |
| 完全无视台阶，像盲走 | depth 没接上/全零/全 far；旋转 180° 把地板翻到上面 | 换常量 far 对比；可视化 policy 输入 |
| 踢台阶边缘、抬脚太晚 | 延迟；FOV 太窄；far clip 太小；历史帧重复 | 注入 0/3/6 帧延迟做 A/B；看 depth age |
| 对远处物体过度反应 | 训练 clip 2–3 m，部署 10 m；归一化错 | 把 far clip 调到训练值 |
| 左右绕偏/转向反 | 水平镜像；外参 yaw 错；crop 左右不对称 | 左前方放箱子看图像左右 |
| 上台阶时后仰/不敢上 | 台阶被高估（俯仰角/scale/内参） | 1 m 处已知高度目标测误差 |
| 2–3 Hz 抖动/振荡 | 深度延迟进入反馈环；时间戳抖动；重复帧 | 记录 depth age 分布；固定延迟重放 |
| 早上好、中午坏 | 阳光红外干扰；反光 | 室内外对比；开/关 IR projector |
| 走 10 分钟后漂移 | 相机/IMU 温漂；外参松动 | 冷机/热机各做一次标定对比 |
| 偶发跳变、单帧全零 | USB 带宽/掉线；共享内存撕裂（Jetson） | 看 fps/帧计数；双缓冲 + 内存屏障 |

---

## 9. 一天诊断流程（建议照做）

### Step 0：确认训练观测（30 min）
- 打开训练配置，确认 actor obs 里到底有没有 depth；
- 如果是 height_scan → 不要再调部署了，先决定“蒸馏”还是“重训”。

### Step 1：链路体检（30 min）
- `ros2 topic hz/info/echo`；
- 确认 encoding、分辨率、单位、frame_id；
- 确认 depth 与 joint_states 时间戳同源；
- 确认 policy 进程真的收到了新帧（打印帧计数，不要只看“没报错”）。

### Step 2：保存一帧，离线看（30 min）
- 在平地/楼梯/反光地板各存一帧 `.npy`；
- 用 `depth_gap_check.py stats/view` 看无效比例、近远饱和、policy 视角；
- 与 sim 同场景帧对比，自动测试旋转/镜像。

### Step 3：对齐契约（1–2 h）
- 按第 5 节写一份 YAML；
- 把部署 preprocess 改成读同一份配置；
- 对每一项做“改错→看现象”的实验（只改一项），确认自己知道它影响什么。

### Step 4：sim2sim 回放（2–4 h）
- 录 2–3 分钟真实深度 rosbag（平地、楼梯、反光地面）；
- 在仿真里把真实深度注入 policy（Holosoma 的 `depth-shm` / ROS depth topic，或 Isaac Lab 的 depth 输入）；
- 如果 sim 里用真实深度也走不好 → 策略鲁棒性问题，进入第 10 节；
- 如果 sim 里能走、实机不行 → 部署链路/时序/控制问题。

### Step 5：消融（1–2 h）
按顺序做，每次只改一个：

1. 真实深度 → 常量 far；
2. 真实深度 → 仿真深度；
3. 真实深度 + 3 帧延迟；
4. 真实深度 + 水平翻转；
5. 真实深度 + 标定后的 crop/FOV；
6. 真实深度 + 无效值填 far。

哪一步“突然好了”，就是根因。

### Step 6：决策
- 契约问题 → 改代码，当天可验证；
- 噪声/分布问题 → 补 sim 噪声 + 重训 student（几天）；
- 相机硬件/安装问题 → 换安装位/加遮光/换相机（先做，不要硬训）。

---

## 10. 如果确认是策略鲁棒性：训练侧怎么补

### 10.1 噪声模型（按真实统计，不要拍脑袋）
参考 InstinctLab 的 noise pipeline，至少覆盖：

- **holes / dropout**：按距离、反光度、入射角采样无效概率；
- **飞点/边缘膨胀**：深度不连续处按概率生成前景/背景混合值；
- **stereo too close**：小于最小距离的区域整块无效；
- **sky artifact**：远处（>2 m）偶发大块错误值；
- **blur**：3×3 Gaussian，模拟振动/滤波；
- **depth-dependent Gaussian**：`σ(d) = a + b*d^2`（双目误差随距离平方增长）；
- **latency**：随机 0–6 帧延迟，或按分布采样；
- **dead frame**：整帧无效/重复，持续 0.5–1.5 s；
- **blind spot**：固定区域无效（镜头脏污/支架遮挡）。

### 10.2 域随机化
- 相机外参：位置 ±1–2 cm，俯仰/偏航 ±2–3°；
- FOV：±3°；
- depth scale：±2%；
- clip 范围：near/far 各 ±20%；
- 安装高度：±2 cm（G1 不同版本差异）；
- 光照/纹理：如果仿真支持，随机材质反光度。

### 10.3 训练结构
- **Teacher-student**：teacher 用 height_scan + 特权速度；student 用 proprio history + depth history；
- **Asymmetric actor-critic**：critic 可以用特权信息，actor 不行；
- **Depth encoder**：小型 CNN（或冻结的预训练 backbone），输出 latent 与 proprio 拼接；
- **History**：depth 3–8 帧，proprio 5–8 帧；训练时随机 skip/delay；
- **Normalization**：用固定统计量，不要把 BatchNorm 放在部署路径上（小 batch/域偏移会炸）；优先 GroupNorm/LayerNorm；
- **Export**：ONNX 输入名/形状固定，部署端做 shape check；Jetson 上用 TensorRT/ONNX Runtime 实测延迟。

### 10.4 评价协议
- 先在 sim2sim 里用**真实深度回放**评估，而不是只用 sim 深度；
- 指标：成功率、平均速度、最小离障碍距离、depth age p95、invalid ratio；
- 每次改动只变一个因素，记录对照。

---

## 11. 安全与降级

- **Watchdog**：depth 超过 `max_age_ms` 未更新 → 降速/切盲走/damping；
- **Invalid ratio**：连续 N 帧 > `max_invalid_ratio` → 降速/停；
- **Shape/encoding 检查**：启动时校验，不匹配直接退出；
- **限速**：第一次上楼梯用 0.3–0.5 m/s，有人在旁保护；
- **吊架**：先吊架验证站立/踏步，再落地；
- **急停**：不要只依赖 ROS service，确认机器人本体急停可用；
- **日志**：每次实验录 rosbag（depth、camera_info、joint_states、imu、cmd_vel、policy action）。

---

## 12. 关键数值对照（便于快速核对）

| 项目 | 相机/安装 | 网络输入 (H×W) | 有效 FOV | clip (m) | 时序 |
|---|---|---|---|---|---|
| PHP / Holosoma | G1 29DoF + D435i，约 27° 下俯 | 58×87 | 约 87°×58° | 0.3–3.0 | 延迟 3–4 帧，buffer 6 |
| Isaac Lab G1 Visual | G1 29DoF + 胸部 D435i | 38×64 | 87.0°×58.8° | 3.0 | 3 帧 depth，50 Hz |
| InstinctLab / Hiking | G1 29DoF + 头部 RealSense | 36×64 | 89.51°×58.29° | 0.1–2.5 | 8 帧，skip 5，delay 0–1 |
| Unitree `unitree_sim_isaaclab` | G1 头部双目（标定） | 640×480 原始 | 由标定决定 | 由配置决定 | 仿真相机 |
| Holosoma `g1-29dof-depth-d435i` | D435i 头部 | 58×87 | 约 87°×58° | 0.3–3.0 | `frame_delay_ms` 可配 |

> 注意：表中的 FOV 是“训练时有效 FOV”，不是相机标称 FOV。crop 之后的有效 FOV 才是关键。

---

## 13. 参考链接

### 官方
- Unitree G1 depth camera：<https://support.unitree.com/home/en/G1_developer/depth_camera_instruction>
- `unitree_sim_isaaclab`：<https://github.com/unitreerobotics/unitree_sim_isaaclab>
- `uni_calib`：<https://github.com/unitreerobotics/uni_calib>
- `unitree_ros2`：<https://github.com/unitreerobotics/unitree_ros2>
- Isaac Lab G1 Visual Locomotion：<https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/07_g1_sim2real/training_and_deploying_a_g1_visual_locomotion_policy.html>

### 社区/学术
- PHP：<https://github.com/amazon-far/php_parkour>
- Holosoma：<https://github.com/amazon-far/holosoma>
- Holosoma sim-to-sim depth：<https://github.com/amazon-far/holosoma/blob/main/src/holosoma_inference/docs/workflows/sim-to-sim-depth-locomotion.md>
- InstinctLab：<https://github.com/project-instinct/InstinctLab>
- Hiking in the Wild：<https://project-instinct.github.io/hiking-in-the-wild/>
- `instinct_onboard`：<https://github.com/project-instinct/instinct_onboard>
- `rl-wbc-g1-stairs`：<https://github.com/mlandergan/rl-wbc-g1-stairs>
- `g1_sim_to_real`：<https://github.com/nepyope/g1_sim_to_real>
- `hiking-in-the-wild-isaaclab3`：<https://github.com/Nagato-Yukii/hiking-in-the-wild-isaaclab3>
- `unitree_g1_bridge_navigation`：<https://github.com/zhangyuyu2023/unitree_g1_bridge_navigation>
- `LP-NavOA`：<https://github.com/shenqiqishi/LP-NavOA-code>

---

## 附录 A：最小日志字段

每次实验至少记录：

```
timestamp, frame_id, depth_seq, depth_stamp, policy_step,
depth_age_ms, depth_fps, invalid_ratio, near_sat_ratio, far_sat_ratio,
depth_min, depth_p05, depth_median, depth_p95, depth_max,
rotate_deg, crop, out_hw, clip_m, invalid_fill, normalize,
action[29], joint_pos[29], joint_vel[29], imu_quat[4], imu_gyro[3],
cmd_vel[3], base_height_est
```

## 附录 B：常见“静默失败”

- `cv2.resize` 对 `uint16` 毫米图做插值 → 溢出/截断；
- `np.zeros` 初始化 depth buffer，第一帧没来就进 policy；
- ONNX 输入 shape 不匹配，runtime 自动 broadcast/补零；
- `image_rect_raw` 和 `image_raw` 混用，重复去畸变；
- 多线程读写同一块 depth buffer，读到半帧；
- ROS QoS 不匹配（best effort vs reliable），收不到帧但无报错；
- 时间戳用 `sensor_msgs` 的采集时间 vs 收到时间混用，延迟统计失真。
