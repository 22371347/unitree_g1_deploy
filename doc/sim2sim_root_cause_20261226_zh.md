# G1 C++ sim2sim 视觉策略成功率差异：根因定位与验证报告

- 日期：2026-12-26
- 机器：`lab-4090`（RTX 4090，C++ MuJoCo 3.3.6；按 `user.md` 使用 NVIDIA PRIME）
- 范围：`llp / yf / yz / zx / dx` 五个视觉策略
- 对照包：`~/下载/G1_A_RC1_SIM.zip`（yz）、`~/下载/depth.zip`（yf）、
  `~/下载/G1_new_URDF_training_review_20261208 (1).zip`（dx）
- 结论先行：**不能把这轮差距归因成单一的“策略泛化不足”。**
  视觉链路/仿真契约中有若干**已复现、可量化**的错误；其中最容易让*所有*深度策略一起崩的是
  GPU/PRIME 下隐藏深度 GL 上下文被禁用。修掉这些之后，`dx` 的 22 s 名义越障已经通过；
  `yz` 明显改善但尚未复现组员的 72/72；`yf` 不再一进入就倒，但还停箱前；
  `llp` 仍受已知的 31-body/命令/plant 问题限制。剩余差距里有**真实策略鲁棒性不足**，
  也有**训练/组员 Python 仿真与 C++/实机的 plant、碰撞模型、时序不一致**，不能混为一谈。

---

## 0. 最短结论表

| 策略 | 你看到的差距，已确认的直接原因 | 验证结果 / 当前状态 |
|---|---|---|
| **llp (D51)** | ① 纯倾角保护误触发（见下）；② C++ 默认 40-body split，训练是 merged 31-body；③ 策略对 armature/action delay/起点/深度延迟本身敏感；④ C++ 深度噪声比训练弱 | `config_d50_vault` 倾角阈值 1.2→2.0 后，D51 full route 0/3→2/3；剩 1/3 是物理摔倒，不是 Passive。仍未上机，见 §3.1 |
| **yz** | **`projected_gravity` 必须是 torso_link 系，C++ 用了 pelvis**；另：训练模型是 40-body、手部球 0.0204 m、足底摩擦 0.6、箱摩擦 0.9、position 伺服，C++ 原来用的是 30-body/无手球/1.0 摩擦/explicit PD | torso 修复后 C++ 能过箱，但仍非 72/72；参考 Python 换 explicit torque 也能过，说明**不是 explicit 本身**，剩余在 C++ 模型/碰撞/时序集成。见 §3.3 |
| **yf** | **深度归一化错了：不是 pm0.5，A/B 指向 `(d-0.3)/2.7 ∈ [0,1]`**；另外 ONNX 是 `model_7700`，deploy.yaml 写 `model_4000`，checkpoint 对不上；训练延迟 3~4 控制步，C++ 原来按相机帧/0 帧做；纯倾角保护 1.55 已提到 2.0 | 修复归一化后不再秒倒；当前 `-o yf` rev1+01+d3 停在箱前（x≈1.75），**不触发 bad_orientation**；早期 position/手球实验的 bad_orientation 发生在骨盆 z≈0.08–0.15 m（真实摔倒），不是高姿态误触发。见 §3.4 |
| **zx** | 2026-12-24 已定位：本机默认 llvmpipe + PRIME 下隐藏深度上下文全部失效；viewer FPS 与策略频率不同源 | 已有修复与 A/B 证据；本次再次确认 GL 修复后 PRIME 深度可用。见 §2/§3.2 |
| **dx** | ① 训练深度延迟 3~4 个**控制步**，C++ 没加；② `--cmd 1 0 0` 没有训练 world +X 的 yaw 纠偏；③ 旧场景 30-body、无手部接触球；④ 策略 sim-time 与深度相机 wall-time 混用 | 改为 rev1+0.055 m 手球、`command_mode: world_x`、延迟 3 控制步、**策略与相机都 sim-time** 后，22 s 名义运行通过：`xmax=24.85 m, zmin=0.689 m, up_min=0.410`。见 §3.5 |

---

## 1. 方法与口径

- C++：`simulate/build/unitree_mujoco` + `deploy/robots/g1/build/g1_ctrl`，headless、50 Hz trace。
- 参考：yz 包自带 `tests/course.py` + `course.mjb`（MuJoCo 3.11.0）；dx/yf 用包内
  `deploy.yaml`、`deploy_spec.json`、ONNX metadata 和证据 JSON。
- 单变量优先：
  - yz：把参考 `course.py` 的 `LowState` 四元数从 torso 换成 pelvis，只改这一项；
  - yf：只改 `depth_norm`（pm0.5 / 01 / div3）与延迟；
  - dx：逐项加/减模型、手球、延迟、命令、时间基准。
- **所有单次结果都不是统计结论**。组员 yz 的 72/72、dx 的 30/32 + 45/48 是统计；
  本报告 C++ 主要是 nominal 单例/少量重复，用于定位，不用于给出最终成功率。
- 验证日志在 `logs/`（被 `.gitignore` 忽略），例如：
  - `/home/buaa/g1_deploy/logs/final_dx/`
  - `/home/buaa/g1_deploy/logs/eval_yz_refplant_both_1/`
  - `/home/buaa/g1_deploy/logs/eval_yf_*`
  - 双机报告：`/home/buaa/g1_compare/CROSS_MACHINE_TEST_REPORT_2026-12-24_zh.md`

---

## 2. 所有深度策略共用的第一颗雷：PRIME 下深度 GL 上下文被禁用

### 2.1 现象

`~/g1_deploy/user.md` 明确设置：

```bash
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
```

而 `simulate/src/depth_camera.cc` 原来在隐藏离屏窗口创建前写：

```cpp
glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_FALSE);   // <-- PRIME 下 GLXFBConfig 选择失败
glfwWindowHint(GLFW_DEPTH_BITS, 24);
```

在混合显卡 + PRIME 下，第二个 GLFW 上下文创建失败，日志是：

```text
GLX: Failed to find a suitable GLXFBConfig
[depth_camera] WARNING: failed to create offscreen GL context; depth disabled
```

结果是 **所有 GL 深度流被静默禁用**。`State_*` 仍然显示 `depth_attached=1`，但 shm 是全 0
或未被有效写入；策略看到全“贴脸/无效”深度，几乎必然失败。2026-12-24 的
`CROSS_MACHINE_TEST_REPORT` 已实测：PRIME + 原代码时 `depth mean=0 / invalid=1.00`，
机器人 10 s 内倒地；删除 `GLFW_DOUBLEBUFFER=FALSE` 后，GPU 渲染恢复、深度正常、
策略 50 Hz、20 s 稳定。该补丁当时只放在对比 worktree，**主工作区仍有此 bug**。

### 2.2 本次处理

已把该 hint 删除（保留双缓冲），保留离屏上下文“只渲染不 swap”的语义。
修复后 PRIME 下日志恢复为：

```text
[depth_camera] offscreen GL context created (106x60)
[depth_camera] stream 'yz_depth_shm' ... ready
```

**这是“多个视觉策略一起明显变差”最可能的共同根因。**
单独修它不能解决 yz/yf/dx 的契约问题，但不修它，后面的 A/B 全部会被“深度全失效”污染。

### 2.3 建议加的启动自检

- 启动时打印 `GL_RENDERER`，若是 `llvmpipe` 或 `depth disabled` 直接 warning；
- 进入任何深度策略前检查 shm 首帧的 `valid_ratio`、`min/mean`，避免 `depth_attached=1` 造成假阳性；
- 把 `depth mean/invalid/far%` 写进每次评测摘要。

---

## 3. 分策略定位

### 3.1 llp（D51）

当前 `deploy/robots/g1/config/policy/llp/exported/policy.onnx` sha256
`0307f9e8...` 是 **D51 model_12000**，不是 D50/C2。

已经确定的、会直接改变越障率的部署差异：

1. **模型**：训练资产是 merge 后的 31-body（逐关节 armature、passive damping/friction=0），
   C++ 默认 `scene_g1_rev1` 是 40-body split。之前实验：
   - helper 31-body + 逐关节 + `--wait-fresh-lowstate`：2.5 m 12 s **3/3 过箱未倒**；
   - 40-split rev1（同 C++ 口径）：过箱后倒（x≈9.14，z_min≈0.386）；
   - 同一个 rev1 资产放回 helper 也过箱后倒，说明是**模型/plant**，不是 C++ controller 独有。
2. **命令/路线**：D50/D51 的评测口径是 `command_mode: constant` + `FRAME=body` +
   A_YAW=0.8 + switch 起点 2.5/4.0 m + 过箱切回 loco。`config_llp.yaml` 的
   `world_x`/`pass_x` 是 C2 旧口径，不是 D50/D51 评测口径；
   D51 请用 `config_d50_vault.yaml` 和 `-o llp_train --init-pose init_pose_llp_switch2p5.yaml`。
3. **post-vault**：C++ 已实现完整 post-vault，但 D51 full route 仍 0/3 stable（前期报告）。
   **2026-12-26 追加（用户提出“倾角过大自动 Passive”后核实）**：
   `config_d50_vault.yaml` 原来写的是 `bad_orientation_limit: 1.2`，而 D50 训练/评测的摔倒
   条件是「倾角>1.2 rad **且** 骨盆高度<0.45 m」；C++ 侧没有高度项，是**纯倾角**检查，
   于是上箱峰值约 86°(1.5 rad)、高度约 0.8 m 时会被误判成摔而切 Passive。
   **已改为 2.0**（与 `config_llp.yaml` 及 README 的“纯倾角留裕量”一致）。
   修后 D51 full route 3 次（`-o llp_train`, switch2.5, 12 s）：
   - rep1：x_fin=14.71 m, z_min=0.687 m, up_min=0.432（通过）
   - rep2：x_fin=9.48 m, z_min=0.059 m, up_min=-0.060（物理摔倒，**日志无 bad_orientation / 无 Passive**）
   - rep3：x_fin=16.95 m, z_min=0.689 m, up_min=0.424（通过）
   即 **0/3 → 2/3**；剩下的 1/3 是过箱后的物理/plant 鲁棒性，不再是倾角保护误触发。
   日志：`logs/eval_d51_full_after_tilt2p0{,_2,_3}/`。
4. **策略自身鲁棒性确实不足**：D52 报告里 D51 的部署域测试：
   clean crossed/stable 96.5/92.6%，完整部署域 57.2/46.1%，`armature×0.5` stable 4.7%，
   `delay1` stable 46.1%，`start_y0.2` 63.6%。这些不是 C++ 配置能修掉的。
5. **C++ 深度噪声比训练弱**（σ、block dropout、噪声/延迟顺序不同），会高估成功率。

**结论**：llp 的“C++ vs 组员 Python”差距是**模型/命令/plant/时序**与**策略鲁棒性**的叠加。
当前默认 D51 不应直接用于 vault 实机。先按前期报告把 31-body、命令、full route、
深度噪声对齐，再谈策略泛化；单独改阈值或加一次测试没有意义。

### 3.2 zx

2026-12-24 双机报告已经给出完整结论：

- 本机默认 GL 是 Mesa `llvmpipe`，viewer 只有约 10 fps；组员端 NVIDIA 1280×720 约 60 fps；
- 本机设 PRIME 后，**原代码会把隐藏深度上下文弄坏**，策略深度全 0 并倒地；
- 删除 `GLFW_DOUBLEBUFFER=FALSE` 后，本机 1280×720 约 59 fps，深度正常，50 Hz 策略、
  20 s 稳定；
- viewer FPS 不是 policy Hz。本机 llvmpipe 时 `sim_rate≈0.95`、`policy_hz≈50`，
  肉眼看到的慢主要是显示刷新。

zx 本身在双机对比里已经站住；本次没有新增 zx 问题。保留：
`--start-state Zx --sim-time-sync`，并使用 zx 的 sim-time proxy 深度。
**需要确认主工作区已经包含 GL 修复**。

### 3.3 yz（G1_A_RC1）

#### 已证实根因：投影重力坐标系

yz 的 `model_23000_v1_96.json` / `dst96_res6_a7it40.json` 明确写：

```json
"projected_gravity_frame": "torso_link"
```

它的参考 Python 仿真（`tests/course.py`）构造 `LowState` 时：

```python
d.xquat[b.torso]          # 姿态用 torso_link
d.sensordata[b.gyro:...]  # 角速度用 pelvis IMU
```

而 C++ `State_Yz` 原来用的是：

- `art->data.projected_gravity_b`（pelvis）；
- 反馈四元数 `art->data.root_quat_w`（pelvis）；
- heading 也是 pelvis yaw - waist_yaw。

**只把参考 Python 的 torso quat 换成 pelvis，其它全不变**，结果：

- 正常（torso）：越箱通过，x=12.598，z_min=0.591，trigger 87/189/406；
- 换成 pelvis quat（仅这一项）：278 步倒，x≈1.061，z≈0.491，trigger 87/189 后倒。

这与 C++ 的失败形态几乎一致。已把 `State_Yz` 改为：
`root_quat_w * R_z(waist_yaw) * R_x(waist_roll) * R_y(waist_pitch)`，
policy 的 gravity、feedback 四元数、heading yaw 全部用 torso；
`base_ang_vel` 仍是 pelvis（与参考一致）。

#### 第二个模型/契约问题

yz 的 `course.mjb` 还告诉我们，训练用的不是仓库旧的 `scene_g1`：

- 40-body，torso mass 6.78（旧 `scene_g1` 是 30-body、torso 7.818）；
- 手部有 0.04 m 碰撞球（左/右 hand body local `(0.0204,-0.006,0)`）；
- 足底球 friction 0.6 / priority 1；地板 1.0；箱 0.9；
- **position 伺服**（`kp/kv` 与 LowCmd 200 Hz + 前馈），不是 explicit torque。

本次已把 `-o yz` 切到：
`scene_g1_rev1_handsphere_yz_contact.xml`（40-body + 0.0204 m 手球 + 0.6/0.9 接触参数），
并把 torso 修复编进 `State_Yz`。

#### 还没有闭环的部分

- 参考 yz 只换到 **explicit torque**（同一 `course.mjb`、无 DDS、单进程）也能全场通过：
  `x=12.622, z=0.777, zmin=0.597, trigger 86/188/406`。
  所以“explicit 扭矩本身”不是根因。
- C++ 用显式 torch 扭矩（`config_yz` 的 mode 1）时好时坏；
  用训练同款 position/compiled gain 时，在 C++/DDS 集成中会 QACC NaN
  （即使已加 torso、sim-time、fresh lowstate、depth-sim-time、3.11.0 也一样）。
- 结论：torso 修复是**必要且已证实**的；剩余问题是
  **C++ 的模型碰撞集/plant/控制集成**（包括与组员单进程 Python 不同的 DDS 时序和
  碰撞几何），加上策略本身对此敏感。
  目前 **不能拿 C++ 单次“过箱”当 yz 可上机依据**，也还不能说已经复现 72/72。
- 当前 `-o yz` 默认（rev1 + 0.0204 m 手球 + 0.6/0.9 接触 + `config_yz` explicit + wall/PRIME）
  12 s 名义运行：`xmax=1.705 m, zmin=0.059 m`，trigger 89/191/309/448/563 后倒。
  旧 `scene_g1`（30-body，torso 7.818）曾有单次“过箱”，那是**错误模型下的假阳性**，
  不能作为训练/实机依据。
- **倾角保护核查（2026-12-26）**：`config_yz.yaml` 的 `bad_orientation_limit` 是 **0（关闭）**，
  `State_Yz` 默认也是 0，只有显式 >0 才注册；启动日志现在是
  `[State_Yz] bad_orientation check DISABLED (limit=0.00 rad)`。本次失败日志没有
  `bad_orientation`、没有 `Change state from Yz to Passive`。而且一次 nominal 通过时
  **最大倾角约 80.8°(1.41 rad)**；当前失败运行最大倾角 115.8°(2.02 rad) 仍未触发 Passive。
  所以 **yz 不是这个原因**；反过来，纯 1.2 rad 保护会误杀 80.8° 的合法上箱动作。
  若你看到 yz 的 `bad_orientation`，请核对实际加载的 `config_yz.yaml`/二进制或状态
  （`State_Yf` 1.55、`config_d50_vault` 现为 2.0、`State_Wbc` 硬编码 1.0、`State_Php` 缺省 1.0）。
  已把 yz 的检查（仅在未来显式启用时）改为使用 **torso** gravity，与 policy 同源；
  默认仍关闭。

### 3.4 yf（depth.zip / depth4000）

#### 已证实根因：深度归一化猜错了

原配置注释写“原包未写明公式”，默认用了 PHP/holosoma 的
`clip(0.3,3.0) → (d-0.3)/2.7 - 0.5`（pm0.5）。

做了只改归一化的 A/B（同一 ONNX、同一场景、同一显式 PD）：

| depth_norm | 结果（8 s 名义） |
|---|---|
| `pm0.5` | 1 s 内倒（x≈0.32） |
| `div3` | 倒（x≈1.86） |
| **`01`** | **稳定行走，x≈1.75，up_min≈0.82** |

所以 `01`（`clip(0.3,3.0)` 后 `(d-0.3)/2.7`，值域 [0,1]）是有用口径；
原 pm0.5 足以让策略一进入就倒。已把 `State_Yf` 默认/`config_yf.yaml` 改为 `01`。

#### 深度延迟

ONNX metadata 和 deploy.yaml 都写“训练延迟 3~4 个控制步”。
`State_Yf` 原来按“相机帧”去重延迟：yf 相机 30 Hz、策略 50 Hz，3 个相机帧约 100 ms，
而不是 3 个控制步 60 ms。已改成每个策略步推进 buffer、取 `-1-delay` 的控制步语义。

但当前交付 checkpoint 下：

- `01 + delay=0`：进入后能站/走，停在箱前（x≈1.69，箱近边≈1.95），up≈0.88；
- `01 + delay=3`：**当前 `-o yf`（rev1、显式、01、3 步）8/15 s 停在箱前（x≈1.75, z_min≈0.728），
  不触发 `bad_orientation`**；早期用 position/手球/旧场景的 `01+d3` 实验会倒，不能混为当前默认。
- 换手球、换 old/rev1、condim=1/3，都没有解决“停在箱前”。

#### checkpoint provenance

`params/deploy.yaml` 写 `source_checkpoint: model_4000.pt`
（sha256 `fc12b60f...`），但实际 `exported/policy.onnx` 的 ONNX metadata 写
`source_checkpoint: model_7700.pt`（sha256 `9eaa89ab...`）。
**这是目前最需要 yf 确认的事项**：他自称 Python sim2sim 成功时到底用的是哪个
checkpoint/导出？如果用的是 4000，而交付的是 7700，那么“C++ 过不了”根本不是同一个策略。
在确认前，不能把 yf 的 C++ 在箱前停住直接判为 C++ 链路问题，也不能判为泛化问题。

**结论**：yf 的“进入即倒”是归一化 bug（已修）；但“到箱前不越”尚未闭环，
优先让 yf 提供训练/验证同 checkpoint、同 `position_servo` 设置和 3~4 深度延迟的原始 runner。

**倾角保护核查（2026-12-26，用户反馈“yf 上箱自动 Passive”）**：
- yf deploy.yaml 的 `max_orientation_angle=1.55`，C++ `State_Yf` 是纯倾角检查（无骨盆高度项）；
  已把 `config_yf.yaml` 和代码兜底从 1.55 提到 **2.0 rad**，并加启动日志
  `[State_Yf] bad_orientation check enabled (limit=2.00 rad)`。
- 但当前默认 yf（`-o yf`, rev1, 01, delay3, 显式）实测 **1.55/0/2.0 三种阈值都没有
  触发 bad_orientation**，只是停在箱前（x≈1.75, z≈0.74, max tilt≈31°）。
- 之前 yf 的 `bad_orientation` 日志来自 **position 伺服/手球/旧场景实验**，触发时
  骨盆 z≈0.08–0.15 m（实为摔倒后），不是“高姿态上箱”误触发。把阈值提高只能让
  Passive 晚一点发生，不能修 yf 的 position plant/checkpoint。若你的 yf 日志触发时
  骨盆 z 仍然 >0.5 m，请把该行和 trace 发我，我再按“倾角+高度”复合条件改。

### 3.5 dx（G1_new_URDF_training_review / G1Depth 24801）

这是本次唯一把名义链路完整跑通的。

#### 训练契约（从包内证据）

- 观测：5×96（velocity_command 3、projected_gravity 3、base_ang_vel 3、
  joint_pos_rel 29、joint_vel 29、last_action 29）+ 深度 latent 32 = 512；
- 深度：106×60 光轴 z，10 Hz 采集，**深度延迟 3~4 个控制步**；
- 动作：29 维 q_target = default + action；
- 命令：**世界 +X 1 m/s，机体系 + yaw 纠偏**（`body_command_from_quaternion`）；
- 机器人：新 URDF（torso 6.78），手部 0.055 m 接触球；
- 证据：MuJoCo 标准初态可越箱并走满 22 s；最高噪声+推搡 4/5 完成。

#### C++ 逐项 A/B

| 条件 | 结果 |
|---|---|
| 旧 `scene_g1` / 无延迟 / `--cmd 1 0 0` | 过箱后倒（x≈9.76，z_min≈0.084） |
| rev1 + 手球 / 无延迟 | 过箱后倒（x≈10.11，z_min≈0.092） |
| 旧场景 / 延迟 3 / 策略 sim-time + 相机 wall | 倒（x≈8.65） |
| rev1 无手球 / 延迟 3 | 倒（x≈8.94） |
| rev1 + 手球 condim=3 / 延迟 3 | 倒（x≈8.03） |
| **rev1 + 手球 condim=1 / 延迟 3 / world +X / 策略与相机都 sim-time + fresh lowstate** | **通过**：n=1072，xmax=24.85，zmin=0.689，z_final=0.724，up_min=0.410 |
| 仅 `--cmd 1 0 0`（stick 固定机体系） | 失败。它没有 world +X 的 yaw 纠偏，不是训练验收命令 |

启用的修复：

- `State_G1Depth` 增加深度 **3 个控制步**延迟；
- 默认 `command_mode: world_x`，并把 `world_x` 优先级放到 `--cmd` 之上；
- `-o dx/g1depth` 改为 40-body + 0.055 m 手部球模型；
- 增加 `--sim-time-sync` / `--wait-fresh-lowstate` / `--depth-sim-time` 配套时间基准。

**最终建议命令（已验证名义通过）**：

```bash
cd ~/g1_deploy
./simulate/build/unitree_mujoco -o dx \
  --init-pose simulate/init_pose_llp.yaml --headless --depth-sim-time

# 另一终端
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_dx.yaml --start-state G1Depth \
  --sim-time-sync --wait-fresh-lowstate --duration 22
```

（`config_dx.yaml` 现在默认 `command_mode: world_x`；不要再用 `--cmd 1 0 0` 去评估训练口径。）

---

## 4. 第二个共性时序坑：策略 sim-time 与深度相机 wall-time

C++ 里策略前的 `--sim-time-sync` 只用仿真时间驱动策略；此前**深度相机仍按 wall clock
渲染**。两者在 sim_rate≠1 时频率比会被扭曲：

- 训练：相机 10/30 Hz **sim time**、策略 50 Hz **sim time**；
- 错误组合：策略 50 Hz sim、相机 10 Hz wall → sim_rate≈0.95 时相机实际约 9.5 Hz sim，
  每策略步的相机帧比例与训练不一致；
- 正确组合：**两者都 sim-time**，或两者都 wall（都 wall 时相对比例一致，但会受
  CPU/GL 抖动影响）。

本次加了 simulator 参数 `--depth-sim-time`。dx 的对照很直观：
同一模型/命令/延迟下，策略 sim-time 但相机 wall → 倒；策略+相机 sim-time → 通过。
**因此推荐**：

```bash
./unitree_mujoco ... --headless --depth-sim-time
./g1_ctrl ... --sim-time-sync --wait-fresh-lowstate
```

注意：zx 的 `zx` 深度是专门的 sim-time proxy，不受这个开关影响，原本就应配
`--sim-time-sync`。

---

## 5. 已应用的代码/配置改动

| 文件 | 改动 |
|---|---|
| `simulate/src/depth_camera.cc` | 删除 PRIME 下致命的 `GLFW_DOUBLEBUFFER=FALSE`；增加按 `d->time` 调度的 sim-time 深度捕获（默认关闭） |
| `simulate/src/depth_camera.h`、`param.h`、`main.cc` | 新增 `--depth-sim-time`；`-o dx/g1depth` 改用 rev1+手球场景；`-o yz` 改用 rev1+yz 手球+接触参数场景 |
| `deploy/robots/g1/src/State_Yz.cpp` | `projected_gravity`/反馈/heading 改用 torso_link；支持 sim-time 与 `--wait-fresh-lowstate` |
| `deploy/robots/g1/src/State_G1Depth.cpp/.h` | 深度 3 控制步延迟；`world_x` 优先级高于 `--cmd`；支持 sim-time / fresh lowstate |
| `deploy/robots/g1/src/State_Yf.cpp` | 深度归一化默认 01；深度延迟改为控制步语义 |
| `deploy/robots/g1/config/config_yf.yaml` | `depth_norm: 01`，`depth_delay_frames: 3` |
| `deploy/robots/g1/config/config_dx.yaml`、`config_g1depth.yaml` | `command_mode: world_x`，`depth_delay_frames: 3` |
| `src/assets/.../g1_29dof_rev1.xml` | 增加 d435i/g1depth 相机（供 rev1 场景给 yz/dx 使用） |
| 新增场景/模型 | `g1_29dof_rev1_handsphere.xml`（dx 0.055 m 手球）、`g1_29dof_rev1_handsphere_yz_contact.xml`（yz 0.0204 m + 0.6/0.9 接触参数）、`g1_29dof_rev1_posyz_contact.xml`（yz 参考 position 伺服诊断）、对应 scene |

诊断性遗留（默认关闭）：

- `--position-servo`：要求 MJCF 本身是 `<position>` 执行器，bridge 只送 `q`/前馈，
  用于复现组员 position_servo 的 Python sim2sim。yz 目前用它仍不稳定，
  **不要用于实机决策**。
- yz 的 `g1_29dof_rev1_posyz_contact.xml` 是这份诊断的同款模型。

---

## 6. 归因结论：哪些是“策略泛化”，哪些是“sim2sim 链路”

1. **初始大规模变差，主因是链路/契约错误，不是先验的“策略泛化不足”**：
   - PRIME 深度 GL 上下文失效（所有策略共性）；
   - yz 投影重力系用错、模型/接触参数不对；
   - dx 深度延迟/命令/模型/时间基准不对；
   - yf 深度归一化猜错；
   - llp 40-split/命令/plant 未对齐。
2. **但修完链路后仍存在真实的策略鲁棒性差距**：
   - yz 的 torso 修复后，C++ 仍不能稳定复现 72/72；参考 Python 同策略、explicit torque、
     同模型却能过，说明**组员 Python 成功本身不能外推到 C++/实机**，C++ 的碰撞模型/plant/
     DDS 集成是第二道鸿沟；
   - yf 交付 checkpoint 与配置不一致，且策略在 correct 3 步延迟下明显退化；
   - llp 的 D51 部署域测试中 `armature×0.5`、1 步动作延迟、起点扰动、深度延迟都大幅掉点。
     这是训练 DR 没覆盖部署域，属于**真实策略泛化不足**；
   - 训练/组员 Python 多是 position 伺服/Isaac，而 C++ 默认 explicit torque + MuJoCo
     3.3.6 + 30/40-body 近似碰撞；**“Python 能过”不等于“实机能过”**。
3. **可执行的判断标准**：先让每一条链路同时满足
   （a）GL 真实硬件上下文、（b）同一模型/同一碰撞集、（c）同一观测/深度契约、
   （d）策略与相机同一时间基准、（e）3~5 次 nominal + 训练分布统计。
   之后剩下的成功率差距，才能归因给策略泛化或训练。

---

## 7. 建议的下一步顺序

1. **先修 GL 并加自检**（对 llp/zx/dx/yf/yz 都是必要条件）。确认 `GL_RENDERER` 不是
   `llvmpipe`、深度首帧 `invalid<30%`、`min/mean` 合理。
2. **dx**：按 §3.5 的命令，连续跑 5 次 nominal + 3 个随机起点/2 个延迟档，确认统计；
   再用组员的新 URDF 精确碰撞（不只是手球）替换 C++ 的 rev1 近似。
3. **yz**：
   - 保留 torso_link 修复；
   - 把 `course.mjb`（或它来源的完整 URDF）导入 C++，精确匹配其碰撞集、摩擦、手球，
     而不是用 `g1_29dof_rev1` 近似；
   - 用 position 伺服 + 单进程/同步路径核对 C++ 与 `course.py` 的 72 例；
   - 在未达到 72/72 前不要在实机上放开 vault。
4. **yf**：让 yf 确认 `model_4000` vs `model_7700` 哪个是成功 sim2sim 的权重，
   并给同口径的 runner/深度延迟；C++ 侧保留 01 归一化、3~4 控制步延迟。
5. **llp**：按前期报告，用 31-body merged 训练资产 + `config_d50_vault` + switch 2.5/4.0
   + full post-vault；D51 的 `armature×0.5`/delay/起点是训练域问题，不是再加一个 C++ 参数能解决；
   不建议直接上实机。
6. **zx**：保持现有修复，继续用真实 GL/固定窗口做 A/B；不要把 viewer FPS 当 policy Hz。
7. **CI/验收**：每次策略准入同时检查深度有效、观测维度/哈希、相机/策略时间基准、
   nominal 3~5 次 + 训练分布统计，禁止单次“过箱”作为准入。

---



---

## 附录 A：yz 参考 A/B 的可复现改法

解压 `~/下载/G1_A_RC1_SIM.zip` 到任意目录，安装 `requirements-sim.txt`
（Must have `mujoco==3.11.0`），然后：

**A.1 只把 torso 换成 pelvis（torso 消融）**

在 `tests/course.py` 的 `run()` 里，把

```python
d.xquat[b.torso],
```

改成

```python
d.xquat[1],        # 1 = pelvis body id
```

其余不动，运行 `python tests/course.py`。这就是报告中“278 步倒”的来源。

**A.2 只把 position 伺服换成 explicit 力矩（actuator 消融）**

加载 `course.mjb` 后：

```python
for i in range(m.nu):
    m.actuator_gaintype[i] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_gainprm[i, 0] = 1.0
    m.actuator_biastype[i] = mujoco.mjtBias.mjBIAS_NONE
    m.actuator_biasprm[i, :] = 0.0
```

主循环里把

```python
d.ctrl[b.actuators] = q
m.actuator_biasprm[b.actuators, 0] = tau
```

改成

```python
torque = np.asarray(tau) + c.KP * (q - d.qpos[b.qpos]) - c.KD * d.qvel[b.dof]
d.ctrl[b.actuators] = torque
```

并删掉文件顶部“position actuator gain==KP / bias==KD”的两个 assert。
该 explicit 版本 nominal **通过**（x=12.622，z=0.777，trigger 86/188/406）。
这证明 explicit 扭矩本身不是 yz 失败的唯一根因，C++ 侧还混入了模型/碰撞集/
DDS/时序差异。

**A.3 dx 参考证据**

`G1_new_URDF_training_review_20261208/05_Evidence/` 下已有：
- `eval_24801_clean.jsonl`（标准初态 30/32 等）
- `noise_push_final.json`（MuJoCo 成功样本，手部接触力峰值 ~1508 N）
- `deployed_model_contract.json`（5×96+32、10 Hz、延迟 3~4 控制步）
- `isaac_control_contract.json`（box/world material、armature、effort limit）

本文 C++ 的延迟、model、command、timebase 修复均对照这些字段。


## 附：关键证据

- 双机 GL/FPS/PRIME 报告：
  `/home/buaa/g1_compare/CROSS_MACHINE_TEST_REPORT_2026-12-24_zh.md`
- yz 参考包（本地）：
  `/tmp/pkg_yz/G1_A_RC1/tests/course.py`、`course_explicit.py`、`deploy/course.mjb`
  （原始 zip：`~/下载/G1_A_RC1_SIM.zip`）
- yz torso 单变量 A/B：`/tmp/yz_ref_ablate.py`（输出见报告正文）
- 本次主要日志：
  - `logs/final_dx/`（dx 最终通过）
  - `logs/final_yz_contact/`（当前 `-o yz` 默认：rev1+yz 手球+0.6/0.9 接触，explicit，12 s 仍未过）
  - `logs/eval_yz_refplant_both_1/`（yz 参考 position plant，C++ 里 QACC 不稳定）
  - `logs/eval_yz_explicit_contact/`（yz explicit + 接触参数，C++ 仍倒）
  - `logs/eval_d51_full_after_tilt2p0{,_2,_3}/`（D50 倾角阈值 1.2→2.0；full route 2/3 通过）
  - `logs/yz_guard_check/`（`bad_orientation check DISABLED (limit=0.00 rad)`）
  - `logs/yf_guard155_current/`, `logs/yf_guard200_current/`, `logs/yf_guard200_15s/`
    （当前 yf 1.55/2.0 均未触发，停在箱前；`logs/yf_ab2/d3/` 等旧 position 实验在 z≈0.09 才触发）
  - `logs/eval_yf_*`（yf 归一化/延迟 A/B）
- llp 历史报告：
  `/home/buaa/llp_data/handoff/G1_DEPLOY_SIM2SIM_REPORT.md`
  `/home/buaa/llp_data/handoff/LLP_DEPTH_LINK_REPORT.md`
  `/home/buaa/llp_data/handoff/D52_TRAINING_REPORT.md`
  `/home/buaa/llp_data/handoff/TEAMMATE_SIM2SIM_COMPARISON.md`
