# Unitree RL Mjlab


## ✳️ 概述

Unitree RL Mjlab 是一个基于 [mjlab](https://github.com/mujocolab/mjlab.git) 构建的强化学习项目，
使用 MuJoCo 作为物理仿真后端，当前支持 Unitree Go2, A2, As2, G1, R1, H1_2 和 H2 机器人。

Mjlab 结合了 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 的成熟高层 API 与 
[MuJoCo](https://github.com/google-deepmind/mujoco_warp) 的高精度物理引擎，
为强化学习机器人研究与 Sim-to-Real（仿真到实机） 部署提供了一个轻量化、模块化的框架。

<div align="center">

| <div align="center">  MuJoCo </div>                                                                                                                                           | <div align="center"> Physical </div>                                                                                                                                               |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/g1-velocity.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> | <div style="width:250px; height:150px; overflow:hidden;"><img src="doc/gif/g1-velocity-real.gif" style="width:100%; height:100%; object-fit:cover; object-position:center;"></div> |

</div>


## 📦 安装配置

安装和配置步骤请参考 [setup.md](doc/setup_zh.md)


## 🔁 流程概览

使用强化学习实现机器人运动控制的基本流程如下：

`训练` → `仿真验证` → `仿真到实机`

- **训练**: 在 MuJoCo 模拟环境中让机器人与环境交互，并通过奖励函数最大化学习策略。
- **仿真验证**: 加载训练好的策略进行回放，验证策略行为是否符合预期。
- **仿真到实机**: 将策略部署到物理机器人上，实现真实环境中的运动控制。


## 🛠️ 使用指南

### 1. 速度跟踪训练

运行以下命令进行速度跟踪训练：

```bash
python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096
```

多 GPU 训练：使用 --gpu-ids 扩展到多块 GPU：

```bash
python scripts/train.py Unitree-G1-Flat \
  --gpu-ids 0 1 \
  --env.scene.num-envs=4096
```

- 第一个参数(如 Mjlab-Velocity-Flat-Unitree-G1)为必选参数，确定要启用的训练环境。可选：
  - Unitree-Go2-Flat
  - Unitree-G1-Flat
  - Unitree-G1-23Dof-Flat
  - Unitree-H1_2-Flat
  - Unitree-A2-Flat
  - Unitree-R1-Flat

> [!NOTE]
> 更多有关详细说明，请参阅 mjlab 文档
> [mjlab documentation](https://mujocolab.github.io/mjlab/index.html).

### 2. 动作模仿训练

训练 Unitree G1 模仿参考动作序列。

<div style="margin-left: 20px;">

#### 2.1 准备动作文件

将准备好的 csv 格式的动作文件保存在 mjlab/motions/g1/ 目录下，执行下面的指令将其转为训练可用的 npz 文件：

```bash
python scripts/csv_to_npz.py \
--input-file src/assets/motions/g1/dance1_subject2.csv \
--output-name dance1_subject2.npz \
--input-fps 30 \
--output-fps 50 \
--robot g1 # g1 or g1_23dof
```

**npz文件默认保存路径为**：`src/motions/g1/...`

#### 2.2 训练

确保有可用的npz文件之后，执行以下指令进行训练：

```bash
python scripts/train.py Unitree-G1-Tracking-No-State-Estimation --motion_file=src/assets/motions/g1/dance1_subject2.npz --env.scene.num-envs=4096
```

可用任务:
  - Unitree-G1-Tracking-No-State-Estimation
  - Unitree-G1-23Dof-Tracking-No-State-Estimation

</div>

> [!NOTE]
> 有关动作模仿训练的详细说明，请参阅BeyondMimic 文档
> [BeyondMimic documentation](https://github.com/HybridRobotics/whole_body_tracking/blob/main/README.md#motion-preprocessing--registry-setup).

#### ⚙️  参数说明
- `--env.scene`: 仿真场景配置，包括环境数量（num_envs）、物理仿真步长、地面类型、重力、随机扰动等参数。
- `--env.observations`: 观测空间配置，控制训练时输入到策略网络的状态信息，如关节位置、速度、IMU等内容。
- `--env.rewards`: 奖励函数配置，定义每步训练时的优化目标。
- `--env.commands`: 控制命令配置，用于生成训练时随机或指定的速度 / 姿态 / 动作指令。
- `--env.terminations`: 终止条件配置，定义训练 episode 的结束条件。
- `--agent.seed`: 训练随机种子，用于结果复现，不同 seed 会导致策略略有差异。
- `--agent.resume`: 是否从上次中断的 checkpoint 继续训练。 设置为 True 时，会自动加载最近一次保存的 .pt 模型文件。
- `--agent.policy`: 策略网络结构配置，例如 MLP 层数、隐藏维度、激活函数等。
- `--agent.algorithm`: 强化学习算法配置。可设置优化超参数，如学习率、批量大小、GAE λ 等。

**默认保存训练结果**：`logs/rsl_rl/<robot>_(velocity | tracking)/<date_time>/model_<iteration>.pt`

### 3. 仿真验证

如果想要在 MuJoCo 中查看训练效果，可以运行以下命令：

查看速度跟踪训练效果：
```bash
python scripts/play.py Unitree-G1-Flat --checkpoint_file=logs/rsl_rl/g1_velocity/2026-xx-xx_xx-xx-xx/model_xx.pt
```

查看动作模仿训练效果：
```bash
python scripts/play.py Unitree-G1-Tracking-No-State-Estimation --motion_file=src/assets/motions/g1/dance1_subject2.npz --checkpoint_file=logs/rsl_rl/g1_tracking/2026-xx-xx_xx-xx-xx/model_xx.pt
```

**说明**：

- 训练时在每次保存模型时会同步导出 policy.onnx 文件在同层目录下，可用于实物部署。

**效果**：

| Go2                              | G1                             | H1_2                               | G1_mimic                          |
|----------------------------------|--------------------------------|------------------------------------|-----------------------------------|
| ![go2](doc/gif/go2-velocity.gif) | ![g1](doc/gif/g1-velocity.gif) | ![h1_2](doc/gif/h1_2-velocity.gif) | ![g1_mimic](doc/gif/g1-mimic.gif) |

### 4. 策略部署与测试指南

> 下面以 G1 为例，所有路径均以**仓库根目录**为基准。先进入仓库根目录（下称 `<REPO>`）：
> ```bash
> cd <REPO>   # 例如 cd ~/g1_ws/unitree_rl_mjlab
> ```

#### 4.1 注册新策略（配置文件修改指南）

一个待部署的 ONNX 策略要接入本框架，一般需要完成以下 5 步：

> 📌 **工作方式**：默认 `config.yaml` 只保留当前核心策略。要接入新策略时，请【复制 `config.yaml`
> 为 `config_<策略名>.yaml`】并在其中新增/修改该策略的状态与配置（用 `--config` 启动），
> 而不是直接修改默认文件——见下方“多配置并行测试”。

1. **准备策略文件**：将训练导出的 `policy.onnx` 与 `policy.onnx.data` 放入
   `deploy/robots/g1/config/policy/<策略名>/exported/`
2. **编写部署配置** `deploy/robots/g1/config/policy/<策略名>/params/deploy.yaml`：
   - `joint_ids_map`：模型关节顺序 → 硬件关节顺序 的重映射（长度 = 模型 DOF）
   - `step_dt`：控制周期（如 `0.02` = 50Hz）
   - `stiffness` / `damping` / `default_joint_pos`：关节刚度、阻尼、默认位置（按**模型顺序**给出）
   - `actions`：动作配置（`target = action * scale + offset`）
   - `observations`：观测项配置，**书写顺序即 ONNX 输入张量的拼接顺序，必须与训练一致**
   - > ⚠️ 关节映射 / 观测顺序不匹配，是部署后动作异常的最常见原因。
   - > ⚠️ **历史观测布局**也必须与训练一致：部署 `use_gym_history: true` = 按帧组织
     （`[帧0: 全部项, 帧1: 全部项, ...]`，mjlab `history_ordering="time"`）；`false` = 按项组织
     （`[项0: 全部帧, 项1: 全部帧, ...]`，IsaacLab `concatenate_terms`）。
     布局错误会让策略收到错乱观测却照常推理（无报错）→ 抽搐 / 无法响应。
3. **注册 FSM 状态**：在 `deploy/robots/g1/config/config_<策略名>.yaml`（从 `config.yaml` 复制而来，见下方“多配置并行测试”）的 `FSM._` 中新增状态，指定**唯一 id** 与 `type`：
   - `type: RLBase` —— 无参考轨迹的策略（如速度控制，对应 `State_RLBase`）
   - `type: Mimic` —— 动作模仿策略，需额外提供 `motion_file`（对应 `State_Mimic`）
   - `type: <自定义>` —— 观测逻辑差异较大时，见第 5 步
4. **添加状态配置块**：配置 `transitions`（手柄切换条件）、`policy_dir`；Mimic 类型还需 `motion_file`、`time_start/end`
5. **观测逻辑差异较大时**：在 `deploy/robots/g1/include/` 与 `deploy/robots/g1/src/` 下编写自定义
   `State_<名字>.h/.cpp`（继承 `FSMState`，重写 `enter/run/exit` 与观测计算，用 `REGISTER_FSM` 注册），
   并在 `deploy/robots/g1/main.cpp` 中 `#include` 对应头文件。

> [!TIP]
> `config.yaml` 内已内置完整的注册引导注释与可直接照抄的示例
> （`Velocity` = RLBase 示例，`Fight1` / `AMP` = 策略状态示例）。

#### 4.1.1 一次性动作策略部署（后空翻 backflip 示例，State_Mimic 播放式）⭐

适用场景：**后空翻 / 拳击 / 踢腿** 等「一次性动作」策略。

**两种部署方式**：
- `type: Mimic`（`State_Mimic`，推荐）：仿照 `beyondmimic_nostate`，用 `observation_manager` + `env->step()` 自动构建观测，播放到 `time_end` 自动回 `end_state`。
- 自定义 State（`State_Backflip` / `State_Fight1` / `State_Fight2`）：手动 `build_obs_map`，支持「进入停末帧 + 按 `r` 重播」模式。

**行为模式（State_Mimic 播放式）**：
- 进入状态 → 从头播放动作 → 播放到 `time_end` 自动切回 `end_state`（如 `Velocity`）
- 若需「停末帧 + 重播」，改用自定义 State（见 `State_Backflip`）

**实现要点**（backflip 当前用 `type: Mimic`，`config_backflip.yaml`）：
```yaml
FSM:
  _:
    Backflip:
      id: 5
      type: Mimic          # 用 State_Mimic + observation_manager + env->step()
  Backflip:
    transitions: { Passive: LT + B.on_pressed, FixStand: LT + up.on_pressed, Velocity: RT + A.on_pressed }
    policy_dir: config/policy/backflip
    motion_file: config/policy/backflip/params/motion.npz
    # backflip motion 为 IsaacLab 关节序，腰部在 2/5/8（State_Mimic 默认 12/13/14，需显式覆盖）
    waist_yaw_idx: 2
    waist_roll_idx: 5
    waist_pitch_idx: 8
    # 后空翻全程翻转（倾角远超 57°），禁用 bad_orientation，靠 time_end 结束回 Velocity
    disable_bad_orientation: true
    end_state: Velocity
```
**deploy.yaml 要点**（`config/policy/backflip/params/deploy.yaml`）：
1. 观测用 6 项（`motion_command` 58 + `motion_anchor_ori_b` 6 + `base_ang_vel` 3 + `joint_pos_rel` 29 + `joint_vel_rel` 29 + `last_action` 29 = 154），由 `State_Mimic` 的 `observation_manager` 自动生成——**与手动 `build_obs_map` 相比能排除观测拼序/漏项问题**。
2. `stiffness/damping` 按 **IsaacLab 对称序**（`[40.2,40.2,40.2,99.1,99.1,28.5,...]`），避免左右腿刚度不平衡导致失衡。
3. `actions.joint_ids: [0,6,12,...]` 显式指定模型→硬件映射。

> ⚠️ **重要：motion 的 joint_vel 必须平滑！**
> 后空翻等快速动作的 `csv` 通常不含关节速度，差分得到的 `joint_vel` 含**高频噪声**。AMP 系策略
> （无世界模型）对 `motion_command` 里的 joint_vel 噪声敏感 → 起跳/翻转阶段机器人跟不上 → 输出
> 大动作 → 正反馈**指数爆炸**（act 可到 1e21+，实机表现为剧烈抽搐）。
> 解决：对差分后的 `joint_vel` 做**滑动平均（窗口 5）**再写回 motion.npz（见 `scripts` 或
> `deploy/robots/g1/config/policy/backflip/params/motion_orig_vel.npz` 备份对比）。

> 📌 关节序速查：**backflip 为 IsaacLab 序**（`joint_ids_map = [0,6,12,...]`，腰 2/5/8）；AMP_mjlab 系
> （`fight2` / `amp_recovery`）为 **qpos 序**（恒等映射 `[0..28]`，腰 12/13/14）；WBT 系
> （`fight1` / `fight_right` / `beyondmimic_nostate`）为 **IsaacLab 序**。
> 用错关节序会导致肢体错乱——判断依据：csv 中 knee 位置（qpos 在 col3/9）与 stiffness 分组
> （腿6+腿6+腰3+臂7+臂7）；且 **backflip 的 onnx 为单输出（AMP），无 time_step**。

#### 多配置并行测试（配置预设）

在 `deploy/robots/g1/config/` 下保存为 `config_<策略名>.yaml`（如 `config_fight.yaml`、`config_AMP.yaml`），
启动时用 `--config` 选择即可——无需复制粘贴，无需重新编译：

```bash
cd deploy/robots/g1/build
./g1_ctrl -n lo -c config_fight1.yaml    # 仿真，fight1（WBT）策略
./g1_ctrl -n lo -c config_AMP.yaml       # 仿真，AMP 策略
./g1_ctrl -n lo -c config_php.yaml       # 仿真，PHP 感知跑酷策略
./g1_ctrl -n lo -c config_llp.yaml       # 仿真，LLP 深度学生策略
./g1_ctrl -n lo -c config_depth52000.yaml  # 仿真，G1 Depth 52000 深度策略
./g1_ctrl -c config_fight1.yaml          # 实机（默认 DDS 配置）
```

- 未指定 `--config` 时默认加载 `config.yaml`。
- 各预设共享公共状态（`Passive` / `FixStand` / `Velocity`），仅在启用的策略状态（`Fight1` / `AMP` / `Php` / …）上不同，
  编辑时请保持公共部分一致。

**键盘键位与状态 id 对齐**：各预设可在**文件顶层**用 `keyboard:` 段显式声明「键盘字母 → 状态名」，
`CtrlFSM` 会按 `FSM._` 里该状态的 `id` 自动解析，避免出现“按了键但与 id 对不上”的问题：

```yaml
keyboard:
  a: Passive
  b: FixStand
  c: Velocity
  i: Php
```

- 写了 `keyboard:` 段 → **完全以配置为准**（未注册的状态会告警并被忽略）；
- 不写 → 使用内置默认映射 `a=1 b=2 c=3 d=5 e=6 f=7 g=9 h=10 i=11`。
- 方向键（`↑ ↓ ← →`）始终是“模拟摇杆 / 策略方向指令”，与上面的字母键互不干扰。

#### 4.2 Sim2Real：MuJoCo 仿真验证

上真机前先在 MuJoCo 仿真中验证策略。需要两个程序：仿真器 `unitree_mujoco` 与控制程序 `g1_ctrl`。

**编译控制程序**（以 G1 为例）：

```bash
cd deploy/robots/g1
rm -rf build && mkdir build && cd build
cmake ..
make -j$(nproc)
```

**编译仿真器**：

```bash
cd simulate
rm -rf build && mkdir build && cd build
cmake ..
make -j$(nproc)
```

**运行仿真**（需要连接手柄）：

终端 1 —— 启动仿真器：

```bash
cd simulate/build
./unitree_mujoco
```

终端 2 —— 启动控制程序：

```bash
cd deploy/robots/g1/build
./g1_ctrl -n lo
```

进入后可通过键盘 `a` `b` `c` `d` 切换四个状态进行观测
（`a`=Passive，`b`=FixStand，`c`=Velocity，`d`=当前预设里的自定义策略）。

> **默认仿真（人工实测）**：`simulate/config.yaml` 默认是 **Zx 场景**（`scene_climb_v2_zx.xml` +
> `obstacle none` + `depth_stream zx`），`./unitree_mujoco` 不传参数即可配合 `-c config_zx.yaml`。
> 默认控制器 `config.yaml` 是 LLP D51 平地 loco（`d` 进入 Llp），它需要 `-o llp`（或
> `-o llp --obstacle-dist 20` 平地）。**`-o` 现在是预设置：同时切场景/模型/深度**（见下表）；
> 不传 `-s`/`--depth-stream` 时由 `-o` 自动选；`-s`/`--depth-stream` 显式优先。
> `-o` 必须和 `-c` 的 config 匹配：config_zx → 默认或 `-o zx`；config_llp → `-o llp_train`；
> config_llp_loco 平地 → `-o llp --obstacle-dist 20`；config_php → `-o php`；
> config_g1depth / config_dx → `-o g1depth --init-pose ../init_pose_llp.yaml`（`-o dx` 为别名，均放 24801 训练箱）；
> config_depth52000 → `-o depth52000`；
> config_yf → `-o yf`；config_yz → `-o yz --init-pose ../init_pose_yz.yaml`。
> 用 `-o llp` 跑 config_zx 会切到 rev1 场景/llp 深度，Zx 策略
> 拿不到 zx_depth 会倒，这是预设不匹配，不是链路故障。
> 机器人在 FixStand 位姿先保持；按 `b` 的 FixStand 固定 PD 可能倒（已确认属正常现象）。
> 方向键按**当前策略** `deploy.yaml` 的 `commands.base_velocity.ranges` 端点置位；
> 虚拟摇杆经 DDS/Axis 平滑会衰减，代码在注入端乘 2.5 饱和系数；策略 observation 再 clamp 到端点。
> 按一次置位、再按一次归零（`z` 也归零）。
> 自动测试（agent）可加
> `--headless --init-pose simulate/init_pose_llp.yaml --hold-until-policy --hold-until-policy-ready`
> 和 `./g1_ctrl` 的 `--start-state Llp --cmd ...`；人工不需要这些复杂开关。

> [!TIP]
> 上面的 `./g1_ctrl -n lo` 加载的是默认 `config.yaml`。若要跑某个预设（如 PHP），
> 加上 `-c`：`./g1_ctrl -n lo -c config_php.yaml`。

**`-o` 预设置（同时选场景/模型/深度/障碍物）**：全版本的场景各自带的深度相机不同：
Zx 用 `scene_climb_v2_zx.xml`（zx_depth）、PHP 用 `scene_g1.xml`（d435i_depth）、
G1Depth/dx 用 `scene_g1_rev1_handsphere.xml`（rev1 + 0.055 m 手部球 + g1depth_camera）、
Yz 用 `scene_g1_rev1_handsphere_yz_contact.xml`（rev1 + 0.0204 m 手球 + 0.6/0.9 接触 + yz_depth）、
LLP/Yf/Depth52000 用 `scene_g1_rev1.xml`（llp_depth / yf_depth / depth52000_depth）。
`-o` 预设选择如下：不传 `-s`/`--depth-stream` 时自动应用；显式 `-s`/`--depth-stream` 优先。

> **2026-12-26 根因修复（先读）**：PRIME 下深度 GL 上下文失效已修；
> yz 的 `projected_gravity` 改为 torso 系；dx 的深度延迟/`world_x`/模型/时间基准已对齐；
> yf 深度归一化改为 01；yf 纯倾角阈值从 1.55 提到 2.0（当前默认实测未触发，仍是箱前停）。
> **D50/D51 full-route 的 `config_d50_vault` 纯倾角保护已从 1.2 提到 2.0**
> （训练口径是「倾角>1.2 且骨盆<0.45m」，C++ 无高度项，1.2 会误触发；full route 0/3→2/3）。
> **精确 sim2sim 必须让策略与深度相机使用同一时间基准**：
> 仿真端加 `--depth-sim-time`，控制端加 `--sim-time-sync --wait-fresh-lowstate`。
> 完整证据、各策略 A/B 与仍未闭环项见
> [`doc/sim2sim_root_cause_20261226_zh.md`](doc/sim2sim_root_cause_20261226_zh.md)。

| `-o`（或默认） | robot_scene | depth_stream | 障碍物 |
|---|---|---|---|
| 默认（simulate/config.yaml） | `scene_climb_v2_zx.xml` | `zx` | none（Zx 场景自带 climb_box） |
| `zx` | `scene_climb_v2_zx.xml` | `zx` | none（场景自带） |
| `llp` | `scene_g1_rev1.xml` | `llp` | LLP 通用箱 |
| `llp_train` | `scene_g1_rev1.xml` | `llp` | LLP 训练摆放 |
| `depth52000` | `scene_g1_rev1.xml` | `depth52000` | Depth 52000 训练等价箱（0.4×10×0.6，露出 0.355 m，近边 `--obstacle-dist`） |
| `php` | `scene_g1.xml` | `php` | PHP 单块越障箱（`php_obstacle_box.xml`） |
| `g1depth`（别名 `dx`） | `scene_g1_rev1_handsphere.xml` | `g1depth` | G1Depth/dx 训练等价箱（0.4×10×0.6 m，箱心 z=0.055 → 顶 0.355 m，近边 8.017 m，y=−0.118 m） |
| `yf` | `scene_g1_rev1.xml` | `yf` | yf depth4000 训练箱（`deploy.yaml box`：1.483×0.704×0.660 m，中心 (2.382,-0.147,0.256)，顶面 0.586 m，yaw −96.2°） |
| `yz` | `scene_g1_rev1_handsphere_yz_contact.xml` | `yz` | yz G1_A_RC1 单箱（`singlebox_m0.xml`：1.346×0.716×0.754 m，中心 (1.944,-0.135,0.377)，顶面 0.754 m） |
| `field`（别名 `terrain` / `php_field`） | `scene_g1.xml` | `php` | 实验室实测障碍场（`php_field_terrain.xml`：缓坡 + 平台 + 台阶 + 栏杆） |
| `surface4`（别名 `surface` / `ground4`） | `scene_g1.xml` | `php` | 四块 2×2 m 地面（沿 +x：草坪 x1-3 → 沙袋 x3-5 → 沙地 x5-7 → 碎石 x7-9） |
| `none` | 保持当前场景 | 保持当前深度 | 关掉运行期障碍物 |

```bash
cd simulate/build
./unitree_mujoco                                         # 默认 Zx 场景/深度，配 config_zx
./unitree_mujoco -o llp                                   # LLP rev1 场景 + llp 深度（近边 3.0 m）
./unitree_mujoco -o llp --obstacle-dist 20.0               # LLP 平地（箱体放远）
./unitree_mujoco -o llp_train                              # LLP 训练箱（rev1）
./unitree_mujoco -o depth52000                            # Depth52000 训练模型 + 48x32 深度（近边 3.0 m，可用 --obstacle-dist 2.0）
./unitree_mujoco -o yf --init-pose ../init_pose_llp.yaml   # yf depth4000：rev1 场景 + yf 深度（48x32 pinhole）+ 训练箱
./unitree_mujoco -o yz --init-pose ../init_pose_yz.yaml    # yz G1_A_RC1：scene_g1 + yz 深度（106x60）+ 单箱
./unitree_mujoco -o php                                   # PHP 场景 + d435i_depth
./unitree_mujoco -o g1depth --init-pose ../init_pose_llp.yaml  # G1Depth/dx：scene_g1 + g1depth_camera + 24801 训练箱（0.4×10×0.6，近边 8.017 m）
./unitree_mujoco -o field                                 # 实验室实测障碍场（缓坡/台阶/平台/栏杆）+ d435i_depth
./unitree_mujoco -o surface4                              # 简易四块 2x2 m 地面（草坪/沙袋/沙地/碎石）+ d435i_depth
```

- `--obstacle-dist` 指的是**近侧边**到机器人原点（世界 `x=0`）的距离；箱体中心会放在
  `dist + thick/2`，底面贴地。
- LLP 箱参数与训练契约一致：**露出地面的有效高度 = 0.355 m**（训练场景里箱体高 0.6 m、
  箱心 `z=0.055`，下埋 0.245 m，露出 0.355 m；几何上与“0.355 m 高、底面贴地”
  完全等价）。改尺寸/距离后深度图里的障碍位置会同步变化，可用来测不同起手距离。
- 参数写在 `simulate/config.yaml` 的 `obstacle / obstacle_dist / obstacle_thick /
  obstacle_length / obstacle_height`；尺寸/距离等仍可用命令行微调。
- **碰撞/穿模**：MuJoCo 3.x 把静态 body 的碰撞 BVH/AABB 缓存在模型里，运行时改 `geom_pos/size/quat`
  后若不同步重建，宽相位会继续用编译期旧 AABB 裁剪候选对 → 抬高/旋转/移动后的箱体根本不参与碰撞
  （表现为机器人直接穿模）。`obstacle.h` 现在每次 `Apply` 都调用 `RefreshStaticBvh` 重建静态 BVH +
  同步 `geom_aabb`，对 `yz`/`yf`/`llp_train`/`g1depth`/`dx` 等都生效。
- **朝向/长宽**：MuJoCo 3.x 用 `geom_sameframe` 缓存“geom 是否与 body 共朝向”的快速路径；只写
  `geom_quat` 而不把它置 `mjSAMEFRAME_NONE` 时，kinematics/渲染会用旧朝向（yz/yf 箱体长宽看起来就反了）。
  `PlaceBoxPose` 现在先清 `geom_sameframe`，旋转生效：yz 世界尺寸约 x 0.75 × y 1.35 m、yf 约 x 0.86 × y 1.55 m，
  **长边横向正对机器人**。


> [!NOTE]
> `-n` / `--network` 指定 DDS 网络接口。仿真时用 `lo`（本机回环）。

#### 4.2.1 PHP 感知跑酷策略（State_Php，预设 `config_php.yaml`，键盘 `d` 进入）

- **启动**：本策略在**独立预设** `config_php.yaml` 中，默认 `config.yaml` 不含 `Php` 状态。
  默认仿真只渲染 llp 流，所以 PHP 需要显式选择 PHP 深度流：
  ```bash
  # 终端1
  cd simulate/build && ./unitree_mujoco --depth-stream php
  # 终端2
  cd deploy/robots/g1/build && ./g1_ctrl -n lo -c config_php.yaml
  ```
- **状态号**：`Php` 使用 `id: 4` —— 设计时预留给自定义策略的序号，对应键盘 `d`。
- **进入**：在 `g1_ctrl` 终端按键盘 `d`（或手柄 `RB + Y`）进入 PHP；**进入时默认 0 指令（站立）**。
- **切出**：`LT + B` 回 Passive（急停），`LT + up` 回 FixStand，`RT + A` 回 Velocity。
- **速度指令**：与 `Velocity` 等策略**共用同一套摇杆 / 键盘 toggle 设计**——状态只读摇杆量，
  方向键只是把虚拟摇杆置位（按一次置位，再按一次归零 → 站立）：

  | 按键 | 虚拟摇杆 | 行为 | `command` |
  |---|---|---|---|
  | ↑ | `ly=+1` | 前进（**再按一下归零 = 站立**） | 1 |
  | ↓ | `ly=-1` | 后退（再按一下归零） | 11 |
  | ← / → | `lx=∓1` | 左 / 右横移 90°（再按一下归零） | 3 / 5 |
  | q / e | `rx=∓1` | 左 / 右原地转（再按一下归零） | 3 / 5 |
  | ↑ + ← / ↑ + → | `ly=+1, lx=∓1` | 左前 / 右前 45° | 2 / 4 |
  | `z` | 全部归零 | 停止 / 站立 | 0 |

  实机直接推左摇杆（前后 / 左右）、右摇杆（转向），回中即站立。

  > `command` 列是 PHP 的 15 维 one-hot 方向索引（1/3/5/11 等），**不是速度 m/s**；
  > PHP 的 deploy.yaml 没有 `commands` 范围，方向键回落为 ±1（虚拟摇杆内部同样饱和注入）。
  > 默认 `config.yaml` 是 Llp，走连续速度指令（`vx/vy/wz`），不会再出现这些方向索引。

- **观测构成**：`[ actions(29), base_ang_vel(3), dof_pos(29), dof_vel(29), projected_gravity(3) ]`（共 93）
  `+ velocity_command(15) + depth_latent(32) = 140`；`time_step` 恒为 0。
- **深度采集（与 holosoma 官方 sim2sim 同一路径）**：`scene_g1_rev1.xml` 中 `torso_link` 下的
  `<camera name="d435i_depth">`（`pos="0.01 0.01 0.44"`、D435i 训练标定四元数、`fovy=58.5953°`），
  `unitree_mujoco` 用隐藏 GLFW 上下文离屏渲染（`mjr_render` + `mjr_readPixels`，reverse-Z 反解成米制
  z 深度），以 10Hz 把 `106×60` 原始平面深度写入 `/dev/shm/depth_raw_shm`。
  - 用**渲染**而非射线投射，是为了让画面里包含机器人自身的近场几何（胸口/手臂/大腿）——
    训练时就是这样的分布；用 `mj_multiRay` 时相机在躯干网格内部必须排除 torso，
    会丢掉约 8% 的近场像素，导致策略步态偏保守（长距离前进时会逐渐下蹲）。
  - 深度单位/定义/内外参/预处理与官方逐项对齐，实测同姿态下 C++ 输出与 `mujoco.Renderer`
    的结果逐像素一致（`mean|diff| = 0.0000`）。
- **实物越障软垫**：`scene_g1_rev1.xml` 中 `php_pad_stack`（1×1 m 软垫堆，前沿 `x=1.1m`）。
  **实测高度结论（2026-11-19）**：
  | 台阶有效高度 | 表现 |
  |---|---|
  | 0.30 m | 策略不响应，直接走过（太低） |
  | 0.35 m | 能成功看到并越上（首次验证用的就是这个有效高度） |
  | **0.40 m** | **当前采用**（对应实验室 4 块 1×1 m 软垫堆） |
  改高度：`size` 第 3 个数 = 高度/2，且 `pos` 的 z 必须等于该值（否则会埋进地面，
  有效高度 = `pos_z + size_z`）。
- **深度相机探测范围可视化**：`torso_link` 下的 `depth_fov` 子体（橙色半透明视锥，near0.3~far3.0）。
  它位于 geom **group 4**，深度渲染时通过 `mjvOption.geomgroup[4]=0` 排除，因此不会被当成障碍物。
  在 MuJoCo 查看器中可按需切换显示 geom 分组。

> [!NOTE]
> 深度共享内存 `depth_raw_shm` 由 `unitree_mujoco` 创建；若先启动 `g1_ctrl` 再启动仿真，进入 PHP 时会自动重连该 shm。

#### 4.2.1 LLP 深度学生策略（config.yaml / config_llp.yaml / State_Llp）

`LLP`（LightLP 深度学生，ckpt D51_12000）与本框架的 PHP 是**两套不同契约**，因此使用独立的
`State_Llp`（不复用 `State_Php`）：

- **观测（12672）**：7 项 × 4 帧（term-major，每项内部 oldest→newest）
  `depth_image(4×48×64=12288) | velocity_command(12) | projected_gravity(12) | base_ang_vel(12)
  | joint_pos_rel(116) | joint_vel(116) | last_action(116)`。
  由 `deploy.yaml` 的 7 个观测项 + `history_length: 4` 自动拼成；**不要**开启 `use_gym_history`
  （那会变成“按帧”布局，与训练不一致）。
- **动作**：`q_target = q_default + 1.0 * action`（29 维），PD 逐关节（deploy_spec 原值）。
- **关节顺序**：policy 序 = IsaacLab articulation 序（腰在 2/5/8），
  `joint_ids_map = [0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28]`。
- **深度**：`48×64`（H×W，行优先、顶行在前），米制 `clip(0,5)/5`，30Hz 更新。
  仿真侧由 `scene_g1_rev1.xml` 的 `<camera name="llp_depth">`（torso_link，下俯 34°，fovy 70°）
  渲染并写入 `/dev/shm/llp_depth_shm`；**与 PHP 的 `d435i_depth`/`depth_raw_shm` 并存**，互不影响。
  默认仿真只渲染 llp 流；PHP/G1Depth/ZX/Depth52000/Yf/Yz 需显式
  `--depth-stream php|g1depth|zx|depth52000|yf|yz`（或直接用 `-o` 预设一并切换）；
  Zx 还需按上文把 `robot_scene` 改为 `scene_climb_v2_zx.xml`、`obstacle` 改为 `none`。
  实机换成同契约（64×48 float32 米制、顶行在前）的真深度源即可。
- **速度指令**：直接用摇杆（`vx=ly, vy=-lx, wz=-rx`，范围见 deploy.yaml 的 `commands`）。
- **配置项**（`config_llp.yaml` 的 `FSM.Llp`）：`depth_shm`、`disable_depth`（喂全量程，A/B）、
  `depth_noise`（复现训练深度噪声：σ=0.0025+0.01d + 尺度抖动）、`bad_orientation_limit`。

```bash
# 平地 loco（默认 config.yaml / config_llp_loco.yaml，command_mode=stick）
cd deploy/robots/g1/build && ./g1_ctrl -n lo
# 越障 world_x（config_llp.yaml，自动向世界+X，方向键不参与；需 simulate/config.yaml obstacle: llp_train）
cd deploy/robots/g1/build && ./g1_ctrl -n lo -c config_llp.yaml
# 键盘 d / 手柄 RB+Y 进入；平地 stick 才用方向键/摇杆给速度指令
```

> **D50 策略（当前 `policy.onnx`）的评测口径特别注意**：D50 训练/评测用
> `UNIFIED_VAULT_CMD_MODE=constant` + `FRAME=body` + `A_YAW=0.8` + `switch_dist 2.5/4.0`
> （机器人从训练箱前 2.5/4.0 m 的默认站姿出生，越障后切回 loco）。`config_llp.yaml`
> 的 `world_x` / `pass_x` 是 **C2 旧口径**，不能用它复现 D50 的 81.5/73.4。
> 已新增/补齐 D50 预设 `config_d50_vault.yaml` 和
> `simulate/init_pose_llp_switch{2p5,3p0,4p0}.yaml`：现在实现了 D50 完整命令
> `vault constant/body+A_YAW → far_x+0.1（8.517）起 1 s ramp → 随机 loco`
> （`post_vault=true`、`box_far_x=8.417`、`post_vault_mode=loco`、`vx_min=0`、
> `post_vault_gate_on_pass=true`，等 `vault_box_passed`；`hold_fwd` 可选）。
> **2026-12-17 16:04 重测：C++ 2.5/3.0/4.0 m 仍倒（过箱后 x≈8.86/9.03/9.56）；
> gate=0 的 2.5 m 也倒（x≈9.0）**。所以缺 post-vault 是真实契约 bug，但补上后
> **仍不足以**解释全部 C++ 倒地；剩余候选是显式 PD/plant/起点/`bad_orientation`。
> 不要把这次单次 C++ 结果直接等同 81.5/73.4 的统计，也不要据此下“策略泛化”结论。
> 详见报告 §11.8/§11.9；`config_llp_loco` 的 stick 只是 C2/手动 loco。
>
> **`obstacle: llp` 与 `obstacle: llp_train` 不是一回事**：`llp` 是默认近边 3.0 m 的通用箱；
> `llp_train` 才是训练一致的摆放（近边 8.017 m、箱长 10 m）。`config_llp.yaml` 的
> `world_x` 的 `box_near_x=8.017` / `pass_x=8.917` 是按 `llp_train` 填的；若用 `llp`，
> 请把这两个值改为 3.0 / 3.9（文件注释已写明），否则越障时机不对，容易倒。


> 启动时会打印 `[State_Llp] obs dim OK: 12672`；若维度不符会报错提示检查 term 顺序/历史布局。

**深度自遮挡（已修正）**：LLP 相机在 `torso_link` 内部，GL 渲染会取“最近表面”，
实测第 6–7 行（整行、4.17% 像素）命中的是自身躯干（≈0.014 m）；训练侧 raycaster 用
`min_distance=0.05` 会丢弃这类命中并看到背景。现在 LLP 流渲染前会临时隐藏
`torso_link` 的全部 geom（渲染后立刻恢复，不影响查看器与 PHP 流），使深度语义与训练一致。

**实时深度查看器**（读取与策略输入同源的 `/dev/shm/llp_depth_shm`）：

```bash
# 仿真/g1_ctrl 运行中，另开一个终端
python3 scripts/llp_depth_viewer.py                 # 窗口：近=白、远=黑，8x 放大
python3 scripts/llp_depth_viewer.py --color --scale 10   # 伪彩色（近=暖色）
python3 scripts/llp_depth_viewer.py --dump /tmp/llp_depth  # 同时每 30 帧存 PNG
python3 scripts/llp_depth_viewer.py --no-window      # ssh 无 GUI：只打印统计
```

- 终端会周期打印 `d_min / mean / far% / center / top / bot` 并给出
  “方向 OK（下近上远）/ 疑似上下翻转”的判定（俯视相机应满足下方更近）。
- `g1_ctrl` 侧也会每 2 s 打印一次
  `depth min=… mean=… far=…% top=… bot=…`（`[State_Llp]`），可与查看器互相印证。

#### 4.2.2 G1 Depth 52000 深度策略（State_Depth52000，预设 `config_depth52000.yaml`，键盘 `d` 进入）

`Depth52000` 来自 InstinctLab `g1_transition_depth_ppo_robust_rand`（model_52000），
与 `LLP` / `Zx` 是**不同契约**，因此使用独立的 `State_Depth52000`，深度流/预设也独立，
不要和其它深度策略同时开。

- **资产**：`config/policy/depth52000/`
  - `exported/actor.onnx`：CNN + Actor 已合并，`observation[1,5076] -> action[1,29]`，
    **无 policy normalizer**
  - `params/deploy.yaml`：29 维关节映射 / PD / q_default、速度指令范围、7 项观测（各自历史长度）
  - `params/package/`：原始训练快照（`env.yaml` / `agent.yaml` / `manifest.json` /
    `inference_reference.npz`），冲突时以 `env.yaml` 为准
- **观测（5076）**：7 项，**term-major**（IsaacLab `concatenate_terms=false`；不要开
  `use_gym_history`），每项内部 oldest→newest：
  `depth_image(3×32×48=4608) | velocity_command(3×1帧) | projected_gravity(3×5帧)
  | base_ang_vel(3×5帧) | joint_pos_rel(29×5帧) | joint_vel(29×5帧) | last_action(29×5帧)`
  （注意：深度只有 3 帧、`velocity_command` 只有 1 帧、其余本体项 5 帧——与 LLP 的“全 4 帧”不同）
- **动作**：`q_target = q_default + 1.0 * action`（29 维）；50 Hz（`step_dt: 0.02`）。
- **关节顺序**：policy 序 = P1_JOINT_ORDER（IsaacLab articulation 序，腰在 2/5/8），
  `joint_ids_map` 与 `llp` / `zx` 相同；PD 与 q_default 取自本次 `env.yaml`（与 llp 同值）。
- **深度**：`48×32`（H×W，行优先、顶行在前），米制**平面 z 深度**，
  `clip(0, 3 m) / 3.0 → [0,1]`（无命中/超量程/贴脸 < 0.05 m = 最远 1.0），50 Hz 更新。
  训练相机：`torso_link` 下 offset `(0.048127, 0.015, 0.437030)` m、下俯 34°、fovy 70°
  （48×32 → fovx ≈ 92.8°）。
  仿真侧：`scene_g1_rev1.xml` 的 `<camera name="depth52000_depth">` 渲染并写入
  `/dev/shm/depth52000_shm`（独立流，与 llp/zx/php 共存互不影响；渲染时临时隐藏
  `torso_link` 几何、`< 0.05 m` 的命中写 far，与训练 raycaster 同口径）。
  实机侧：`scripts/realsense_depth_shm_publisher.py --mode depth52000`。
- **速度指令**：摇杆 / 方向键（`vx=ly, vy=-lx, wz=-rx`，范围见 deploy.yaml：
  `vx[-2,2] vy[-1.5,1.5] wz[-1.5,1.5]`）。
  ⚠️ 方向键按 ranges **端点**置位：`↑` = `vx=+2.0 m/s`（再按一次归零，`z` 也归零）；
  实机摇杆最大 ±1。训练越障用的前向指令是 1.0 m/s，若想复现可用 `--cmd 1.0 0 0`。
- **配置项**（`config_depth52000.yaml` 的 `FSM.Depth52000`）：`depth_shm`、`disable_depth`
  （喂全量程，A/B）、`depth_noise`（复现训练噪声：σ=0.0025+0.01d + 尺度抖动）、
  `depth_delay_frames`（训练含 0~3 帧随机延迟）、`bad_orientation_limit`。

**仿真启动（终端 1 / 终端 2）**：

```bash
# 终端1：rev1 场景 + depth52000 深度流 + 训练等价越障箱（近边默认 3.0 m）
cd ~/g1_ws/unitree_rl_mjlab/simulate/build
./unitree_mujoco -o depth52000 --init-pose ../init_pose_llp.yaml
# 想复现训练距离（0.8 / 1.5 / 2.2 m）就改近边，例如 2.0 m：
#   ./unitree_mujoco -o depth52000 --obstacle-dist 2.0 --init-pose ../init_pose_llp.yaml

# 终端2：独立预设（键盘 a/b/c/d；d 进 Depth52000）
cd ~/g1_ws/unitree_rl_mjlab/deploy/robots/g1/build
./g1_ctrl -n lo -c config_depth52000.yaml
# 自动测试可用：
# ./g1_ctrl -n lo -c config_depth52000.yaml --start-state Depth52000 --sim-time-sync --cmd 1.0 0 0

# 终端3（可选）：看策略同源深度
cd ~/g1_ws/unitree_rl_mjlab
python3 scripts/llp_depth_viewer.py --shm depth52000_shm --width 48 --height 32 --max-range 3.0
```

- 进入状态后日志应有：`[State_Depth52000] attached depth shm 'depth52000_shm' (48x32 float32).`
  与 `[State_Depth52000] obs dim OK: 5076`；若 shm 尺寸不符会报 contract mismatch 并喂全远场。
- 遥测（约 10 Hz）：`[State_Depth52000] hz=... depth=1 ... depth min=... mean=... far=...% top=... bot=...`
  （俯视相机应满足 `bot < top`）。
- 实测深度噪声 / 延迟可按需打开（默认关闭，与包 README 一致：「实机或 MuJoCo 推理不用主动加入训练噪声」）。

#### 4.2.3 yz 同学策略（G1_A_RC1_SIM，预设 `config_yz.yaml`，State_Yz，键盘 `d` 进入）

yz 包是**固定档单箱越障**方案：同一套 96 维本体观测 + 58×87 深度，walk / climb 两个 ONNX
按前方距离**自动切换**，200 Hz PD + 前馈力矩（不走 ManagerBasedRLEnv），因此使用独立的
`State_Yz`。

> **2026-12-26 修复**：`projected_gravity` / 反馈四元数 / heading yaw 已改为 **torso_link 系**
> （原 C++ 用 pelvis；这是 yz C++ 与 `course.mjb` 的关键契约差异）。`-o yz` 现在使用
> 40-body rev1 + 0.0204 m 手部球 + 0.6/0.9 接触参数。注意：修后 C++ 仍未能复现组员的
> 72/72；`course.mjb` 的碰撞集/position plant/单进程时序与 C++ 还不完全一致，详见报告。

- **资产**：`config/policy/yz/`
  - `exported/walk.onnx`（model_23000_v1_96）、`exported/climb.onnx`（dst96_res6_a7it40）：
    输入 `obs[1,96]` + `student_depth[1,1,58,87]` → `actions[1,29]`
  - `params/feedback.npz`：跟踪反馈表 `K[2200,29,64]`（已 clip ±10）、`ref[2200,65]`、`target[2200,29]`
  - `params/start.npz`（`simulate/init_pose_yz.yaml` 由 qpos 生成）、`singlebox_m0.xml`、
    `bindings.json`、两个 model json；原始代码快照在 `params/package/`（11C / auto_core /
    feedback / heading / g1_shadow）
  - `params/deploy_spec.json`：契约与哈希清单
- **观测（96）**：`projected_gravity(3) | base_ang_vel(3) | joint_pos - default(29) | joint_vel(29)
  | last_action(29) | gait(3)`；gait = `[vx=0.4, walk_norm=0.4, step_norm=0.583333]`
  （walk/climb 默认相同，可在 config 改 `walk_gait` / `climb_gait`）。**不读速度指令**（没有 command 观测）。
- **关节序**：policy 序 = SDK 硬件序（`joint_ids_map` 恒等）；`default_q` / `KP` / `KD` /
  `LOW/HIGH` / `EFFORT` 全部取自 11C 与原包 metadata。
- **控制回路**：50 Hz 策略 / 200 Hz 指令（`q = clamp(rate_limit(target,des,100(越障中)/20,0.005), LOW, HIGH)`，
  `tau = clip((target - q)*KP, ±EFFORT*0.8)`，`kp/kd = 11C 定值`）。
  - 切换：连续 3 个策略步 `dist ∈ [0.3, gate(0.85)]` 且 `max−min ≤ 0.08` → 触发 climb 并保持
    `climb_steps(100)` 步；`dist` = 60×106 深度 3×3 中值 → ROI（行 24:42，列 28:78）→
    像素 ∈[0.3,3.0] 且 ≥20 个 → 10 分位（否则无效）。
  - 越障反馈跟踪：触发后 `j = tick/4 ∈ [140,510)` 时用 `feedback.npz` 的 `K/ref` 修正
    （`gain 0.7 / j≥290 时 0.4`，修正限幅 ±0.2；`events≥3` 时相位对齐到 `min(2199, tick+4*(406−events[2]))`）。
  - 航向修正：`events≥3` 且非 climb 且 `dist>1.15` 时给 `desired[12]`（腰 yaw）加 ±0.25 内偏置。
- **深度**：`106×60` 米制**平面 z 深度**（`/dev/shm/yz_depth_shm`），与 PHP 同一训练相机
  （`d435i_depth`：torso (0.01,0.01,0.44)，下俯 27°，fovy 58.5953°，HFOV 89.5°），30 Hz，量程 [0.3,3.0]。
  相机**排除机器人自身**（yz 回归用 `FixedDepthCamera(exclude_self=True)`，仿真渲染时隐藏
  全部机器人 geom）。状态侧预处理与原包逐项一致：最近 3 帧相机帧逐像素中值 →
  `clip(median*1.05, 0, 3)` → `where(≤0/nan→3)` → `clamp(0.3,3.0)` → crop `[2:,4:-4]`(58×98) →
  3×3 高斯模糊（σ=1，reflect）→ 双三次抗锯齿 → 58×87 → `clamp(max 3)` → `<0.15→3` →
  `(d−0.3)/2.7−0.5`。
- **配置项**（`config_yz.yaml` 的 `FSM.Yz`）：`policy_dir`、`depth_shm`、`gate`、`climb_steps`、
  `depth_gain`、`depth_median`、`depth_delay_frames`、`walk_gait`/`climb_gait`、`feedback_gains`、
  `effort_fraction`（≤0.8）、`heading_target_deg`（可选，平地转向测试）、`bad_orientation_limit`（0=关闭）。

```bash
# 终端1：scene_g1 + yz 深度（106x60 @ 30Hz，隐藏机器人）+ 单箱 + yz 起始姿态
cd ~/g1_ws/unitree_rl_mjlab/simulate/build
./unitree_mujoco -o yz --init-pose ../init_pose_yz.yaml

# 终端2：按 d 进 Yz（无需方向键/速度指令，walk→climb 自动切换）
cd ~/g1_ws/unitree_rl_mjlab/deploy/robots/g1/build
./g1_ctrl -n lo -c config_yz.yaml

# 终端3（可选）：看策略同源深度
cd ~/g1_ws/unitree_rl_mjlab
python3 scripts/llp_depth_viewer.py --shm yz_depth_shm --width 106 --height 60 --max-range 3.0
```

- 进入日志：`[State_Yz] loaded walk/climb ONNX + feedback.npz (K=2200x29x64, ref=2200x65) ...`、
  `[State_Yz] attached depth shm 'yz_depth_shm' (106x60 float32).`；
  遥测（10 Hz）：`[State_Yz] hz=50.0 mode=walk|climb tick=... remaining=... events=... dist=... depth=1 |a|max=... |ff|max=...`；
  触发越障时打印 `[State_Yz] vault trigger: events=... dist=... tick=...`。
- 注：`init_pose_yz.yaml` 只含 pelvis 位置 + 29 关节角；`start.npz` 里约 2.6° 的根 yaw
  未写入（init-pose 不支持），影响可忽略。

#### 4.2.4 yf 同学策略（depth.zip / depth4000，预设 `config_yf.yaml`，State_Yf，键盘 `d` 进入）

- **资产**：`config/policy/yf/`
  - `exported/policy.onnx`：单 ONNX（CNN 编码器 + Actor 已合并），`obs[1,1632] -> actions[1,29]`
  - `params/deploy.yaml`：yf 专用关节序 `joint_ids_map`、PD / q_default、指令范围、7 项观测
    （原包同名观测已改为 `yf_depth_image` / `yf_velocity_command`；原文件在 `params/package/deploy_orig.yaml`）
  - `params/deploy_spec.json`：契约与 sha256 清单
- **观测（1632）**：`depth_image(48×32=1536) | velocity_command(3) | projected_gravity(3)
  | base_ang_vel(3) | joint_pos_rel(29) | joint_vel_rel(29) | last_action(29)`（单帧，无本体历史）
- **动作**：`q_target = default_joint_pos + 1.0 * action`（yf 专用关节序，与 llp/zx 的 P1 不同），50 Hz。
- **深度**：`48×32` 米制平面 z，**非方形内参** `fx=25.2907, fy=28.8648, cx=24, cy=16`
  （fovx 87° × fovy 58°，下俯 47.6°，torso 位置 `(0.0576235, 0.01753, 0.42987)`），30 Hz，量程 [0.3,3.0]。
  因 MuJoCo 单个 fovy 无法表达 `fx≠fy` 的非方形像素，仿真侧该流改用**逐像素 pinhole raycast**
  （`/dev/shm/yf_depth_shm`，`-o yf`）；实机侧 `realsense_depth_shm_publisher.py --mode yf`。
  > **2026-12-26 A/B**：`depth_norm=pm0.5` 与 `div3` 都会进入即倒；`01`
  > （`(d−0.3)/2.7 ∈[0,1]`）才能站/走，已设为默认。原包标注「调用方补 3~4 个控制步
  > 的训练延迟」，C++ 已按**控制步**实现（当前 3）。另外 ONNX metadata 是
  > `model_7700.pt`，deploy.yaml 却写 `model_4000.pt`，需向 yf 确认成功 sim2sim 用的权重。
  > 详见 `doc/sim2sim_root_cause_20261226_zh.md`。
- **速度指令**：摇杆 / 方向键（`vx=ly, vy=-lx, wz=-rx`，范围 `x/y ±0.5, wz ±1`）；
  训练主分布 `x∈[0,0.5], y=0, wz=0`，`deploy.yaml` 的 `fixed_command=[0.5,0,0]`；
  可用 `--cmd 0.5 0 0` 或 `config_yf.yaml` 的 `command_mode: fixed` 复现。
- **配置项**（`config_yf.yaml` 的 `FSM.Yf`）：`policy_dir`、`depth_shm`、`depth_norm`（`pm0.5|01|div3`）、
  `depth_delay_frames`、`disable_depth`、`command_mode`（`keyboard|fixed`）、`fixed_cmd`、
  `bad_orientation_limit`（deploy.yaml `max_orientation_angle=1.55`；C++ 无高度项，部署兜底设为 2.0，
  当前 `-o yf` 实测不触发，见根因报告 §3.4）。

```bash
# 终端1：rev1 场景 + yf 深度（48x32 pinhole）+ yf 训练箱
cd ~/g1_ws/unitree_rl_mjlab/simulate/build
./unitree_mujoco -o yf --init-pose ../init_pose_llp.yaml

# 终端2：按 d 进 Yf；方向键/摇杆给速度（或 --cmd 0.5 0 0）
cd ~/g1_ws/unitree_rl_mjlab/deploy/robots/g1/build
./g1_ctrl -n lo -c config_yf.yaml
# ./g1_ctrl -n lo -c config_yf.yaml --cmd 0.5 0 0   # 训练主分布前向 0.5 m/s

# 终端3（可选）：看策略同源深度
cd ~/g1_ws/unitree_rl_mjlab
python3 scripts/llp_depth_viewer.py --shm yf_depth_shm --width 48 --height 32 --max-range 3.0
```

- 进入日志：`[State_Yf] attached depth shm 'yf_depth_shm' (48x32 float32).`、
  `[State_Yf] obs dim OK: 1632`；若 shm 尺寸不符会报 size mismatch 并喂最远深度。

#### 4.2.5 dx 同学策略（G1_new_URDF_training_review，预设 `config_dx.yaml`）

dx 包 `G1_new_URDF_training_review_20261208` 经核对与仓库已有 `G1Depth`（24801）是**同一份模型**
（`depth_backbone.onnx` / `student.onnx` 的 sha256 完全一致），因此不需要新状态：

- `config_dx.yaml` = `config_g1depth.yaml` 的副本（仅改文件头注释与标注），`type: G1Depth`，键盘 `d` 进入。
- 仿真（训练等价障碍）：`./unitree_mujoco -o g1depth --init-pose ../init_pose_llp.yaml`（或 `-o dx`）。
  `-o g1depth` / `-o dx` 现在摆的是 24801 的**训练越障箱**：0.4×10×0.6 m、箱心 z=0.055（顶面 0.355 m）、
  近边 8.017 m、横向偏置 y=−0.118 m（等价训练世界 robot=(-6.517, 0.618, 0.770)、box near x=1.5、y=0.5；
  与此前误用的 PHP 单块窄箱不同）。训练/审阅包仿真验收用**世界 +X 1 m/s + yaw 纠偏**；
  本仓默认 `command_mode: world_x`。`--cmd 1 0 0` 是机体系固定指令，**不含 yaw 纠偏**，
  不能等价替代；`-o dx` 现在使用 rev1+0.055 m 手球模型，深度延迟 3 控制步。
  精确仿真请成对加：仿真 `--depth-sim-time`，控制 `--sim-time-sync --wait-fresh-lowstate`。
- 控制：`./g1_ctrl -n lo -c config_dx.yaml`（按 `d` 进 G1Depth）。
  **倾角安全终止已在代码里关闭**：`State_G1Depth` 此前总会注册 `bad_orientation`（缺省 1.0 rad，`<=0` 也不关闭），
  翻越时误切 Passive 摔倒；现与 `State_Zx`/`State_Yz` 同口径：缺省 0（不注册检查），仅显式 `>0` 才启用，
  `config_dx.yaml` / `config_g1depth.yaml` 均设 `bad_orientation_limit: 0`。
- 实机深度发布器：`--mode g1depth`（或别名 `--mode dx`）。




#### 4.3 实机部署

> 前置依赖：需先安装通信库
> - [cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git)
> - [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)

**4.3.1 开机与调试模式**
- 将机器人悬挂悬空启动，等待进入 `zero-torque`（零力矩）模式
- 在零力矩模式下按手柄 `L2 + R2`，进入 `debug mode`（关节阻尼生效）

**4.3.2 网络连接**
用网线连接 PC 与机器人，配置 IPv4：
- 地址：`192.168.123.222`
- 子网掩码：`255.255.255.0`

机器人默认地址通常为 `192.168.123.164`（以实际为准，可用 `ifconfig` / 宇树文档确认）。

**4.3.3 传输项目到机器人**

```bash
ssh unitree@192.168.123.164        # 或对应的机器人地址
scp -r deploy unitree@192.168.123.164:~/wu/
```

> 💡 整个 `deploy` 有 650 MB+，其中大半是 PC 上编译产物。实机只需源码 + 策略：
> ```bash
> tar -cf /tmp/deploy_aarch64.tar --exclude='deploy/robots/g1/build' \
>     --exclude='deploy/thirdparty/onnxruntime-linux-x64-1.22.0' deploy   # 249 MB
> scp /tmp/deploy_aarch64.tar unitree@192.168.123.164:~/pkg/
> ssh unitree@192.168.123.164 'mkdir -p ~/wu && tar -xf ~/pkg/deploy_aarch64.tar -C ~/wu'
> ```



**4.3.4 在机器人上编译并运行**
手柄按下R2+L2、L2+A，进入调试模式
```bash
ssh unitree@192.168.123.164
cd ~/wu/deploy/robots/g1              # 按实际 scp 路径调整
rm -rf build && mkdir build && cd build
cmake ..
make -j$(nproc)

tmux new -s 1
./g1_ctrl
```

拉起后启动
> [!NOTE]
> 在机器人板载计算机内运行 `g1_ctrl` 时无需指定网络参数（使用默认 DDS 配置）。
> 若在 PC 上做仿真则使用 `-n lo`；若 PC 通过网口直连机器人运行，则改用对应网卡名（如 `-n enp5s0`，用 `ifconfig` 查看）。

**4.3.5 深度感知策略的实机深度链路（PHP / LLP / G1Depth / ZX / Depth52000 / Yf / Yz，实机必做）**

PHP / LLP / G1Depth / ZX / Depth52000 / Yf / Yz 都是**深度感知**策略，实机上必须有一个「D435i → `/dev/shm/<shm>`」的发布器在跑
（同一脚本用 `--mode` 选择契约，默认 `php`；`dx` 是 `g1depth` 的别名）。
**`g1_ctrl` 不会启动发布器、也不会创建 shm**；并且 `g1_ctrl` 与发布器必须在**同一台机器**上
（共享本机 `/dev/shm`）：在机器人板载机跑 `g1_ctrl` 最稳妥；如果 `g1_ctrl` 在 PC 上、发布器在机器人上，
两边 shm 不通，控制器只会看到全远场。另外 `scripts/realsense_depth_shm_publisher.py` **不在 `deploy` 包里**，
需要单独 scp 到机器人（如 `~/wu/`），并确认机器人系统 Python 有 `pyrealsense2`/`numpy`。
否则对应 `State_*` 找不到该 shm 时只会打一条 warning，
然后把整幅深度填成全远场（PHP/G1Depth/Depth52000/Yf/Yz = 3.0 m，LLP/ZX = 5.0 m）——策略等于蒙眼，
表现为「站着不动 / 步态迟钝 / 对着台阶直接撞上去」。PHP 的日志自查：

```
[State_Php] attached depth shm 'depth_raw_shm' (106x60).   ← 正常
[State_Php] depth shm 'depth_raw_shm' not found; using all-far depth.  ← 没接上
[State_Php] cmd=1 depth=1 ...                              ← 1Hz 遥测里 depth=1 才正常
```

> ⚠️ **时序**：shm 只在进入 PHP 状态的那一刻 attach 一次（`State_Php::enter()`），
> 所以**先起发布器，再按 `d` 进 PHP**；中途重启发布器需要退出再重进 PHP。

启动发布器（机器人上，脚本随仓库 `scripts/realsense_depth_shm_publisher.py`）：

```bash
# 前台观察（推荐第一次）：每 1s 打印有效率 + ASCII 深度图
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --stats --preview

# 实际跑策略时（tmux 里挂一个窗口）
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py
```

输出契约与仿真 `unitree_mujoco` 完全一致：`float32[60][106]`、行 0 = 画面顶部、
单位 m 的**平面 z 深度**、未命中 = 3.0。

实现要点（踩过的坑）：

| 项 | 说明 |
|---|---|
| 分辨率/帧率 | 该 D435i 固件 848×480 只支持 6/15/30/60/90 fps（**没有 10**）：`php/g1depth` 按 15 fps 采集、10 Hz 发布；`llp/zx` 按 30 fps 采集、30 Hz 发布 |
| 预热 3 s | 冷启动自动曝光未收敛时 **70%** 像素为 0，预热后降到 ~11%；脚本 `--warmup 3` 会先丢弃 |
| 重投影而非缩放 | 训练相机（torso_link, offset `(0.01,0.01,0.44)`, HFOV 89.5°/VFOV 58.5953°）与实机 848×480（HFOV 90.4°）像素网格不同，脚本按训练相机每条射线去实机图采样（`--d-pitch/--d-roll/--d-yaw` 可补标定残差，实测 <1° 可留 0） |
| 降采样取分位 | 每个目标像素在源窗口取 30% 分位（≈“最近表面”），纯降采样会平均掉台阶前沿；`np.nanpercentile` 在 Jetson 上 800 ms/帧，已改为排序取秩（~13 ms/帧） |
| 彩色流 | 本机彩色 UVC 被占用（`VIDIOC_S_FMT: busy`），不影响深度 |
| 外参 | 见 `hiking_deploy/docs/calibration/20261203_g1_420122070799.yaml`（相机在头部、已锁死，Δpitch −0.57°/Δroll +0.99°）；各模式的训练相机角度见下表，可用 `--mount-pitch` 换算 |

**多契约模式（LLP / G1Depth / ZX / Depth52000 / Yf / Yz）**

`scripts/realsense_depth_shm_publisher.py` 用 `--mode` 切换七套训练契约（不传 `--mode` 仍是 `php`，默认行为与原脚本一致；`dx` 是 `g1depth` 的别名）：

| `--mode` | shm | 分辨率 | 帧率 | 训练相机（相对 torso_link） | 量程 / 无效值 | 消费端 |
|---|---|---|---|---|---|---|
| `php`（默认） | `/dev/shm/depth_raw_shm` | 106×60 | 10 Hz | 下俯 27° / fovy 58.60° | [0.3, 3.0] m / 3.0 | `State_Php` |
| `llp` | `/dev/shm/llp_depth_shm` | 64×48 | 30 Hz | 下俯 34° / fovy 70° | [0, 5.0] m / 5.0 | `State_Llp` |
| `g1depth`（别名 `dx`） | `/dev/shm/g1depth_depth_shm` | 106×60 | 10 Hz | 下俯 47.6° / fovy 58° | [0.3, 3.0] m / 3.0 | `State_G1Depth` |
| `zx` | `/dev/shm/zx_depth_shm` | 48×32 | 30 Hz | 下俯 47.6° / fovy 66.86° | [0, 5.0] m / 5.0 | `State_Zx` |
| `depth52000` | `/dev/shm/depth52000_shm` | 48×32 | 30 Hz | 下俯 34° / fovy 70° | [0.05, 3.0] m / 3.0 | `State_Depth52000` |
| `yf` | `/dev/shm/yf_depth_shm` | 48×32 | 30 Hz | 下俯 47.6° / **fovx 87° × fovy 58°**（非方形内参 fx 25.29 / fy 28.86，脚本已按独立 fovx 重投影） | [0.3, 3.0] m / 3.0 | `State_Yf` |
| `yz` | `/dev/shm/yz_depth_shm` | 106×60 | 30 Hz | 下俯 27° / fovy 58.60°（与 PHP 同相机） | [0.3, 3.0] m / 3.0 | `State_Yz` |

```bash
# LLP（30 Hz 64x48）：先起发布器，再按 d 进 Llp
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode llp --stats --preview
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode llp

# G1Depth / dx / Zx
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode g1depth   # 或 --mode dx
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode zx

# Depth52000（48x32，量程 3 m）：先起发布器，再按 d 进 Depth52000
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode depth52000 --stats --preview
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode depth52000

# yf（48x32，fovx 87° × fovy 58°，量程 3 m）/ yz（106x60，30 Hz）
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode yf --stats --preview
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode yz --stats --preview

# 离线映射自检（PC / 机器人均可，不需要相机）：合成平面验证重投影与深度换算
python3 scripts/realsense_depth_shm_publisher.py --self-test
```

- **无效值**：0 / NaN / 超量程像素一律写该契约的 far 哨兵（LLP/ZX=5.0，PHP/G1Depth/Depth52000/Yf/Yz=3.0），**不写 0**（`State_Llp.cpp` 的 `clamp(0,5)` 不会把 0 变成 5；0 会被当成贴脸障碍）。
- **视野差**：LLP 训练 fovy 70°（ZX 66.86°）比 D435i 垂直视野（≈58.8°）大，超出实机视野的顶部/底部训练射线写 far（自检 `in_fov`：llp≈81%、zx≈84%；yf≈84%、yz≈82%）。
- **相机安装角**：默认假设实机相机朝向 = 训练相机朝向。若实测支架下俯角与训练不同（如 LLP 训练 34°、实机 43°），用 `--mount-pitch 43`（脚本自动算 `d_pitch = 43 − 训练pitch`）；`--d-pitch/--d-roll/--d-yaw` 仍可做残差微调。符号：正 `d_pitch` = 实机比训练**多下俯**。
- **与仿真互斥**：仿真 `unitree_mujoco` 也用同名 `/dev/shm` 发布深度；脚本检测到本机有 `unitree_mujoco` 进程会直接拒绝启动（确需并行加 `--allow-sim`），避免覆盖仿真深度、污染 sim2sim 结果。
- 实机日志自查：`[State_Llp] attached depth shm 'llp_depth_shm' (64x48 float32).`、`[State_G1Depth] attached depth shm 'g1depth_depth_shm' (106x60).`、`[State_Zx] attached depth shm 'zx_depth_shm' (48x32 float32).`、`[State_Depth52000] attached depth shm 'depth52000_shm' (48x32 float32).`、`[State_Yf] attached depth shm 'yf_depth_shm' (48x32 float32).`、`[State_Yz] attached depth shm 'yz_depth_shm' (106x60 float32).`；若 shm 大小不符（例如误挂 PHP 的 106×60），`State_Llp` / `State_Depth52000` / `State_Yf` / `State_Yz` 会报 size mismatch 并拒绝 attach（不再静默截取）。
- 其他查看器：`python3 scripts/llp_depth_viewer.py --shm zx_depth_shm --width 48 --height 32 --max-range 5.0 --no-window` 也可看 G1Depth/ZX；Depth52000 用 `--shm depth52000_shm --width 48 --height 32 --max-range 3.0`；Yf 用 `--shm yf_depth_shm --width 48 --height 32 --max-range 3.0`；Yz 用 `--shm yz_depth_shm --width 106 --height 60 --max-range 3.0`（默认参数是 LLP）。

#### 4.4 手柄操作指南

| 当前状态              | 按键     | 目标状态               | 说明                          |
|----------------------|---------|-----------------------|------------------------------|
| Passive（阻尼模式）    | L2 + Up | FixStand              | 进入力矩模式，调整机器人姿态至触地 |
| FixStand             | R2 + A  | Velocity              | 进入运控模式（速度控制）         |
| Velocity / FixStand  | R1 + A  | 自定义locomotion       | 进入自定义locomotion           |
| 自定义locomotion      | R1 + Up/left/down/right | 自定义动作  | 进入自定义动作1                |

| 任意状态              | L2 + B  | Passive               | 回到阻尼模式（**急停**）         |

> 键盘辅助（仿真调试）：`a`=Passive，`b`=FixStand，`c`=Velocity，`d`=自定义策略（PHP 预设即为 PHP，需 `-c config_php.yaml` 启动；Depth52000 / yz / yf / dx 预设分别用 `-c config_depth52000.yaml` / `config_yz.yaml` / `config_yf.yaml` / `config_dx.yaml`）
PHP的按键为R1+Y

## 🎉  致谢

本仓库开发离不开以下开源项目的支持与贡献，特此感谢：

- [mjlab](https://github.com/mujocolab/mjlab.git): 构建训练与运行代码的基础。
- [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking.git): 用于动作跟踪的通用人形机器人控制框架。
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl.git): 强化学习算法实现。
- [mujoco_warp](https://github.com/google-deepmind/mujoco_warp.git): 提供 GPU 加速渲染与仿真接口。
- [mujoco](https://github.com/google-deepmind/mujoco.git): 提供强大仿真功能。

终端1（默认 Zx 场景/深度）：
cd ~/g1_ws/unitree_rl_mjlab/simulate/build
./unitree_mujoco --init-pose ../init_pose_llp.yaml
终端1（LLP 平地，切 rev1 场景 + llp 深度，箱体放远）：
cd ~/g1_ws/unitree_rl_mjlab/simulate/build
./unitree_mujoco -o llp --obstacle-dist 20.0 --init-pose ../init_pose_llp.yaml
终端2（与终端1 的 preset 匹配）：
cd ~/g1_ws/unitree_rl_mjlab/deploy/robots/g1/build
./g1_ctrl -n lo -c config_zx.yaml        # 默认 Zx 场景时
# 或：./g1_ctrl -n lo -c config_llp_loco.yaml   # -o llp --obstacle-dist 20 时

终端3深度：
cd ~/g1_ws/unitree_rl_mjlab
python3 scripts/llp_depth_viewer.py


python3 scripts/llp_depth_viewer.py --shm g1depth_depth_shm --width 106 --height 60 --max-range 3.0

相机角度调整：
ssh unitree@192.168.123.164

conda activate g1brainco
cd ~/camera_dr
python3 measure_camera_pitch.py  --frame floor --target 27  --roi "400:476,150:700"

PHP为27，hiking为48

# php需要的深度发布器：
/usr/bin/python3 ~/wu/realsense_depth_shm_publisher.py --mode php --stream-fps 15 --rate 10 --stats --preview

测试脚本没有问题，视角调整后深度相机有问题
php真实相机视角的确定，php使用的视距范围
php原部署包的参考

