# G1 29DoF EDU 越障策略部署说明

适用模型包 **`depth_ppo_30000_exported`**，使用单帧本体观测和四帧深度图。本文定义数据接口与时间顺序，可以接入自建的 C++、Python 或其他控制框架。所有相对路径均以本目录为起点。[离线对照程序](#offline)只需要 NumPy、ONNX Runtime 和包内文件，无需训练仓库或机器人。

## 1. 先把两张计算图接起来

每 20 ms 推理一次。两个模型的输入名均为 `input`，输出名均为 `output`，数据类型为连续的 `float32`，batch 固定为 1。

```text
深度历史 [1,4,32,48] ── 0-depth.onnx ──→ F [1,64] ───┐
                                                      ├─→ X = concat(Pn, F) [1,160] ─→ actor.onnx ─→ A [1,29]
单帧本体  [1,96] ── policy_normalizer.npz ─→ Pn [1,96] ┘
```

| 文件 | 作用 |
|---|---|
| [exported/0-depth.onnx](exported/0-depth.onnx) | 深度编码器，opset 18。保留网络输出的 64 个值，包含最后一层 ELU |
| [exported/actor.onnx](exported/actor.onnx) | 动作网络，opset 12。输入前 96 个值是归一化本体，后 64 个值是视觉特征 |
| [exported/policy_normalizer.npz](exported/policy_normalizer.npz) | 与本次模型配套的冻结统计量，两个 ONNX 都没有内置这一步 |
| [params/agent.yaml](params/agent.yaml) | 核对 `student_obs_schema`、网络与归一化配置 |
| [params/env.yaml](params/env.yaml) | 核对观测、默认姿态、执行器、控制周期和相机设置。含训练专用 YAML 标签及绝对路径，运行时无需解析 |

**6240 = 96 + 4×32×48** 是训练端编码前的总维度。actor 直接接收 160 维。推理只加载上面三个 `exported/` 文件。`load_checkpoint: model_28000.pt` 是训练续训来源，部署无需寻找该文件。训练中的 critic、高程图、冻结 DAgger、动作参考 NPZ、阶段 mask 和目标点均不参与推理。

## 2. 控制周期和数据流

将相机采集、策略推理和底层执行三个环节解耦。可用带序号、时间戳的双缓冲传递完整快照，避免读取一半更新的数据。初始化时加载两张计算图并离线预热，预热不更新控制历史。

| 环节 | 频率 | 每次做什么 |
|---|---|---|
| 深度采集 | 30 Hz | 采集新帧，完成第 4 节处理，发布最新完整图像、采集时间、到达时间和帧号 |
| 策略推理 | **50 Hz** | 取一份最新机器人状态、速度指令和已到达深度图，推进四帧历史，推理一次 |
| 底层控制 | 按目标平台周期 | 保持最新有效关节目标，经控制器的限位和故障处理后执行。训练物理步长 5 ms，动作每 4 步更新 |

```text
进入策略或重新初始化
    等状态和第一张有效深度图都就绪
    a_prev = zeros(29)
    清空深度历史
每个 20 ms 控制时刻
    取得完整、未过期的状态与最新已到达深度图 D
    若为首步，history = [D, D, D, D]
    否则，history = [history[1], history[2], history[3], D]
    P = 按第 3 节组装原始本体向量，使用上一步的 a_prev
    Pn = (P - mean[:96]) / (std[:96] + eps)
    F = depth_encoder(history)
    A = actor(concat(Pn, F))
    q_des = q0 + A
    校验输出并按关节名映射到执行器，发布完整目标
    成功提交本步后，a_prev = copy(A)
```

**历史队列跟随 50 Hz 策略时钟。** 相机帧依次为 A、B、C，若五次推理读到 `A A B B C`，则第五次输入为 `[A,B,B,C]`。四个通道从旧到新，覆盖三个控制间隔，即 60 ms。即使本次没有新图也推进一次，保留重复帧。不要等待相机阻塞控制，也不要在入队前去重。若相机重启、仿真重置或重新进入策略，丢弃旧历史并重新初始化。

## 3. 本体输入 P 与归一化

所有索引从 0 开始，区间右端不包含在内。采用机器人坐标系 +X 向前、+Y 向左、+Z 向上。下表各项均只用**当前一帧**，不叠加五帧历史。

| P 的区间 | 维数 | 训练字段 | 输入定义 |
|---|---:|---|---|
| `[0,3)` | 3 | `velocity_command` | 机体速度指令 `[vx,vy,wz]`，m/s、m/s、rad/s。填期望值，不填测量值 |
| `[3,6)` | 3 | `projected_gravity` | 世界单位重力方向在 **pelvis** 坐标系的分量，直立静止时约 `[0,0,-1]` |
| `[6,9)` | 3 | `base_ang_vel` | pelvis 自身坐标系角速度 `[wx,wy,wz]`，rad/s |
| `[9,38)` | 29 | `joint_pos_rel` | 测得关节角按策略顺序排列后减 `q0`，rad |
| `[38,67)` | 29 | `joint_vel` | 测得关节速度按策略顺序排列，rad/s |
| `[67,96)` | 29 | `last_action` | 上一策略周期 actor 的 29 维原始输出，保持策略顺序。首步全零 |

**IMU 坐标系。** 若 `R_WB` 把 pelvis 系向量转到世界系，重力输入就是 `R_WBᵀ · [0,0,-1]`。先归一化四元数并确认库的分量顺序。对表示机体到世界旋转的 `(w,x,y,z)`，等价公式为 `[2(wy−xz), −2(yz+wx), 2(x²+y²)−1]`。正 roll 0.16 rad 时应得到约 `[0,-0.159318,-0.987227]`。不要直接填加速度计数值或乘 9.81。优先使用已核实的骨盆 IMU。若只有 torso IMU，必须结合腰关节姿态和相对角速度换算，不能直接代入。相机安装在 torso，策略的惯性观测来自 pelvis。

**指令。** 训练中翻越环境始终使用 `[1,0,0]`。平地训练范围为 `vx ∈ [-0.5,1.0]`、`vy ∈ [-0.5,0.5]`、`wz ∈ [-1.5,1.5]`，另有零指令。平地与翻越共用一个 actor，外部无需切换策略或输入动作进度。目标到达在训练中由环境判定，**模型不会根据训练目标点自动停车**。实际速度指令、何时停止和退出策略由上层决定。

**归一化。** NPZ 中 `mean`、`std` 为 `float32[1,6240]`，按行展开后只取前 96 项。`eps` 为标量 `float64`，值为 0.01，计算时转成 float32。`normalize_mask` 长度为 6240，只有前 96 个值为真。`until=-1` 无需参与计算。逐维执行 `Pn[i]=(P[i]-mean[i])/(std[i]+0.01)`。不要对 std 开方，亦不要再加经验缩放、在线更新统计或对视觉特征做第二次归一化。

## 4. 深度相机与四帧输入

### 实机采集

以 D435i 的原始、已校正深度流 `848×480 @ 30 Hz`、`Z16` 为目标。关闭向 RGB 对齐。读取设备实际的 `depth_scale`，将每个采样点换算为米制光轴深度 `Z = Z16 × depth_scale`。图像左上角为原点，列向右，行向下。若上游已给出米制 Z，跳过单位换算。见 [RealSense SDK 深度格式与单位](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0#depth-image-formats)。

1. **全视野缩放到宽 48、高 32。** 对目标列 `u=0…47`、行 `v=0…31`，源列为 `floor((u+0.5)×848/48)`，源行为 `floor((v+0.5)×480/32)`。这是按像素中心取最近邻。可直接预计算两张索引表。首末源列是 8、839，首末源行是 7、472。保留全幅，不裁边、不补黑边、不镜像。若驱动每行有填充，取值时遵守行跨度。
2. **处理有效范围。** 只有有限且 `0.3 ≤ Z ≤ 3.0` 的值有效。有效值归一化为 `(Z−0.3)/2.7`。零、负数、NaN、Inf、过近和过远一律填 `1.0`。先判断有效性，直接把过近值截到 0.3 会颠倒缺测含义。
3. **打包。** 单帧 `float32[32,48]`，四帧堆叠成 NCHW `[1,4,32,48]`。连续数组偏移为 `(t*32+v)*48+u`，`t=0` 最旧，`t=3` 最新。不要调用伪彩色或预览图转换。

| 输入 Z（米） | 0 | 0.20 | 0.30 | 1.65 | 3.00 | 3.10 | NaN |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN 像素值 | 1 | 1 | 0 | 0.5 | 1 | 1 | 1 |

本模型训练时开启了深度噪声、丢点、边缘及块状空洞、模糊和偶发整帧异常。**实机不再人工叠加这些扰动**，也不额外模拟训练中的 0～40 ms 延迟、±5 ms 抖动与 1% 丢帧。先用上述确定性预处理对齐，不默认加填洞、空间滤波或时间平滑。训练使用的 nominal profile 未读取本机标定，首轮接入请记录设备实际分辨率、帧率、内参、单位和帧龄。

### 仿真复现

| 项目 | 训练设置 |
|---|---|
| 机器人和挂载 | G1 29DoF Rev 1.0，父坐标系 `torso_link` |
| 相机平移 | `(0.0576235, 0.01753, 0.42987)` m，相对 torso |
| 朝向 | 相机向前下俯 47.6°。ROS 光学系到 torso 的四元数 `wxyz=(-0.255707186, 0.659252482, -0.659252482, 0.255707186)`。两种表达描述同一姿态，选其一，勿重复叠加俯角 |
| 光学轴 | ROS 光学系 +X 右、+Y 下、+Z 前。若渲染器为 OpenGL 相机系，转换为 +X 右、+Y 上、−Z 前 |
| 名义投影 | 水平 87°、垂直 58°，按 848×480 推算 `fx≈446.803, fy≈432.971, cx=423.5, cy=239.5`。若直接构造 48×32 理想针孔光线，`fx≈25.291, fy≈28.865, cx=23.5, cy=15.5`，像素中心以整数编号 |
| 深度语义 | 使用到成像平面的距离。若渲染器给出归一化射线的命中距离 `r`，则 `Z=r·cos(射线与光轴夹角)`。无命中按无效深度处理，保留手臂等自身可见遮挡 |

训练为节省显存，先用 48×32 的方形像素 RTX 代理相机，再按目标内参最近邻取样。上表的理想针孔是几何近似。若要复现训练的光线量化，对第 1 步得到的源像素 `(u_s,v_s)` 计算下式，仅用于仿真。不要在实机采样后再执行这一步。

```text
f_proxy = 48 / 1.980447791404966
x_proxy = round_nearest_even((u_s - 423.5) / fx_source * f_proxy + 24)
y_proxy = round_nearest_even((v_s - 239.5) / fy_source * f_proxy + 16)
ray_optical = [(x_proxy - 24) / f_proxy, (y_proxy - 16) / f_proxy, 1]
```

仿真里以独立的 30 Hz 绝对时间表采图，每个采集截止时间按 `t₀+n/30` 推进，落在下一物理步时执行。若每次都从实际采集时刻再加 1/30 秒，离散步长会产生累计漂移。复现标准 Play 可用固定的 20 ms 交付延迟，首帧立即填充。实际硬件按真实到达时刻读取。

## 5. 关节顺序、位置目标与增益

`i` 是策略索引，`j` 是宇树 G1 29DoF 的 SDK 关节编号。表中采用关节空间的 pitch/roll（PR）定义，适用于腰部 3 轴和两侧手腕都可用的机型。若驱动采用其他编号或并联电机 A/B 坐标，先按关节名称核对并完成相应运动学转换。编号参考[宇树 G1 SDK2 示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/low_level/g1_ankle_swing_example.cpp#L77-L117)。导出 YAML 的关节选择是 `.*`，下面补全了训练工程的展开顺序。

```text
M[i] = j
M = [0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28]

对每个 i = 0…28
    j = M[i]
    P[9+i]  = q_measured[j] - q0[i]
    P[38+i] = dq_measured[j]
    P[67+i] = a_prev[i]
    推理完成后，将 q0[i] + A[i] 写到 q_des[j]
    同一行的 Kp、Kd 也写到 j
```

| i | 关节名 | j | q0 (rad) | Kp (N·m/rad) | Kd (N·m·s/rad) |
|---:|---|---:|---:|---:|---:|
| 0 | left_hip_pitch_joint | 0 | -0.312 | 40.17923847 | 2.55788977 |
| 1 | right_hip_pitch_joint | 6 | -0.312 | 40.17923847 | 2.55788977 |
| 2 | waist_yaw_joint | 12 | 0.000 | 40.17923847 | 2.55788977 |
| 3 | left_hip_roll_joint | 1 | 0.000 | 99.09842778 | 6.30880185 |
| 4 | right_hip_roll_joint | 7 | 0.000 | 99.09842778 | 6.30880185 |
| 5 | waist_roll_joint | 13 | 0.000 | 28.50124620 | 1.81444569 |
| 6 | left_hip_yaw_joint | 2 | 0.000 | 40.17923847 | 2.55788977 |
| 7 | right_hip_yaw_joint | 8 | 0.000 | 40.17923847 | 2.55788977 |
| 8 | waist_pitch_joint | 14 | 0.000 | 28.50124620 | 1.81444569 |
| 9 | left_knee_joint | 3 | 0.669 | 99.09842778 | 6.30880185 |
| 10 | right_knee_joint | 9 | 0.669 | 99.09842778 | 6.30880185 |
| 11 | left_shoulder_pitch_joint | 15 | 0.200 | 14.25062310 | 0.90722284 |
| 12 | right_shoulder_pitch_joint | 22 | 0.200 | 14.25062310 | 0.90722284 |
| 13 | left_ankle_pitch_joint | 4 | -0.363 | 28.50124620 | 1.81444569 |
| 14 | right_ankle_pitch_joint | 10 | -0.363 | 28.50124620 | 1.81444569 |
| 15 | left_shoulder_roll_joint | 16 | 0.200 | 14.25062310 | 0.90722284 |
| 16 | right_shoulder_roll_joint | 23 | -0.200 | 14.25062310 | 0.90722284 |
| 17 | left_ankle_roll_joint | 5 | 0.000 | 28.50124620 | 1.81444569 |
| 18 | right_ankle_roll_joint | 11 | 0.000 | 28.50124620 | 1.81444569 |
| 19 | left_shoulder_yaw_joint | 17 | 0.000 | 14.25062310 | 0.90722284 |
| 20 | right_shoulder_yaw_joint | 24 | 0.000 | 14.25062310 | 0.90722284 |
| 21 | left_elbow_joint | 18 | 0.600 | 14.25062310 | 0.90722284 |
| 22 | right_elbow_joint | 25 | 0.600 | 14.25062310 | 0.90722284 |
| 23 | left_wrist_roll_joint | 19 | 0.000 | 14.25062310 | 0.90722284 |
| 24 | right_wrist_roll_joint | 26 | 0.000 | 14.25062310 | 0.90722284 |
| 25 | left_wrist_pitch_joint | 20 | 0.000 | 16.77832748 | 1.06814150 |
| 26 | right_wrist_pitch_joint | 27 | 0.000 | 16.77832748 | 1.06814150 |
| 27 | left_wrist_yaw_joint | 21 | 0.000 | 16.77832748 | 1.06814150 |
| 28 | right_wrist_yaw_joint | 28 | 0.000 | 16.77832748 | 1.06814150 |

例如策略输出 `A[9]` 控制左膝，写入 `q_des[3] = 0.669 + A[9]`。下个周期 `P[76]` 回填 `A[9]`，不能回填目标角或 SDK 顺序数组。进入策略前若需要准备姿态，按表将 `q0` 映射到执行器顺序，并由已有姿态控制器平滑过渡。

本包采用 `JointPositionAction`，`scale=1.0`、`use_default_offset=true`、`clip=null`。`offset: 0.0` 会被关节默认角覆盖，见 [Isaac Lab 动作定义](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions.py#L175-L180)。输出是相对固定 `q0` 的位置偏移。不要累加到当前角度，不做 tanh、额外动作缩放或随机采样。

采用关节位置接口时，目标速度为 0，前馈力矩为 0，按表传入名义增益。若仿真后端只有力矩接口，等效 PD 为 `Kp·(q_des−q)−Kd·dq`，按后端执行器能力限幅。底层已有 PD 时只传目标与增益，避免重复计算。表内为训练名义参数，实际执行仍需保留平台的关节保护、控制权管理和故障处理。

<a id="offline"></a>
## 6. 离线验证，不连接机器人

在本模型包根目录运行以下 Python 代码。依赖为 `numpy` 和 `onnxruntime`，CPU 即可。测试特意使用左右不对称的关节值、非零上一动作、非平坦图像和重复帧，便于识别顺序错误。**合成数据及其输出仅用于数字对比，不能作为机器人动作指令。**

```python
from pathlib import Path
import hashlib
import numpy as np
import onnxruntime as ort

p = Path("exported")
for name in ("0-depth.onnx", "actor.onnx", "policy_normalizer.npz"):
    print(name, hashlib.sha256((p / name).read_bytes()).hexdigest())

M = np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])
q0 = np.array([-.312,-.312,0,0,0,0,0,0,0,.669,.669,.2,.2,-.363,-.363,
               .2,-.2,0,0,0,0,.6,.6,0,0,0,0,0,0], np.float32)
assert sorted(M.tolist()) == list(range(29))
with np.load(p / "policy_normalizer.npz", allow_pickle=False) as f:
    mean = f["mean"].reshape(-1)
    std = f["std"].reshape(-1)
    eps = np.float32(f["eps"].item())
    assert mean.size == std.size == 6240
    assert np.array_equal(f["normalize_mask"], np.arange(6240) < 96)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()

def session(name):
    return ort.InferenceSession(str(p / name), providers=["CPUExecutionProvider"])

cnn, actor = session("0-depth.onnx"), session("actor.onnx")
def run(model, data):
    return model.run(["output"], {"input": np.ascontiguousarray(data, dtype=np.float32)})[0]

def image(raw_z16, scale_m):
    assert raw_z16.shape == (480, 848)
    u = ((2*np.arange(48)+1)*848)//96
    v = ((2*np.arange(32)+1)*480)//64
    z = raw_z16[np.ix_(v, u)].astype(np.float32) * np.float32(scale_m)
    valid = np.isfinite(z) & (z >= .3) & (z <= 3.)
    return np.where(valid, (z - .3) / 2.7, 1.).astype(np.float32)

# 合成输入。图像左上角缺测，右下角超量程。时间顺序为 A、B、B、C。
y, x = np.ogrid[:480, :848]
def frame(k):
    raw = (400 + (3*x + 5*y + 307*k) % 2400).astype(np.uint16)
    raw[:80, :120] = 0
    raw[390:, 700:] = 3400
    return image(raw, .001)

D = np.stack([frame(k) for k in (0, 1, 1, 2)])[None]
j = np.arange(29, dtype=np.float32)
q_sdk = np.empty(29, np.float32)
q_sdk[M] = q0
q_sdk += .002*(j-14)
dq_sdk = .03*(14-j)
a_prev = .005*(j-14)  # 此处 j 的数值作为策略索引
# 合成姿态为绕 X 轴正转 0.16 rad，四元数 wxyz = (cos(.08),sin(.08),0,0)
base = np.array([1,0,0, 0,-np.sin(.16),-np.cos(.16), .11,-.22,.33], np.float32)
P = np.concatenate([base, q_sdk[M]-q0, dq_sdk[M], a_prev])[None]
Pn = (P - mean[:96]) / (std[:96] + eps)
F = run(cnn, D)
X = np.concatenate([Pn, F], axis=1)
A = run(actor, X)
target_sdk = np.empty(29, np.float32)
target_sdk[M] = q0 + A[0]
assert D.shape == (1,4,32,48) and P.shape == (1,96) and F.shape == (1,64)
assert X.shape == (1,160) and A.shape == (1,29) and np.isfinite(target_sdk).all()
np.set_printoptions(precision=7, suppress=True, linewidth=120)
for name, a in [("Pn", Pn), ("F", F), ("A", A), ("target_sdk", target_sdk)]:
    print(name, a.ravel()[:6])
# 如需逐元素比对，可取消下面两行的注释，保存到当前目录。
# np.savez("offline_reference.npz", q_sdk=q_sdk, dq_sdk=dq_sdk, a_prev=a_prev,
#          depth=D, raw_proprio=P, norm_proprio=Pn, feature=F, actor_in=X, action=A, target_sdk=target_sdk)
```

使用包内模型和 ONNX Runtime CPU 1.22.0 得到以下各数组的前六个值。

```text
Pn          [ 0.8187923,  0.0028931, -0.0007458, -0.3976275, -1.2244748, -0.3067778]
F           [-1.0000000,  0.8197611, -0.9611091, -0.9999996, -0.9994549,  2.1078753]
A           [ 0.0564854, -0.0243308, -0.0069391,  0.0859532, -0.0662373, -0.0940511]
target_sdk  [-0.2555146,  0.0859532, -0.0792647,  0.6468688, -0.2586823,  0.0241824]
```

文件 SHA-256 如下，可先排除模型和归一化器混用。

```text
7296f5f689fa0e9d113c222cb1fadc06314b98c807fbd1788afb61fe1d1bd910  exported/0-depth.onnx
3853ea2291f6c2b0e4e3c9a310628ba59564a9244a7137cd58a1f0ea117d50bf  exported/actor.onnx
f508eaed08c1bf086f29c44a7a07bb09d05c34f60a3e4208f394a5ef6afaad65  exported/policy_normalizer.npz
```

在目标框架中构造相同输入，逐元素比较完整数组。可先用 FP32 CPU、`rtol=1e-4, atol=1e-5` 作为排查起点，再分别评估加速后端与低精度误差。

| 最先出现偏差的位置 | 优先排查 |
|---|---|
| `D` | 单位、无效值、像素中心、宽高、行跨度、四帧顺序和重复帧 |
| `P` / `Pn` | IMU 方向、关节映射、上一动作、默认姿态、`std+eps` |
| `F` | 输入是否为 NCHW、是否重复归一化、是否取了完整 CNN 输出 |
| `X` / `A` | 96 维在前、64 维在后，是否加载本包 actor |
| `target_sdk` | 默认角是否只加一次、策略到电机的反向写入、位置与力矩接口是否混用 |

## 7. 闭环联调顺序

1. **先做离线对照和只读采集。** 检查 29 个关节能否按名称双向映射。核对正向倾斜时重力符号、静止角速度、图像上下左右、有效深度比例以及实际相机帧龄。首个动作前确保 4 个通道都已有图。
2. **用仿真检查时序和行为。** 先看平地站立与行走，再测翻越。训练箱体横向宽约 1.044 m、沿行进方向厚约 0.713 m，顶面距地约 **0.586 m**。配置中的 0.66 m 是实体总高，箱底部分埋入地面。可从骨盆距前侧约 1.99 m、正对箱体的场景开始，以 `[1,0,0]` 复现训练指令。
3. **验证异常退出。** 记录帧号、帧龄、状态时间戳、推理耗时、动作和最终目标。区分正常重复帧与传感器停更。先在仿真中验证相机断流、无效状态、推理超时、非有限输出、控制权切换和紧急停止。异常时阻止继续下发过期目标，并交给平台已验证的保护流程。实机超时阈值由实测延迟及控制系统确定。
4. **确认平台控制条件后再实机联调。** 验证状态切换、支撑与急停条件，先做受保护的站立和平地测试。离线结果只能验证推理与映射，本包不包含底层驱动、起身、自动停车或急停控制器，也未在此处完成实机闭环验证。
