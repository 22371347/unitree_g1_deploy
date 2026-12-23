# 笔记本端初步结论：GL / 构建 / 仿真配置核查（回传组员）

> 对应文档：`CROSS_MACHINE_GL_FPS_TEST.md`（lab-4090 编写）
> 本端机器：RTX 3050 Laptop（`leo-Jiaolong15K-Series-GM5BGEE`）
> 日期：2026-12-20
> 状态：**初步结论**（环境 + GL 探测 + 构建核查已完成；§3/§4/§5 的基准与 C++ 实测待补测）

---

## 0. 一句话结论

1. **本机默认 OpenGL 渲染器就是 NVIDIA RTX 3050**（`GL_RENDERER = NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2`），不是 `llvmpipe`；设置 PRIME 后结果相同。
   - 按 `CROSS_MACHINE_GL_FPS_TEST.md` §7 规则 1：lab（4090）的 10–20fps 画面差异**主因很可能是 lab 默认 `llvmpipe`**，而非策略/CPU。
2. **发现一个需要先修的构建问题**：本机 `unitree_rl_mjlab/simulate/build`（`unitree_mujoco`）当前是 **Debug（`-O0 -g`）**；`deploy/robots/g1/build`（`g1_ctrl`）是 Release。按文档 §1 要求，跨机对比前应统一为 Release（命令见 §3）。
3. 本端代码 HEAD 与文档基线一致（`21cd296`），但工作区有未提交改动（见 §1），跨机对账时需要注明。

---

## 1. 环境与版本（对应文档 §1 / §6.1）

### 1.1 机器

| 项 | 值 |
|---|---|
| hostname | `leo-Jiaolong15K-Series-GM5BGEE` |
| OS | Ubuntu 22.04，内核 `6.8.0-149-generic` x86_64 |
| CPU | AMD Ryzen 7 7435H，16 线程 |
| GPU / 驱动 | NVIDIA GeForce RTX 3050 Laptop GPU，驱动 `580.196.07` |
| 显示 | `DISPLAY=:1`，X11（Xorg），`XDG_SESSION_TYPE=x11` |
| 电源 | `AC0/online=1`（已插电） |
| CPU governor | `powersave` |
| `MUJOCO_GL` | 未设置（`<unset>`） |
| `/dev/nvidia*` | 存在（nvidia0 / nvidiactl / nvidia-modeset / nvidia-uvm / nvidia-uvm-tools） |

### 1.2 仓库状态（`~/g1_ws/unitree_rl_mjlab`）

| 项 | 值 |
|---|---|
| HEAD | `21cd2967013a06ded9f4d115d3a61b7ee9fce33a`（与文档基线 21cd296 一致） |
| 分支 | `full-version` |
| 未提交修改 | `README_zh.md`、`scripts/realsense_depth_shm_publisher.py`、`simulate/config.yaml`、`simulate/src/obstacle.h`、`simulate/src/param.h`、`src/assets/robots/unitree_g1/xmls/scene_g1.xml`、`.../scene_g1_rev1.xml` |
| 未跟踪 | `download/`、`src/assets/robots/unitree_g1/xmls/surface4_terrain.xml`、`user.md` |
| policy sha256 | 未核对（待补） |

> 说明：工作区 ≠ 21cd296（含 `-o field/surface4` 预设与 `obstacle.h/param.h` 改动），对比时需注明；本次未做任何提交/重建。

### 1.3 构建与依赖版本

| 项 | `simulate/build/unitree_mujoco` | `deploy/robots/g1/build/g1_ctrl` |
|---|---|---|
| `CMAKE_BUILD_TYPE` | **Debug** | Release |
| 实际 CXX flags | `-std=c++17 -g -O0 -fPIC -g` | `-O3 -DNDEBUG` |
| 二进制 | 19 MB，`with debug_info, not stripped`（12-20 11:28） | 6.9 MB，`not stripped`（12-19 17:53） |
| 编译器 | `/usr/bin/c++`（GCC 11） | 同左 |
| C++ MuJoCo | **3.3.6**（`mjVERSION_HEADER 336`，内嵌 `simulate/mujoco/lib/libmujoco.so.3.3.6`） | — |

- Python 侧：系统 `python3`（3.10.12）的 `mujoco = 3.17.0`；conda 环境可见 `beyondmimic 3.9.0`、`gmr 3.17.0`、`hsinference 3.17.0`、`hsmujoco 3.17.0`、`instinct 3.13.0`。**未发现名为 `unitree_rl_mjlab` 的训练 conda 环境**（待确认训练用哪个环境）。
- 注意：**C++ MuJoCo 3.3.6 与 Python MuJoCo 3.17.0 版本不同**，跨链路（C++ sim2sim vs mjlab play）对比需分开对待。

---

## 2. GL 后端探测（对应文档 §2 / §6.2）

命令（探测脚本取自 `~/Downloads/gl_probe.py`，本仓库无该文件）：

```bash
python3 ~/Downloads/gl_probe.py
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia python3 ~/Downloads/gl_probe.py
```

输出：

| 组 | `GL_VENDOR` | `GL_RENDERER` | `GL_VERSION` |
|---|---|---|---|
| 默认（不设 offload） | NVIDIA Corporation | **NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2** | 4.6.0 NVIDIA 580.196.07 |
| PRIME（`__NV_PRIME_RENDER_OFFLOAD=1` + `__GLX_VENDOR_LIBRARY_NAME=nvidia`） | NVIDIA Corporation | NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2 | 4.6.0 NVIDIA 580.196.07 |

- 本机**默认就是硬件 GL**，没有 lab 的 `llvmpipe` 回退问题（因为 Xorg 的显示驱动挂在 NVIDIA 上，`nvidia-smi` 显示该 GPU `display_active=Enabled`）。
- 结论（文档 §7 规则 1）：若 lab 端 `GL_RENDERER` 是 `llvmpipe`，则 lab 需要：
  ```bash
  export __NV_PRIME_RENDER_OFFLOAD=1
  export __GLX_VENDOR_LIBRARY_NAME=nvidia
  ```
  两条都要设（只设后者会 GLX context 创建失败）。

---

## 3. `unitree_rl_mjlab` 仿真配置摘要（与帧率/时序判读相关）

### 3.1 渲染路径

- **查看器**：主线程 `sim->RenderLoop()`（全窗口 RGB，`sim.refresh_rate = 60`）；`main.cc` 注释明确「viewer's RenderLoop is the main CPU consumer in software GL」。
- **深度相机**：`simulate/src/depth_camera.cc` 在主线程建隐藏 GLFW 窗口/独立 context（`PrepareContext`），物理线程 `Init()` 接管；`MaybeUpdate()` 在**物理线程且持有 `g_mj_mutex`**时执行 `mjr_render` + `mjr_readPixels`（离屏、reverse-Z 反解为米制深度）。
- **`--headless`**：隐藏窗口并跳过 `RenderLoop`（深度相机仍用 GL 运行）→ 可用它隔离策略/物理时序。

### 3.2 四路深度流（`simulate/src/depth_camera.h`）

| `--depth-stream` | shm | 分辨率 | 频率 | 量程 (m) | 相机 | 说明 |
|---|---|---|---|---|---|---|
| `php` | `depth_raw_shm` | 106×60 | 10 Hz | [0.3, 3.0] | `d435i_depth` | 隐藏 `torso_link` 自身几何 |
| `llp` | `llp_depth_shm` | 64×48 | 30 Hz | [0, 5.0] | `llp_depth` | 隐藏自身几何 |
| `g1depth` | `g1depth_depth_shm` | 106×60 | 10 Hz | [0.3, 3.0] | `g1depth_camera` | 隐藏自身几何 |
| `zx` | `zx_depth_shm` | 48×32 | 30 Hz | [0, 5.0] | `zx_depth`（CPU 射线投射代理） | 不隐藏自身；额外 20 ms 交付延迟 |

- **默认 `simulate/config.yaml`：`depth_stream: "zx"`，只渲染 zx 一路**；`--depth-stream all` 才会四路全开（注释明确为了避免软件 GL 把 50 Hz 策略线程拖垮）。
- 在 `llvmpipe` 下（参考 lab 实测：64×48 深度 12.1 ms/帧、480×360 RGB 97.1 ms/帧），`llp` 30 Hz 深度每 33 ms 持物理锁渲染约 12 ms，会直接扰动 50 Hz 时序 —— 这属于**软件 GL 的时序污染**，不是策略问题。

### 3.3 物理/时序（`simulate/src/main.cc`）

| plant mode | 状态 | timestep | integrator | cone / impratio | PD |
|---|---|---|---|---|---|
| 0 | Passive / FixStand（真实 plant） | 2 ms | Euler | pyramidal / 1 | 1 kHz 异步 DDS |
| 1 | LLP / D50 / D51 / C2（训练 plant） | 5 ms | implicitfast | elliptic / 10 | 5 ms 同步 explicit PD |
| 2 | Zx / Velocity / team | 5 ms | implicitfast | pyramidal / 1 | 1 kHz 异步桥 |

- 物理线程 pacing：`refreshTime = simRefreshFraction(0.7) / refresh_rate(60) ≈ 11.7 ms`；默认 1× 实时（`percentRealTime[0]=100`）；`mj_step` 后默认 `mj_forward`（`--no-fwd-after-step` 可关）。
- 仿真时间每步写 `llp_simtime_shm`（`g1_ctrl --sim-time-sync` 用）；`--trace` 默认 50 Hz 记录 CSV；默认 `--hold-until-policy`（等 LowCmd kp>0），`--hold-until-policy-ready` 等首帧 action（settle 20 ms）。
- 控制侧：LLP `deploy.yaml` `step_dt: 0.02`（50 Hz）；PHP `student.onnx` `time_step` 恒 0。

### 3.4 默认场景

- 默认：`scene_climb_v2_zx.xml`（自带 `climb_box`，顶面约 0.586 m）+ `obstacle: "none"` + `depth_stream: "zx"`。
- `init_pose` 缺省 `simulate/init_pose_fixstand.yaml`（人工版）；代理自动测试用 `--init-pose simulate/init_pose_llp.yaml`。
- `-o` 预设置：`llp|llp_train`→`scene_g1_rev1.xml`+`llp`；`php|g1depth|field|surface4`→`scene_g1.xml`；`zx`→climb 场景+`zx`；显式 `-s`/`--depth-stream` 优先。

---

## 4. 待补测清单（对应文档 §3 / §4 / §5 / §6.3 / §6.4）

本次**尚未执行**（本机工作区没有文档提到的 `llp_data` 仓库 / `replay_student.py` / `mujoco_render_bench.py`）：

- [ ] `render_bench`（depth 64×48 / RGB 480×360，默认 + PRIME）
- [ ] helper no-view profile（`replay_student.py --no-view --speed 0 --profile`）
- [ ] C++ LLP / Zx 各 3 次（`--headless --trace`，记录 crossed/stable/fall、`policy_hz`）
- [ ] C++ GUI 画面 FPS（目测）
- [ ] `simulate/build` Release 重建后的同口径复测
- [ ] policy sha256、训练用 conda 环境确认

**先做的修复（建议）**：

```bash
cd ~/g1_ws/unitree_rl_mjlab/simulate
rm -rf build && mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release .. && make -j$(nproc)
# 验证：grep CMAKE_BUILD_TYPE build/CMakeCache.txt  -> Release
```

---

## 5. 结果汇总表（按文档 §6.5 模板，填已测项）

| 项 | 笔记本（RTX 3050） |
|---|---|
| hostname / CPU / GPU / 驱动 | `leo-Jiaolong15K-Series-GM5BGEE` / AMD Ryzen 7 7435H 16T / RTX 3050 Laptop / 580.196.07 |
| 是否插电 / 电源模式 / governor | AC0 online=1 / — / `powersave` |
| `unitree_rl_mjlab` HEAD / 工作区 | `21cd296`（`full-version`） / 有 7 处未提交修改 + 未跟踪文件 |
| `llp_data` HEAD | 本机工作区无该仓库（待确认） |
| policy sha256 | 待核 |
| C++ MuJoCo / Python MuJoCo / 编译器 | 3.3.6 / 3.17.0（系统 py3.10）/ GCC 11 |
| `simulate` CMAKE_BUILD_TYPE / flags | **Debug / `-O0 -g`（需重建 Release）** |
| `deploy/g1` CMAKE_BUILD_TYPE / flags | Release / `-O3 -DNDEBUG` |
| 默认 `GL_RENDERER` | NVIDIA GeForce RTX 3050 Laptop GPU/PCIe/SSE2 |
| PRIME `GL_RENDERER` | 同上 |
| depth 64×48 ms（默认 / PRIME） | 待补测 |
| RGB 480×360 ms（默认 / PRIME） | 待补测 |
| helper no-view 每步 ms / 上限 Hz | 待补测（无 llp_data helper） |
| C++ LLP crossed / stable / fall | 待补测 |
| C++ Zx crossed / stable / fall | 待补测 |
| 画面 FPS（GUI） | 待补测 |
| 仿真默认深度配置 | 仅 `zx` 一路（48×32@30Hz，20 ms 延迟） |

---

## 6. 初步判读（对照文档 §7）

1. **笔记本默认 `GL_RENDERER` 已是 NVIDIA**（lab 默认 `llvmpipe`）→ 画面/渲染效率差异主要由 GL 后端解释；lab 加上 `PRIME/GLX` 两个环境变量后应接近笔记本表现。
2. **本仓库 `simulate/build` 是 Debug(-O0)**：在 lab/笔记本任何“稳定性/时序”对比前必须统一为 Release，否则编译优化本身就是一个混淆变量（顺带一提，`simulate/CMakeLists.txt` 只有在非 Debug 时才加 `-O3 -DNDEBUG`）。
3. 本机未发现 `llp_data`（`tools/gl_probe.py`、`sim/mujoco/replay_student.py`、`tools/mujoco_render_bench.py` 均不在 `unitree_rl_mjlab` 中）——如需完成文档 §3/§4/§5，请确认 `llp_data` 路径或把只读工具同步过来。
4. 仿真侧判读顺序建议：先保证 GL 硬件后端 + Release 构建 → 用 `unitree_mujoco --headless` 测策略/物理时序 → 再看 GUI 画面 FPS；**不要把 viewer FPS 当作 `policy_hz`**。

---

## 附：本次命令记录

```bash
# GL 探测
python3 ~/Downloads/gl_probe.py
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia python3 ~/Downloads/gl_probe.py

# 仓库/构建核查
git rev-parse HEAD && git branch --show-current && git status --short
grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CXX_FLAGS_RELEASE|CMAKE_CXX_COMPILER:)' \
  simulate/build/CMakeCache.txt deploy/robots/g1/build/CMakeCache.txt
grep -E 'CXX_FLAGS' simulate/build/CMakeFiles/unitree_mujoco.dir/flags.make
file simulate/build/unitree_mujoco deploy/robots/g1/build/g1_ctrl
```

（未修改任何代码、未提交、未重建。）
