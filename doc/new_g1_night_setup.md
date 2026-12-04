# 新 G1 今晚配置实操指南（SDK + Conda + 深度相机图像集）

> 适用：**一台全新的 G1（板载机为 Jetson / aarch64 / Ubuntu 20.04）**，从零配到能跑
> `unitree_rl_mjlab` 的 `g1_ctrl`，并拿到 RealSense 深度相机测试图像集。
>
> 已有机器人上的部署路径见 [`README_zh.md`](../README_zh.md) 第 4 章，本文只管**"新机器从零到能跑"**。
>
> 🔴 **2026-11-23 对实验室这台新 G1 的实测结论**（本文部分假设已被推翻）：
> - 板载机是 Jetson aarch64，但**已预装 SDK 到 `/usr/local`（2024-01 旧版）、预装 ROS Noetic +
>   `ros-noetic-librealsense2 2.50` + `realsense2_camera`**，D435i 在 USB3 正常枚举；
> - 因此**不需要**编译 cyclonedds / librealsense，深度用 `roslaunch realsense2_camera` 即可；
> - 旧 SDK 缺 `unitree/dds_wrapper/*` 与 `unitree/idl/hg/*`，**必须**把本仓库新版 SDK 装到
>   `/opt/unitree_robotics` 并显式 `-I/opt/unitree_robotics/include`；
> - 机器人**无外网**（DNS 失败），`apt install` 一律改「PC 下 `arm64.deb` → `dpkg -i`」。
>
> 详细盘点与执行记录：`../../g1_test/inventory/robot_inventory.md`、`../../g1_test/docs/tonight_checklist.md`
> 配套脚本（本仓库 `scripts/`）：
> - `check_g1_env.sh` —— 环境自检（只读，5 分钟出结论）
> - `setup_g1_onboard.sh` —— 依赖 + SDK + `g1_ctrl` 一键编译
> - `capture_realsense_set.py` —— 深度图像集采集（color/depth/npy + 内参 + 统计）

---

## 0. 今晚的验收标准（Definition of Done）

按重要性排序，**打勾到哪算哪**，后面步骤可顺延到明天：

| # | 交付物 | 判据（可数值验证） |
|---|---|---|
| D1 | 能 SSH 进新机器人 | `ssh unitree@<IP>` 成功，`uname -m` = `aarch64` |
| D2 | `unitree_sdk2` 装好 | `/opt/unitree_robotics/lib` 有 `libunitree_sdk2.a` + `libddsc.so` + `libddscxx.so` |
| D3 | `g1_ctrl` 编译成功且 DDS 通 | 二进制存在，`ldd` 能解析 onnxruntime/ddsc；悬挂启动后稳定停在 `Passive`，终端有低状态刷新 |
| D4 | conda 可用 | `conda env list` 有 `unitree_rl_mjlab` 环境（py3.11） |
| D5 | 深度相机被识别 | `lsusb` 有 Intel 8086 设备，`rs-enumerate-devices -s` 能列出型号/序列号/固件 |
| D6 | **深度图像集落盘并回传 PC** | `~/depth_sets/<日期>_<场景>/` 内含 `color/ depth/ depth_npy/ meta.json stats.json`，`stats.json` 的有效像素占比 > 30% |
| D7 | 一页记录 | 机型/序列号/固件版本/相机序列号/IP/异常现象，写进本文末尾「今晚记录」 |

---

## 1. 出发前（在你的 PC 上，约 20 分钟）

### 1.1 打包要带过去的东西（GitHub 在机器人/云上常常不通，**必须先本地备好**）

```bash
# ① 部署目录（排除 build 与 x64 版 onnxruntime，约 250 MB）
cd ~/g1_ws/unitree_rl_mjlab
tar czf ~/g1_night_deploy.tgz \
  --exclude='deploy/robots/g1/build' \
  --exclude='deploy/thirdparty/onnxruntime-linux-x64-1.22.0' \
  deploy

# ② SDK 源码（含 thirdparty 里 aarch64 预编译 DDS 库）
cd ~/g1_ws
tar czf ~/g1_night_sdk.tgz --exclude='unitree_sdk2/build' unitree_sdk2

# ③ 脚本
cd ~/g1_ws/unitree_rl_mjlab
tar czf ~/g1_night_scripts.tgz -C scripts \
  check_g1_env.sh setup_g1_onboard.sh capture_realsense_set.py

# ④ 备用：librealsense 源码（Jetson 上大概率要源码编译，见第 6 节分支 C）
wget -O ~/librealsense-2.55.1.tar.gz \
  https://github.com/IntelRealSense/librealsense/archive/refs/tags/v2.55.1.tar.gz || \
  echo "GitHub 慢/不通 → 用 ghproxy 镜像或从本机已有缓存拷"

ls -lh ~/g1_night_*.tgz ~/librealsense-*.tar.gz
```

### 1.2 物理清单

- [ ] 网线 ×2（PC↔机器人、备用）、USB3 Type-C 短数据线（RealSense 用，2.0 线会掉到 320×240）
- [ ] 机器人**悬挂架 / 吊带**（首次上电必须悬空）
- [ ] 手柄（遥控器）+ 电池充满（>60%）；U 盘（FAT32，装上面 4 个包）
- [ ] 笔记本静态 IP 设成 `192.168.123.222 / 255.255.255.0`
- [ ] 手机拍一下机器人铭牌（型号/序列号），今晚记录要用

---

## 2. T+0：连接与体检（20 min）

```bash
# PC 侧
ping -c3 192.168.123.164          # 机器人板载机默认地址，以实际为准
ssh unitree@192.168.123.164       # 出厂密码一般是 123
```

机器人**悬挂上电**（不急，先通电看它是否进 `zero-torque` 零力矩；不要落地）。

```bash
# 机器人侧：把三个脚本传上来后先体检（5 分钟出结论）
scp ~/g1_night_scripts.tgz unitree@192.168.123.164:~/
# 机器人上：
tar xzf ~/g1_night_scripts.tgz -C ~/ && bash ~/check_g1_env.sh
```

**看最后的汇总**：
- `MISS` 里是今晚要装的项（对应第 3/4/6 节）
- `WARN` 里若出现「HOME 仅剩 xG」→ conda 环境改到外置盘（第 4 节）
- `WARN` 里若出现「未见 USB3 速率」→ 先换 RealSense 的线（第 6 节的坑）

顺手记录：`hostname`、`uname -m`、`df -h ~`、`nproc`。

---

## 3. T+20：安装 unitree_sdk2（50 min）

> 🔑 **省时点**：本仓库的 `unitree_sdk2` 在 `thirdparty/lib/{aarch64,x86_64}` **已自带预编译
> `libddsc.so` / `libddscxx.so`**。所以**不需要**像官方 README 那样先源码编译 cyclonedds，
> 直接把 SDK 装到 `/opt/unitree_robotics` 即可（`deploy/robots/g1/CMakeLists.txt` 正是找这个路径）。

```bash
# 机器人侧
mkdir -p ~/pkg && tar xzf ~/g1_night_sdk.tgz -C ~/pkg   # → ~/pkg/unitree_sdk2
bash ~/setup_g1_onboard.sh --only apt --sdk ~/pkg/unitree_sdk2
```

等价的手工命令（想看清每步时用）：

```bash
sudo apt-get install -y build-essential cmake git \
  libyaml-cpp-dev libeigen3-dev libboost-all-dev libspdlog-dev libfmt-dev zlib1g-dev
cd ~/pkg/unitree_sdk2
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)     # 先编出 example，验证工具链
sudo cmake --install build && sudo ldconfig
```

**验证（D2）**：

```bash
ls /opt/unitree_robotics/lib      # libunitree_sdk2.a libddsc.so libddsc.so.0 libddscxx.so libddscxx.so.0
ls /opt/unitree_robotics/include/unitree/robot/channel/channel_factory.hpp
```

> 不要指望在这台机器上跑 `git clone github.com/...`。缺什么就回 PC 下载再 scp。

---

## 4. T+70：Miniconda（40 min，可与第 5 节并行）

> 注意：`g1_ctrl` 是 **C++ 程序，不依赖 conda**。conda 是为 `unitree_sdk2_python` 监控脚本、
> 数据处理和后续训练环境准备的。若时间紧，**先做第 5、6 节，conda 放最后**。

Jetson 是 aarch64，要用 **aarch64 安装包**，官方源慢就用清华镜像：

```bash
mkdir -p ~/miniconda3
wget -O ~/miniconda3/miniconda.sh \
  https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-aarch64.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
~/miniconda3/bin/conda init bash && source ~/.bashrc
conda create -y -n unitree_rl_mjlab python=3.11
conda activate unitree_rl_mjlab
```

- 磁盘：conda 本体 + 一个 3.11 环境约 **2~3 GB**；`df -h ~` 不足 5 GB 时把 `~/miniconda3` 指到外置盘。
- 若板载机完全无外网：PC 侧先下好 `Miniconda3-latest-Linux-aarch64.sh`，scp 过去，安装命令不变。
- **坑**：conda 激活后 `python3` 变成 3.11，而系统 `pyrealsense2`（若有）是给 3.8 编的 →
  深度采集脚本**用系统 python3 跑**（`/usr/bin/python3 capture_realsense_set.py`），别用 conda 环境。

---

## 5. T+110：部署目录编译 g1_ctrl（40 min）

```bash
# 机器人侧
mkdir -p ~/wu && tar xzf ~/g1_night_deploy.tgz -C ~/wu    # → ~/wu/deploy
bash ~/setup_g1_onboard.sh --only ctrl --deploy ~/wu/deploy
```

手工等价：

```bash
cd ~/wu/deploy/robots/g1
rm -rf build && mkdir build && cd build
cmake .. && make -j$(nproc)
ldd ./g1_ctrl | grep -Ei 'onnxruntime|ddsc|unitree|yaml'   # 依赖必须全部解析到
```

**DDS 连通验证（D3）**：机器人保持悬挂，手柄 `L2 + R2` 进 **debug mode**（关节阻尼）：

```bash
tmux new -s g1          # 防 SSH 断线
cd ~/wu/deploy/robots/g1/build
./g1_ctrl               # 板载机内运行，不要加 -n
```

判据：
- 终端无 `bind` / `interface` 报错，状态停在 `Passive`
- 按键盘/手柄不动作时关节保持阻尼（可以轻微晃动它，能感到阻力）
- **此时不要让机器人站立**，今晚只验证链路

> 若报 `Failed to find network interface` 之类：板载机上不要传 `-n`；只有在 PC 上通过网口跑时才
> `-n <PC 网卡名>`（`ifconfig` 查，如 `enp5s0`），仿真才是 `-n lo`。

---

## 6. T+150：深度相机测试（40~90 min，**今晚最容易超时的一段，先做体检再决定分支**）

### 6.1 先判定是哪个分支（5 分钟）

```bash
lsusb | grep -i 8086                 # 期望: Intel Corp. RealSense ... D435i/D455
lsusb -t | grep -i 5000M             # 有 5000M 才是 USB3
rs-enumerate-devices -s              # 有输出 → 分支 A
/usr/bin/python3 -c "import pyrealsense2 as rs; print(rs.__version__)"   # 有版本号 → 分支 A（最好）
sudo apt list --installed 2>/dev/null | grep -i realsense
```

| 分支 | 现状 | 动作 | 预计耗时 |
|---|---|---|---|
| **A** | `librealsense` + `pyrealsense2` 都有 | 直接第 6.2 节采集 | 15 min |
| **B** | 有 `librealsense`（能 `rs-enumerate-devices`）但无 python 绑定 | 用 `realsense-viewer` 的录制，或只做 `rs-enumerate-devices -s` + 截图存证，图像集明天补 | 20 min |
| **C** | 完全没有 | 源码编译 librealsense（见 6.4），或用今晚的「降级目标」 | 40~60 min |

> ⚠️ `pyrealsense2` 的 PyPI 轮子基本只有 x86_64，Jetson 上 `pip install pyrealsense2` 大概率失败；
> Intel 的 apt 源也只发 amd64。所以分支 C 只能**源码编译**，务必带好 `librealsense-2.55.1.tar.gz`。

### 6.2 分支 A：采集图像集（今晚的主交付之一）

```bash
# ① 一帧探针：打印内参 + 中心 5x5 中位深度 + 有效像素占比
/usr/bin/python3 ~/capture_realsense_set.py --once

# ② 正式采集（平地、站姿、前方 1.0 m 放个纸箱）
/usr/bin/python3 ~/capture_realsense_set.py \
  --out ~/depth_sets/$(date +%m%d)_flat_1m0 \
  --frames 120 --scene "平地/站姿/前方1.0m纸箱" --note "torso 相机, 下俯约27deg"
```

脚本产出：

```
~/depth_sets/1123_flat_1m0/
├── color/0000.png ...        # BGR 彩色（与原图同尺寸）
├── depth/0000.png ...        # 16UC1，单位 mm
├── depth_npy/0000.npy ...    # float32，单位 m（直接可喂 numpy/ONNX）
├── meta.json                 # 内参 fx/fy/cx/cy、depth_scale、每帧时间戳
└── stats.json                # 有效像素占比、中位深度 mean±std
```

**采集清单（建议 6 组，每组 100~120 帧）**

| 组名 | 场景 | 目的 |
|---|---|---|
| `flat_1m0` | 平地 + 前方 1.0 m 箱子 | 基线，验证深度正常 |
| `flat_2m0` | 平地 + 前方 2.0 m 箱子 | 远距离精度 |
| `step_035_1m2` | 0.35 m 台阶（对应 PHP 实测最小可越高度） | 对齐越障训练分布 |
| `step_040_1m2` | 0.40 m 软垫堆（当前 PHP 场景高度） | 对齐实验室软垫 |
| `side_30deg` | 台阶偏左/偏右 30° | 分布外 |
| `dark_flat` | 关灯/弱光平地 | 红外质量检查（D435i 弱光仍可用，彩色会废） |

> 每组之间记录：**相机离地高度 + 下俯角 + 目标距离**（写进 `--note`），否则数据后期没法对齐。
> 判据：`stats.json` 的 `valid_ratio_mean` **> 0.30**；中位深度与卷尺实测相差 < 3%。

### 6.3 分支 B：只做存证

```bash
rs-enumerate-devices           # 完整型号/序列号/固件/支持的 profile
rs-enumerate-devices -s        # 传感器列表
# 有 GUI（HDMI/远程桌面）时：
realsense-viewer               # 手动开深度流拍照/录 .bag
```
今晚的 D5 就算过，D6 顺延；同时把 `rs-enumerate-devices` 输出贴进记录。

### 6.4 分支 C：源码编译 librealsense（Jetson 专用）

```bash
tar xzf ~/librealsense-2.55.1.tar.gz && cd librealsense-2.55.1
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DFORCE_RSUSB_BACKEND=ON \        # Jetson 上避免打内核补丁（关键）
         -DBUILD_PYTHON_BINDINGS=ON \
         -DPYTHON_EXECUTABLE=/usr/bin/python3 \
         -DCMAKE_C_FLAGS="-march=native" -DCMAKE_CXX_FLAGS="-march=native"
make -j$(nproc) && sudo make install && sudo ldconfig

# USB 权限（非 root 打开相机必需）
sudo cp ../config/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

- 编译约 40~60 min（Jetson Orin 上 `-j$(nproc)`），**先开 tmux**。
- `-DFORCE_RSUSB_BACKEND=ON` 是 Jetson 上的关键选项（不走 V4L2 内核补丁，直接走 USB 后端）。
- 编译完回到 6.1 重新判定 → 变成分支 A。
- 时间不够时的**降级目标**：只完成 `lsusb` + `rs-enumerate-devices -s` 存证（相机硬件/固件确认），
  图像集明天白天补——别为了编译把 `g1_ctrl` 的 DDS 验证挤掉。

---

## 7. T+230：回传与收尾（20 min）

```bash
# PC 侧拉回（先建目录）
mkdir -p ~/g1_ws/depth_sets
rsync -av --info=progress2 unitree@192.168.123.164:~/depth_sets/ ~/g1_ws/depth_sets/
rsync -av unitree@192.168.123.164:'~/depth_sets/*/stats.json' ~/g1_ws/depth_sets/

# 顺便把机器人侧环境快照拉回，便于复现
ssh unitree@192.168.123.164 'bash ~/check_g1_env.sh' > ~/g1_ws/depth_sets/env_snapshot.txt 2>&1
```

**本地秒验数据集**（不依赖机器人）：

```bash
python3 - <<'EOF'
import json, glob, os
for d in sorted(glob.glob(os.path.expanduser("~/g1_ws/depth_sets/*/"))):
    p = os.path.join(d, "stats.json")
    if os.path.exists(p):
        s = json.load(open(p)); print(f"{os.path.basename(d.rstrip('/'))}: "
            f"{s['frames']}f valid={s['valid_ratio_mean']*100:.1f}% med={s['median_m_mean']}m")
EOF
```

---

## 8. 时间不够时的裁剪顺序

**必须完成**（否则明天没法继续）：第 2 节连机 → 第 3 节 SDK → 第 5 节 `g1_ctrl` 编译 + Passive。
**可顺延**：conda（第 4 节）→ 深度分支 C 的源码编译 → 多场景图像集（先只采 `flat_1m0` + `step_040_1m2` 两组）。

---

## 9. 坑速查（都是踩过的）

| 现象 | 原因 / 处理 |
|---|---|
| `apt update` 大量 404 | JetPack 的 apt 源被墙/失效 → 换清华/中科大源，或跳过 update 只装已缓存包 |
| 编译报找不到 `ddsc` / `ddscxx` | `/opt/unitree_robotics` 未装或未 `sudo ldconfig`；`ldd ./g1_ctrl` 看具体缺失 |
| 链接到 x86 版 onnxruntime | `deploy/thirdparty/onnxruntime-linux-x64-*` 被误传但架构判断走了 aarch64 分支 → 确认 `uname -m` |
| `build/` 里残留旧 `CMakeCache.txt` | 换机后必须 `rm -rf build` 重新 cmake（历史坑：Release 缓存导致策略行为异常） |
| `g1_ctrl` 起来无数据 | 未进 debug mode（手柄 `L2+R2`）；或误加 `-n` 参数 |
| `lsusb` 看不到相机 | 线/口问题；换 USB3 短线上电再看 `dmesg | tail` |
| `lsusb -t` 只有 480M | 走了 USB2 → `--width 424 --height 240 --fps 15` 降级先跑通 |
| `Permission denied` 开相机 | 未装 `99-realsense-libusb.rules`；临时可 `sudo` 跑 |
| pyrealsense2 装不上 | aarch64 无轮子 → 编译时加 `-DBUILD_PYTHON_BINDINGS=ON` |
| conda python3.11 里没有 pyrealsense2 | 用 `/usr/bin/python3` 跑采集脚本 |
| 深度图全 0 / 大洞 | 目标在 0.3 m 内（D435i 最小距离）、镜面反光、镜头脏、过曝 |
| 机器人关节异响/发烫 | 立刻 `L2+B` 回 Passive，断电排查，别硬跑 |

---

## 10. 与后续 PHP 深度链路的衔接（明天用）

本仓 PHP 策略在实机上读的是 **`/dev/shm/depth_raw_shm` = float32 `106×60`（m，未命中=3.0）**，
由发布端（仿真 `unitree_mujoco` 或实机上的 RealSense→shm 发布器）写入。今晚采集的是
**原始 640×480 流**，两者契约不同，所以：

1. 今晚只需证明：**相机能出图 + 深度数值可信 + 内参/固件已记录**（D5/D6）。
2. 明天再做：把 `capture_realsense_set.py` 的取帧逻辑接到发布器，按 `106×60` + `depth_scale`
   + 训练时的内参重采样，写同名 shm，然后用 `php_parkour/local_tools/watch_depth.py` 可视化核对。
3. 对照项：相机安装位置（torso）、下俯角（训练标定约 27°）、`fovy`、最近有效距离。

---

## 11. 今晚记录（现场填）

```
日期            :
机器人型号/序列号:
板载机 hostname/IP:
uname -m / 系统  :
磁盘可用         :
相机型号/序列号/固件:
相机 USB 速率    : 5000M / 480M
分支（A/B/C）    :
采到的数据集     :
异常现象         :
明天第一件事     :
```

---

## 附：命令速查卡（可直接粘贴）

```bash
# --- PC 侧 ---
ping -c3 192.168.123.164
ssh unitree@192.168.123.164

# --- 机器人侧：体检 ---
bash ~/check_g1_env.sh

# --- 机器人侧：装 SDK + 编 g1_ctrl ---
bash ~/setup_g1_onboard.sh --sdk ~/pkg/unitree_sdk2 --deploy ~/wu/deploy

# --- 跑控制程序（悬挂 + debug mode）---
cd ~/wu/deploy/robots/g1/build && ./g1_ctrl

# --- 深度相机 ---
lsusb | grep -i 8086
rs-enumerate-devices -s
/usr/bin/python3 ~/capture_realsense_set.py --once
/usr/bin/python3 ~/capture_realsense_set.py --out ~/depth_sets/$(date +%m%d)_flat_1m0 --frames 120 --scene "平地/站姿/1.0m箱子"

# --- PC 侧回传 ---
rsync -av --info=progress2 unitree@192.168.123.164:~/depth_sets/ ~/g1_ws/depth_sets/
```
