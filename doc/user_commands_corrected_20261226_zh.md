# user.md 指令核对与可直接复制的测试流程（2026-12-26）

> 结论：`user.md` 里的命令**路径/参数基本合法**，但如果要拿来做可复现的 sim2sim 验收，
> 每一组命令都需要补上状态、仿真时钟/深度时钟；少数命令本身有误（viewer 路径和 Python 环境、
> dx 的 `--cmd`、LLP 的配置选择）。`user.md` **不是可执行脚本**（没有 shebang，也没有
> `chmod +x`），不要 `./user.md` 或 `source user.md`；按下面分终端复制。

## 0. 每个终端启动前

**仿真终端（只这个终端需要 GL 变量）：**

```bash
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
```

- 本机 `lab-4090` 的 Xorg 显示不接在 NVIDIA 上，不设这两条会用 Mesa `llvmpipe`：
  虽然深度仍可用，但 viewer 很慢，且双机 FPS 对比会失真。
- 控制终端（`g1_ctrl`）不需要这两条。
- 先确认当前二进制是新版本：

```bash
cd ~/g1_deploy
stat -c '%y %n' simulate/build/unitree_mujoco deploy/robots/g1/build/g1_ctrl
```

若时间早于本次修改，先在两个 build 目录 `make -j`（仿真和控制器都要重编译）。

**通用约定：**

- `--headless`：不开窗口，适合统计测试；需要看画面就删掉。
- 仿真端加 `--depth-sim-time`，控制端加 `--sim-time-sync`，**两者必须成对**；
  否则策略用 sim-time、相机仍是 wall-time，sim_rate≠1 时视觉时序会错。
- **手动 GUI 测试也可以让策略和相机都走 wall-time**（两边都不加 `--sim-time-sync`/`--depth-sim-time`），
  但**不能只加一边**。例外是 **Zx**：zx 深度从设计上就是 sim-time proxy，所以 Zx 手动也建议
  `--sim-time-sync`；否则策略 wall、深度 sim-time 会不一致。
- `--wait-fresh-lowstate` 当前只有 **Llp / Yz / G1Depth** 真正使用；Yf/Zx/Depth52000 接受但忽略。
- `--hold-until-policy` 默认就是 true，不需要手加。
- 自动测试用 `--start-state <状态> --duration <秒>`；手动测试可以不加，按键盘 `d` 进入对应状态。
- `--trace` 是仿真端的；控制端用 `--duration`，不要把 `--trace` 当控制端参数。

---

## 1. 默认 Zx（原 `user.md` 第一组）

原命令：

```bash
./unitree_mujoco --init-pose ../init_pose_llp.yaml
./g1_ctrl -n lo -c config_zx.yaml
```

**需要补：** `config_zx` 默认 Passive，且 `command_mode: stick`；自动测试建议给
`--start-state Zx --sim-time-sync` 和前进指令。改用：

```bash
# 终端 1
cd ~/g1_deploy/simulate/build
./unitree_mujoco --init-pose ../init_pose_llp.yaml --headless

# 终端 2
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_zx.yaml \
  --start-state Zx --sim-time-sync --cmd 1 0 0 --duration 20
```

- 不用 `--depth-sim-time`：zx 深度是专门的 sim-time proxy，不是 GL 流。
- 手动测试可去掉 `--start-state/--cmd/--duration`，按 `d` 后按方向键给前进指令。
- `config_zx` 的 `--cmd 1 0 0` 会走 `fixed_cmd`；没有指令时 `hold_until_command: false`，策略也能启动，但不是训练验收的 +X 1 m/s。

---

## 2. LLP 平地（原 `user.md` 第二组）

原命令：

```bash
./unitree_mujoco -o llp --obstacle-dist 20.0 --init-pose ../init_pose_llp.yaml
./g1_ctrl -n lo -c config_llp_loco.yaml
```

**需要补：** `config_llp_loco` 是 stick 模式，自动测试要 `--cmd`，并指定状态/时钟。改用：

```bash
# 终端 1
cd ~/g1_deploy/simulate/build
./unitree_mujoco -o llp --obstacle-dist 20.0 \
  --init-pose ../init_pose_llp.yaml --headless --depth-sim-time

# 终端 2
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_llp_loco.yaml \
  --start-state Llp --sim-time-sync --wait-fresh-lowstate \
  --cmd 1 0 0 --duration 10
```

- 这是**平地/简单移动**流程，不是 D51 vault 验收。
- 当前默认 `policy.onnx` 是 D51；vault 评测不要用 `config_llp.yaml`（C2 world_x 旧口径），
  用 `config_d50_vault.yaml`；D51 的训练 plant 是 31-body，`-o llp` 的 rev1 40-split
  不是精确训练模型（见根因报告 §3.1）。
- 手动测试可去掉 `--start-state/--cmd/--duration`，按 `d` 后按方向键。

---

## 3. “浩人策略” Depth52000（原 `user.md` 第三组）

原命令的 viewer **路径和 Python 环境都有问题**：

```bash
python3 scripts/llp_depth_viewer.py --shm depth52000_shm ...
```

- 从 `simulate/build` 目录执行时 `scripts/` 不存在；应回到仓库根目录。
- 系统 `python3` 没有 `numpy`，会报 `ModuleNotFoundError`；用 conda env：

```bash
# 终端 1
cd ~/g1_deploy/simulate/build
./unitree_mujoco -o depth52000 --init-pose ../init_pose_llp.yaml \
  --headless --depth-sim-time

# 终端 2
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_depth52000.yaml \
  --start-state Depth52000 --sim-time-sync --cmd 1.0 0 0 --duration 20

# 终端 3（可选，看策略同源深度）
cd ~/g1_deploy
~/miniconda3/envs/amp/bin/python scripts/llp_depth_viewer.py \
  --shm depth52000_shm --width 48 --height 32 --max-range 3.0
```

- 该策略的 `velocity_command` 来自摇杆/固定指令；不按键且不加 `--cmd` 时是零指令，
  应会站立/不前进。自动测试请保留 `--cmd 1.0 0 0`（训练越障用 1.0 m/s）。
- 若用 `source ~/.llp_env.sh` 后再 `python3`，也可以；关键是 numpy 环境。

---

## 4. yz（雨季/雨泽，原 `user.md` 第四组）

原命令：

```bash
./unitree_mujoco -o yz --init-pose ../init_pose_yz.yaml
./g1_ctrl -n lo -c config_yz.yaml
```

**需要补状态/时钟；另外当前 C++ 仍未复现组员 72/72。**

```bash
# 终端 1
cd ~/g1_deploy/simulate/build
./unitree_mujoco -o yz --init-pose ../init_pose_yz.yaml \
  --headless --depth-sim-time

# 终端 2
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_yz.yaml \
  --start-state Yz --sim-time-sync --wait-fresh-lowstate --duration 12
```

- yz 没有速度命令输入，不需要 `--cmd`。
- 这是**现在最应该按新模型跑的一跑**：`-o yz` 已改为 40-body + 0.0204 m 手球 +
  0.6/0.9 接触模型；仍然会失败，失败点正是待解决的 C++ 模型/碰撞集/plant 集成问题，
  不是原来的 torso 重力 bug。
- 若要看策略同源深度：

```bash
cd ~/g1_deploy
~/miniconda3/envs/amp/bin/python scripts/llp_depth_viewer.py \
  --shm yz_depth_shm --width 106 --height 60 --max-range 3.0
```

---

## 5. yf（雨菲，原 `user.md` 第五组）

原命令缺少 yf 的固定前进指令和状态/时钟；`config_yf` 现在是 `command_mode: keyboard`，
不按键会站着不动，自动测试要 `--cmd`：

```bash
# 终端 1
cd ~/g1_deploy/simulate/build
./unitree_mujoco -o yf --init-pose ../init_pose_llp.yaml \
  --headless --depth-sim-time

# 终端 2
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_yf.yaml \
  --start-state Yf --sim-time-sync --cmd 0.5 0 0 --duration 15
```

- yf 的 `--cmd` 是有效固定指令；`config_yf` 的训练主分布是 vx∈[0,0.5]。
- 当前 C++ 会把 01 归一化、3 控制步延迟实现进去，但仍停在箱前；先不要期待越障通过。
- **请向 yf 确认 `model_4000.pt` vs ONNX metadata 的 `model_7700.pt` 哪个是成功 sim2sim 的权重。**
- `--wait-fresh-lowstate` 对 Yf 未实现，不要加；`--sim-time-sync` 对 Yf 有效。

---

## 6. dx（德轩，原 `user.md` 第六组）

原命令没有显式速度指令；`config_dx` 现在默认 `command_mode: world_x`（训练世界 +X + yaw 纠偏），
会自动前进。**不要再额外加 `--cmd 1 0 0`**：它是机体系固定指令、没有 yaw 纠偏，
且 `world_x` 会优先；

```bash
# 终端 1
cd ~/g1_deploy/simulate/build
./unitree_mujoco -o dx --init-pose ../init_pose_llp.yaml \
  --headless --depth-sim-time

# 终端 2
cd ~/g1_deploy/deploy/robots/g1/build
./g1_ctrl -n lo -c config_dx.yaml \
  --start-state G1Depth --sim-time-sync --wait-fresh-lowstate --duration 22
```

- 这是本次 **已验证能跑通** 的唯一 nominal：`xmax≈24.8 m, zmin≈0.689 m, up_min≈0.410`。
- `-o dx` 现在用 rev1 + 0.055 m 手球模型，深度延迟 3 控制步。
- 不要再加 `--cmd 1 0 0`；若强行加，world_x 优先，`--cmd` 无效。
- 若要看深度：

```bash
cd ~/g1_deploy
~/miniconda3/envs/amp/bin/python scripts/llp_depth_viewer.py \
  --shm g1depth_depth_shm --width 106 --height 60 --max-range 3.0
```

---

## 7. 必改 / 建议改清单

### 必须修改

1. **`user.md` 不能直接当脚本执行**；`./user.md`/`source user.md` 不会按预期工作。
2. **仿真端 PRIME 环境变量**必须在启动 `unitree_mujoco` 的终端里。
3. **所有自动/可复现测试**：
   - 仿真端加 `--depth-sim-time`（zx 可用也可不加，zx 是 sim-time proxy）；
   - 控制端加 `--sim-time-sync`；
   - 指定 `--start-state <Zx|Llp|Depth52000|Yf|Yz|G1Depth>`。
4. **stick 模式状态（Zx/Llp/Yf/Depth52000）**要么加 `--cmd ...`，要么手动按键；
   `Yz` 和 `Dx` 不用 `--cmd`。
5. **dx 不要额外加 `--cmd 1 0 0`**，用 `config_dx` 默认 `world_x`；
6. **viewer**：从 `~/g1_deploy` 根目录运行；用 `~/miniconda3/envs/amp/bin/python`
   （系统 `python3` 没 numpy）。
7. **LLP vault 评测**不要用 `config_llp.yaml` 的 C2 world_x 口径；D51 用
   `config_d50_vault.yaml` + `-o llp_train` + switch 起点。D51 精确 plant 还需要 31-body 模型。

### 建议修改（影响结论可信度）

- 打开 `--headless` 并记录 `--trace`，不要只看 viewer 画面；
- 用 `--duration 12/20/22` 自动退出，避免进程残留；
- 每组至少 3~5 次，不要用一次过箱下结论；
- `--wait-fresh-lowstate` 只在 Llp/Yz/G1Depth 有意义；其他状态加了也是 no-op；
- 需要看 viewer 时再开 GUI，统计测试用 headless；
- 每次先确认日志有 `offscreen GL context created` 和 `stream ... ready`，
  以及 `GL_RENDERER` 不是 `llvmpipe`。

---

## 8. 当前预期结果（避免误判）

| 流程 | 当前 C++ 预期 |
|---|---|
| `dx`（上面的修正命令） | nominal 22 s 通过，`xmax≈24.8 m`，可继续做多次/随机起点统计 |
| `zx` | 已有修复后稳定；按 `--start-state Zx --sim-time-sync --cmd 1 0 0` 测 |
| `llp`（平地） | 只用于链路；不是 D51 vault 验收 |
| `llp`（vault） | 仍受 31-body/命令/plant/策略鲁棒性限制，不应作为可上机结论 |
| `yz` | 已修 torso/模型，但仍未复现 72/72；当前失败是待解决的 C++ 集成问题 |
| `yf` | 归一化已修，但仍停在箱前；先确认 checkpoint 和组员原始 runner |
| `Depth52000`（浩人） | 链路测试；不是本次五个视觉越障的统计验收 |

更详细的证据、模型/契约差异和各策略 A/B 见
[`sim2sim_root_cause_20261226_zh.md`](sim2sim_root_cause_20261226_zh.md)。
