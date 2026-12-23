#!/usr/bin/env python3
"""实机 D435i 深度 → /dev/shm/<name> 发布器（PHP / LLP / G1Depth / ZX / Depth52000 多契约）。

同一台 D435i 的 848x480 深度流，按 `--mode` 发布成不同策略要求的训练契约：
    --mode php        /dev/shm/depth_raw_shm      float32[60][106]  10 Hz  (State_Php)
    --mode llp        /dev/shm/llp_depth_shm      float32[48][64]   30 Hz  (State_Llp)
    --mode g1depth    /dev/shm/g1depth_depth_shm  float32[60][106]  10 Hz  (State_G1Depth)
    --mode zx         /dev/shm/zx_depth_shm       float32[32][48]   30 Hz  (State_Zx)
    --mode depth52000 /dev/shm/depth52000_shm     float32[32][48]   30 Hz  (State_Depth52000)
    --mode yf         /dev/shm/yf_depth_shm       float32[32][48]   30 Hz  (State_Yf, 非方形 fov 87x58)
    --mode yz         /dev/shm/yz_depth_shm       float32[60][106]  30 Hz  (State_Yz)
    --mode dx         == g1depth 别名（dx 同学 G1_new_URDF_training_review == G1Depth 24801）

公共契约：
    - 行主序，**行 0 = 画面顶部**
    - 单位米、**平面 z 深度**（沿训练相机光轴，不是欧氏距离）
    - 无效 / 0 / NaN / 超量程一律写该契约的 far 哨兵（php/g1depth=3.0，llp/zx=5.0），
      **不写 0**（策略侧会把 0 当成“贴脸障碍”，clamp(0,5) 不会把它变成 5）

为什么要做「重投影」而不是直接 resize：
    实机 D435i（848x480，fx=fy≈425.6、cx≈429、cy≈236，HFOV≈89.8°/VFOV≈58.8°）
    与训练相机（各自分辨率 / fovy / 下俯角）的**像素网格和视野不同**，必须按
    “训练相机每条射线 → 实机图采样”的方式映射；超出实机视野的训练射线写 far。

camera 视觉外参：
    训练各相机的机位/朝向见 `simulate/src/depth_camera.h` 与 `scene_g1.xml`。
    脚本默认假设“实机相机朝向 == 训练相机朝向”；若实机支架的物理下俯角与训练相机
    不同，用 `--mount-pitch <实机下俯角>`（自动换算 d_pitch = mount_pitch - 训练
    pitch），或用 `--d-pitch/--d-roll/--d-yaw` 做小角度标定残差微调。
    ⚠️ 符号约定：`--d-pitch` 为正 = 实机相机相对训练相机**多下俯**该角度。

用法（机器人上）：
    python3 realsense_depth_shm_publisher.py                     # 默认 php（兼容旧用法）
    python3 realsense_depth_shm_publisher.py --mode llp          # LLP 30Hz 64x48
    python3 realsense_depth_shm_publisher.py --mode g1depth
    python3 realsense_depth_shm_publisher.py --mode zx
    python3 realsense_depth_shm_publisher.py --mode depth52000
    python3 realsense_depth_shm_publisher.py --mode llp --stats --preview
    python3 realsense_depth_shm_publisher.py --mode llp --frames 30     # 自检后退出
    python3 realsense_depth_shm_publisher.py --self-test         # 离线映射自检（无需相机）
    python3 realsense_depth_shm_publisher.py --mode llp --mount-pitch 43   # 物理安装角标定

日志自查（g1_ctrl）：
    [State_Llp] attached depth shm 'llp_depth_shm' (64x48 float32).   ← 正常
    [State_Llp] depth shm 'llp_depth_shm' not found; ...              ← 没接上
    [State_Php] attached depth shm 'depth_raw_shm' (106x60).          ← PHP 正常

⚠️ 与仿真互斥：仿真 `unitree_mujoco` 会用同名 /dev/shm 发布深度。本脚本启动时若
   发现本机有 `unitree_mujoco` 进程会拒绝运行（避免覆盖仿真深度、污染 sim2sim
   结果）；确实需要并行时显式加 `--allow-sim`。

依赖: pyrealsense2, numpy（机器人系统 python3 已装）
"""

from __future__ import annotations

import argparse
import mmap
import os
import sys
import time
from dataclasses import dataclass

import numpy as np


# ============================================================================
# 七套训练契约（必须与 simulate/src/depth_camera.h + 对应场景 XML 保持一致）
# ============================================================================
@dataclass(frozen=True)
class Contract:
    name: str
    shm: str
    width: int        # 目标（训练）宽
    height: int       # 目标（训练）高
    fovy_deg: float   # 训练相机垂直 FOV（方形像素 -> 焦距 = (H/2)/tan(fovy/2)）
    near_m: float     # 下发前裁剪下限（0 = 不裁剪，只剔除 <=0）
    far_m: float      # 无效值哨兵 / 量程上限
    rate_hz: float    # 发布频率
    stream_fps: int   # D435i 采集帧率（848x480 只支持 6/15/30/60/90）
    default_win: int  # 降采样源窗口边长默认值
    pitch_deg: float  # 训练相机相对躯干下俯角（仅用于 --mount-pitch 换算）
    policy: str       # 消费端状态
    fovx_deg: float = 0.0  # >0 时用独立水平 FOV（非方形像素，如 yf: 87x58）


CONTRACTS = {
    "php": Contract("php", "/dev/shm/depth_raw_shm", 106, 60, 58.5953,
                    0.3, 3.0, 10.0, 15, 5, 27.0, "State_Php"),
    "llp": Contract("llp", "/dev/shm/llp_depth_shm", 64, 48, 70.0,
                    0.0, 5.0, 30.0, 30, 11, 34.0, "State_Llp"),
    "g1depth": Contract("g1depth", "/dev/shm/g1depth_depth_shm", 106, 60, 58.0,
                        0.3, 3.0, 10.0, 15, 8, 47.6, "State_G1Depth"),
    "zx": Contract("zx", "/dev/shm/zx_depth_shm", 48, 32, 66.8615,
                   0.0, 5.0, 30.0, 30, 15, 47.6, "State_Zx"),
    # G1 Depth 52000（InstinctLab transition depth PPO）：
    #   48x32，fovy 70°，下俯 34°，量程 3.0 m（策略侧 clip(0,3)/3），min_distance 0.05
    "depth52000": Contract("depth52000", "/dev/shm/depth52000_shm", 48, 32, 70.0,
                           0.05, 3.0, 30.0, 30, 13, 34.0, "State_Depth52000"),
    # yf depth4000：48x32，非方形内参 fx=25.2907 / fy=28.8648 => fovx 87° / fovy 58°，
    # 下俯 47.6°，量程 3.0 m（状态侧 clip(0.3,3.0) 后归一化）
    "yf": Contract("yf", "/dev/shm/yf_depth_shm", 48, 32, 58.0,
                   0.3, 3.0, 30.0, 30, 13, 47.6, "State_Yf", fovx_deg=87.0),
    # yz G1_A_RC1：复用 PHP 106x60 相机契约，30 Hz（状态侧再取 3 帧中值）
    "yz": Contract("yz", "/dev/shm/yz_depth_shm", 106, 60, 58.5953,
                   0.3, 3.0, 30.0, 30, 5, 27.0, "State_Yz"),
}
# dx 同学（G1_new_URDF_training_review）：与 g1depth 是同一 ONNX/同一契约，
# 仅作方便记忆的别名（config_dx.yaml / --mode dx）。
CONTRACTS["dx"] = CONTRACTS["g1depth"]
DEFAULT_MODE = "php"


def euler_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """光学系（x 右 / y 下 / z 前）下的 RPY 旋转矩阵 Rz(roll)Rx(pitch)Ry(yaw)。

    这里 pitch 为正 => 实机相机相对训练相机**多下俯**（实机光轴向下倾斜），
    因此训练相机的中心视线会落在实机画面中心的上方（proj_y < cy）。
    """
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return rz @ rx @ ry


def build_mapper(fx: float, fy: float, cx: float, cy: float,
                 src_w: int, src_h: int, con: Contract,
                 d_roll: float, d_pitch: float, d_yaw: float):
    """预计算「目标像素（训练视角）→ 源像素（实机视角）」的映射与 z 换算系数。

    记 R_d = 实机相对训练相机的旋转（实机系坐标 = R_d · 训练系坐标，即
    ray_r = R_d · ray_t）。对目标像素 (u,v)：
      - 训练射线 r_t = ((u-cx_t)/f_t, (v-cy_t)/f_t, 1)，f_t 由 fovy 和 H 给出；
      - 实机射线 r_r = R_d · r_t，投影到实机内参得到源像素 (su, sv)；
      - 源像素深度 z_s 是该点在实机系沿光轴的 z 分量；换回训练系：
            P_t = R_d^T · P_r,  z_t = (R_d^T 第 3 行) · P_r = (R_d 第 3 列) · r_pix
        其中 r_pix = ((su-cx)/fx, (sv-cy)/fy, 1)（用四舍五入后的源像素近似）。
    返回 (su, sv, z_scale, in_fov, proj_x, proj_y)。
    """
    w, h = con.width, con.height
    f_t_y = (h * 0.5) / np.tan(np.radians(con.fovy_deg) * 0.5)
    if con.fovx_deg > 0.0:
        f_t_x = (w * 0.5) / np.tan(np.radians(con.fovx_deg) * 0.5)
    else:
        f_t_x = f_t_y
    cx_t = (w - 1) * 0.5
    cy_t = (h - 1) * 0.5

    u, v = np.meshgrid(np.arange(w, dtype=np.float64),
                       np.arange(h, dtype=np.float64))
    ray_t = np.stack([(u - cx_t) / f_t_x,
                      (v - cy_t) / f_t_y,
                      np.ones_like(u)], axis=-1)

    rd = euler_rpy_deg(d_roll, d_pitch, d_yaw)
    ray_r = ray_t @ rd.T                      # (H,W,3)

    with np.errstate(divide="ignore", invalid="ignore"):
        proj_x = fx * (ray_r[..., 0] / ray_r[..., 2]) + cx
        proj_y = fy * (ray_r[..., 1] / ray_r[..., 2]) + cy
    in_fov = (
        (ray_r[..., 2] > 1e-6)
        & (proj_x >= -0.5) & (proj_x <= src_w - 0.5)
        & (proj_y >= -0.5) & (proj_y <= src_h - 0.5)
    )
    su = np.clip(np.rint(proj_x).astype(np.int32), 0, src_w - 1)
    sv = np.clip(np.rint(proj_y).astype(np.int32), 0, src_h - 1)

    kx = (su - cx) / fx
    ky = (sv - cy) / fy
    col_z = rd[:, 2]                          # R_d 第 3 列（= R_d^T 第 3 行）
    z_scale = (col_z[0] * kx + col_z[1] * ky + col_z[2]).astype(np.float32)
    return su, sv, z_scale, in_fov, proj_x, proj_y


def intr_components(intr):
    """兼容不同 pyrealsense2 绑定：新版用 cx/cy，旧版用 ppx/ppy。"""
    fx, fy = float(intr.fx), float(intr.fy)
    cx = float(intr.cx) if hasattr(intr, "cx") else float(intr.ppx)
    cy = float(intr.cy) if hasattr(intr, "cy") else float(intr.ppy)
    return fx, fy, cx, cy


def reduce_window(depth_m: np.ndarray, su, sv, win: int, pct: float) -> np.ndarray:
    """把实机 848x480 降到目标视角：每个目标像素在其源窗口内取**分位数**。

    为什么取分位数而不是直接缩放：训练图是「一个像素覆盖的视锥内最近表面」（渲染
    语义），对应实机就是若干源像素的“近端”。纯 min 会被传感器噪声/飞点拉近，
    故默认取 30% 分位，兼顾“前沿不能被平均模糊”与“抗噪”。
    无效像素（<=0）置 nan，不参与分位。
    """
    d = depth_m.astype(np.float32)
    d[d <= 0.0] = np.nan
    r = win // 2
    h, w = d.shape
    stack = np.empty((win * win, su.shape[0], su.shape[1]), dtype=np.float32)
    k = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy = np.clip(sv + dy, 0, h - 1)
            xx = np.clip(su + dx, 0, w - 1)
            stack[k] = d[yy, xx]
            k += 1
    # 不要用 np.nanpercentile —— 它在小机上走逐列 Python 循环（800+ ms/帧）。
    cnt = np.count_nonzero(~np.isnan(stack), axis=0)
    st = np.where(np.isnan(stack), np.inf, stack)
    st.sort(axis=0)
    rank = np.clip((cnt.astype(np.float32) * (pct / 100.0)).astype(np.int32),
                   0, np.maximum(cnt - 1, 0))
    out = np.take_along_axis(st, rank[np.newaxis, ...], axis=0)[0]
    out[cnt == 0] = np.nan
    return out.astype(np.float32)


def to_raw_depth(depth_mm: np.ndarray, su, sv, z_scale, in_fov,
                 con: Contract, scale: float = 0.001,
                 win: int = 5, pct: float = 30.0) -> np.ndarray:
    """uint16(×depth_scale) → 目标契约 float32(m, 平面 z, 无效=far)。"""
    z = reduce_window(depth_mm * scale, su, sv, win, pct) * z_scale
    with np.errstate(invalid="ignore"):
        ok = (in_fov & np.isfinite(z) & (z > 0.0) & (z < 0.99 * con.far_m))
    z = np.where(ok, np.clip(z, con.near_m, con.far_m), con.far_m)
    return z.astype(np.float32)


def ascii_preview(z: np.ndarray, con: Contract) -> str:
    """把深度画成字符图（近="#"、远="."），用于肉眼确认视角是否正常。"""
    chars = " .:-=+*#@"
    lo = con.near_m if con.near_m > 0.0 else 0.3
    t = (con.far_m - z) / max(con.far_m - lo, 1e-6)
    idx = np.clip((t * (len(chars) - 1)).astype(int), 0, len(chars) - 1)
    lines = []
    h, w = z.shape
    for r in range(h):
        if h > 40 and r % 2 == 1:
            continue
        row = idx[r]
        merged = [chars[min(row[i], row[min(i + 1, w - 1)])] for i in range(0, w, 2)]
        lines.append("".join(merged))
    return "\n".join(lines)


def measure_camera_pitch_deg(fx, fy, cx, cy, src_w, src_h, con: Contract,
                             d_roll, d_pitch, d_yaw):
    """返回 (目标中心射线在实机图中的像素坐标, 有效视野占比)，仅用于启动日志。"""
    su, sv, z_scale, in_fov, proj_x, proj_y = build_mapper(
        fx, fy, cx, cy, src_w, src_h, con, d_roll, d_pitch, d_yaw)
    return (float(proj_x[con.height // 2, con.width // 2]),
            float(proj_y[con.height // 2, con.width // 2]),
            float(in_fov.mean()))


def sim_process_running():
    """检查本机是否有 unitree_mujoco 在跑（仿真也用同名 shm，不能同时发布）。"""
    hits = []
    try:
        pids = os.listdir("/proc")
    except OSError:
        return hits
    for pid in pids:
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:
            continue
        if not raw:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        if "unitree_mujoco" in cmd:
            hits.append((pid, cmd))
    return hits


def parse_args():
    p = argparse.ArgumentParser(
        description="G1 D435i depth -> /dev/shm/<mode shm> (multi-contract publisher)")
    p.add_argument("--mode", choices=sorted(CONTRACTS.keys()), default=DEFAULT_MODE,
                   help="目标训练契约（默认 php；llp/g1depth/zx/depth52000/yf/yz 见 README §4.3.5）")
    p.add_argument("--shm", default=None,
                   help="覆盖 shm 路径（默认按 mode 选择）")
    # 实机源流参数
    p.add_argument("--width", type=int, default=848, help="D435i 深度流宽（默认 848）")
    p.add_argument("--height", type=int, default=480, help="D435i 深度流高（默认 480）")
    p.add_argument("--stream-fps", type=int, default=None,
                   help="D435i 深度流帧率（默认按 mode：php/g1depth=15，llp/zx=30）")
    p.add_argument("--rate", type=float, default=None,
                   help="向 shm 的发布频率 Hz（默认按 mode：php/g1depth=10，llp/zx=30）")
    p.add_argument("--serial", default="", help="RealSense 序列号（空=第一台）")
    p.add_argument("--frames", type=int, default=0, help="只发 N 帧后退出（0=无限）")
    p.add_argument("--stats", action="store_true", help="每 1s 打印统计")
    p.add_argument("--preview", action="store_true", help="每 1s 打印 ASCII 深度图")
    p.add_argument("--window", type=int, default=None,
                   help="降采样的源窗口边长 px（默认按 mode 给出）")
    p.add_argument("--percentile", type=float, default=30.0,
                   help="窗口内取的分位数（越小越靠近“最近表面”，但越受噪声影响）")
    p.add_argument("--warmup", type=float, default=3.0,
                   help="启动后丢弃这么多秒的帧（D435i 自动曝光收敛，冷启动 70%% 零值）")
    p.add_argument("--wait-timeout-ms", type=int, default=2000,
                   help="单帧等待超时；超时只告警不重连，掉线才重连")
    p.add_argument("--reconnect-delay", type=float, default=2.0,
                   help="掉线后等待多久再重连（s）；USB 重新枚举通常 1~3s")
    p.add_argument("--lost-frame", default="hold", choices=["hold", "far", "near"],
                   help="掉线期间写进 shm 的内容：hold=保持上一帧 / far=全 far / near=全近")
    p.add_argument("--dump", default="", help="把最后一帧存成 .npy（目标尺寸 float32, m）")
    # 外参微调 / 标定
    p.add_argument("--d-pitch", type=float, default=0.0,
                   help="标定残差：实机相对训练相机 pitch 偏差(deg)，正=多下俯")
    p.add_argument("--d-roll", type=float, default=0.0, help="标定残差 roll(deg)")
    p.add_argument("--d-yaw", type=float, default=0.0, help="标定残差 yaw(deg)")
    p.add_argument("--mount-pitch", type=float, default=None,
                   help="实机相机相对躯干的总下俯角(deg)；给出则 d_pitch += mount_pitch - 训练pitch")
    p.add_argument("--allow-sim", action="store_true",
                   help="即使检测到 unitree_mujoco 也在跑也继续（默认拒绝，避免覆盖仿真深度）")
    p.add_argument("--self-test", action="store_true",
                   help="离线自检：合成平面验证重投影与深度换算，不需要相机")
    return p.parse_args()


def start_stream(rs, args, con: Contract, d_pitch: float):
    """开深度流并预热，返回 (pipeline, depth_scale, su, sv, z_scale, in_fov)。"""
    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.depth, args.width, args.height,
                      rs.format.z16, args.stream_fps)
    pipe = rs.pipeline()
    prof = pipe.start(cfg)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    intr = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    fx_r, fy_r, cx_r, cy_r = intr_components(intr)
    print(f"[depth_pub] mode={con.name} stream {intr.width}x{intr.height}@{args.stream_fps} "
          f"fx={fx_r:.3f} fy={fy_r:.3f} cx={cx_r:.3f} cy={cy_r:.3f} "
          f"depth_scale={scale}", file=sys.stderr)
    su, sv, z_scale, in_fov, _, _ = build_mapper(
        fx_r, fy_r, cx_r, cy_r, intr.width, intr.height, con,
        args.d_roll, d_pitch, args.d_yaw)
    px, py, fov_frac = measure_camera_pitch_deg(
        fx_r, fy_r, cx_r, cy_r, intr.width, intr.height, con,
        args.d_roll, d_pitch, args.d_yaw)
    print(f"[depth_pub] target {con.width}x{con.height} fovy={con.fovy_deg}° "
          f"in_fov={fov_frac * 100:.1f}% center->({px:.1f},{py:.1f}) "
          f"(real center {cx_r:.1f},{cy_r:.1f}; 训练中心应在上方: {py < cy_r})",
          file=sys.stderr)
    # 预热：丢弃自动曝光/立体匹配收敛期的帧（否则前几秒 60~70% 像素为零值）
    if args.warmup > 0:
        t_warm = time.time()
        while time.time() - t_warm < args.warmup:
            pipe.wait_for_frames()
        print(f"[depth_pub] 预热 {args.warmup:.1f}s 完成", file=sys.stderr)
    return pipe, scale, su, sv, z_scale, in_fov


def write_lost_frame(view: np.ndarray, mode: str, con: Contract) -> None:
    """相机掉线期间往 shm 写什么：hold=保持上一帧 / far=全 far / near=全近。"""
    if mode == "far":
        view[:] = con.far_m
    elif mode == "near":
        view[:] = con.near_m if con.near_m > 0.0 else 0.3
    # hold：什么都不做


def run_self_test() -> int:
    """合成实机内参 + 垂直训练光轴平面，验证重投影与深度换算（无需相机）。"""
    fx = fy = 425.6
    cx, cy = 429.0, 236.0
    sw, sh = 848, 480
    ok_all = True
    cases = [
        ("php", 0.0), ("php", 15.0),
        ("llp", 0.0), ("llp", 9.0),
        ("g1depth", 0.0),
        ("zx", 0.0), ("zx", 9.0),
        ("depth52000", 0.0), ("depth52000", 9.0),
        ("yf", 0.0), ("yf", 9.0),
        ("yz", 0.0), ("yz", 9.0),
    ]
    for mode, d_pitch in cases:
        con = CONTRACTS[mode]
        su, sv, z_scale, in_fov, proj_x, proj_y = build_mapper(
            fx, fy, cx, cy, sw, sh, con, 0.0, d_pitch, 0.0)
        rd = euler_rpy_deg(0.0, d_pitch, 0.0)
        col_z = rd[:, 2]
        uu, vv = np.meshgrid(np.arange(sw, dtype=np.float64),
                             np.arange(sh, dtype=np.float64))
        kx = (uu - cx) / fx
        ky = (vv - cy) / fy
        denom = col_z[0] * kx + col_z[1] * ky + col_z[2]

        # 方向约定：d_pitch>0（实机多下俯）时，训练中心射线应落在实机中心上方
        # （索引中心像素与 (W-1)/2 差 0.5 px，换算到实机约 fy/f_t 像素，留足容差）
        cy_px = con.height // 2
        cx_px = con.width // 2
        f_t = (con.height * 0.5) / np.tan(np.radians(con.fovy_deg) * 0.5)
        tol_px = fy / f_t + 2.0
        if d_pitch > 1.0:
            dir_ok = bool(proj_y[cy_px, cx_px] < cy)
        else:
            dir_ok = bool(abs(proj_y[cy_px, cx_px] - cy) < tol_px)

        msgs = []
        for D in (1.0, 2.0):
            with np.errstate(divide="ignore", invalid="ignore"):
                zs = D / denom
            src_ok = np.isfinite(zs) & (zs > 0.0) & (zs < 0.99 * con.far_m)
            depth_u16 = np.where(
                src_ok,
                np.clip(np.rint(zs * 1000.0), 0, 65535),
                0,
            ).astype(np.uint16)
            out = to_raw_depth(depth_u16, su, sv, z_scale, in_fov, con,
                               scale=0.001, win=1, pct=50.0)
            # 1) 映射精确性：out == clip(源深度 * z_scale)
            z_src = depth_u16[sv, su].astype(np.float32) * 0.001
            exp = z_src * z_scale
            valid = (in_fov & (z_src > 0.0) & (exp > 0.0)
                     & (exp < 0.99 * con.far_m) & (exp >= con.near_m))
            exp_clip = np.clip(exp[valid], con.near_m, con.far_m)
            diff = np.abs(out[valid] - exp_clip) if valid.any() else np.array([0.0])
            # 2) 精度：中心区域应还原真实距离 D
            h, w = con.height, con.width
            c = np.zeros((h, w), dtype=bool)
            c[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
            m2 = c & in_fov & (out < 0.99 * con.far_m)
            rel = (np.abs(out[m2] - D) / D) if m2.any() else np.array([9.0])
            med = float(np.median(rel))
            # 3) 视野外写 far
            oof = out[~in_fov]
            oof_ok = (oof.size == 0) or bool(np.all(oof == con.far_m))
            good = (float(diff.max()) < 1e-3) and (med < 0.02) and oof_ok
            ok_all &= good
            msgs.append(
                f"D={D:.0f}m maxdiff={float(diff.max()):.2e} "
                f"rel_med={med * 100:.2f}% oof={int((~in_fov).sum())}"
                f"{'(ok)' if oof_ok else '(FAIL)'} {'OK' if good else 'FAIL'}")
        ok_all &= dir_ok
        print(f"[self-test] mode={mode:<7} d_pitch={d_pitch:4.1f} "
              f"in_fov={in_fov.mean() * 100:5.1f}% dir={'OK' if dir_ok else 'FAIL'} | "
              + " | ".join(msgs))
    print(f"[self-test] {'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


def main() -> int:
    args = parse_args()

    if args.self_test:
        return run_self_test()

    con = CONTRACTS[args.mode]
    shm_name = args.shm if args.shm else con.shm
    rate = con.rate_hz if args.rate is None else args.rate
    stream_fps = con.stream_fps if args.stream_fps is None else args.stream_fps
    win = con.default_win if args.window is None else args.window
    d_pitch = args.d_pitch
    if args.mount_pitch is not None:
        d_pitch += args.mount_pitch - con.pitch_deg

    # 与仿真互斥：unitree_mujoco 也用同名 /dev/shm 发布深度
    if not args.allow_sim:
        hits = sim_process_running()
        if hits:
            print("[depth_pub][FATAL] 检测到本机 unitree_mujoco 正在运行——仿真与"
                  "实机发布器会争用同一个 /dev/shm 深度块，会污染仿真结果。", file=sys.stderr)
            for pid, cmd in hits[:3]:
                print(f"  pid={pid}: {cmd}", file=sys.stderr)
            print("  → 先停掉仿真；或在机器人上运行（本机无仿真）；"
                  "确需并行请加 --allow-sim", file=sys.stderr)
            return 3

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        print(f"[FATAL] 无法 import pyrealsense2: {exc}", file=sys.stderr)
        return 2

    shm_bytes = con.width * con.height * 4

    # ---- 共享内存优先创建：即使相机还没就绪，g1_ctrl 也能 attach ----
    fd = os.open(shm_name, os.O_CREAT | os.O_RDWR, 0o666)
    os.ftruncate(fd, shm_bytes)
    mm = mmap.mmap(fd, shm_bytes)
    view = np.ndarray((con.height, con.width), dtype=np.float32, buffer=mm)
    view[:] = con.far_m
    print(f"[depth_pub] 已创建 {shm_name} ({shm_bytes} bytes = {con.width}x{con.height} "
          f"float32) 等待 {con.policy} 进入", file=sys.stderr)
    print(f"[depth_pub] mode={con.name} '{con.policy}' | train camera "
          f"{con.width}x{con.height} fovy={con.fovy_deg}° pitch={con.pitch_deg}° "
          f"near/far={con.near_m}/{con.far_m} | rate={rate}Hz stream_fps={stream_fps} "
          f"win={win} pct={args.percentile} d_rpy=({args.d_roll},{d_pitch},{args.d_yaw})",
          file=sys.stderr)

    n = 0
    reconnects = 0
    last_z = None
    pipe = None
    scale = su = sv = z_scale = in_fov = None
    t0 = time.time()
    t_next = t0
    period = 1.0 / max(rate, 1.0)
    last_stat = 0.0

    try:
        while args.frames <= 0 or n < args.frames:
            # ---------- 相机未就绪：尝试连接/重连 ----------
            if pipe is None:
                try:
                    pipe, scale, su, sv, z_scale, in_fov = start_stream(
                        rs, args, con, d_pitch)
                    if reconnects:
                        print(f"[depth_pub] 第 {reconnects} 次重连成功，恢复发布",
                              file=sys.stderr)
                    t_next = time.time()
                except Exception as exc:  # noqa: BLE001
                    print(f"[depth_pub][WARN] 相机不可用（{type(exc).__name__}: {exc}），"
                          f"{args.reconnect_delay:.1f}s 后重试", file=sys.stderr)
                    write_lost_frame(view, args.lost_frame, con)
                    mm.flush()
                    time.sleep(args.reconnect_delay)
                    continue

            # ---------- 取帧 ----------
            try:
                frames = pipe.wait_for_frames(timeout_ms=args.wait_timeout_ms)
            except RuntimeError as exc:
                msg = str(exc)
                if "didn't arrive" in msg or "timeout" in msg.lower():
                    print("[depth_pub][WARN] 等待帧超时（链路卡顿），继续", file=sys.stderr)
                    continue
                # 典型：Device disconnected / xioctl VIDIOC_S_FMT failed (errno=5)
                print(f"[depth_pub][WARN] 相机掉线：{msg}", file=sys.stderr)
                print("[depth_pub][WARN] 多半是 USB 供电/线缆/带宽问题；正在自动重连"
                      "（设备通常会在 1~3s 内重新枚举）", file=sys.stderr)
                try:
                    pipe.stop()
                except Exception:  # noqa: BLE001
                    pass
                pipe = None
                reconnects += 1
                write_lost_frame(view, args.lost_frame, con)
                mm.flush()
                time.sleep(args.reconnect_delay)
                continue

            dframe = frames.get_depth_frame()
            if not dframe:
                continue
            depth_mm = np.asanyarray(dframe.get_data())
            z = to_raw_depth(depth_mm, su, sv, z_scale, in_fov, con,
                             scale=scale, win=win, pct=args.percentile)

            np.copyto(view, z)
            n += 1
            last_z = z

            now = time.time()
            if (args.stats or args.preview) and now - last_stat >= 1.0:
                last_stat = now
                valid = float(np.count_nonzero(z < 0.99 * con.far_m)) / z.size
                print(f"[depth_pub] mode={con.name} frame={n} "
                      f"hz={n / max(now - t0, 1e-6):.1f} valid={valid * 100:.1f}% "
                      f"min={z.min():.3f} med={np.median(z):.3f} max={z.max():.3f} "
                      f"reconn={reconnects}", file=sys.stderr)
                if valid < 0.40:
                    print("[depth_pub][WARN] 有效深度 <40%：可能曝光未收敛 / 光线过暗 / "
                          "面向空旷远处，策略会当“全远场”处理", file=sys.stderr)
                if args.preview:
                    print(ascii_preview(z, con), file=sys.stderr)

            # 限速到目标帧率（D435i 自身可能更快）
            t_next += period
            sleep = t_next - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                t_next = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        if args.dump and last_z is not None:
            np.save(args.dump, last_z)
            print(f"[depth_pub] 已保存 {args.dump}", file=sys.stderr)
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                pass
        view[:] = con.far_m
        mm.flush()
        mm.close()
        os.close(fd)
        print(f"\n[depth_pub] 退出（mode={con.name}），共发布 {n} 帧，重连 {reconnects} 次",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
