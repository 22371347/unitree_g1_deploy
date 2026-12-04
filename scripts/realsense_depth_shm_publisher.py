#!/usr/bin/env python3
"""实机 D435i 深度 → /dev/shm/depth_raw_shm 发布器（PHP 策略实机链路）。

契约（与仿真 `simulate/src/depth_camera.cc` 完全一致）:
    /dev/shm/depth_raw_shm  = float32[60][106] 行主序，**行 0 = 画面顶部**
    单位 m、**平面 z 深度**（沿相机光轴，不是欧氏距离）、未命中 = 3.0
    写出前不做任何裁剪/缩放（C++ 侧 `PhpDepthPreprocess.h` 负责 crop+resize+归一化）

为什么要做「重投影」而不是直接把 848x480 缩成 106x60：
    训练相机（holosoma `single_d435i_depth`）是 torso_link 下
      offset = (0.01, 0.01, 0.44) m，rotation ≈ (roll 1°, pitch 27°, yaw 1°)
      HFOV 89.5° / VFOV 58.5953° / near 0.3 / far 3.0
    实机 D435i 装在（已锁死的）头部，实测 848x480 内参 fx=fy=425.6、cx=429.0、cy=236.0，
    对应 HFOV 90.4° / VFOV 58.7°。两者的**像素网格不同**，必须按「训练相机每条射线」
    去实机图上采样，否则近处（画面下半）会整体错位 —— 这就是只做等比缩放
    时机器人「看不准台阶前沿」的原因。

用法（机器人上）:
    python3 realsense_depth_shm_publisher.py                  # 10Hz，持续发布
    python3 realsense_depth_shm_publisher.py --stats          # 每 1s 打印统计
    python3 realsense_depth_shm_publisher.py --preview        # 每 1s 打印 ASCII 深度图
    python3 realsense_depth_shm_publisher.py --frames 30      # 只发 30 帧后退出（自检）

自检（PC 上，需先 ssh 到机器人或在机器人本地跑）:
    python3 ~/g1_ws/php_parkour/local_tools/watch_depth.py    # 或任意读 shm 的小脚本
    g1_ctrl 日志里应有：[State_Php] attached depth shm 'depth_raw_shm' (106x60)
    以及 1Hz 遥测里的 depth=1（depth=0 表示没接上）

依赖: pyrealsense2, numpy（机器人系统 python3.8 已装）
"""

from __future__ import annotations

import argparse
import mmap
import os
import sys
import time

import numpy as np

# ---- 训练相机（holosoma single_d435i_depth）----
RAW_W, RAW_H = 106, 60
TRAIN_HFOV_DEG = 89.5
TRAIN_VFOV_DEG = 58.5953
NEAR_M, FAR_M = 0.3, 3.0
SHM_NAME = "/dev/shm/depth_raw_shm"
SHM_BYTES = RAW_W * RAW_H * 4

# 训练内参：焦距由 VFOV 与 60px 高推出（与 training K 一致）
_F_TRAIN = (RAW_H * 0.5) / np.tan(np.radians(TRAIN_VFOV_DEG) * 0.5)
CX_TRAIN = (RAW_W - 1) * 0.5   # 52.5：MuJoCo 以 cx=W/2 + 像素中心 0.5 对齐
CY_TRAIN = (RAW_H - 1) * 0.5   # 29.5


def euler_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """光学系（x 右 / y 下 / z 前）下的 RPY 小角度旋转矩阵 Rz(roll)Rx(pitch)Ry(yaw)。"""
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return rz @ rx @ ry


def build_mapper(fx: float, fy: float, cx: float, cy: float, src_w: int, src_h: int,
                 d_roll: float, d_pitch: float, d_yaw: float):
    """预计算「目标像素（训练视角）→ 源像素（实机视角）」的映射与 z 换算系数。

    目标像素 (u,v) 的射线在训练光学系中是 r_t = ((u-CX)/f, (v-CY)/f, 1)；
    实机相机相对训练位姿旋转 R_d（实机 = R_d · 训练），故实机系中 r_r = R_d · r_t。
    投影到实机内参得到源像素，再按 z_t = (R_d^T·P_r).z / ... 换算平面深度。
    """
    u, v = np.meshgrid(np.arange(RAW_W, dtype=np.float64),
                       np.arange(RAW_H, dtype=np.float64))
    ray_t = np.stack([(u - CX_TRAIN) / _F_TRAIN,
                      (v - CY_TRAIN) / _F_TRAIN,
                      np.ones_like(u)], axis=-1)

    rd = euler_rpy_deg(d_roll, d_pitch, d_yaw)
    ray_r = ray_t @ rd.T                      # (H,W,3)

    proj_x = fx * (ray_r[..., 0] / ray_r[..., 2]) + cx
    proj_y = fy * (ray_r[..., 1] / ray_r[..., 2]) + cy
    su = np.clip(np.rint(proj_x).astype(np.int32), 0, src_w - 1)
    sv = np.clip(np.rint(proj_y).astype(np.int32), 0, src_h - 1)

    # 源点 P_r = z_s * ((su-cx)/fx, (sv-cy)/fy, 1)，转到训练系后取 z 分量：
    #   z_t = rd^T 的第 3 行 · P_r
    kx = (su - cx) / fx
    ky = (sv - cy) / fy
    row = rd[2]                               # rd^T 的第三行
    # z_t = row · (z_s * [kx,ky,1]) = z_s * (row0*kx + row1*ky + row2)
    z_scale = row[0] * kx + row[1] * ky + row[2]
    return su, sv, z_scale.astype(np.float32), proj_x, proj_y


def intr_components(intr):
    """兼容不同 pyrealsense2 绑定：新版用 cx/cy，旧版用 ppx/ppy。"""
    fx, fy = float(intr.fx), float(intr.fy)
    cx = float(intr.cx) if hasattr(intr, "cx") else float(intr.ppx)
    cy = float(intr.cy) if hasattr(intr, "cy") else float(intr.ppy)
    return fx, fy, cx, cy


def reduce_window(depth_m: np.ndarray, su, sv, win: int, pct: float) -> np.ndarray:
    """把实机 848x480 降到训练视角：对每个目标像素，在其源窗口内取**分位数**。

    为什么取分位数而不是直接缩放：训练图是「一个像素覆盖的视锥内最近表面」（渲染语义），
    对应实机就是 8x8 源像素的“近端”。但纯 min 会被传感器噪声/飞点拉近，
    故默认取 30% 分位（--percentile），兼顾“前沿不能被平均模糊”与“抗噪”。
    无效像素（<=0）置 nan，不参与分位。
    """
    d = depth_m.astype(np.float32)
    d[d <= 0.0] = np.nan
    r = win // 2
    h, w = d.shape
    stack = np.empty((win * win, RAW_H, RAW_W), dtype=np.float32)
    k = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy = np.clip(sv + dy, 0, h - 1)
            xx = np.clip(su + dx, 0, w - 1)
            stack[k] = d[yy, xx]
            k += 1
    # 注意：不要用 np.nanpercentile —— 它在小机上内部走 apply_along_axis 逐列 Python 循环，
    # 实测 800+ ms/帧。排序 + 按有效计数取秩只要几 ms。
    cnt = np.count_nonzero(~np.isnan(stack), axis=0)
    st = np.where(np.isnan(stack), np.inf, stack)
    st.sort(axis=0)
    rank = np.clip((cnt.astype(np.float32) * (pct / 100.0)).astype(np.int32),
                   0, np.maximum(cnt - 1, 0))
    out = np.take_along_axis(st, rank[np.newaxis, ...], axis=0)[0]
    out[cnt == 0] = np.nan
    return out.astype(np.float32)


def to_raw_depth(depth_mm: np.ndarray, su, sv, z_scale,
                 scale: float = 0.001, win: int = 5, pct: float = 30.0) -> np.ndarray:
    """848x480 uint16(×depth_scale) → 106x60 float32(m, 平面 z, 未命中=FAR)。"""
    z = reduce_window(depth_mm * scale, su, sv, win, pct) * z_scale
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(z) & (z > 0.0) & (z < 0.99 * FAR_M)
    z = np.where(ok, z, FAR_M)
    return np.clip(z, NEAR_M, FAR_M).astype(np.float32)


def ascii_preview(z: np.ndarray) -> str:
    """把 106x60 深度画成字符图（近="#"、远="."），用于肉眼确认视角是否正常。"""
    chars = " .:-=+*#@"
    # 近 -> @（索引 8），远 -> 空格（索引 0）
    idx = np.clip(((FAR_M - z) / (FAR_M - NEAR_M) * (len(chars) - 1)).astype(int),
                  0, len(chars) - 1)
    # 每行抽 2 个字符合并，保持终端宽高比
    lines = []
    for r in range(RAW_H):
        row = idx[r]
        if r % 2 == 1:
            continue
        merged = [chars[min(row[i], row[min(i + 1, RAW_W - 1)])] for i in range(0, RAW_W, 2)]
        lines.append("".join(merged))
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="G1 D435i depth -> /dev/shm/depth_raw_shm (106x60 m)")
    p.add_argument("--shm", default=SHM_NAME)
    p.add_argument("--width", type=int, default=848)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--stream-fps", type=int, default=15,
                   help="D435i 深度流帧率；848x480 实测只支持 6/15/30/60/90（无 10）")
    p.add_argument("--rate", type=float, default=10.0,
                   help="向 shm 的发布频率 Hz（训练侧是 10Hz）")
    p.add_argument("--serial", default="", help="RealSense 序列号（空=第一台）")
    p.add_argument("--frames", type=int, default=0, help="只发 N 帧后退出（0=无限）")
    p.add_argument("--stats", action="store_true", help="每 1s 打印统计")
    p.add_argument("--preview", action="store_true", help="每 1s 打印 ASCII 深度图")
    p.add_argument("--window", type=int, default=5,
                   help="降采样的源窗口边长 px（848/106≈8，5 是兼顾噪声的折中）")
    p.add_argument("--percentile", type=float, default=30.0,
                   help="窗口内取的分位数（越小越靠近“最近表面”，但越受噪声影响）")
    p.add_argument("--warmup", type=float, default=3.0,
                   help="启动后丢弃这幺多秒的帧（D435i 自动曝光收敛，冷启动 70%% 零值）")
    p.add_argument("--wait-timeout-ms", type=int, default=2000,
                   help="单帧等待超时；超时只告警不重连，掉线才重连")
    p.add_argument("--reconnect-delay", type=float, default=2.0,
                   help="掉线后等待多久再重连（s）；USB 重新枚举通常 1~3s")
    p.add_argument("--lost-frame", default="hold", choices=["hold", "far", "near"],
                   help="掉线期间写进 shm 的内容：hold=保持上一帧 / far=全3.0m / near=全0.3m")
    p.add_argument("--dump", default="", help="把最后一帧存成 .npy（106x60 float32, m）")
    # 外参微调（标定记录 20261203: delta pitch -0.57°, roll +0.99°，<1° 通常可忽略）
    p.add_argument("--d-pitch", type=float, default=0.0, help="实机相对训练相机 pitch 偏差(deg)")
    p.add_argument("--d-roll", type=float, default=0.0, help="实机相对训练相机 roll 偏差(deg)")
    p.add_argument("--d-yaw", type=float, default=0.0, help="实机相对训练相机 yaw 偏差(deg)")
    return p.parse_args()


def start_stream(rs, args):
    """开深度流并预热，返回 (pipeline, depth_scale, su, sv, z_scale)。"""
    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.stream_fps)
    pipe = rs.pipeline()
    prof = pipe.start(cfg)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    intr = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    fx_r, fy_r, cx_r, cy_r = intr_components(intr)
    print(f"[depth_pub] stream {intr.width}x{intr.height}@{args.stream_fps} "
          f"fx={fx_r:.3f} fy={fy_r:.3f} cx={cx_r:.3f} cy={cy_r:.3f} "
          f"depth_scale={scale}", file=sys.stderr)
    su, sv, z_scale, _, _ = build_mapper(fx_r, fy_r, cx_r, cy_r,
                                         intr.width, intr.height,
                                         args.d_roll, args.d_pitch, args.d_yaw)
    # 预热：丢弃自动曝光/立体匹配收敛期的帧（否则前几秒 60~70% 像素为零值）
    if args.warmup > 0:
        t_warm = time.time()
        while time.time() - t_warm < args.warmup:
            pipe.wait_for_frames()
        print(f"[depth_pub] 预热 {args.warmup:.1f}s 完成", file=sys.stderr)
    return pipe, scale, su, sv, z_scale


def write_lost_frame(view: np.ndarray, mode: str) -> None:
    """相机掉线期间往 shm 写什么：hold=保持上一帧 / far=全 3.0m / near=全 0.3m。"""
    if mode == "far":
        view[:] = FAR_M
    elif mode == "near":
        view[:] = NEAR_M
    # hold：什么都不做


def main() -> int:
    args = parse_args()

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        print(f"[FATAL] 无法 import pyrealsense2: {exc}", file=sys.stderr)
        return 2

    # ---- 共享内存优先创建：即使相机还没就绪，g1_ctrl 进入 PHP 也能 attach ----
    fd = os.open(args.shm, os.O_CREAT | os.O_RDWR, 0o666)
    os.ftruncate(fd, SHM_BYTES)
    mm = mmap.mmap(fd, SHM_BYTES)
    view = np.ndarray((RAW_H, RAW_W), dtype=np.float32, buffer=mm)
    view[:] = FAR_M
    print(f"[depth_pub] 已创建 {args.shm} ({SHM_BYTES} bytes) 等待 g1_ctrl 进入 PHP", file=sys.stderr)
    print(f"[depth_pub] 训练相机 f={_F_TRAIN:.3f}px 目标 {RAW_W}x{RAW_H} "
          f"V/HFOV={TRAIN_VFOV_DEG}/{TRAIN_HFOV_DEG} near/far={NEAR_M}/{FAR_M}", file=sys.stderr)

    n = 0
    reconnects = 0
    last_z = None
    pipe = None
    scale = su = sv = z_scale = None
    t0 = time.time()
    t_next = t0
    period = 1.0 / max(args.rate, 1.0)
    last_stat = 0.0

    try:
        while args.frames <= 0 or n < args.frames:
            # ---------- 相机未就绪：尝试连接/重连 ----------
            if pipe is None:
                try:
                    pipe, scale, su, sv, z_scale = start_stream(rs, args)
                    if reconnects:
                        print(f"[depth_pub] 第 {reconnects} 次重连成功，恢复发布",
                              file=sys.stderr)
                    t_next = time.time()
                except Exception as exc:  # noqa: BLE001
                    print(f"[depth_pub][WARN] 相机不可用（{type(exc).__name__}: {exc}），"
                          f"{args.reconnect_delay:.1f}s 后重试", file=sys.stderr)
                    write_lost_frame(view, args.lost_frame)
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
                write_lost_frame(view, args.lost_frame)
                mm.flush()
                time.sleep(args.reconnect_delay)
                continue

            dframe = frames.get_depth_frame()
            if not dframe:
                continue
            depth_mm = np.asanyarray(dframe.get_data())
            z = to_raw_depth(depth_mm, su, sv, z_scale,
                             scale=scale, win=args.window, pct=args.percentile)

            np.copyto(view, np.clip(z, NEAR_M, FAR_M))
            n += 1
            last_z = z

            now = time.time()
            if (args.stats or args.preview) and now - last_stat >= 1.0:
                last_stat = now
                valid = float(np.count_nonzero(z < 0.99 * FAR_M)) / z.size
                print(f"[depth_pub] frame={n} hz={n / max(now - t0, 1e-6):.1f} "
                      f"valid={valid * 100:.1f}% min={z.min():.3f} "
                      f"med={np.median(z):.3f} max={z.max():.3f} reconn={reconnects}",
                      file=sys.stderr)
                if valid < 0.40:
                    print("[depth_pub][WARN] 有效深度 <40%：可能曝光未收敛 / 光线过暗 / "
                          "面向空旷远处，策略会当“全远场”处理", file=sys.stderr)
                if args.preview:
                    print(ascii_preview(z), file=sys.stderr)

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
        view[:] = FAR_M
        mm.flush()
        mm.close()
        os.close(fd)
        print(f"\n[depth_pub] 退出，共发布 {n} 帧，重连 {reconnects} 次", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
