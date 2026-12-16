#!/usr/bin/env python3
"""RealSense (G1 上的 D435i/D455) 深度图像集采集工具。

设计目标：一次跑完就得到「可直接用来核对 PHP 深度链路」的数据集
  - color/*.png        彩色对齐图
  - depth/*.png        深度图（16UC1，单位 mm，与 RealSense 惯例一致）
  - depth_npy/*.npy    深度图（float32，单位 m，直接可喂 numpy/ONNX）
  - meta.json          内参、depth_scale、每帧时间戳、有效像素占比、中心距离
  - stats.json         汇总统计（便于打印/贴会议记录）

用法:
  # 0) 只检查设备与可用 profile（不采集，先跑这个）
  python3 capture_realsense_set.py --check

  # 1) 采集一组（平地、站姿、相机前方 1.0 m 有纸箱）
  python3 capture_realsense_set.py --out ~/depth_sets/flat_1m0 --frames 120 \
      --scene "平地, 站姿, 前方1.0m纸箱" --note "torso 相机, 27deg 下俯"

  # 2) 快速探一帧，打印中心距离与有效占比（验证深度是否正常）
  python3 capture_realsense_set.py --once

  # 3) 低带宽/发热降级：640x480@15 且只采深度
  python3 capture_realsense_set.py --out ~/depth_sets/flat --fps 15 --depth-only

依赖: pyrealsense2, numpy；PNG 保存优先用 cv2，退化为 PIL，再退化为 .npy。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


# ----------------------------------------------------------------- PNG 保存
def _png_writer():
    try:
        import cv2  # noqa

        def w(path: str, img: np.ndarray) -> str:
            cv2.imwrite(path, img)
            return path

        return w, "cv2"
    except Exception:
        pass
    try:
        from PIL import Image  # noqa

        def w(path: str, img: np.ndarray) -> str:
            Image.fromarray(img).save(path)
            return path

        return w, "PIL"
    except Exception:
        return None, "npy"


def save_image(img: np.ndarray, path_noext: str, writer, kind: str) -> str:
    if writer is not None:
        return writer(path_noext + ".png", img)
    np.save(path_noext + ".npy", img)
    return path_noext + ".npy"


# ------------------------------------------------------------------ 统计
def depth_stats(depth_m: np.ndarray, max_valid: float = 8.0) -> dict:
    d = depth_m[np.isfinite(depth_m)]
    valid = d[(d > 0.0) & (d < max_valid)]
    h, w = depth_m.shape
    center = depth_m[h // 2 - 2 : h // 2 + 3, w // 2 - 2 : w // 2 + 3]
    c = center[(center > 0) & (center < max_valid)]
    return {
        "shape": [int(h), int(w)],
        "valid_ratio": round(float(valid.size) / float(depth_m.size), 4),
        "min_m": round(float(valid.min()), 4) if valid.size else None,
        "p10_m": round(float(np.percentile(valid, 10)), 4) if valid.size else None,
        "median_m": round(float(np.median(valid)), 4) if valid.size else None,
        "p90_m": round(float(np.percentile(valid, 90)), 4) if valid.size else None,
        "max_m": round(float(valid.max()), 4) if valid.size else None,
        "center_5x5_m": round(float(np.median(c)), 4) if c.size else None,
    }


def print_stats(tag: str, s: dict) -> None:
    print(
        f"  [{tag}] {s['shape'][1]}x{s['shape'][0]} valid={s['valid_ratio']*100:5.1f}% "
        f"min={s['min_m']} p10={s['p10_m']} med={s['median_m']} p90={s['p90_m']} "
        f"max={s['max_m']} center={s['center_5x5_m']}"
    )


# ------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="RealSense 深度图像集采集")
    ap.add_argument("--check", action="store_true", help="只列出设备与 profile，不采集")
    ap.add_argument("--once", action="store_true", help="采一帧并打印统计")
    ap.add_argument("--out", default="", help="输出目录（未给且非 check/once 则报错）")
    ap.add_argument("--frames", type=int, default=100, help="保存帧数（默认 100）")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=30, help="丢弃的前置帧（自动曝光/深度收敛）")
    ap.add_argument("--every", type=int, default=1, help="每 N 帧存 1 帧")
    ap.add_argument("--no-align", action="store_true", help="不做 depth→color 对齐")
    ap.add_argument("--depth-only", action="store_true", help="不采彩色流（省 USB 带宽）")
    ap.add_argument("--serial", default="", help="多相机时指定序列号")
    ap.add_argument("--scene", default="", help="场景描述（写入 meta）")
    ap.add_argument("--note", default="", help="备注（写入 meta）")
    ap.add_argument("--max-valid", type=float, default=8.0, help="统计有效深度上限(m)")
    args = ap.parse_args()

    try:
        import pyrealsense2 as rs
    except Exception as e:  # pragma: no cover
        print(f"[FATAL] 无法 import pyrealsense2: {e}", file=sys.stderr)
        print("        → 走指南「深度相机分支 B/C」先装 librealsense", file=sys.stderr)
        return 2

    # ---- 设备枚举
    ctx = rs.context()
    devs = list(ctx.query_devices())
    if not devs:
        print("[FATAL] 未发现 RealSense 设备。检查: lsusb | grep -i 8086 / 换 USB3 线 / udev 规则",
              file=sys.stderr)
        return 3

    print(f"[INFO] pyrealsense2 {getattr(rs, '__version__', 'unknown')}, "
          f"发现 {len(devs)} 台设备")
    for i, d in enumerate(devs):
        info = {k: d.get_info(k) for k in
                (rs.camera_info.name, rs.camera_info.serial_number, rs.camera_info.firmware_version)
                if d.supports(k)}
        print(f"  #{i} {info}")
        for s in d.sensors:
            try:
                profs = s.get_stream_profiles()
                kinds = sorted({str(p.stream_type()).split(".")[-1] for p in profs})
                print(f"      sensor {s.get_info(rs.camera_info.name)}: {kinds}")
            except Exception:
                pass

    if args.check:
        return 0
    if not args.once and not args.out:
        print("[FATAL] 需要 --out 目录（或用 --check / --once）", file=sys.stderr)
        return 2

    # ---- 配置流
    cfg = rs.config()
    if args.serial:
        cfg.enable_device(args.serial)
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    if not args.depth_only:
        cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)

    pipe = rs.pipeline()
    try:
        prof = pipe.start(cfg)
    except Exception as e:
        print(f"[FATAL] 启动管线失败: {e}", file=sys.stderr)
        print("        常见原因: USB2 链路 → 试 --fps 15 / --width 424 --height 240"
              " / 该分辨率不支持", file=sys.stderr)
        return 4

    dev = prof.get_device()
    depth_sensor = dev.first_depth_sensor()
    depth_scale = float(depth_sensor.get_depth_scale())
    depth_intr = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()

    align = None
    if not args.no_align and not args.depth_only:
        align = rs.align(rs.stream.color)

    print(f"[INFO] depth_scale={depth_scale} (raw*scale = m)")
    print(f"[INFO] depth intrinsics: {depth_intr.width}x{depth_intr.height} "
          f"fx={depth_intr.fx:.2f} fy={depth_intr.fy:.2f} cx={depth_intr.ppx:.2f} cy={depth_intr.ppy:.2f} "
          f"model={depth_intr.model}")
    if align is not None:
        cintr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        print(f"[INFO] 已对齐到彩色: {cintr.width}x{cintr.height} fx={cintr.fx:.2f} fy={cintr.fy:.2f} "
              f"cx={cintr.ppx:.2f} cy={cintr.ppy:.2f}")
        out_intr = {"width": cintr.width, "height": cintr.height, "fx": cintr.fx, "fy": cintr.fy,
                    "cx": cintr.ppx, "cy": cintr.ppy, "model": str(cintr.model), "aligned_to": "color"}
    else:
        out_intr = {"width": depth_intr.width, "height": depth_intr.height, "fx": depth_intr.fx,
                    "fy": depth_intr.fy, "cx": depth_intr.ppx, "cy": depth_intr.ppy,
                    "model": str(depth_intr.model), "aligned_to": None}

    writer, backend = _png_writer()
    print(f"[INFO] PNG 后端: {backend}")

    out = args.out
    dirs = {}
    if not args.once:
        dirs = {"color": os.path.join(out, "color"), "depth": os.path.join(out, "depth"),
                "depth_npy": os.path.join(out, "depth_npy")}
        for p in dirs.values():
            os.makedirs(p, exist_ok=True)

    # ---- 预热
    print(f"[INFO] 预热 {args.warmup} 帧 ...")
    for _ in range(args.warmup):
        pipe.wait_for_frames(5000)

    # ---- meta 先落盘一份（中途 Ctrl-C 也有内参）
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scene": args.scene, "note": args.note,
        "device": {str(k): dev.get_info(k) for k in
                   (rs.camera_info.name, rs.camera_info.serial_number, rs.camera_info.firmware_version)
                   if dev.supports(k)},
        "stream": {"width": args.width, "height": args.height, "fps": args.fps,
                   "depth_only": args.depth_only,
                   "depth_format": "z16 (raw uint16, unit=depth_scale m)",
                   "png_encoding": "depth/*.png = 16UC1, unit=mm; depth_npy/*.npy = float32, unit=m"},
        "depth_scale": depth_scale,
        "intrinsics": out_intr,
        "frames": [],
        "stats": [],
    }
    if not args.once:
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    # ---- 采集
    saved = 0
    seen = 0
    t0 = time.time()
    last_print = t0
    try:
        while saved < args.frames:
            fs = pipe.wait_for_frames(5000)
            if align is not None:
                fs = align.process(fs)
            d_frame = fs.get_depth_frame()
            if not d_frame:
                continue
            seen += 1
            if seen % max(1, args.every) != 0:
                continue

            depth_m = np.asarray(d_frame.get_data(), dtype=np.uint16).astype(np.float32) * depth_scale
            st = depth_stats(depth_m, args.max_valid)

            if args.once:
                print_stats("once", st)
                break

            ts = d_frame.get_timestamp()
            basename = f"{saved:04d}"
            d16 = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
            save_image(d16, os.path.join(dirs["depth"], basename), writer, "png")
            np.save(os.path.join(dirs["depth_npy"], basename + ".npy"), depth_m)

            color_path = None
            c_frame = fs.get_color_frame() if not args.depth_only else None
            if c_frame is not None:
                color_bgr = np.asarray(c_frame.get_data())
                # cv2 直接吃 BGR；PIL 需要 RGB
                if backend == "PIL":
                    color_bgr = color_bgr[:, :, ::-1]
                color_path = save_image(color_bgr, os.path.join(dirs["color"], basename), writer, "png")

            meta["frames"].append({"i": saved, "ts_ms": ts, "depth": f"depth/{basename}.png",
                                   "depth_npy": f"depth_npy/{basename}.npy", "color": color_path})
            meta["stats"].append(st)
            saved += 1

            now = time.time()
            if saved % 10 == 0 or now - last_print > 2.0:
                print(f"  {saved}/{args.frames}  ({saved / max(now - t0, 1e-6):.1f} fps)")
                print_stats(f"{saved-1:04d}", st)
                last_print = now
    except KeyboardInterrupt:
        print("\n[WARN] 用户中断，保存已采帧")
    finally:
        pipe.stop()

    if args.once:
        return 0

    # ---- 汇总
    tot = len(meta["stats"])
    if tot:
        vr = np.array([s["valid_ratio"] for s in meta["stats"]])
        med = np.array([s["median_m"] for s in meta["stats"] if s["median_m"] is not None])
        summary = {
            "frames": tot,
            "valid_ratio_mean": round(float(vr.mean()), 4),
            "valid_ratio_min": round(float(vr.min()), 4),
            "median_m_mean": round(float(med.mean()), 4) if med.size else None,
            "median_m_std": round(float(med.std()), 4) if med.size else None,
            "elapsed_s": round(time.time() - t0, 1),
        }
        meta["summary"] = summary
        with open(os.path.join(out, "stats.json"), "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print("\n[OK] 采集完成")
        print(f"  dir            : {out}")
        print(f"  frames         : {summary['frames']}")
        print(f"  valid_ratio    : mean={summary['valid_ratio_mean']*100:.1f}% "
              f"min={summary['valid_ratio_min']*100:.1f}%")
        print(f"  median depth   : {summary['median_m_mean']} ± {summary['median_m_std']} m")
        if summary["valid_ratio_mean"] < 0.30:
            print("  [WARN] 有效像素 <30%：可能镜头被遮挡/过曝/贴太近(<0.3m)，请换场景重采")
    return 0


if __name__ == "__main__":
    sys.exit(main())
