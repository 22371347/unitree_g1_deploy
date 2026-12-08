#!/usr/bin/env python3
"""LLP 深度共享内存实时预览。

读取与策略输入**完全同源**的 `/dev/shm/llp_depth_shm`（float32, 48x64, 行优先,
行 0 = 画面顶部, 米制），在窗口里实时显示并打印数值统计，用于确认：

  1) 深度图方向是否正确（俯视相机：下方应更近，上方更远）；
  2) 障碍物是否出现在画面里、位置是否合理；
  3) 量程/归一化是否正常（策略输入 = clip(d,0,5)/5）。

用法（仿真 `unitree_mujoco` 运行中另开一个终端）：
    python3 scripts/llp_depth_viewer.py
    python3 scripts/llp_depth_viewer.py --scale 8 --hz 20
    python3 scripts/llp_depth_viewer.py --dump /tmp/llp_depth   # 同时落盘 PNG
    python3 scripts/llp_depth_viewer.py --color                # 伪彩色（近=暖色）

无 GUI 环境（ssh）时加 `--no-window`，只打印统计 +（配合 --dump）落盘。
"""

from __future__ import annotations

import argparse
import mmap
import os
import sys
import time

import numpy as np

DEPTH_MAX = 5.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shm", default="llp_depth_shm", help="共享内存名（默认 llp_depth_shm）")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--scale", type=int, default=8, help="显示放大倍数（最近邻）")
    p.add_argument("--hz", type=float, default=20.0, help="刷新率")
    p.add_argument("--max-range", type=float, default=DEPTH_MAX, help="归一化量程（米）")
    p.add_argument("--color", action="store_true", help="伪彩色显示（近=暖色）")
    p.add_argument("--dump", default=None, help="把每帧 PNG 写到该目录")
    p.add_argument("--dump-every", type=int, default=30, help="每 N 帧落盘一次")
    p.add_argument("--no-window", action="store_true", help="不打开窗口，仅打印/落盘")
    p.add_argument("--print-hz", type=float, default=2.0, help="终端统计打印频率")
    return p.parse_args()


class DepthShm:
    """只读映射一个 float32 深度 shm；文件不存在时返回全量程。"""

    def __init__(self, name: str, width: int, height: int):
        self.path = f"/dev/shm/{name}"
        self.width = width
        self.height = height
        self.size = width * height * 4
        self.mm = None
        self.fd = -1
        self.fallback = np.full((height, width), DEPTH_MAX, np.float32)

    def _try_open(self) -> bool:
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            return False
        try:
            sz = os.fstat(fd).st_size
            if sz < self.size:
                os.close(fd)
                return False
            mm = mmap.mmap(fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ)
        except Exception:
            os.close(fd)
            return False
        self.fd = fd
        self.mm = mm
        return True

    def read(self) -> tuple[np.ndarray, bool]:
        if self.mm is None:
            if not self._try_open():
                return self.fallback.copy(), False
        try:
            arr = np.frombuffer(self.mm, dtype=np.float32, count=self.width * self.height)
        except (ValueError, BufferError):
            self.close()
            return self.fallback.copy(), False
        return arr.reshape(self.height, self.width).copy(), True

    def close(self):
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def colorize(norm: np.ndarray, use_color: bool) -> np.ndarray:
    """norm in [0,1] (0=近, 1=远) -> uint8 RGB."""
    t = np.clip(norm, 0.0, 1.0)
    if not use_color:
        v = ((1.0 - t) * 255.0).astype(np.uint8)     # 近=白, 远=黑
        return np.repeat(v[..., None], 3, axis=2)
    # turbo 近似：近(0)=红 -> 黄 -> 绿 -> 青 -> 蓝 -> 远(1)=深紫
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def stats_line(depth: np.ndarray, ok: bool, max_range: float) -> tuple[str, str]:
    d = np.where(np.isfinite(depth), depth, max_range)
    h = d.shape[0]
    top = float(d[: h // 4].mean())
    bot = float(d[3 * h // 4 :].mean())
    near = float(d.min())
    mean = float(d.mean())
    far_frac = float((d >= max_range - 1e-3).mean())
    center = float(d[h // 2, d.shape[1] // 2])
    if not ok:
        verdict = "shm 未就绪"
    elif bot < top - 0.2:
        verdict = "方向 OK（下近上远）"
    elif top < bot - 0.2:
        verdict = "疑似上下翻转！"
    else:
        verdict = "方向不明确"
    line1 = (f"{'OK ' if ok else 'NO '} d_min={near:5.2f} mean={mean:5.2f} "
             f"far={far_frac:5.1%} center={center:5.2f} m | top={top:5.2f} bot={bot:5.2f} | {verdict}")
    line2 = (f"策略输入区间: [{(np.clip(d,0,max_range)/max_range).min():.3f}, "
             f"{(np.clip(d,0,max_range)/max_range).max():.3f}]  ({d.shape[1]}x{d.shape[0]} row0=top)")
    return line1, line2


def main() -> int:
    args = parse_args()
    shm = DepthShm(args.shm, args.width, args.height)

    dump_dir = args.dump
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        Image = None
        if dump_dir:
            print("[viewer] 需要 Pillow 才能 --dump，已忽略", file=sys.stderr)
            dump_dir = None

    root = None
    label_img = None
    label_txt = None
    photo = None
    if not args.no_window:
        try:
            import tkinter as tk
            from PIL import ImageTk  # noqa: F401
            root = tk.Tk()
            root.title(f"LLP depth viewer — {shm.path}")
            label_img = tk.Label(root)
            label_img.pack()
            label_txt = tk.Label(root, justify="left", font=("monospace", 9))
            label_txt.pack()
        except Exception as e:  # noqa: BLE001
            print(f"[viewer] 无法创建窗口（{e}），改为仅打印", file=sys.stderr)
            root = None

    print(f"[viewer] reading {shm.path}  ({args.width}x{args.height} float32, "
          f"row0=top, metres)  q/ESC 退出")
    interval_ms = max(1, int(1000.0 / max(args.hz, 1.0)))
    period_print = 1.0 / max(args.print_hz, 0.1)
    state = {"n": 0, "last_print": 0.0, "last_frame": None}

    def tick():
        depth, ok = shm.read()
        norm = np.clip(np.where(np.isfinite(depth), depth, args.max_range), 0.0, args.max_range) / args.max_range
        frame = colorize(norm, args.color)
        state["n"] += 1

        line1, line2 = stats_line(depth, ok, args.max_range)
        now = time.time()
        if now - state["last_print"] >= period_print:
            state["last_print"] = now
            print(line1)
            print(line2)

        if dump_dir and Image is not None and (state["n"] % max(args.dump_every, 1) == 0):
            Image.fromarray(frame).resize(
                (args.width * args.scale, args.height * args.scale), Image.NEAREST
            ).save(os.path.join(dump_dir, f"depth_{state['n']:07d}.png"))

        if root is not None:
            from PIL import ImageTk
            img = Image.fromarray(frame).resize(
                (args.width * args.scale, args.height * args.scale), Image.NEAREST
            )
            state["last_frame"] = ImageTk.PhotoImage(img)  # 必须保引用
            label_img.configure(image=state["last_frame"])
            label_txt.configure(text=line1 + "\n" + line2)
            root.after(interval_ms, tick)
        else:
            time.sleep(1.0 / max(args.hz, 1.0))

    if root is None:
        try:
            while True:
                tick()
        except KeyboardInterrupt:
            pass
    else:
        root.bind("<Escape>", lambda _e: root.destroy())
        root.bind("q", lambda _e: root.destroy())
        root.after(0, tick)
        root.mainloop()

    shm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
