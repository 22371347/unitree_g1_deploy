#!/usr/bin/env python3
"""Offline depth-image diagnostics for G1 sim2real debugging.

No ROS / OpenCV / matplotlib dependency: only numpy + stdlib.  It works on
depth frames saved as .npy arrays (H, W), which you can dump from a ROS node
or from the simulator.

Subcommands
-----------
stats    Distribution / invalid-pixel / near-far saturation report.
view     Apply the deployment depth contract and write a policy-view PNG.
compare  Compare a sim frame and a real frame; automatically test 8
         rotation/mirror variants to expose a flipped/rotated depth stream.

Examples
--------
python3 tools/depth_gap_check.py stats real.npy --unit-scale 0.001 --near 0.3 --far 3.0

python3 tools/depth_gap_check.py view real.npy --out real_view.png \
    --height 58 --width 87 --rotate 180 --near 0.3 --far 3.0 --invalid-fill far

python3 tools/depth_gap_check.py compare sim.npy real.npy \
    --real-unit-scale 0.001 --near 0.3 --far 3.0
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_depth(path: str | Path) -> np.ndarray:
    """Load a 2-D depth frame from .npy, squeezing trivial dimensions."""
    arr = np.load(path, allow_pickle=False)
    arr = np.asarray(arr)
    if arr.ndim == 3 and 1 in arr.shape:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D depth frame, got shape {arr.shape}")
    return arr.astype(np.float32, copy=False)


def write_png_gray(path: str | Path, img: np.ndarray) -> None:
    """Write an 8-bit grayscale PNG (Pillow-free)."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape
    raw = b"".join(b"\x00" + img[row].tobytes() for row in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    Path(path).write_bytes(png)


# ---------------------------------------------------------------------------
# Geometry / contract
# ---------------------------------------------------------------------------
def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = img.shape
    ys = (np.arange(out_h, dtype=np.float64) + 0.5) * h / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float64) + 0.5) * w / out_w - 0.5
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bottom = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bottom * wy).astype(np.float32)


def resize_area(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Exact box average when shrinking; bilinear when enlarging."""
    h, w = img.shape
    if out_h == h and out_w == w:
        return img.copy()
    if out_h > h or out_w > w:
        return resize_bilinear(img, out_h, out_w)

    ys = np.linspace(0, h, out_h + 1).round().astype(np.int64)
    xs = np.linspace(0, w, out_w + 1).round().astype(np.int64)
    ys = np.maximum.accumulate(np.clip(ys, 0, h))
    xs = np.maximum.accumulate(np.clip(xs, 0, w))
    if len(np.unique(ys)) != out_h + 1 or len(np.unique(xs)) != out_w + 1:
        return resize_bilinear(img, out_h, out_w)

    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(img.astype(np.float64), axis=0), axis=1)
    out = (
        ii[ys[1:]][:, xs[1:]]
        - ii[ys[:-1]][:, xs[1:]]
        - ii[ys[1:]][:, xs[:-1]]
        + ii[ys[:-1]][:, xs[:-1]]
    )
    counts = (ys[1:] - ys[:-1])[:, None] * (xs[1:] - xs[:-1])[None, :]
    return (out / counts).astype(np.float32)


def apply_transform(img: np.ndarray, name: str) -> np.ndarray:
    if name == "identity":
        return img
    if name == "rot90":
        return np.rot90(img, k=-1)
    if name == "rot180":
        return np.rot90(img, k=2)
    if name == "rot270":
        return np.rot90(img, k=1)
    if name == "fliplr":
        return np.fliplr(img)
    if name == "flipud":
        return np.flipud(img)
    if name == "transpose":
        return img.T
    if name == "anti_transpose":
        return np.flipud(np.fliplr(img)).T
    raise ValueError(name)


TRANSFORMS = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "fliplr",
    "flipud",
    "transpose",
    "anti_transpose",
)


def preprocess(
    depth: np.ndarray,
    *,
    unit_scale: float = 1.0,
    near: float = 0.3,
    far: float = 3.0,
    rotate: int = 0,
    crop: tuple[int, int, int, int] = (0, 0, 0, 0),
    out_hw: tuple[int, int] | None = None,
    resize: str = "area",
    invalid_fill: str = "far",
    normalize: str = "symmetric",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the deployment contract.

    Returns (processed, valid_mask_before_fill).  ``valid_mask`` has the same
    shape as the processed image (invalid holes are filled for the network,
    but the mask is useful for diagnostics / invalid-ratio metering).
    """
    if far <= near:
        raise ValueError(f"far ({far}) must exceed near ({near})")

    d = np.asarray(depth, dtype=np.float32) * float(unit_scale)
    valid = np.isfinite(d) & (d > 0.0)

    if rotate:
        k = -(int(rotate) // 90)
        d = np.rot90(d, k=k)
        valid = np.rot90(valid, k=k)

    top, bottom, left, right = crop
    if top or bottom or left or right:
        h, w = d.shape
        if top + bottom >= h or left + right >= w:
            raise ValueError(f"crop {crop} removes the whole image {d.shape}")
        d = d[top : h - bottom, left : w - right]
        valid = valid[top : h - bottom, left : w - right]

    fill = far if invalid_fill == "far" else near
    d = np.where(valid, d, fill)
    d = np.clip(d, near, far)

    if out_hw is not None and tuple(out_hw) != d.shape:
        if resize == "area":
            d = resize_area(d, int(out_hw[0]), int(out_hw[1]))
        elif resize == "bilinear":
            d = resize_bilinear(d, int(out_hw[0]), int(out_hw[1]))
        else:
            raise ValueError(f"unknown resize {resize!r}")
        if tuple(out_hw) != valid.shape:
            valid = resize_area(valid.astype(np.float32), int(out_hw[0]), int(out_hw[1])) > 0.5

    d = np.clip(d, near, far)
    if normalize == "symmetric":
        d = (d - near) / (far - near) - 0.5
    elif normalize == "unit":
        d = (d - near) / (far - near)
    elif normalize == "none":
        pass
    else:
        raise ValueError(f"unknown normalize {normalize!r}")
    return d.astype(np.float32), valid


def auto_unit_scale(depth: np.ndarray, explicit: float | None) -> tuple[float, bool]:
    """Guess mm vs m when the caller did not say.  Returns (scale, guessed)."""
    if explicit is not None:
        return explicit, False
    finite = depth[np.isfinite(depth)]
    if finite.size and float(np.nanmax(finite)) > 100.0:
        return 0.001, True
    return 1.0, False


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def depth_stats(depth: np.ndarray, *, unit_scale: float, near: float, far: float) -> dict:
    d = np.asarray(depth, dtype=np.float32) * unit_scale
    valid = np.isfinite(d) & (d > 0.0)
    vals = d[valid]
    total = int(d.size)
    if vals.size == 0:
        return {
            "shape": list(d.shape),
            "pixels": total,
            "valid": 0,
            "invalid_ratio": 1.0,
        }
    q = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99])
    near_sat = float(np.mean(vals <= near + 1e-6))
    far_sat = float(np.mean(vals >= far - 1e-6))
    h, w = d.shape
    quads = {}
    for name, sl in {
        "tl": (slice(0, h // 2), slice(0, w // 2)),
        "tr": (slice(0, h // 2), slice(w // 2, w)),
        "bl": (slice(h // 2, h), slice(0, w // 2)),
        "br": (slice(h // 2, h), slice(w // 2, w)),
    }.items():
        region = d[sl]
        m = np.isfinite(region) & (region > 0)
        quads[name] = float(np.median(region[m])) if m.any() else None
    return {
        "shape": list(d.shape),
        "pixels": total,
        "valid": int(vals.size),
        "invalid_ratio": float(1.0 - vals.size / total),
        "near_sat_ratio": near_sat,
        "far_sat_ratio": far_sat,
        "min": float(vals.min()),
        "p01": float(q[0]),
        "p05": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "max": float(vals.max()),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "quadrant_median": quads,
    }


def print_stats(stats: dict) -> None:
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def cmd_stats(args: argparse.Namespace) -> int:
    depth = load_depth(args.depth)
    scale, guessed = auto_unit_scale(depth, args.unit_scale)
    if guessed:
        print("[info] max > 100; assuming uint16 millimetres (unit_scale=0.001)", file=sys.stderr)
    stats = depth_stats(depth, unit_scale=scale, near=args.near, far=args.far)
    stats["unit_scale"] = scale
    print_stats(stats)
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    depth = load_depth(args.depth)
    scale, guessed = auto_unit_scale(depth, args.unit_scale)
    if guessed:
        print("[info] max > 100; assuming uint16 millimetres (unit_scale=0.001)", file=sys.stderr)
    processed, valid = preprocess(
        depth,
        unit_scale=scale,
        near=args.near,
        far=args.far,
        rotate=args.rotate,
        crop=tuple(args.crop),
        out_hw=(args.height, args.width),
        resize=args.resize,
        invalid_fill=args.invalid_fill,
        normalize=args.normalize,
    )

    if args.normalize == "symmetric":
        disp = np.clip(processed + 0.5, 0.0, 1.0)
    elif args.normalize == "unit":
        disp = np.clip(processed, 0.0, 1.0)
    else:
        disp = np.clip((processed - args.near) / (args.far - args.near), 0.0, 1.0)
    # near = white, far = black
    img8 = ((1.0 - disp) * 255.0).astype(np.uint8)
    write_png_gray(args.out, img8)
    print(f"wrote {args.out} shape={processed.shape} (near=white, far=black)")

    if args.mask_out:
        write_png_gray(args.mask_out, (valid.astype(np.uint8) * 255))
        print(f"wrote {args.mask_out} (valid=white, invalid=black)")

    stats = depth_stats(depth, unit_scale=scale, near=args.near, far=args.far)
    print(f"raw invalid_ratio={stats['invalid_ratio']:.3f} "
          f"median={stats.get('median', float('nan')):.3f} m "
          f"near_sat={stats.get('near_sat_ratio', float('nan')):.3f} "
          f"far_sat={stats.get('far_sat_ratio', float('nan')):.3f}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    sim_raw = load_depth(args.sim)
    real_raw = load_depth(args.real)

    sim_scale, sim_guessed = auto_unit_scale(sim_raw, args.sim_unit_scale)
    real_scale, real_guessed = auto_unit_scale(real_raw, args.real_unit_scale)
    if sim_guessed:
        print("[info] sim max > 100; assuming mm", file=sys.stderr)
    if real_guessed:
        print("[info] real max > 100; assuming mm", file=sys.stderr)

    sim, sim_valid = preprocess(
        sim_raw,
        unit_scale=sim_scale,
        near=args.near,
        far=args.far,
        rotate=args.sim_rotate,
        crop=tuple(args.sim_crop),
        out_hw=(args.height, args.width),
        resize=args.resize,
        invalid_fill=args.invalid_fill,
        normalize="none",
    )

    rows = []
    best = None
    for name in TRANSFORMS:
        transformed = apply_transform(real_raw, name)
        real, real_valid = preprocess(
            transformed,
            unit_scale=real_scale,
            near=args.near,
            far=args.far,
            rotate=args.real_rotate,
            crop=tuple(args.real_crop),
            out_hw=(args.height, args.width),
            resize=args.resize,
            invalid_fill=args.invalid_fill,
            normalize="none",
        )
        both = sim_valid & real_valid
        coverage = float(both.sum()) / max(int(sim_valid.sum()), 1)
        if both.sum() < 16:
            rows.append((name, float("nan"), float("nan"), coverage))
            continue
        diff = np.abs(sim[both] - real[both])
        mae = float(diff.mean())
        med = float(np.median(diff))
        rows.append((name, mae, med, coverage))
        if best is None or mae < best[1]:
            best = (name, mae, med, coverage)

    print(f"target shape: {args.height}x{args.width}; near={args.near} far={args.far}")
    print(f"{'transform':<16}{'MAE(m)':>10}{'median(m)':>12}{'overlap':>10}")
    for name, mae, med, coverage in rows:
        print(f"{name:<16}{mae:>10.4f}{med:>12.4f}{coverage:>10.3f}")

    if best is None:
        print("\n[error] no transform had enough valid overlap; check units/shape/scene", file=sys.stderr)
        return 2

    print(f"\nbest: {best[0]}  MAE={best[1]:.4f} m  median={best[2]:.4f} m  overlap={best[3]:.3f}")
    if best[0] != "identity":
        print(f"[hint] the real stream is likely mis-oriented; best transform is '{best[0]}'")

    if args.save_best:
        transformed = apply_transform(real_raw, best[0])
        real, _ = preprocess(
            transformed,
            unit_scale=real_scale,
            near=args.near,
            far=args.far,
            rotate=args.real_rotate,
            crop=tuple(args.real_crop),
            out_hw=(args.height, args.width),
            resize=args.resize,
            invalid_fill=args.invalid_fill,
            normalize="none",
        )
        disp = np.clip((real - args.near) / (args.far - args.near), 0, 1)
        write_png_gray(args.save_best, ((1.0 - disp) * 255).astype(np.uint8))
        print(f"wrote best-view {args.save_best}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--near", type=float, default=0.3, help="near clip in metres")
    common.add_argument("--far", type=float, default=3.0, help="far clip in metres")
    p_stats = sub.add_parser("stats", parents=[common], help="print depth statistics")
    p_stats.add_argument("depth")
    p_stats.add_argument("--unit-scale", type=float, default=None,
                         help="multiply raw values by this to get metres (e.g. 0.001 for z16)")
    p_stats.set_defaults(func=cmd_stats)

    p_view = sub.add_parser("view", parents=[common], help="apply contract and write a PNG")
    p_view.add_argument("depth")
    p_view.add_argument("--unit-scale", type=float, default=None,
                        help="multiply raw values by this to get metres (e.g. 0.001 for z16)")
    p_view.add_argument("--out", required=True)
    p_view.add_argument("--mask-out", default=None)
    p_view.add_argument("--height", type=int, default=58)
    p_view.add_argument("--width", type=int, default=87)
    p_view.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0)
    p_view.add_argument("--crop", type=int, nargs=4, default=(0, 0, 0, 0),
                        metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"))
    p_view.add_argument("--resize", choices=("area", "bilinear"), default="area")
    p_view.add_argument("--invalid-fill", choices=("far", "near"), default="far")
    p_view.add_argument("--normalize", choices=("symmetric", "unit", "none"), default="symmetric")
    p_view.set_defaults(func=cmd_view)

    p_cmp = sub.add_parser("compare", parents=[common], help="compare sim vs real frames")
    p_cmp.add_argument("sim")
    p_cmp.add_argument("real")
    p_cmp.add_argument("--height", type=int, default=58)
    p_cmp.add_argument("--width", type=int, default=87)
    p_cmp.add_argument("--resize", choices=("area", "bilinear"), default="area")
    p_cmp.add_argument("--invalid-fill", choices=("far", "near"), default="far")
    p_cmp.add_argument("--sim-rotate", type=int, choices=(0, 90, 180, 270), default=0)
    p_cmp.add_argument("--real-rotate", type=int, choices=(0, 90, 180, 270), default=0)
    p_cmp.add_argument("--sim-crop", type=int, nargs=4, default=(0, 0, 0, 0),
                       metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"))
    p_cmp.add_argument("--real-crop", type=int, nargs=4, default=(0, 0, 0, 0),
                       metavar=("TOP", "BOTTOM", "LEFT", "RIGHT"))
    p_cmp.add_argument("--sim-unit-scale", type=float, default=None)
    p_cmp.add_argument("--real-unit-scale", type=float, default=None)
    p_cmp.add_argument("--save-best", default=None)
    p_cmp.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
