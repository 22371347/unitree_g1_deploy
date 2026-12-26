#!/usr/bin/env python3
"""Grab one depth frame (and optional CameraInfo) from ROS 2 into .npy/.json.

Run this on the machine that can see the camera topic (G1 PC2, or the control
PC if the topic is bridged).  It intentionally depends only on rclpy + numpy.

Examples
--------
python3 tools/dump_depth_once.py \
    --topic /camera/camera/depth/image_rect_raw \
    --out real_depth.npy \
    --camera-info /camera/camera/depth/camera_info \
    --info-out real_camera_info.json

python3 tools/dump_depth_once.py --topic /depth --out stairs.npy --timeout 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


DTYPES = {
    "16UC1": np.dtype("<u2"),
    "32FC1": np.dtype("<f4"),
    "mono16": np.dtype("<u2"),
}


def image_to_array(msg) -> np.ndarray:
    if msg.encoding not in DTYPES:
        raise ValueError(f"unsupported encoding {msg.encoding!r}; expected one of {sorted(DTYPES)}")
    dtype = DTYPES[msg.encoding]
    itemsize = dtype.itemsize
    if msg.step < msg.width * itemsize:
        raise ValueError(f"step {msg.step} < width*itemsize {msg.width * itemsize}")
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    rows = buf.reshape(msg.height, msg.step)[:, : msg.width * itemsize]
    arr = rows.reshape(msg.height, msg.width, itemsize).view(dtype)
    if msg.is_bigendian:
        arr = arr.byteswap()
    return np.ascontiguousarray(arr[..., 0] if arr.shape[-1] == 1 else arr)


def camera_info_to_dict(msg) -> dict:
    return {
        "width": int(msg.width),
        "height": int(msg.height),
        "distortion_model": msg.distortion_model,
        "k": [float(x) for x in msg.k],
        "d": [float(x) for x in msg.d],
        "r": [float(x) for x in msg.r],
        "p": [float(x) for x in msg.p],
        "frame_id": msg.header.frame_id,
        "stamp": {"sec": int(msg.header.stamp.sec), "nanosec": int(msg.header.stamp.nanosec)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", required=True, help="sensor_msgs/Image depth topic")
    parser.add_argument("--out", required=True, help="output .npy path")
    parser.add_argument("--camera-info", default=None, help="optional sensor_msgs/CameraInfo topic")
    parser.add_argument("--info-out", default=None, help="output .json path for CameraInfo")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds to wait for a frame")
    args = parser.parse_args(argv)

    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
    except ImportError as exc:  # pragma: no cover - only on machines without ROS
        print(f"rclpy is required: {exc}", file=sys.stderr)
        return 2

    rclpy.init()
    node = Node("dump_depth_once")

    state = {"image": None, "info": None}

    def on_image(msg) -> None:
        try:
            arr = image_to_array(msg)
        except Exception as exc:  # noqa: BLE001 - surface the real reason to the user
            node.get_logger().error(f"failed to parse image: {exc}")
            return
        if state["image"] is None:
            state["image"] = arr
            node.get_logger().info(
                f"got {msg.encoding} {arr.shape} frame_id={msg.header.frame_id!r} "
                f"stamp={msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}"
            )

    def on_info(msg) -> None:
        if state["info"] is None:
            state["info"] = camera_info_to_dict(msg)

    node.create_subscription(Image, args.topic, on_image, qos_profile_sensor_data)
    if args.camera_info:
        node.create_subscription(CameraInfo, args.camera_info, on_info, qos_profile_sensor_data)

    import time

    deadline = time.monotonic() + args.timeout
    while rclpy.ok() and state["image"] is None and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)

    if state["image"] is None:
        node.get_logger().error(f"no frame on {args.topic} within {args.timeout:.1f}s")
        node.destroy_node()
        rclpy.shutdown()
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, state["image"])
    print(f"wrote {args.out} shape={state['image'].shape} dtype={state['image'].dtype}")

    if args.info_out:
        if state["info"] is None:
            print("[warn] no CameraInfo received", file=sys.stderr)
        else:
            Path(args.info_out).write_text(json.dumps(state["info"], indent=2), encoding="utf-8")
            print(f"wrote {args.info_out}")

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
