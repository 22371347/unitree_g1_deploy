#!/usr/bin/env python3
"""11B: G1 SDK2 shadow runner. Read-only: subscribes LowState, runs A7 ONNX
at 50 Hz, logs actions/targets. It never creates a LowCmd publisher.

Run on the robot control PC (Unitree SDK2 + onnxruntime installed):
  python g1_shadow.py --onnx dst96_res6_a7it40.onnx --meta dst96_res6_a7it40.json \
      --domain-id 0 --interface eth0 --duration 60 --out shadow.npz

Depth is supplied as a preprocessed 1x1x58x87 tensor from 11A (`depth_norm` in
the npz). Without --depth-npz it uses a constant 2 m plane, so this mode only
validates SDK2 state + policy loop, not perception.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class LowState:
    t: float
    q: np.ndarray
    dq: np.ndarray
    quat_wxyz: np.ndarray
    gyro: np.ndarray


class StateBuffer:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state: LowState | None = None
        self.count = 0
        self.error: str | None = None

    def callback(self, msg) -> None:
        try:
            q = np.asarray([msg.motor_state[i].q for i in range(29)], dtype=np.float32)
            dq = np.asarray([msg.motor_state[i].dq for i in range(29)], dtype=np.float32)
            quat = np.asarray(msg.imu_state.quaternion, dtype=np.float64)
            gyro = np.asarray(msg.imu_state.gyroscope, dtype=np.float32)
            if q.shape != (29,) or dq.shape != (29,) or quat.shape != (4,) or gyro.shape != (3,):
                raise ValueError(f"bad lowstate shapes {q.shape} {dq.shape} {quat.shape} {gyro.shape}")
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(dq)) and np.all(np.isfinite(quat)) and np.all(np.isfinite(gyro))):
                raise ValueError("non-finite lowstate")
            quat = quat / max(float(np.linalg.norm(quat)), 1e-9)
            st = LowState(time.monotonic(), q, dq, quat, gyro)
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
            return
        with self.lock:
            self.state = st
            self.count += 1
            self.error = None


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class Policy:
    def __init__(self, onnx: str, meta: dict, gait=None) -> None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx, sess_options=so, providers=["CPUExecutionProvider"])
        self.default = np.asarray(meta["default_joint_pos"], dtype=np.float32)
        self.joint_names = meta["joint_names"]
        self.gait = np.asarray(gait if gait is not None else [0.4, 0.4, 0.583333], dtype=np.float32)
        if self.gait.shape != (3,):
            raise ValueError(f"gait must be 3 values, got {self.gait.shape}")
        self.input_names = [i.name for i in self.sess.get_inputs()]
        if self.input_names != ["obs", "student_depth"]:
            raise ValueError(f"unexpected ONNX inputs {self.input_names}")

    def __call__(self, st: LowState, last_action: np.ndarray, depth: np.ndarray) -> np.ndarray:
        rot = quat_to_rot(st.quat_wxyz)
        grav = -rot[2, :].astype(np.float32)
        obs = np.concatenate([
            grav,
            st.gyro.astype(np.float32),
            (st.q - self.default).astype(np.float32),
            st.dq.astype(np.float32),
            last_action.astype(np.float32),
            self.gait,
        ]).reshape(1, 96)
        out = self.sess.run(None, {"obs": obs, "student_depth": depth})[0][0]
        return np.asarray(out, dtype=np.float32)


def constant_depth(z_m: float = 2.0) -> np.ndarray:
    norm = (z_m - 0.3) / 2.7 - 0.5
    return np.full((1, 1, 58, 87), norm, dtype=np.float32)


def load_depth(path: str | None) -> np.ndarray:
    if not path:
        return constant_depth(2.0)
    d = np.load(path)
    key = "depth_norm" if "depth_norm" in d else list(d.keys())[0]
    tensor = np.asarray(d[key], dtype=np.float32)
    if tensor.shape == (58, 87):
        tensor = tensor[None, None]
    if tensor.shape != (1, 1, 58, 87):
        raise ValueError(f"depth tensor must be 1x1x58x87, got {tensor.shape}")
    if not np.all(np.isfinite(tensor)):
        raise ValueError("depth tensor has NaN/inf")
    return tensor


def run_shadow(onnx: str, meta: dict, depth: np.ndarray, duration: float,
               domain_id: int, interface: str, out: str, gait=None) -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    buf = StateBuffer()
    ChannelFactoryInitialize(domain_id, interface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(buf.callback, 10)

    policy = Policy(onnx, meta, gait)
    last_action = np.zeros(29, dtype=np.float32)
    actions, targets, qs, dqs, quats, gyros, ts = [], [], [], [], [], [], []
    t0 = time.monotonic()
    next_t = t0
    while time.monotonic() - t0 < duration:
        with buf.lock:
            st = buf.state
            err = buf.error
        if err:
            raise RuntimeError(f"lowstate error: {err}")
        if st is None:
            time.sleep(0.002)
            continue
        a = policy(st, last_action, depth)
        if not np.all(np.isfinite(a)):
            raise RuntimeError("policy action NaN/inf")
        last_action = a
        actions.append(a)
        targets.append(policy.default + a)
        qs.append(st.q)
        dqs.append(st.dq)
        quats.append(st.quat_wxyz)
        gyros.append(st.gyro)
        ts.append(time.monotonic() - t0)
        next_t += 0.02
        delay = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.02:
            next_t = time.monotonic()

    sub.Close()
    arr = {k: np.asarray(v, dtype=np.float32) for k, v in {
        "action": actions, "target": targets, "q": qs, "dq": dqs,
        "quat_wxyz": quats, "gyro": gyros, "t": ts,
    }.items()}
    np.savez_compressed(out, **arr)
    rate = len(ts) / max(ts[-1] - ts[0], 1e-9) if len(ts) > 1 else 0.0
    print(json.dumps({
        "frames": len(ts), "rate_hz": round(rate, 2), "lowstate_count": buf.count,
        "duration_s": round(ts[-1], 2) if ts else 0.0,
        "action_abs_max": float(np.abs(arr["action"]).max()) if len(ts) else 0.0,
        "out": out,
    }, ensure_ascii=False))


def selftest(onnx: str, meta: dict, gait=None) -> None:
    policy = Policy(onnx, meta, gait)
    st = LowState(time.monotonic(), policy.default.copy(), np.zeros(29, dtype=np.float32),
                  np.array([1.0, 0, 0, 0]), np.zeros(3, dtype=np.float32))
    depth = constant_depth(2.0)
    last = np.zeros(29, dtype=np.float32)
    acts = []
    for _ in range(5):
        a = policy(st, last, depth)
        assert a.shape == (29,), a.shape
        assert np.all(np.isfinite(a))
        acts.append(a)
        last = a
    print("11B_SELFTEST_OK", json.dumps({
        "action_shape": list(acts[0].shape),
        "action_abs_max": float(np.abs(np.stack(acts)).max()),
        "default_q": float(policy.default[0]),
    }, ensure_ascii=False))


def parse_gait(text: str) -> np.ndarray:
    vals = [float(v) for v in str(text).replace(";", ",").split(",") if v.strip()]
    if len(vals) != 3:
        raise SystemExit(f"--gait needs 3 comma-separated values, got {text!r}")
    return np.asarray(vals, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--depth-npz", default=None)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--domain-id", type=int, default=0)
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--out", default="shadow.npz")
    ap.add_argument("--gait", default="0.4,0.4,0.583333",
                    help="3-D gait/command descriptor: vx,walk_norm,step_norm (default 0.4,0.4,0.583333)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    meta = json.loads(Path(a.meta).read_text())
    gait = parse_gait(a.gait)
    if a.selftest:
        selftest(a.onnx, meta, gait)
        return
    depth = load_depth(a.depth_npz)
    run_shadow(a.onnx, meta, depth, a.duration, a.domain_id, a.interface, a.out, gait)


if __name__ == "__main__":
    main()
