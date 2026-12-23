"""Offline mock only. Hardware publisher explicitly disabled."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from g1_shadow import (
    LowState,
    Policy,
    StateBuffer,
    constant_depth,
    load_depth,
    parse_gait,
)


# Conservative G1 29-DoF envelope, SDK/URDF order used by dst96_res6_a7it40.json.
LOW = np.array(
    [
        -2.5,
        -2.0,
        -2.5,
        0.0,
        -0.9,
        -0.5,
        -2.5,
        -2.0,
        -2.5,
        0.0,
        -0.9,
        -0.5,
        -2.5,
        -0.5,
        -0.5,
        -2.5,
        -1.5,
        -2.0,
        0.0,
        -1.5,
        -1.5,
        -1.5,
        -2.5,
        -1.5,
        -2.0,
        0.0,
        -1.5,
        -1.5,
        -1.5,
    ],
    dtype=np.float32,
)
HIGH = np.array(
    [
        2.5,
        2.0,
        2.5,
        2.8,
        0.6,
        0.5,
        2.5,
        2.0,
        2.5,
        2.8,
        0.6,
        0.5,
        2.5,
        0.5,
        0.5,
        2.5,
        1.5,
        2.0,
        2.5,
        1.5,
        1.5,
        1.5,
        2.5,
        1.5,
        2.0,
        2.5,
        1.5,
        1.5,
        1.5,
    ],
    dtype=np.float32,
)
KP = np.array(
    [
        40.17923863450712,
        99.09842777666111,
        40.17923863450712,
        99.09842777666111,
        28.50124619574858,
        28.50124619574858,
        40.17923863450712,
        99.09842777666111,
        40.17923863450712,
        99.09842777666111,
        28.50124619574858,
        28.50124619574858,
        40.17923863450712,
        28.50124619574858,
        28.50124619574858,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        16.77832748089279,
        16.77832748089279,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        14.25062309787429,
        16.77832748089279,
        16.77832748089279,
    ],
    dtype=np.float32,
)
KD = np.array(
    [
        2.557889775413375,
        6.308801853496639,
        2.557889775413375,
        6.308801853496639,
        1.814445686584846,
        1.814445686584846,
        2.557889775413375,
        6.308801853496639,
        2.557889775413375,
        6.308801853496639,
        1.814445686584846,
        1.814445686584846,
        2.557889775413375,
        1.814445686584846,
        1.814445686584846,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        1.06814150219,
        1.06814150219,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        0.907222843292423,
        1.06814150219,
        1.06814150219,
    ],
    dtype=np.float32,
)
EFFORT_LIMIT = np.array(
    [
        88,
        139,
        88,
        139,
        50,
        50,
        88,
        139,
        88,
        139,
        50,
        50,
        88,
        50,
        50,
        25,
        25,
        25,
        25,
        25,
        5,
        5,
        25,
        25,
        25,
        25,
        25,
        5,
        5,
    ],
    dtype=np.float32,
)


def clamp_target(target: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(target.astype(np.float32), LOW), HIGH).astype(
        np.float32
    )


def rate_limit(
    prev: np.ndarray, target: np.ndarray, max_rate: float, dt: float
) -> np.ndarray:
    step = max_rate * dt
    return prev + np.clip(target - prev, -step, step)


def yaw_deg_from_quat(quat_wxyz: np.ndarray) -> float:
    """Yaw from Unitree's w,x,y,z quaternion, in degrees."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def make_damping_cmd(cmd, n: int = 29) -> None:
    for i in range(n):
        cmd.motor_cmd[i].mode = 1
        cmd.motor_cmd[i].q = 0.0
        cmd.motor_cmd[i].dq = 0.0
        cmd.motor_cmd[i].tau = 0.0
        cmd.motor_cmd[i].kp = 0.0
        cmd.motor_cmd[i].kd = 8.0


def make_pd_cmd(cmd, q: np.ndarray) -> None:
    for i in range(29):
        cmd.motor_cmd[i].mode = 1
        cmd.motor_cmd[i].q = float(q[i])
        cmd.motor_cmd[i].dq = 0.0
        cmd.motor_cmd[i].tau = 0.0
        cmd.motor_cmd[i].kp = float(KP[i])
        cmd.motor_cmd[i].kd = float(KD[i])


def selftest() -> None:
    t = np.full(29, 99.0, dtype=np.float32)
    c = clamp_target(t)
    assert np.all(c <= HIGH) and np.all(c >= LOW), "clamp failed"
    p = np.zeros(29, dtype=np.float32)
    r = rate_limit(p, np.ones(29, dtype=np.float32) * 10, 0.5, 0.005)
    assert np.allclose(r, 0.0025), r[:3]
    assert abs(yaw_deg_from_quat(np.array([1.0, 0.0, 0.0, 0.0]))) < 1e-9
    q90 = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)])
    assert abs(yaw_deg_from_quat(q90) - 90.0) < 1e-6, yaw_deg_from_quat(q90)
    print(
        "11C_SELFTEST_OK",
        json.dumps(
            {
                "low0": float(LOW[0]),
                "high0": float(HIGH[0]),
                "rate_step": 0.0025,
                "yaw90": round(yaw_deg_from_quat(q90), 6),
            }
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--mode", choices=["auto"], default="auto")
    ap.add_argument("--climb-onnx", default=None)
    ap.add_argument("--climb-meta", default=None)
    ap.add_argument("--climb-steps", type=int, default=100)
    ap.add_argument("--switch-dist", type=float, default=0.85)
    ap.add_argument("--switch-confirm", type=int, default=3)
    ap.add_argument("--gate-tol", type=float, default=0.08)
    ap.add_argument("--climb-max-target-rate", type=float, default=100.0)
    ap.add_argument("--depth-npz", default=None)
    ap.add_argument("--depth-source", choices=["npz", "d435"], default="npz")
    ap.add_argument("--depth-gain", type=float, default=1.05)
    ap.add_argument("--depth-median", type=int, default=3)
    ap.add_argument("--depth-max-age-ms", type=float, default=100.0)
    ap.add_argument(
        "--walk-gait",
        default="0.4,0.4,0.583333",
        help="walker 3-D gait descriptor: vx,walk_norm,step_norm; only vx is effective on dst96",
    )
    ap.add_argument(
        "--heading-target",
        type=float,
        choices=(-15.0, -10.0, 0.0, 10.0, 15.0),
        default=None,
        help="flat-floor mock only",
    )
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--ramp", type=float, default=3.0)
    ap.add_argument("--domain-id", type=int, default=0)
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--state-timeout-ms", type=float, default=50.0)
    ap.add_argument("--max-target-rate", type=float, default=20.0)
    ap.add_argument("--enable-write", action="store_true")
    ap.add_argument("--out", default="11c_lowcmd.npz")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.enable_write:
        raise SystemExit(
            "11C refuses to write without --enable-write; use 11B shadow first"
        )

    import unitree_sdk2py

    if not getattr(unitree_sdk2py, "A_LINE_OFFLINE_MOCK", False):
        raise SystemExit("Physical LowCmd disabled in this build")
    if a.mode != "auto":
        raise SystemExit("This test only supports auto mode")
    if (a.switch_confirm, a.gate_tol, a.climb_max_target_rate, a.max_target_rate) != (
        3,
        0.08,
        100.0,
        20.0,
    ):
        raise SystemExit("Only the fixed control profile is supported")
    from auto_core import AutoCore

    core = None
    meta = json.loads(Path(a.meta).read_text())
    buf = StateBuffer()
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize,
        ChannelPublisher,
        ChannelSubscriber,
    )
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

    ChannelFactoryInitialize(a.domain_id, a.interface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(buf.callback, 10)
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    cmd = LowCmd_()
    cmd.mode_pr = 0
    cmd.mode_machine = 0
    try:
        from unitree_sdk2py.utils.crc import CRC

        crc = CRC()
    except Exception:
        raise RuntimeError("Mock CRC missing")

    if a.mode == "auto" and a.depth_source != "d435":
        raise SystemExit("auto mode requires --depth-source d435")
    if a.mode in ("auto", "climb") and not (a.climb_onnx and a.climb_meta):
        raise SystemExit("auto/climb mode requires --climb-onnx and --climb-meta")
    walker_policy = (
        None if a.mode == "hold" else Policy(a.onnx, meta, parse_gait(a.walk_gait))
    )
    climb_meta = json.loads(Path(a.climb_meta).read_text()) if a.climb_meta else None
    climb_policy = (
        Policy(a.climb_onnx, climb_meta)
        if (a.mode in ("auto", "climb") and climb_meta)
        else None
    )
    current = "walk" if a.mode == "auto" else a.mode
    policy = walker_policy
    from real_depth_replay import D435Live

    depth_source = D435Live(
        gain=a.depth_gain, median=a.depth_median, max_age_s=a.depth_max_age_ms / 1000.0
    )
    print(
        json.dumps(
            {
                "mode": "mock",
                "state_timeout_ms": a.state_timeout_ms,
                "heading": a.heading_target,
            }
        )
    )
    t0 = time.monotonic()
    next_ctrl = t0
    next_pol = t0
    last_state_t = None
    sent = []
    feedforward = []
    while time.monotonic() - t0 < a.duration:
        now = time.monotonic()
        with buf.lock:
            st = buf.state
            err = buf.error
        if err:
            raise RuntimeError(f"lowstate error: {err}")
        if st is None:
            time.sleep(0.002)
            continue
        if last_state_t is None:
            last_state_t = st.t
            target = st.q.copy()
        age_ms = (now - st.t) * 1000.0
        if age_ms > a.state_timeout_ms:
            make_damping_cmd(cmd)
            if crc is not None:
                cmd.crc = crc.crc(cmd)
            pub.Write(cmd)
            print(json.dumps({"damping": True, "state_age_ms": round(age_ms, 2)}))
            time.sleep(2.0)
            break

        # 50 Hz policy; 200 Hz PD.
        if policy is not None and now >= next_pol:
            dist = None
            if depth_source is not None:
                depth, dist, depth_age = depth_source.read_state()
                if depth is None:
                    make_damping_cmd(cmd)
                    if crc is not None:
                        cmd.crc = crc.crc(cmd)
                    pub.Write(cmd)
                    time.sleep(0.02)
                    continue
                if depth_age * 1000.0 > a.depth_max_age_ms:
                    make_damping_cmd(cmd)
                    if crc is not None:
                        cmd.crc = crc.crc(cmd)
                    pub.Write(cmd)
                    print(
                        json.dumps(
                            {
                                "damping": True,
                                "depth_age_ms": round(depth_age * 1000.0, 2),
                            }
                        )
                    )
                    time.sleep(2.0)
                    break
            if core is None:
                core = AutoCore(
                    walker_policy,
                    climb_policy,
                    __import__("11C_lowcmd_controller"),
                    st.q,
                    a.switch_dist,
                    a.climb_steps,
                )
                core.request = a.heading_target
            core.update(st, depth, dist)
            new_mode = "climb" if core.active else "walk"
            if current != new_mode:
                print(json.dumps({"switch": new_mode, "step": len(sent)}), flush=True)
                current = new_mode
            next_pol += 0.02
        if now >= next_ctrl and core is not None:
            target, ff = core.command(st)
            make_pd_cmd(cmd, target)
            for idx, torque in enumerate(ff):
                cmd.motor_cmd[idx].tau = float(torque)
            if crc is not None:
                cmd.crc = crc.crc(cmd)
            pub.Write(cmd)
            sent.append(target.copy())
            feedforward.append(ff.copy())
            next_ctrl += 0.005
            if next_ctrl < now - 0.1:
                next_ctrl = now

    for _ in range(3):
        make_damping_cmd(cmd)
        if crc is not None:
            cmd.crc = crc.crc(cmd)
        pub.Write(cmd)
        time.sleep(0.002)
    if depth_source is not None:
        depth_source.stop()
    sub.Close()
    pub.Close()
    arr = np.asarray(sent, dtype=np.float32)
    np.savez_compressed(a.out, target=arr, feedforward=np.array(feedforward))
    print(
        json.dumps(
            {
                "frames": int(arr.shape[0]),
                "target_abs_max": float(np.abs(arr).max()) if arr.size else 0.0,
                "out": a.out,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
