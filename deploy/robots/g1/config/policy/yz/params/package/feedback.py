import numpy as np
from pathlib import Path

with np.load(Path(__file__).resolve().parents[1] / "deploy" / "feedback.npz") as f:
    K = np.clip(f["K"], -10.0, 10.0)
    ref = f["ref"]
    target = f["target"]


def tracking(i, st, des, gain, weight):
    r = ref[i]
    qr = r[:4]
    q = st.quat_wxyz
    err = (
        2 * (qr[0] * q[1:] - q[0] * qr[1:] - np.cross(qr[1:], q[1:])) * np.sign(q @ qr)
    )
    obs = np.concatenate((err, st.q - r[4:33], st.gyro - r[33:36], st.dq - r[36:]))
    correction = np.clip(gain * (K[i] @ obs), -0.2, 0.2)
    return des + weight * (target[i] - des) - correction
