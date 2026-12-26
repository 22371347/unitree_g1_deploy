# Depth diagnostics

Two small utilities for the G1 depth sim2real workflow. They are deliberately
dependency-light so they can run on the robot's Jetson or a laptop.

| File | Purpose | Deps |
|---|---|---|
| `dump_depth_once.py` | Grab one `sensor_msgs/Image` depth frame (+ optional `CameraInfo`) into `.npy` / `.json` | `rclpy`, `numpy` |
| `depth_gap_check.py` | Offline stats / policy-view / sim-vs-real orientation comparison | `numpy` |

## 1. Grab a frame on the robot

```bash
# On G1 PC2 (or wherever the RealSense topic is visible)
python3 tools/dump_depth_once.py \
    --topic /camera/camera/depth/image_rect_raw \
    --camera-info /camera/camera/depth/camera_info \
    --out real_flat.npy \
    --info-out real_flat_camera_info.json
```

Do this for at least:

- flat floor,
- the actual stairs / platform you care about,
- a reflective or textureless surface (to see the holes).

## 2. Inspect it

```bash
# Distribution, invalid ratio, near/far saturation
python3 tools/depth_gap_check.py stats real_flat.npy --near 0.3 --far 3.0

# The exact 58x87 tensor the policy sees (near=white, far=black)
python3 tools/depth_gap_check.py view real_flat.npy --out real_flat_view.png \
    --height 58 --width 87 --rotate 180 --near 0.3 --far 3.0 --invalid-fill far \
    --mask-out real_flat_mask.png
```

## 3. Compare sim vs real (same scene)

```bash
python3 tools/depth_gap_check.py compare sim_flat.npy real_flat.npy \
    --real-unit-scale 0.001 --near 0.3 --far 3.0 --save-best best.png
```

It prints the MAE for identity and 7 rotated/mirrored variants. If the best is
not `identity`, your real depth stream is probably flipped/rotated relative to
training (a very common cause of "the policy walks into the stair edge").

> Note: only compare frames from the *same* viewpoint/scene. For sim2real, put
> the robot at the same distance/heading as the sim capture, or compare after
> replaying the real frame through the sim renderer.

## 4. Suggested acceptance checks

| Check | Healthy | Investigate |
|---|---|---|
| invalid ratio (flat, indoor) | 2–15 % | > 30 % |
| depth fps | >= 30 Hz, no drops | < 15 Hz or bursty |
| depth age at policy step | < 100 ms | > 200 ms |
| orientation MAE vs identity | lowest | another transform wins |
| near/far saturation | < 10 % | > 30 % |
| calibration reprojection RMS | < 1 px | > 2 px |

These are rules of thumb, not hard limits; log them per run and compare against
your own baseline.
