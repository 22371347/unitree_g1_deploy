// Depth camera publisher for the G1 sim2sim rig (PHP / Perceptive Humanoid Parkour).
//
// Publishes RAW metric depth (106x60, float32, row-major, metres, image-plane
// Z depth) to a POSIX shared-memory block.  The crop / clip / bicubic-resize /
// normalise preprocessing is intentionally NOT done here: the deployment-side
// runner (food for depth_backbone.onnx) performs it with torch so that it is
// bit-identical to training.
//
// Acquisition path (matches holosoma's official sim2sim EXACTLY):
//   MJCF <camera name="d435i_depth">  (torso_link, pos/quat/fovy per training rig)
//   -> mjr_render + mjr_readPixels    (offscreen, reverse-Z depth buffer)
//   -> hyperbolic inverse projection  (same maths as mujoco.Renderer)
//   => metric Z depth in metres, with the robot's own near-field geometry
//      (chest rim / arms / thighs) included, because GL backface culling makes
//      it visible from inside the torso shell just like in training.
//
// Camera model (D435i training rig, holosoma: sensor.py -> d435i_front_depth_camera):
//   - mounted on `torso_link`
//   - offset_pos = (0.01, 0.01, 0.44) m
//   - quat (wxyz) = (0.60290764, 0.37585401, -0.362958, -0.60290764)
//     == euler(1, 27, 1) deg (sensor -> base) composed with euler(-90, 0, -90) deg
//   - 106 x 60 px, vertical FOV 58.5953 deg (<=> HFOV 89.5 deg), clip [0.3, 3.0] m
//
// NOTE: the camera element lives in `scene_g1.xml`; the numbers must stay in
// sync with holosoma's `config_values/wbt/g1/sensor.py`.
#pragma once

#include <mujoco/mujoco.h>
#include <string>

namespace depth_camera {

// Which shared-memory block to publish into ("/dev/shm/<name>").
inline constexpr const char* kShmName = "depth_raw_shm";
inline constexpr int    kWidth    = 106;
inline constexpr int    kHeight   = 60;
inline constexpr double kFar      = 3.0;    // non-hit / out-of-range sentinel
inline constexpr double kRenderHz = 10.0;
inline constexpr const char* kCameraName = "d435i_depth";

// ---- Second stream: LLP depth student (C2_8000) -------------------------
//   torso_link, offset_pos=(0.048127, 0.015, 0.437030) m,
//   quat (wxyz) = (0.62433823, 0.33196653, -0.33196653, -0.62433823)
//   == 34 deg down-pitch in MuJoCo camera frame, fovy 70 deg,
//   64x48, max range 5.0 m, 30 Hz (policy runs at 50 Hz).
inline constexpr const char* kLlpShmName    = "llp_depth_shm";
inline constexpr const char* kLlpCameraName = "llp_depth";
inline constexpr int    kLlpWidth    = 64;
inline constexpr int    kLlpHeight   = 48;
inline constexpr double kLlpFar      = 5.0;
inline constexpr double kLlpRenderHz = 30.0;

// ---- Third stream: G1 Vault depth policy (G1_depth_deploy_24801) --------
//   torso_link, pos=(0.0576235, 0.01753, 0.41987) m, 47.6 deg down-pitch,
//   fovy 58 deg, 106x60, max range 3.0 m, 10 Hz.
inline constexpr const char* kG1DepthShmName    = "g1depth_depth_shm";
inline constexpr const char* kG1DepthCameraName = "g1depth_camera";
inline constexpr int    kG1DepthWidth    = 106;
inline constexpr int    kG1DepthHeight   = 60;
inline constexpr double kG1DepthFar      = 3.0;
inline constexpr double kG1DepthRenderHz = 10.0;

// ---- Fourth stream: 治骁越障策略 (depth_ppo_30000 / zx) ----------------
//   torso_link pos=(0.0576235, 0.01753, 0.42987) m，下俯 47.6°，
//   训练用 48x32 方形像素代理相机 f_proxy=24.237 px => fovy 66.8615°，
//   48x32，量程 5.0 m，30 Hz；不隐藏机器人自身几何（训练保留手臂遮挡）。
inline constexpr const char* kZxShmName    = "zx_depth_shm";
inline constexpr const char* kZxCameraName = "zx_depth";
inline constexpr int    kZxWidth    = 48;
inline constexpr int    kZxHeight   = 32;
inline constexpr double kZxFar      = 5.0;
inline constexpr double kZxRenderHz = 30.0;

// ---- Fifth stream: G1 Depth 52000 (InstinctLab transition depth PPO) -----
//   torso_link, offset_pos=(0.048127, 0.015, 0.437030) m, 下俯 34°,
//   fovy 70° (48x32 → fovx ≈ 92.8°, fx=fy=22.8781 px), 48x32,
//   量程 3.0 m (clip(0,3)/3 → [0,1]), 50 Hz (每策略步更新);
//   训练 raycaster min_distance=0.05（更近的命中丢弃 → far），
//   且 ray targets 含机器人自身网格 → 隐藏 torso_link（与 LLP 同口径）。
inline constexpr const char* kDepth52000ShmName    = "depth52000_shm";
inline constexpr const char* kDepth52000CameraName = "depth52000_depth";
inline constexpr int    kDepth52000Width     = 48;
inline constexpr int    kDepth52000Height    = 32;
inline constexpr double kDepth52000Far       = 3.0;
inline constexpr double kDepth52000RenderHz  = 50.0;
inline constexpr double kDepth52000MinDist   = 0.05;

// ---- Sixth stream: yf depth4000 -------------------------------------------------
//   torso_link pos=(0.0576235, 0.01753, 0.42987) m，下俯 47.6°（与 zx camera 同姿态），
//   训练内参 fx=25.2907、fy=28.8648、cx=24、cy=16（48x32，fov 87°×58°，非方形像素），
//   量程 3.0 m（策略侧 clip(0.3,3.0)），30 Hz。
//   因 fx != fy，MuJoCo 的单一 fovy 渲染器无法直接给出该内参，改用逐像素 pinhole
//   raycast（相机位姿 + 精确 fx/fy），深度为光轴 z（米）。
inline constexpr const char* kYfShmName    = "yf_depth_shm";
inline constexpr const char* kYfCameraName = "yf_depth";
inline constexpr int    kYfWidth     = 48;
inline constexpr int    kYfHeight    = 32;
inline constexpr double kYfFar       = 3.0;
inline constexpr double kYfRenderHz  = 30.0;
inline constexpr double kYfFx        = 25.290723006743097;
inline constexpr double kYfFy        = 28.86476408434278;
inline constexpr double kYfCx        = 24.0;
inline constexpr double kYfCy        = 16.0;

// ---- Seventh stream: yz single-box vault (G1_A_RC1) ---------------------------
//   与 PHP/d435i 同一相机（d435i_depth，106x60，fovy 58.5953，下俯 27°），
//   量程 3.0 m，30 Hz（yz 训练/回归：30 Hz 相机 + 最近 3 帧中值 + 增益 1.05）；
//   渲染时隐藏机器人全部 geom（yz 的仿真回归 FixedDepthCamera(exclude_self=True)）。
inline constexpr const char* kYzShmName    = "yz_depth_shm";
inline constexpr const char* kYzCameraName = "d435i_depth";
inline constexpr int    kYzWidth     = 106;
inline constexpr int    kYzHeight    = 60;
inline constexpr double kYzFar       = 3.0;
inline constexpr double kYzRenderHz  = 30.0;

// Create a hidden offscreen GL context (shares GLFW with the viewer, but its own
// window+context).  MUST be called from the main thread BEFORE the physics
// thread starts, so that the physics thread can take ownership of it later.
// Returns true on success; on failure depth publishing is disabled.
// Select which depth streams are rendered.  Spec is "all" or a comma-separated
// subset of php,llp,g1depth,zx,depth52000,yf,yz.  Disabled streams still create
// their shm but are never rendered (avoids saturating software GL when several
// policies are present).
void ConfigureStreams(const std::string& spec);

bool PrepareContext();

// Configure the extra simulated latency (seconds) applied to the zx depth
// stream before a captured frame becomes visible in its shm block.  0.02
// matches the training Play delay used by config_climb_depth_ppo_30000.
void SetZxDepthDelay(double seconds);

// Schedule non-zx depth captures on simulation time (d->time) instead of wall
// clock.  Must be used together with g1_ctrl --sim-time-sync, otherwise the
// policy and camera run on different time bases (train uses sim time for both).
void SetSimTimeMode(bool enabled);

// Resolve the camera element, bind the offscreen context to the calling
// (physics) thread, build the mjrContext / mjvScene and create the shm block.
// Must be called once after the model is loaded, from the thread that will call
// MaybeUpdate().
void Init(mjModel* m);

// Render one depth frame (rate-limited per stream) and publish it to shared
// memory.  Must be called from the physics thread right after a step, while the
// simulator mutex is held (it reads/writes mjModel/mjData).
void MaybeUpdate(mjModel* m, mjData* d);

// Release the GL resources and unlink the shared-memory block.
void Shutdown();

}  // namespace depth_camera
