#include "depth_camera.h"

#include <algorithm>
#include <array>
#include <deque>
#include <sstream>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include "depth_shm.h"

namespace depth_camera {
namespace {

// Geom group hidden by mjv_defaultOption (only 0/1/2 are rendered / seen by depth).
constexpr int kHiddenGroup = 5;

// ---------------------------------------------------------------------------
// Stream table: one entry per published depth source.
// ---------------------------------------------------------------------------
struct StreamCfg {
  const char* shm_name;
  const char* camera_name;
  int         width;
  int         height;
  float       far_sentinel;   // value written for misses / out-of-range
  double      hz;
  // Body whose geoms are hidden while rendering this stream.  The camera sits
  // inside the torso shell; training uses a ray caster with min_distance=0.05
  // which discards such self-hits and sees the world behind.  GL renders the
  // closest surface instead, so hide the mount body's geoms to match.
  const char* hide_body;
  // Use the training depth-proxy raycast (848x480 source intrinsics resampled
  // to 48x32 with the half-pixel/floor/ties-to-even convention) instead of a
  // direct GL render.  This is what the teammate's climb publisher does.
  bool proxy_raycast;
  // Hits closer than this (m) are treated as misses (far sentinel), mirroring
  // the training ray caster's min_distance.  0 = disabled.
  double min_dist;
  // Exact pinhole raycast (per output pixel using fx/fy/cx/cy).  Used when the
  // training intrinsics have non-square pixels, which MuJoCo's single-fovy
  // renderer cannot express (yf depth4000).
  bool   pinhole_raycast;
  double fx, fy, cx, cy;
  // Hide every geom of the robot (pelvis subtree) while rendering (yz's
  // regression camera excludes self; robot geoms would otherwise be visible).
  bool   hide_robot;
};

const StreamCfg kStreams[] = {
    {kShmName,    kCameraName,    kWidth,    kHeight,
     static_cast<float>(kFar),    kRenderHz,  nullptr, false, 0.0,
     false, 0.0, 0.0, 0.0, 0.0, false},
    {kLlpShmName, kLlpCameraName, kLlpWidth, kLlpHeight,
     static_cast<float>(kLlpFar), kLlpRenderHz, "torso_link", false, 0.0,
     false, 0.0, 0.0, 0.0, 0.0, false},
    {kG1DepthShmName, kG1DepthCameraName, kG1DepthWidth, kG1DepthHeight,
     static_cast<float>(kG1DepthFar), kG1DepthRenderHz, nullptr, false, 0.0,
     false, 0.0, 0.0, 0.0, 0.0, false},
    {kZxShmName, kZxCameraName, kZxWidth, kZxHeight,
     static_cast<float>(kZxFar), kZxRenderHz, nullptr, true, 0.0,
     false, 0.0, 0.0, 0.0, 0.0, false},
    {kDepth52000ShmName, kDepth52000CameraName, kDepth52000Width, kDepth52000Height,
     static_cast<float>(kDepth52000Far), kDepth52000RenderHz, "torso_link", false,
     kDepth52000MinDist, false, 0.0, 0.0, 0.0, 0.0, false},
    {kYfShmName, kYfCameraName, kYfWidth, kYfHeight,
     static_cast<float>(kYfFar), kYfRenderHz, nullptr, false, 0.0,
     true, kYfFx, kYfFy, kYfCx, kYfCy, false},
    {kYzShmName, kYzCameraName, kYzWidth, kYzHeight,
     static_cast<float>(kYzFar), kYzRenderHz, nullptr, false, 0.0,
     false, 0.0, 0.0, 0.0, 0.0, true},
};
constexpr int kNumStreams = static_cast<int>(sizeof(kStreams) / sizeof(kStreams[0]));

// Bit i = render stream i.  Default: all (backward compatible).
uint32_t g_enabled_mask = 0xFFFFFFFFu;


struct StreamState {
  depth_shm::Writer shm;
  int               cam_id = -1;
  mjvCamera         cam;
  mjrContext        con;      // own offscreen buffers (fixed per-stream size)
  bool              con_ready = false;
  std::vector<float> raw;     // W*H raw depth buffer (reverse-Z, [0,1])
  std::vector<int>  hidden_geoms;   // geoms temporarily hidden while rendering
  std::vector<int>  hidden_groups;  // their original geom groups
  std::chrono::steady_clock::time_point last;
  double            next_sim = 0.0;
  bool              sim_started = false;
  bool              ready = false;

  // ---- zx training-proxy raycast state (simulation-time driven) ----
  std::deque<std::pair<double, std::vector<float>>> pending;
  bool     proxy_initialized = false;
  double   proxy_origin_sim = 0.0;
  double   proxy_next_capture_sim = 0.0;
  uint64_t proxy_index = 1;
  double   proxy_last_sim_time = 0.0;
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
GLFWwindow* g_win = nullptr;      // hidden offscreen window + its own GL context
bool        g_ctx_ready = false;  // hidden context created (main thread)
bool        g_ready = false;      // mjrContext + scene built, publishing enabled

mjvScene   g_scn;
mjvOption  g_opt;
StreamState g_streams[kNumStreams];

// Extra latency applied to zx depth frames before publishing (training Play
// uses 20 ms; see config_climb_depth_ppo_30000).
double g_zx_delay_s = 0.02;
bool g_sim_time = false;

// Hyperbolic inverse-projection coefficients (mirrors mujoco.Renderer).
float g_coef_c = 0.0f;
float g_coef_d = 0.0f;
float g_far_m = 0.0f;
float g_near_m = 0.0f;

inline bool Due(std::chrono::steady_clock::time_point now,
                std::chrono::steady_clock::time_point& last, double hz) {
  const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(1.0 / hz));
  if (last.time_since_epoch().count() == 0) return true;   // first frame
  return (now - last) >= period;
}

// ---------------------------------------------------------------------------
// zx training depth proxy (mirrors the teammate's climb camera geometry):
//   848x480 source intrinsics -> 48x32 square-pixel proxy, focal 24.236943 px.
//   Each output pixel selects a source pixel with half-pixel centering + floor,
//   maps it into proxy pixel coordinates with float32 arithmetic and nearest
//   (ties-to-even), then casts a ray from the scene camera.  The returned value
//   is optical-axis Z (distance * cosine), exactly like training.
// ---------------------------------------------------------------------------
constexpr int    kZxSourceW = 848;
constexpr int    kZxSourceH = 480;
constexpr float  kZxFx = 446.80277311912806f;
constexpr float  kZxFy = 432.97146126514167f;
constexpr float  kZxCx = 423.5f;
constexpr float  kZxCy = 239.5f;
constexpr double kZxProxyFocal = 24.236942881462134;

struct ProxyRay {
  int x = 0, y = 0;
  std::array<double, 3> direction{};
  double optical_cosine = 1.0;
  bool valid = true;
};

std::array<ProxyRay, kZxWidth * kZxHeight> g_zx_rays{};

inline int NearestEven(float value) {
  const int lower = static_cast<int>(std::floor(value));
  const float fraction = value - lower;
  if (fraction < 0.5f) return lower;
  if (fraction > 0.5f) return lower + 1;
  return lower % 2 == 0 ? lower : lower + 1;
}

void BuildZxProxyRays() {
  const float f = static_cast<float>(kZxProxyFocal);
  for (int y = 0; y < kZxHeight; ++y) {
    for (int x = 0; x < kZxWidth; ++x) {
      const float u = std::floor((x + 0.5f) * kZxSourceW / kZxWidth);
      const float v = std::floor((y + 0.5f) * kZxSourceH / kZxHeight);
      const float px = (u - kZxCx) / kZxFx * f + kZxWidth / 2.0f;
      const float py = (v - kZxCy) / kZxFy * f + kZxHeight / 2.0f;
      const float gx = 2.0f * (px + 0.5f) / kZxWidth - 1.0f;
      const float gy = 2.0f * (py + 0.5f) / kZxHeight - 1.0f;
      ProxyRay& ray = g_zx_rays[y * kZxWidth + x];
      ray.x = NearestEven(((gx + 1.0f) * kZxWidth - 1.0f) / 2.0f);
      ray.y = NearestEven(((gy + 1.0f) * kZxHeight - 1.0f) / 2.0f);
      ray.valid = ray.x >= 0 && ray.x < kZxWidth && ray.y >= 0 && ray.y < kZxHeight;
      const double rx = (ray.x - kZxWidth / 2.0) / kZxProxyFocal;
      const double ry = -(ray.y - kZxHeight / 2.0) / kZxProxyFocal;
      ray.optical_cosine = 1.0 / std::sqrt(rx * rx + ry * ry + 1.0);
      ray.direction = {rx * ray.optical_cosine, ry * ray.optical_cosine, -ray.optical_cosine};
    }
  }
}

// Raycast one fixed camera through the training proxy grid.  Groups 1/2 are the
// visible meshes and the scene (floor/box), matching the teammate's publisher;
// collision-only group 3 is excluded so the depth sees the same surfaces.
std::vector<float> CaptureZxProxy(const mjModel* m, const mjData* d, int cam_id,
                                 int width, int height) {
  std::vector<float> pixels(static_cast<size_t>(width) * height, 0.0f);
  const mjtNum* position = d->cam_xpos + 3 * cam_id;
  const mjtNum* rotation = d->cam_xmat + 9 * cam_id;
  const mjtByte groups[6] = {0, 1, 1, 0, 0, 0};
  for (int i = 0; i < width * height; ++i) {
    const ProxyRay& ray = g_zx_rays[i];
    if (!ray.valid) continue;  // grid_sample zero padding -> invalid
    mjtNum direction[3];
    for (int row = 0; row < 3; ++row) {
      direction[row] = rotation[3 * row] * ray.direction[0] +
                       rotation[3 * row + 1] * ray.direction[1] +
                       rotation[3 * row + 2] * ray.direction[2];
    }
    int geom = -1;
    const mjtNum distance = mj_ray(m, d, position, direction, groups, 1, -1, &geom);
    pixels[i] = distance >= 0.0 ? static_cast<float>(distance * ray.optical_cosine) : 0.0f;
  }
  return pixels;
}

// Exact pinhole raycast for streams whose training intrinsics are known
// (fx/fy/cx/cy).  One ray per output pixel in row-major order (row 0 = top),
// ray direction in the MuJoCo camera frame:
//   x = (u + 0.5 - cx) / fx,  y = -(v + 0.5 - cy) / fy,  z = -1
// Returns optical-axis z in metres (distance * cos = dist / |r|), misses and
// values beyond the stream far sentinel are written as far_sentinel.
std::vector<float> CapturePinhole(const mjModel* m, const mjData* d, int cam_id,
                                  const StreamCfg& cfg) {
  std::vector<float> out(static_cast<size_t>(cfg.width) * cfg.height,
                         cfg.far_sentinel);
  if (cam_id < 0) return out;
  const mjtNum* position = d->cam_xpos + 3 * cam_id;
  const mjtNum* rotation = d->cam_xmat + 9 * cam_id;
  // groups 0/1/2 visible (floor/box in group 0, robot visuals in group 1);
  // collision-only group 3 excluded.
  const mjtByte groups[6] = {1, 1, 1, 0, 0, 0};
  for (int v = 0; v < cfg.height; ++v) {
    for (int u = 0; u < cfg.width; ++u) {
      const double rx = (static_cast<double>(u) + 0.5 - cfg.cx) / cfg.fx;
      const double ry = (static_cast<double>(v) + 0.5 - cfg.cy) / cfg.fy;
      const double rz = -1.0;
      const double norm = std::sqrt(rx * rx + ry * ry + 1.0);
      const double unit[3] = {rx / norm, -ry / norm, rz / norm};
      mjtNum wd[3];
      for (int r = 0; r < 3; ++r) {
        wd[r] = rotation[3 * r] * unit[0] + rotation[3 * r + 1] * unit[1] +
                rotation[3 * r + 2] * unit[2];
      }
      int geom = -1;
      const mjtNum dist = mj_ray(m, d, position, wd, groups, 1, -1, &geom);
      double z = (dist >= 0.0) ? (static_cast<double>(dist) / norm)
                               : cfg.far_sentinel;
      if (!std::isfinite(z) || z <= 0.0 || z > cfg.far_sentinel)
        z = cfg.far_sentinel;
      if (cfg.min_dist > 0.0 && z < cfg.min_dist) z = cfg.far_sentinel;
      out[static_cast<size_t>(v) * cfg.width + u] = static_cast<float>(z);
    }
  }
  return out;
}

// Render one stream through its camera and publish to its shm block.
void PublishOne(mjModel* m, mjData* d, StreamState& s, const StreamCfg& cfg) {
  mjr_setBuffer(mjFB_OFFSCREEN, &s.con);

  // Hide the camera's mount body (e.g. torso_link) so that rays that would hit
  // the robot's own shell see the world behind — same semantics as the training
  // ray caster's min_distance=0.05.
  for (size_t i = 0; i < s.hidden_geoms.size(); ++i) {
    m->geom_group[s.hidden_geoms[i]] = kHiddenGroup;
  }
  mjv_updateScene(m, d, &g_opt, nullptr, &s.cam, mjCAT_ALL, &g_scn);
  for (size_t i = 0; i < s.hidden_geoms.size(); ++i) {
    m->geom_group[s.hidden_geoms[i]] = s.hidden_groups[i];
  }

  // Extra depth precision at long range (as mujoco.Renderer does).
  g_scn.flags[mjRND_SEGMENT] = 1;
  g_scn.flags[mjRND_IDCOLOR] = 1;

  const mjrRect rect{0, 0, cfg.width, cfg.height};
  mjr_render(rect, &g_scn, &s.con);
  mjr_readPixels(nullptr, s.raw.data(), rect, &s.con);

  g_scn.flags[mjRND_SEGMENT] = 0;
  g_scn.flags[mjRND_IDCOLOR] = 0;

  // Reverse-Z -> metric image-plane depth (metres).
  // NOTE: GL framebuffers are bottom-up, so mjr_readPixels gives row 0 = BOTTOM.
  // The shm contract (row 0 = TOP) is satisfied by flipping vertically here.
  float* out = s.shm.data();
  const double far_thresh = 0.99 * static_cast<double>(g_far_m);
  for (int row = 0; row < cfg.height; ++row) {
    const int src_row = cfg.height - 1 - row;
    for (int col = 0; col < cfg.width; ++col) {
      const int src = src_row * cfg.width + col;
      const double ndc = static_cast<double>(s.raw[src]);
      const double z = static_cast<double>(g_coef_d) / (ndc + static_cast<double>(g_coef_c));
      // Misses read the global far plane; treat them as "maximally far" so the
      // policy-side preprocessing clamps them to the stream's far sentinel.
      // Hits closer than cfg.min_dist (training ray caster min_distance) are
      // dropped as misses, matching the training depth semantics.
      out[row * cfg.width + col] =
          (!std::isfinite(z) || z <= 0.0 || z >= far_thresh ||
           (cfg.min_dist > 0.0 && z < cfg.min_dist))
              ? cfg.far_sentinel
              : static_cast<float>(z);
    }
  }
}

// Simulation-time-driven zx publisher: capture at 30 Hz on absolute deadlines
// and release each frame after the configured training Play delay (20 ms), so
// the controller sees the same frame age as the teammate's UDP publisher.
void PublishZxProxy(mjModel* m, mjData* d, StreamState& s, const StreamCfg& cfg) {
  if (s.proxy_initialized && d->time + 1e-9 < s.proxy_last_sim_time) {
    s.proxy_initialized = false;
    s.pending.clear();
  }
  if (!s.proxy_initialized) {
    s.proxy_initialized = true;
    s.proxy_origin_sim = d->time;
    s.proxy_index = 1;
    s.proxy_next_capture_sim = s.proxy_origin_sim + 1.0 / cfg.hz;
    auto pixels = CaptureZxProxy(m, d, s.cam_id, cfg.width, cfg.height);
    // One-time provenance check: how many proxy pixels hit [0.3, 3.0] m?
    {
      int valid = 0;
      double sum = 0.0;
      float zmin = 1e9f;
      for (float z : pixels) {
        if (std::isfinite(z) && z >= 0.3f && z <= 3.0f) {
          ++valid; sum += z; zmin = std::min(zmin, z);
        }
      }
      std::printf("[zx_proxy] first frame at sim t=%.3f: %d/%d pixels in [0.3,3.0] m, min=%.3f mean=%.3f (cam pos %.3f %.3f %.3f)\n",
                  d->time, valid, cfg.width * cfg.height, zmin,
                  valid ? sum / valid : 0.0,
                  d->cam_xpos[3 * s.cam_id], d->cam_xpos[3 * s.cam_id + 1],
                  d->cam_xpos[3 * s.cam_id + 2]);
      std::fflush(stdout);
    }
    std::memcpy(s.shm.data(), pixels.data(), pixels.size() * sizeof(float));
  } else if (d->time + 1e-9 >= s.proxy_next_capture_sim) {
    auto pixels = CaptureZxProxy(m, d, s.cam_id, cfg.width, cfg.height);
    s.pending.emplace_back(d->time + g_zx_delay_s, std::move(pixels));
    ++s.proxy_index;
    s.proxy_next_capture_sim = s.proxy_origin_sim + s.proxy_index / cfg.hz;
    while (s.proxy_next_capture_sim <= d->time + 1e-9) {
      ++s.proxy_index;
      s.proxy_next_capture_sim = s.proxy_origin_sim + s.proxy_index / cfg.hz;
    }
  }
  while (!s.pending.empty() && s.pending.front().first <= d->time + 1e-9) {
    const auto& pixels = s.pending.front().second;
    std::memcpy(s.shm.data(), pixels.data(), pixels.size() * sizeof(float));
    s.pending.pop_front();
  }
  s.proxy_last_sim_time = d->time;
}

}  // namespace

void SetZxDepthDelay(double seconds) { g_zx_delay_s = seconds; }
void SetSimTimeMode(bool enabled) { g_sim_time = enabled; }

void ConfigureStreams(const std::string& spec) {
  if (spec.empty() || spec == "all") {
    g_enabled_mask = 0xFFFFFFFFu;
    return;
  }
  uint32_t mask = 0;
  std::stringstream ss(spec);
  std::string token;
  while (std::getline(ss, token, ',')) {
    const auto first = token.find_first_not_of(" \t");
    if (first == std::string::npos) continue;
    const auto last = token.find_last_not_of(" \t");
    token = token.substr(first, last - first + 1);
    if (token == "all") { mask = 0xFFFFFFFFu; break; }
    else if (token == "php" || token == kShmName) mask |= 1u << 0;
    else if (token == "depth52000" || token == kDepth52000ShmName) mask |= 1u << 4;
    else if (token == "llp" || token == kLlpShmName) mask |= 1u << 1;
    else if (token == "g1depth" || token == kG1DepthShmName) mask |= 1u << 2;
    else if (token == "zx" || token == kZxShmName) mask |= 1u << 3;
    else if (token == "yf" || token == kYfShmName) mask |= 1u << 5;
    else if (token == "yz" || token == kYzShmName) mask |= 1u << 6;
    else if (token == "none") { /* nothing */ }
    else std::printf("[depth_camera] WARNING: unknown depth stream '%s'\n", token.c_str());
  }
  if (mask == 0) {
    std::printf("[depth_camera] WARNING: no valid depth stream in '%s'; enabling all\n", spec.c_str());
    mask = 0xFFFFFFFFu;
  }
  g_enabled_mask = mask;
}



// ---------------------------------------------------------------------------
// PrepareContext: main-thread GL setup (hidden window + context)
// ---------------------------------------------------------------------------
bool PrepareContext() {
  if (g_ctx_ready) return true;

  // GLFW is already initialised by the viewer's PlatformUIAdapter. Keep the
  // viewer's context current on the caller's thread; we only create ours here.
  GLFWwindow* prev = glfwGetCurrentContext();

  glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  // Keep the default double-buffered framebuffer.  GLFW_DOUBLEBUFFER=FALSE
  // makes GLXFBConfig selection fail for this hidden context under NVIDIA
  // PRIME offload on hybrid-graphics desktops, which silently disables all
  // depth rendering.  This context renders offscreen only and never swaps.
  glfwWindowHint(GLFW_DEPTH_BITS, 24);
  g_win = glfwCreateWindow(kWidth, kHeight, "php_depth_offscreen", nullptr, nullptr);
  glfwDefaultWindowHints();

  if (!g_win) {
    std::printf("[depth_camera] WARNING: failed to create offscreen GL context; depth disabled\n");
    g_ctx_ready = false;
    return false;
  }
  g_ctx_ready = true;
  // Leave the caller's (viewer) context current until Init() runs on the
  // physics thread.
  glfwMakeContextCurrent(prev);
  std::printf("[depth_camera] offscreen GL context created (%dx%d)\n", kWidth, kHeight);
  std::fflush(stdout);
  return true;
}

// ---------------------------------------------------------------------------
// Init: bind the offscreen context to the physics thread and build the renderer
// ---------------------------------------------------------------------------
void Init(mjModel* m) {
  BuildZxProxyRays();
  // The shared-memory blocks are created unconditionally so the policy side can
  // attach (and see a constant far plane) even if rendering is unavailable.
  for (int i = 0; i < kNumStreams; ++i) {
    auto& s = g_streams[i];
    const auto& cfg = kStreams[i];
    s.raw.assign(static_cast<size_t>(cfg.width) * cfg.height, 0.0f);
    s.shm.Create(cfg.shm_name, s.raw.size() * sizeof(float));
    // Start from "all far" so a consumer attaching before the first render (or
    // when rendering is unavailable) sees no obstacle instead of 0 m.
    if (s.shm.ok()) {
      std::fill(s.shm.data(), s.shm.data() + s.raw.size(), cfg.far_sentinel);
    }
    s.last = std::chrono::steady_clock::time_point{};
    s.next_sim = 0.0;
    s.sim_started = false;
    s.ready = false;
    if (!(g_enabled_mask & (1u << i))) {
      std::printf("[depth_camera] stream '%s' disabled by depth_stream selection\n", cfg.shm_name);
      continue;
    }
    s.cam_id = mj_name2id(m, mjOBJ_CAMERA, cfg.camera_name);
    if (s.cam_id < 0) {
      std::printf("[depth_camera] WARNING: camera '%s' not found in the model; stream '%s' disabled\n",
                  cfg.camera_name, cfg.shm_name);
    }

    // Record which geoms belong to the mount body (hidden per stream).
    s.hidden_geoms.clear();
    s.hidden_groups.clear();
    if (cfg.hide_body) {
      const int bid = mj_name2id(m, mjOBJ_BODY, cfg.hide_body);
      if (bid < 0) {
        std::printf("[depth_camera] WARNING: hide_body '%s' not found for stream '%s'\n",
                    cfg.hide_body, cfg.shm_name);
      } else {
        const int lo = m->body_geomadr[bid];
        const int n = m->body_geomnum[bid];
        for (int g = lo; g < lo + n; ++g) {
          s.hidden_geoms.push_back(g);
          s.hidden_groups.push_back(m->geom_group[g]);
        }
      }
    }
    if (cfg.hide_robot) {
      const int pelvis = mj_name2id(m, mjOBJ_BODY, "pelvis");
      if (pelvis < 0) {
        std::printf("[depth_camera] WARNING: body 'pelvis' not found for hide_robot stream '%s'\n",
                    cfg.shm_name);
      } else {
        for (int g = 0; g < m->ngeom; ++g) {
          bool is_robot = false;
          for (int b = m->geom_bodyid[g]; b > 0; b = m->body_parentid[b]) {
            if (b == pelvis) { is_robot = true; break; }
          }
          if (is_robot) {
            s.hidden_geoms.push_back(g);
            s.hidden_groups.push_back(m->geom_group[g]);
          }
        }
        std::printf("[depth_camera] stream '%s': hiding %zu robot geoms (hide_robot)\n",
                    cfg.shm_name, s.hidden_geoms.size());
      }
    }
  }

  if (!g_ctx_ready || !g_win) {
    std::printf("[depth_camera] WARNING: no offscreen GL context (call PrepareContext first); "
                "depth disabled\n");
    return;
  }

  // Take ownership of the offscreen context on this (physics) thread.
  glfwMakeContextCurrent(g_win);

  // One mjrContext per stream: each keeps its own fixed-size offscreen
  // buffers, so alternating 106x60 (PHP) and 64x48 (LLP) does not trigger an
  // offscreen reallocation on every frame.
  for (int i = 0; i < kNumStreams; ++i) {
    if (!(g_enabled_mask & (1u << i))) continue;
    auto& s = g_streams[i];
    const auto& cfg = kStreams[i];
    mjr_makeContext(m, &s.con, mjFONTSCALE_150);
    s.con.readDepthMap = mjDEPTH_ZEROFAR;   // reversed-Z, same as mujoco.Renderer
    s.con_ready = true;
    mjr_resizeOffscreen(cfg.width, cfg.height, &s.con);
    mjr_setBuffer(mjFB_OFFSCREEN, &s.con);
  }

  mjv_defaultOption(&g_opt);
  g_opt.geomgroup[4] = 0;                 // group 4 = FOV visualisation only

  mjv_makeScene(m, &g_scn, 2000);

  // Clip planes: MuJoCo uses a GLOBAL frustum (vis.map * stat.extent), shared
  // with the viewer. Non-hits land on the far plane; we remap those later.
  const double extent = static_cast<double>(m->stat.extent);
  const double near_m = static_cast<double>(m->vis.map.znear) * extent;
  const double far_m  = static_cast<double>(m->vis.map.zfar) * extent;
  const float zfar  = static_cast<float>(far_m);
  const float znear = static_cast<float>(near_m);
  g_near_m = near_m;
  g_far_m  = far_m;
  // Perspective (reverse-Z) inverse projection — identical maths/logic to
  // mujoco/rendering/classic/renderer.py.
  g_coef_c = -(zfar + znear) / (zfar - znear);
  g_coef_d = -(static_cast<float>(2) * zfar * znear) / (zfar - znear);
  g_coef_c = static_cast<float>(-0.5) * g_coef_c - static_cast<float>(0.5);
  g_coef_d = static_cast<float>(-0.5) * g_coef_d;

  g_ready = true;

  for (int i = 0; i < kNumStreams; ++i) {
    if (!(g_enabled_mask & (1u << i))) continue;
    auto& s = g_streams[i];
    const auto& cfg = kStreams[i];
    if (s.cam_id < 0) continue;
    mjv_defaultCamera(&s.cam);
    s.cam.type = mjCAMERA_FIXED;
    s.cam.fixedcamid = s.cam_id;
    s.ready = true;
    std::printf("[depth_camera] stream '%s' camera '%s' (id=%d) ready | clip [%.4f, %.2f] m | "
                "render %dx%d @ %.0f Hz\n",
                cfg.shm_name, cfg.camera_name, s.cam_id, g_near_m, g_far_m,
                cfg.width, cfg.height, cfg.hz);
  }
  std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// MaybeUpdate: render + publish (physics thread, simulator mutex held)
// ---------------------------------------------------------------------------
void MaybeUpdate(mjModel* m, mjData* d) {
  if (!g_ready) return;
  const auto now = std::chrono::steady_clock::now();
  for (int i = 0; i < kNumStreams; ++i) {
    auto& s = g_streams[i];
    const auto& cfg = kStreams[i];
    if (!s.ready) continue;
    if (cfg.proxy_raycast) { PublishZxProxy(m, d, s, cfg); continue; }
    if (g_sim_time) {
        if (!s.sim_started) {
            s.sim_started = true;
            s.next_sim = d->time;
        }
        if (d->time + 1e-9 < s.next_sim) continue;
        s.next_sim += 1.0 / cfg.hz;
        while (s.next_sim <= d->time + 1e-9) s.next_sim += 1.0 / cfg.hz;
    } else {
        if (!Due(now, s.last, cfg.hz)) continue;
        s.last = now;
    }
    if (cfg.pinhole_raycast) {
      std::vector<float> pixels = CapturePinhole(m, d, s.cam_id, cfg);
      std::memcpy(s.shm.data(), pixels.data(), pixels.size() * sizeof(float));
    } else {
      PublishOne(m, d, s, cfg);
    }
  }
}

// ---------------------------------------------------------------------------
// Shutdown
// ---------------------------------------------------------------------------
void Shutdown() {
  if (g_ready) {
    mjv_freeScene(&g_scn);
    g_ready = false;
  }
  for (int i = 0; i < kNumStreams; ++i) {
    if (g_streams[i].con_ready) {
      mjr_freeContext(&g_streams[i].con);
      g_streams[i].con_ready = false;
    }
  }
  if (g_win) {
    glfwMakeContextCurrent(nullptr);
    glfwDestroyWindow(g_win);
    g_win = nullptr;
    g_ctx_ready = false;
  }
  for (int i = 0; i < kNumStreams; ++i) {
    g_streams[i].shm.Close();
    g_streams[i].shm.Unlink();
    g_streams[i].ready = false;
  }
  std::printf("[depth_camera] shutdown\n");
  std::fflush(stdout);
}

}  // namespace depth_camera
