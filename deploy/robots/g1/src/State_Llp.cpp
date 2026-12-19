#include "State_Llp.h"

#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/terminations.h"
#include "isaaclab/algorithms/algorithms.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
// ---- 深度契约（deploy_spec.depth）----
constexpr int   DEPTH_W = 64;
constexpr int   DEPTH_H = 48;
constexpr float DEPTH_FAR = 5.0f;                 // 量程上限（米），超量程/无命中填此值
constexpr size_t DEPTH_FRAME_DIM = static_cast<size_t>(DEPTH_W) * DEPTH_H;

// ---- 观测契约 ----
constexpr int OBS_DIM = 12672;   // 12288 + 6 项 × 3/29 维 × 4 帧

// ---- 运行期状态 ----
std::string       g_shm_name = "llp_depth_shm";
float*            g_depth_shm = nullptr;
size_t            g_depth_bytes = 0;
std::vector<float> g_raw_frame(DEPTH_FRAME_DIM, DEPTH_FAR);
std::vector<float> g_norm_frame(DEPTH_FRAME_DIM, 1.0f);
bool              g_disable_depth = false;
bool              g_depth_noise = false;
std::mt19937      g_rng{std::random_device{}()};
std::atomic<double> g_policy_hz{0.0};

// ---- 指令模式 / 延迟（对照训练代码）----
bool  g_cmd_world_x = false;
bool  g_cmd_constant_body = false;
bool  g_cmd_post_vault = false;
float g_cmd_box_far_x = NAN;
float g_cmd_post_vault_margin = 0.1f;
float g_cmd_post_vault_ramp_s = 1.0f;
float g_cmd_post_vault_vx_min = 0.0f;
bool  g_cmd_post_vault_gate_on_pass = true;
float g_cmd_post_vault_reset_x = NAN;
std::string g_cmd_post_vault_mode = "loco";
float g_cmd_vx = 1.0f;
float g_cmd_yaw_k = 0.8f;
float g_cmd_yaw_clamp = 0.5f;
float g_cmd_yaw_d_gate = 1.5f;
float g_cmd_yaw_band = 0.3f;
float g_cmd_box_near_x = NAN;
float g_cmd_pass_x = NAN;
int   g_depth_delay_frames = 0;
std::deque<std::vector<float>> g_depth_ring;      // 延迟用（按相机帧入环）
std::vector<float> g_depth_prev;                  // 上一帧内容（变化检测）
std::shared_ptr<unitree::robot::go2::subscription::SportModeState> g_odom;

// ---- D50 post-vault command state (observation is called at 50 Hz) ----
bool  g_post_vault_passed = false;
int   g_post_vault_pass_count = 0;
long  g_post_vault_last_episode = -1;
bool  g_post_vault_have_loco = false;
float g_post_vault_loco_vx = 0.0f;
float g_post_vault_loco_vy = 0.0f;
float g_post_vault_loco_wz = 0.0f;
std::mt19937 g_post_vault_rng{20261217u};

void SampleD50PostVaultLoco(float& vx, float& vy, float& wz)
{
    // D50 FT loco command distribution (UNIFIED_LOCO_* / [FT] log):
    // low=0.15 side=0.30 lin=0.20 back=0.20 fwd_prob=0.60
    // straight_wz=±0.4 back_wz=±0.3 vy=±0.5 wz=±0.6; straight vx 0.5~1.2,
    // other lin vx [-0.5,1.0], back vx [-1.0,-0.5]; post-vault clamp vx>=vx_min.
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    const float u = U(g_post_vault_rng);
    vx = 0.0f; vy = 0.0f; wz = 0.0f;
    if (u < 0.15f) {
        if (U(g_post_vault_rng) >= 0.6f) {
            const float mag = U(g_post_vault_rng) * 0.1f;
            const float th = U(g_post_vault_rng) * 2.0f * static_cast<float>(M_PI);
            vx = mag * std::cos(th);
            vy = mag * std::sin(th);
        }
    } else if (u < 0.45f) {
        vx = 0.0f;
        vy = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.5f;
        wz = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.6f;
    } else if (u < 0.65f) {
        vy = 0.0f;
        if (U(g_post_vault_rng) < 0.6f) {
            vx = 0.5f + U(g_post_vault_rng) * 0.7f;      // 0.5..1.2
            wz = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.4f;
        } else {
            vx = -0.5f + U(g_post_vault_rng) * 1.5f;     // -0.5..1.0
            wz = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.6f;
        }
    } else if (u < 0.85f) {
        vy = 0.0f;
        vx = -1.0f + U(g_post_vault_rng) * 0.5f;         // -1.0..-0.5
        wz = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.3f;
    } else {
        vx = -0.5f + U(g_post_vault_rng) * 1.5f;
        vy = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.5f;
        wz = (U(g_post_vault_rng) * 2.0f - 1.0f) * 0.6f;
    }
    vx = std::max(vx, g_cmd_post_vault_vx_min);
}

// 仿真里程计（unitree_mujoco 发布 rt/sportmodestate）；实机不可用时返回 false
bool ReadOdomX(float& x)
{
    if (!g_odom || g_odom->isTimeout()) return false;
    std::lock_guard<std::mutex> lock(g_odom->mutex_);
    x = static_cast<float>(g_odom->msg_.position()[0]);
    return std::isfinite(x);
}

// x + height for the D50 post-vault gate (vault_box_passed needs h > 0.55 m).
bool ReadOdomXZ(float& x, float& z)
{
    if (!g_odom || g_odom->isTimeout()) return false;
    std::lock_guard<std::mutex> lock(g_odom->mutex_);
    x = static_cast<float>(g_odom->msg_.position()[0]);
    z = static_cast<float>(g_odom->msg_.position()[2]);
    return std::isfinite(x) && std::isfinite(z);
}

// Optional simulation-time clock published by the MuJoCo simulator.  Read-only,
// one float (seconds).  When present the policy loop can run at exactly 50 Hz of
// simulation time instead of being coupled to wall-clock jitter / DDS ticks.
float* g_simtime_shm = nullptr;
constexpr size_t SIMTIME_BYTES = sizeof(float);
uint32_t* g_policy_ready_shm = nullptr;
constexpr size_t POLICY_READY_BYTES = sizeof(uint32_t);

void AttachPolicyReady()
{
    if (g_policy_ready_shm) return;
    int fd = shm_open("llp_policy_ready_shm", O_RDWR, 0);
    if (fd < 0) return;
    void* p = mmap(nullptr, POLICY_READY_BYTES, PROT_READ | PROT_WRITE,
                   MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return;
    g_policy_ready_shm = static_cast<uint32_t*>(p);
}

void DetachPolicyReady()
{
    if (g_policy_ready_shm)
    {
        munmap(g_policy_ready_shm, POLICY_READY_BYTES);
        g_policy_ready_shm = nullptr;
    }
}

void AttachSimTime()
{
    if (g_simtime_shm) return;
    int fd = shm_open("llp_simtime_shm", O_RDONLY, 0);
    if (fd < 0) return;
    void* p = mmap(nullptr, SIMTIME_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return;
    g_simtime_shm = static_cast<float*>(p);
}

void DetachSimTime()
{
    if (g_simtime_shm)
    {
        munmap(g_simtime_shm, SIMTIME_BYTES);
        g_simtime_shm = nullptr;
    }
}

} // anonymous namespace

// ============================================================================
// 深度共享内存
// ============================================================================
bool State_Llp::AttachDepth(const std::string& name)
{
    DetachDepth();
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        spdlog::warn("[State_Llp] depth shm '{}' not found; feeding max-range depth.", name);
        return false;
    }
    g_depth_bytes = DEPTH_FRAME_DIM * sizeof(float);
    // 校验 shm 大小：尺寸不符（例如误挂 PHP/depth_raw_shm 的 106x60）时拒绝 attach，
    // 避免静默截取前 12288 字节当 64x48 深度图（策略会收到错乱图像）。
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        spdlog::warn("[State_Llp] fstat depth shm '{}' failed; feeding max-range depth.", name);
        ::close(fd);
        return false;
    }
    if (static_cast<size_t>(st.st_size) != g_depth_bytes) {
        spdlog::warn("[State_Llp] depth shm '{}' size {} != {} bytes ({}x{} float32); "
                     "contract mismatch, feeding max-range depth.",
                     name, static_cast<long long>(st.st_size), g_depth_bytes,
                     DEPTH_W, DEPTH_H);
        ::close(fd);
        return false;
    }
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        spdlog::warn("[State_Llp] mmap depth shm failed; feeding max-range depth.");
        return false;
    }
    g_depth_shm = static_cast<float*>(p);
    // 延迟缓冲随状态进入清空（首帧填满）
    g_depth_ring.clear();
    g_depth_prev.assign(DEPTH_FRAME_DIM, -1.0f);
    spdlog::info("[State_Llp] attached depth shm '{}' ({}x{} float32).", name, DEPTH_W, DEPTH_H);
    return true;
}

void State_Llp::DetachDepth()
{
    if (g_depth_shm) {
        munmap(g_depth_shm, g_depth_bytes);
        g_depth_shm = nullptr;
    }
}

void State_Llp::ReadRawDepth(std::vector<float>& out_raw)
{
    if (g_depth_shm) {
        std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_frame.begin(), g_raw_frame.end(), DEPTH_FAR);
    }
    out_raw = g_raw_frame;
}

void State_Llp::ConfigureDepth(const std::string& shm_name,
                               bool disable_depth,
                               bool enable_noise)
{
    g_shm_name = shm_name;
    g_disable_depth = disable_depth;
    g_depth_noise = enable_noise;
}

void State_Llp::Configure(const RuntimeCfg& cfg)
{
    g_cmd_world_x = cfg.world_x;
    g_cmd_constant_body = cfg.constant_body;
    g_cmd_post_vault = cfg.post_vault;
    g_cmd_box_far_x = cfg.box_far_x;
    g_cmd_post_vault_margin = cfg.post_vault_margin;
    g_cmd_post_vault_ramp_s = cfg.post_vault_ramp_s;
    g_cmd_post_vault_vx_min = cfg.post_vault_vx_min;
    g_cmd_post_vault_gate_on_pass = cfg.post_vault_gate_on_pass;
    g_cmd_post_vault_reset_x = cfg.post_vault_reset_x;
    g_cmd_post_vault_mode = cfg.post_vault_mode;
    g_cmd_vx = cfg.world_x_vx;
    g_cmd_yaw_k = cfg.yaw_k;
    g_cmd_yaw_clamp = cfg.yaw_clamp;
    g_cmd_yaw_d_gate = cfg.yaw_d_gate;
    g_cmd_yaw_band = cfg.yaw_band;
    g_cmd_box_near_x = cfg.box_near_x;
    g_cmd_pass_x = cfg.pass_x;
    g_depth_delay_frames = std::max(0, cfg.depth_delay_frames);
}

// ============================================================================
// 观测项: velocity_command (3)
//   stick   : 摇杆 -> 机体系（按 deploy.yaml commands 限幅）
//   world_x : 训练等价指令（unified_velocity_command / _play_position_command）：
//       world +X vx -> 机体系 (vx cos yaw, -vx sin yaw)
//       航向纠偏 wz = clamp(-K*yaw, ±clamp)，距障碍近边 > d_gate 时全增益、
//       在 [gate, gate+band] 线性归零（训练 A_YAW_K=0.8 / clamp=0.5 / gate=1.5 / band=0.3）
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(llp_velocity_command)
{
    // Diagnostic fixed command (default off keeps stick / world_x unchanged).
    if (sim2real::diag.fixed_cmd)
    {
        if (env->episode_length < sim2real::diag.command_start_steps)
            return std::vector<float>{0.0f, 0.0f, 0.0f};
        return std::vector<float>{sim2real::diag.cmd_vx,
                                  sim2real::diag.cmd_vy,
                                  sim2real::diag.cmd_wz};
    }

    auto& d = env->robot->data;

    // D50 unified command:
    //   1) vault: constant + body + A_YAW (no world_x rotation);
    //   2) post-vault: after vault_box_passed and x > far_x+margin, ramp 1 s
    //      to the random loco command (UNIFIED_POST_VAULT_LOCO=1 default).
    if (g_cmd_constant_body) {
        const Eigen::Quaternionf& q = d.root_quat_w;
        const float yaw = std::atan2(2.0f * (q.w() * q.z() + q.x() * q.y()),
                                     1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z()));
        const float vx_base = g_cmd_vx;
        float wz_base = 0.0f;
        float robot_x = 0.0f;
        float height = 0.0f;
        const bool have_odom = ReadOdomXZ(robot_x, height);
        const float up_z = 1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z());
        const float tilt = std::acos(std::clamp(up_z, -1.0f, 1.0f));
        if (vx_base > 0.0f && g_cmd_yaw_k > 0.0f) {
            wz_base = std::clamp(-g_cmd_yaw_k * yaw, -g_cmd_yaw_clamp, g_cmd_yaw_clamp);
            float ramp = 1.0f;
            if (have_odom && std::isfinite(g_cmd_box_near_x)) {
                const float dist = g_cmd_box_near_x - robot_x;
                ramp = std::clamp((dist - g_cmd_yaw_d_gate)
                                  / std::max(g_cmd_yaw_band, 1e-6f), 0.0f, 1.0f);
            }
            wz_base *= ramp;
        }
        if (!g_cmd_post_vault || !std::isfinite(g_cmd_box_far_x) || !have_odom) {
            return std::vector<float>{vx_base, 0.0f, wz_base};
        }

        // ---- vault_box_passed latch (training: x>far_x, upright<0.6, h>0.55, 15 steps) ----
        const long ep = env->episode_length.load();
        if (ep != g_post_vault_last_episode) {
            g_post_vault_last_episode = ep;
            g_post_vault_passed = false;
            g_post_vault_pass_count = 0;
            g_post_vault_have_loco = false;
        }
        if (std::isfinite(g_cmd_post_vault_reset_x) && robot_x < g_cmd_post_vault_reset_x) {
            g_post_vault_passed = false;
            g_post_vault_pass_count = 0;
            g_post_vault_have_loco = false;
        }
        if (robot_x > g_cmd_box_far_x && tilt < 0.60f && height > 0.55f) {
            if (++g_post_vault_pass_count >= 15) g_post_vault_passed = true;
        } else {
            g_post_vault_pass_count = 0;
        }

        const float start_x = g_cmd_box_far_x + g_cmd_post_vault_margin;
        float ramp = std::clamp((robot_x - start_x) / std::max(g_cmd_post_vault_ramp_s, 1e-3f),
                                0.0f, 1.0f);
        if (g_cmd_post_vault_gate_on_pass && !g_post_vault_passed) ramp = 0.0f;
        if (ramp <= 0.0f) {
            return std::vector<float>{vx_base, 0.0f, wz_base};
        }
        if (g_cmd_post_vault_mode == "hold_fwd") {
            // Optional D50 mode: fixed forward until far+1.5 then zero.
            const float stop_x = g_cmd_box_far_x + 1.5f;
            g_post_vault_loco_vx = (robot_x < stop_x) ? 1.0f : 0.0f;
            g_post_vault_loco_vy = 0.0f;
            g_post_vault_loco_wz = 0.0f;
        } else if (!g_post_vault_have_loco) {
            SampleD50PostVaultLoco(g_post_vault_loco_vx, g_post_vault_loco_vy,
                                   g_post_vault_loco_wz);
            g_post_vault_have_loco = true;
        }
        return std::vector<float>{
            (1.0f - ramp) * vx_base + ramp * g_post_vault_loco_vx,
            ramp * g_post_vault_loco_vy,
            (1.0f - ramp) * wz_base + ramp * g_post_vault_loco_wz};
    }

    if (!g_cmd_world_x) {
        float ly = 0.0f, lx = 0.0f, rx = 0.0f;
        if (d.joystick) {
            ly = d.joystick->ly();
            lx = d.joystick->lx();
            rx = d.joystick->rx();
        }
        const auto r = env->cfg["commands"]["base_velocity"]["ranges"];
        return std::vector<float>{
            std::clamp(ly, r["lin_vel_x"][0].as<float>(), r["lin_vel_x"][1].as<float>()),
            std::clamp(-lx, r["lin_vel_y"][0].as<float>(), r["lin_vel_y"][1].as<float>()),
            std::clamp(-rx, r["ang_vel_z"][0].as<float>(), r["ang_vel_z"][1].as<float>())};
    }

    const Eigen::Quaternionf& q = d.root_quat_w;   // (w,x,y,z)
    const float yaw = std::atan2(2.0f * (q.w() * q.z() + q.x() * q.y()),
                                 1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z()));
    float vx = g_cmd_vx;
    float robot_x = 0.0f;
    const bool have_odom = ReadOdomX(robot_x);
    if (have_odom && std::isfinite(g_cmd_pass_x) && robot_x > g_cmd_pass_x) {
        vx = 0.0f;   // 越过障碍后指令归零（训练 _play_position_command）
    }
    float wz = 0.0f;
    if (vx > 0.0f && g_cmd_yaw_k > 0.0f) {
        wz = std::clamp(-g_cmd_yaw_k * yaw, -g_cmd_yaw_clamp, g_cmd_yaw_clamp);
        float ramp = 1.0f;
        if (have_odom && std::isfinite(g_cmd_box_near_x)) {
            const float dist = g_cmd_box_near_x - robot_x;
            ramp = std::clamp((dist - g_cmd_yaw_d_gate)
                              / std::max(g_cmd_yaw_band, 1e-6f), 0.0f, 1.0f);
        }
        wz *= ramp;
    }
    return std::vector<float>{vx * std::cos(yaw), -vx * std::sin(yaw), wz};
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// 观测项: 单帧深度 (48x64, 行优先, top-down), 米 -> clip(0,5)/5
// 4 帧历史由 ObservationManager(history_length=4) 负责
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(llp_depth_image)
{
    (void)params;

    if (g_disable_depth) {
        // A/B 测试：喂"全是量程上限"的深度（归一化后全 1.0）
        return std::vector<float>(DEPTH_FRAME_DIM, 1.0f);
    }

    // Diagnostic: hold each depth frame for a 30 fps stream while the policy runs
    // at 50 Hz.  Disabled by default (depth_hold_hz == 0 -> refresh every step).
    static long last_depth_bucket = -1;
    static long last_depth_step = -1;
    if (sim2real::diag.has_depth_hold())
    {
        const long ep = static_cast<long>(env->episode_length.load());
        if (ep == 0 || ep < last_depth_step) last_depth_bucket = -1;
        const double policy_hz = 1.0 / env->step_dt;
        const long bucket = static_cast<long>(
            std::floor(static_cast<double>(ep) *
                       sim2real::diag.depth_hold_hz / policy_hz));
        last_depth_step = ep;
        if (bucket == last_depth_bucket)
        {
            return g_norm_frame;
        }
        last_depth_bucket = bucket;
    }

    // 拷贝原始米制深度（无 shm 时填量程上限）
    if (g_depth_shm) {
        std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_frame.begin(), g_raw_frame.end(), DEPTH_FAR);
    }

    // Diagnostic dump of the raw metric depth frame (before clamp/normalize).
    if (!sim2real::diag.dump_obs_prefix.empty())
    {
        const long step = static_cast<long>(env->episode_length.load());
        if (step >= 1 && step <= sim2real::diag.dump_steps)
        {
            const std::string path =
                sim2real::diag.dump_obs_prefix + "_depth_raw_seq.bin";
            std::ofstream f(path, std::ios::binary |
                                      (step == 1 ? std::ios::trunc : std::ios::app));
            const int32_t st = static_cast<int32_t>(step);
            f.write(reinterpret_cast<const char*>(&st), sizeof(st));
            f.write(reinterpret_cast<const char*>(g_raw_frame.data()),
                    static_cast<std::streamsize>(g_raw_frame.size() * sizeof(float)));
        }
    }

    // 可选：按相机帧的固定延迟（训练 C2: latency choices {2,3} @30Hz 相机帧）
    // 只有当 shm 内容变化（= 新相机帧）时才入环，保证延迟单位是相机帧。
    const std::vector<float>* src = &g_raw_frame;
    if (g_depth_delay_frames > 0) {
        if (g_depth_ring.empty() || g_depth_prev != g_raw_frame) {
            g_depth_ring.push_back(g_raw_frame);
            while (static_cast<int>(g_depth_ring.size()) > g_depth_delay_frames + 1) {
                g_depth_ring.pop_front();
            }
            g_depth_prev = g_raw_frame;
        }
        if (!g_depth_ring.empty()) src = &g_depth_ring.front();
    }

    float scale = 1.0f;
    std::normal_distribution<float> unit_normal(0.0f, 1.0f);
    if (g_depth_noise) {
        // 训练口径：先按距离加高斯噪声 sigma(d)=0.0025+0.01*d，再整帧尺度抖动 ±2.5%
        std::uniform_real_distribution<float> u_scale(0.975f, 1.025f);
        scale = u_scale(g_rng);
    }

    for (size_t i = 0; i < DEPTH_FRAME_DIM; ++i) {
        float d = (*src)[i];
        // 训练口径：<5cm 命中被 raycaster 丢弃并看背景（far）；0/负值视为无效 -> far
        // （clamp(0,5) 不会把 0 变成 5，若不处理 0 会被策略当成贴脸障碍）
        if (!std::isfinite(d) || d <= 0.0f) d = DEPTH_FAR;
        if (g_depth_noise) {
            const float sigma = 0.0025f + 0.01f * std::max(d, 0.0f);
            d += sigma * unit_normal(g_rng);
            d *= scale;
        }
        d = std::clamp(d, 0.0f, DEPTH_FAR);
        g_norm_frame[i] = d / DEPTH_FAR;
    }

    // Diagnostic dump of the exact normalized single frame fed to the policy.
    if (!sim2real::diag.dump_obs_prefix.empty())
    {
        const long step = static_cast<long>(env->episode_length.load());
        if (step >= 1 && step <= sim2real::diag.dump_steps)
        {
            const std::string path =
                sim2real::diag.dump_obs_prefix + "_depth_norm_seq.bin";
            std::ofstream f(path, std::ios::binary |
                                      (step == 1 ? std::ios::trunc : std::ios::app));
            const int32_t st = static_cast<int32_t>(step);
            f.write(reinterpret_cast<const char*>(&st), sizeof(st));
            f.write(reinterpret_cast<const char*>(g_norm_frame.data()),
                    static_cast<std::streamsize>(g_norm_frame.size() * sizeof(float)));
        }
    }
    return g_norm_frame;
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// State_Llp 实现
// ============================================================================
State_Llp::State_Llp(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
        FSMState::lowstate);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"), articulation);

    // 策略（obs[1,12672] -> action[1,29]）
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    // 深度配置（config 可选；缺省 = 读 llp_depth_shm、不加噪声）
    const std::string shm_name =
        cfg["depth_shm"] ? cfg["depth_shm"].as<std::string>() : "llp_depth_shm";
    const bool disable_depth =
        cfg["disable_depth"] ? cfg["disable_depth"].as<bool>() : false;
    const bool depth_noise =
        cfg["depth_noise"] ? cfg["depth_noise"].as<bool>() : false;
    ConfigureDepth(shm_name, disable_depth, depth_noise);
    if (disable_depth) {
        spdlog::warn("[State_Llp] disable_depth=true -> feeding max-range depth (A/B test)");
    }

    // 指令模式 / 深度延迟（对照训练代码；缺省 = 摇杆、无延迟）
    bool use_world_x = false;
    {
        RuntimeCfg rc;
        const std::string mode = cfg["command_mode"]
            ? cfg["command_mode"].as<std::string>() : "stick";
        rc.world_x = (mode == "world_x");
        rc.constant_body = (mode == "constant_body");
        if (cfg["post_vault"]) rc.post_vault = cfg["post_vault"].as<bool>();
        if (cfg["box_far_x"] && !cfg["box_far_x"].IsNull()) rc.box_far_x = cfg["box_far_x"].as<float>();
        if (cfg["post_vault_margin"]) rc.post_vault_margin = cfg["post_vault_margin"].as<float>();
        if (cfg["post_vault_ramp"]) rc.post_vault_ramp_s = cfg["post_vault_ramp"].as<float>();
        if (cfg["post_vault_vx_min"]) rc.post_vault_vx_min = cfg["post_vault_vx_min"].as<float>();
        if (cfg["post_vault_gate_on_pass"]) rc.post_vault_gate_on_pass = cfg["post_vault_gate_on_pass"].as<bool>();
        if (cfg["post_vault_reset_x"] && !cfg["post_vault_reset_x"].IsNull()) rc.post_vault_reset_x = cfg["post_vault_reset_x"].as<float>();
        if (cfg["post_vault_mode"]) rc.post_vault_mode = cfg["post_vault_mode"].as<std::string>();
        if (cfg["world_x_vx"]) rc.world_x_vx = cfg["world_x_vx"].as<float>();
        if (cfg["yaw_k"]) rc.yaw_k = cfg["yaw_k"].as<float>();
        if (cfg["yaw_wz_clamp"]) rc.yaw_clamp = cfg["yaw_wz_clamp"].as<float>();
        if (cfg["yaw_d_gate"]) rc.yaw_d_gate = cfg["yaw_d_gate"].as<float>();
        if (cfg["yaw_band"]) rc.yaw_band = cfg["yaw_band"].as<float>();
        if (cfg["box_near_x"] && !cfg["box_near_x"].IsNull())
            rc.box_near_x = cfg["box_near_x"].as<float>();
        if (cfg["pass_x"] && !cfg["pass_x"].IsNull())
            rc.pass_x = cfg["pass_x"].as<float>();
        if (cfg["depth_delay_frames"])
            rc.depth_delay_frames = cfg["depth_delay_frames"].as<int>();
        Configure(rc);
        use_world_x = rc.world_x || rc.constant_body;
        spdlog::info("[State_Llp] command_mode={} vx={} yaw_k={} box_near_x={} pass_x={} delay_frames={}",
                     rc.constant_body ? "constant_body" : (rc.world_x ? "world_x" : "stick"),
                     rc.world_x_vx, rc.yaw_k,
                     std::isfinite(rc.box_near_x) ? rc.box_near_x : -999.f,
                     std::isfinite(rc.pass_x) ? rc.pass_x : -999.f,
                     rc.depth_delay_frames);
        spdlog::info("[State_Llp] post_vault={} box_far_x={} margin={} ramp_s={} vx_min={} gate={} mode={}",
                     rc.post_vault ? 1 : 0,
                     std::isfinite(rc.box_far_x) ? rc.box_far_x : -999.f,
                     rc.post_vault_margin, rc.post_vault_ramp_s, rc.post_vault_vx_min,
                     rc.post_vault_gate_on_pass ? 1 : 0, rc.post_vault_mode);
    }

    // 仿真里程计（world_x 门控用；真机不可用时自动退化为“始终纠偏”）
    if (use_world_x) {
        g_odom = std::make_shared<unitree::robot::go2::subscription::SportModeState>();
    }

    // 安全检测：倾角超限 -> Passive
    const float limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 1.0f;
    registered_checks.emplace_back(
        std::make_pair(
            [this, limit]() -> bool {
                const bool bad = isaaclab::mdp::bad_orientation(env.get(), limit);
                if (bad)
                {
                    spdlog::info("[State_Llp] bad_orientation limit={:.3f} gravity=({:.3f},{:.3f},{:.3f})",
                                 limit,
                                 env->robot->data.projected_gravity_b[0],
                                 env->robot->data.projected_gravity_b[1],
                                 env->robot->data.projected_gravity_b[2]);
                }
                return bad;
            },
            FSMStringMap.right.at("Passive")));
}

void State_Llp::enter()
{
    AttachDepth(g_shm_name);
    AttachPolicyReady();
    if (sim2real::diag.sim_time_sync)
    {
        AttachSimTime();
        if (g_simtime_shm)
            spdlog::info("[State_Llp] using shared-memory sim clock for timing");
        else
            spdlog::warn("[State_Llp] sim clock shm unavailable; falling back to LowState tick");
    }

    // set gain（joint_ids_map: policy 顺序 -> 硬件顺序）
    for (int i = 0; i < static_cast<int>(env->robot->data.joint_stiffness.size()); ++i) {
        int hw_idx = static_cast<int>(env->robot->data.joint_ids_map[i]);
        lowcmd->msg_.motor_cmd()[hw_idx].kp() =
            env->robot->data.joint_stiffness[i] * sim2real::diag.kp_scale;
        lowcmd->msg_.motor_cmd()[hw_idx].kd() =
            env->robot->data.joint_damping[i] * sim2real::diag.kd_scale;
        lowcmd->msg_.motor_cmd()[hw_idx].dq() = 0;
        lowcmd->msg_.motor_cmd()[hw_idx].tau() = 0;
    }

    env->robot->update();
    {
        const auto& q = FSMState::lowstate->msg_.imu_state().quaternion();
        spdlog::info("[State_Llp] raw imu quat=({:.4f},{:.4f},{:.4f},{:.4f}) projected_g=({:.3f},{:.3f},{:.3f})",
                     q[0], q[1], q[2], q[3],
                     env->robot->data.projected_gravity_b[0],
                     env->robot->data.projected_gravity_b[1],
                     env->robot->data.projected_gravity_b[2]);
    }
    env->reset();
    // Reset leaves the processed action at *zero*, not at q_default.  The FSM
    // thread starts writing processed_actions immediately, so without this the
    // motors would briefly be commanded to q=0 with full stiffness before the
    // first policy step.  Seed the action with zero *raw* action so
    // processed_actions = q_default, matching training/Python reset.
    {
        std::vector<float> zero_action(env->robot->data.joint_ids_map.size(), 0.0f);
        env->action_manager->process_action(zero_action);
    }

    // 启动前自检：观测维度必须是 12672，错一位（顺序/历史布局）会静默出错
    {
        auto obs = env->observation_manager->compute();
        if (obs.count("obs")) {
            const size_t dim = obs["obs"].size();
            if (dim == static_cast<size_t>(OBS_DIM)) {
                spdlog::info("[State_Llp] obs dim OK: {}", dim);
            } else {
                spdlog::error("[State_Llp] obs dim {} != {}, check deploy.yaml term order/history!",
                              dim, OBS_DIM);
            }
        }
    }

    spdlog::info("[State_Llp] entered (depth shm '{}'). Gamepad/keyboard: move = velocity command.",
                 g_shm_name);

    policy_thread_running = true;
    policy_thread = std::thread([this] {
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        auto next = clock::now() + dt;

        auto last_t0 = clock::now();
        double hz_acc = 0.0;
        int hz_n = 0;
        const uint32_t step_ms = static_cast<uint32_t>(
            std::lround(env->step_dt * 1000.0));
        auto read_sim_tick = [&]() -> uint32_t {
            if (g_simtime_shm)
            {
                return static_cast<uint32_t>(
                    std::llround(static_cast<double>(*g_simtime_shm) * 1000.0));
            }
            std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
            return FSMState::lowstate->msg_.tick();
        };
        auto read_lowstate_tick = [&]() -> uint32_t {
            std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
            return FSMState::lowstate->msg_.tick();
        };
        uint32_t next_tick = 0;
        if (sim2real::diag.sim_time_sync)
        {
            // First policy step is at the current state (like the training/Python
            // reset step); subsequent steps are 20 ms of simulation time apart.
            next_tick = read_sim_tick();
        }
        int diag_policy_step = 0;
        while (policy_thread_running) {
            // Diagnostic: gate each policy step on the simulator's LowState tick
            // so the policy runs at exactly 50 Hz of *simulation* time.
            if (sim2real::diag.sim_time_sync)
            {
                uint32_t now_tick = 0;
                while (policy_thread_running)
                {
                    now_tick = read_sim_tick();
                    // Diagnostic: the DDS LowState is published asynchronously by
                    // the 1 kHz bridge, so at the sim-clock boundary the most
                    // recent LowState can still be one physics step old.  Waiting
                    // for its tick keeps the observation aligned with the sim time
                    // (training/Python read the exact current state).
                    if (now_tick >= next_tick &&
                        (!sim2real::diag.wait_fresh_lowstate ||
                         read_lowstate_tick() >= next_tick))
                        break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                // If the simulator jumped by more than one control period, drop
                // missed ticks instead of bursting several steps at once.
                if (now_tick >= next_tick + step_ms) next_tick = now_tick;
            }
            if (!sim2real::diag.dump_obs_prefix.empty() && diag_policy_step < 50)
            {
                uint32_t logged_tick = read_sim_tick();
                spdlog::info("[policy] step={} tick={} ({:.3f}s)",
                             diag_policy_step + 1, logged_tick, logged_tick * 1e-3);
            }
            ++diag_policy_step;
            auto t0 = clock::now();
            try {
                env->step();
            } catch (const std::exception& e) {
                spdlog::error("[State_Llp] policy step error: {}", e.what());
                policy_thread_running = false;
                break;
            }
            if (!sim2real::diag.dump_obs_prefix.empty() && diag_policy_step <= 50)
            {
                const double env_ms =
                    std::chrono::duration<double, std::milli>(clock::now() - t0).count();
                spdlog::info("[policy] step={} env.step={:.2f}ms inf={:.2f}ms",
                             diag_policy_step, env_ms,
                             env->last_inference_s.load() * 1e3);
            }
            double inst = std::chrono::duration<double>(t0 - last_t0).count();
            last_t0 = t0;
            if (inst > 1e-6) {
                hz_acc += 1.0 / inst;
                if (++hz_n >= 50) { g_policy_hz.store(hz_acc / hz_n); hz_acc = 0.0; hz_n = 0; }
            }
            if (sim2real::diag.sim_time_sync)
            {
                next_tick += step_ms;
            }
            else
            {
                // 固定节拍：落后就丢弃错过的节拍，不补跑
                auto now = clock::now();
                if (next < now) next = now;
                std::this_thread::sleep_until(next);
                next += dt;
            }
        }
    });
}

void State_Llp::run()
{
    auto action = env->action_manager->processed_actions();
    const auto& map = env->robot->data.joint_ids_map;
    const auto& bias = sim2real::diag.q_bias;
    for (size_t i = 0; i < map.size(); ++i) {
        float q_target = action[i];
        // Encoder-zero diagnostic: a constant b shifts both the measurement and
        // the physical equilibrium, so compensate it on the command side too.
        if (!bias.empty() && i < bias.size()) q_target -= bias[i];
        lowcmd->msg_.motor_cmd()[map[i]].q() = q_target;
    }

    // Handshake: the first action has now been written to LowCmd.  The
    // simulator may release physics only after this point.
    if (g_policy_ready_shm && env->episode_length.load() > 0 &&
        *g_policy_ready_shm == 0)
    {
        *g_policy_ready_shm = 1;
    }

    static int dbg_cnt = 0;
    if ((++dbg_cnt % 100) == 0) {
        const auto& av = env->robot->data.root_ang_vel_b;
        float amax = 0.0f;
        for (float a : action) amax = std::max(amax, std::fabs(a));
        float ly = 0.0f, lx = 0.0f, rx = 0.0f;
        if (env->robot->data.joystick) {
            ly = env->robot->data.joystick->ly();
            lx = env->robot->data.joystick->lx();
            rx = env->robot->data.joystick->rx();
        }
        // 深度自检：策略实际看到的原始米制深度（含方向参考：下近上远）
        float dmin = 1e9f, dsum = 0.0f;
        int far_n = 0;
        const size_t h = DEPTH_H, w = DEPTH_W;
        float top_sum = 0.0f, bot_sum = 0.0f;
        for (size_t i = 0; i < DEPTH_FRAME_DIM; ++i) {
            float v = g_raw_frame[i];
            if (!std::isfinite(v)) v = DEPTH_FAR;
            dmin = std::min(dmin, v);
            dsum += v;
            if (v >= DEPTH_FAR - 1e-3f) ++far_n;
        }
        for (size_t c = 0; c < w; ++c) {
            top_sum += g_raw_frame[c];
            bot_sum += g_raw_frame[(h - 1) * w + c];
        }
        spdlog::info("[State_Llp] hz={:.1f} step={} sim_t={:.3f} depth={} stick=({:.2f},{:.2f},{:.2f}) "
                     "fixed={} cmd=({:.2f},{:.2f},{:.2f}) | |a|max={:.2f} angvel={:.2f} | "
                     "depth min={:.2f} mean={:.2f} far={:.0f}% top={:.2f} bot={:.2f}",
                     g_policy_hz.load(), env->episode_length.load(),
                     (g_simtime_shm ? static_cast<double>(*g_simtime_shm)
                                    : lowstate->msg_.tick() * 1e-3),
                     (g_depth_shm ? 1 : 0), ly, lx, rx,
                     sim2real::diag.fixed_cmd ? 1 : 0,
                     sim2real::diag.fixed_cmd ? sim2real::diag.cmd_vx : ly,
                     sim2real::diag.fixed_cmd ? sim2real::diag.cmd_vy : lx,
                     sim2real::diag.fixed_cmd ? sim2real::diag.cmd_wz : rx,
                     amax, std::sqrt(av[0] * av[0] + av[1] * av[1] + av[2] * av[2]),
                     dmin, dsum / static_cast<float>(DEPTH_FRAME_DIM),
                     100.0f * static_cast<float>(far_n) / static_cast<float>(DEPTH_FRAME_DIM),
                     top_sum / static_cast<float>(w), bot_sum / static_cast<float>(w));
    }
}

void State_Llp::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    DetachDepth();
    DetachSimTime();
    DetachPolicyReady();
}
