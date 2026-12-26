#include "State_Yf.h"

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
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
// ---- 深度契约（yf deploy.yaml depth_camera）----
constexpr int   DEPTH_W = 48;
constexpr int   DEPTH_H = 32;
constexpr float DEPTH_NEAR = 0.3f;
constexpr float DEPTH_FAR  = 3.0f;
constexpr size_t DEPTH_FRAME_DIM = static_cast<size_t>(DEPTH_W) * DEPTH_H;  // 1536

// ---- 观测契约 ----
// 1536 depth + 3 cmd + 3 gravity + 3 gyro + 29 q_pos_rel + 29 q_vel + 29 last_action
constexpr int OBS_DIM = 1632;

enum NormMode { NORM_PM05 = 0, NORM_01 = 1, NORM_DIV3 = 2 };

std::string        g_shm_name = "yf_depth_shm";
float*             g_depth_shm = nullptr;
size_t             g_depth_bytes = 0;
std::vector<float> g_raw_frame(DEPTH_FRAME_DIM, DEPTH_FAR);
std::vector<float> g_norm_frame(DEPTH_FRAME_DIM, 0.5f);
bool               g_disable_depth = false;
NormMode           g_norm_mode = NORM_PM05;
int                g_depth_delay_frames = 0;
std::deque<std::vector<float>> g_depth_ring;
std::vector<float> g_depth_prev;
std::atomic<double> g_policy_hz{0.0};

// 可选固定速度指令（deploy.yaml 注释里的 fixed_velocity_commands 等价开关）
bool  g_fixed_cmd = false;
float g_fixed_vx = 0.0f, g_fixed_vy = 0.0f, g_fixed_wz = 0.0f;

// Optional simulation-time clock published by the MuJoCo simulator (same shm
// names as State_Llp).
float* g_simtime_shm = nullptr;
constexpr size_t SIMTIME_BYTES = sizeof(float);
uint32_t* g_policy_ready_shm = nullptr;
constexpr size_t POLICY_READY_BYTES = sizeof(uint32_t);

inline float NormalizeDepth(float d)
{
    if (!std::isfinite(d) || d <= 0.0f) d = DEPTH_FAR;
    d = std::clamp(d, DEPTH_NEAR, DEPTH_FAR);
    switch (g_norm_mode) {
        case NORM_01:
            return (d - DEPTH_NEAR) / (DEPTH_FAR - DEPTH_NEAR);
        case NORM_DIV3:
            return d / DEPTH_FAR;
        case NORM_PM05:
        default:
            return (d - DEPTH_NEAR) / (DEPTH_FAR - DEPTH_NEAR) - 0.5f;
    }
}

inline float FarNormalized() { return NormalizeDepth(DEPTH_FAR); }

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
bool State_Yf::AttachDepth(const std::string& name)
{
    DetachDepth();
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        spdlog::warn("[State_Yf] depth shm '{}' not found; feeding max-range depth.", name);
        return false;
    }
    g_depth_bytes = DEPTH_FRAME_DIM * sizeof(float);
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        spdlog::warn("[State_Yf] fstat depth shm '{}' failed; feeding max-range depth.", name);
        ::close(fd);
        return false;
    }
    if (static_cast<size_t>(st.st_size) != g_depth_bytes) {
        spdlog::warn("[State_Yf] depth shm '{}' size {} != {} bytes ({}x{} float32); "
                     "contract mismatch, feeding max-range depth.",
                     name, static_cast<long long>(st.st_size), g_depth_bytes,
                     DEPTH_W, DEPTH_H);
        ::close(fd);
        return false;
    }
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        spdlog::warn("[State_Yf] mmap depth shm failed; feeding max-range depth.");
        return false;
    }
    g_depth_shm = static_cast<float*>(p);
    g_depth_ring.clear();
    g_depth_prev.assign(DEPTH_FRAME_DIM, -1.0f);
    spdlog::info("[State_Yf] attached depth shm '{}' ({}x{} float32).",
                 name, DEPTH_W, DEPTH_H);
    return true;
}

void State_Yf::DetachDepth()
{
    if (g_depth_shm) {
        munmap(g_depth_shm, g_depth_bytes);
        g_depth_shm = nullptr;
    }
}

void State_Yf::ReadRawDepth(std::vector<float>& out_raw)
{
    if (g_depth_shm) {
        std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_frame.begin(), g_raw_frame.end(), DEPTH_FAR);
    }
    out_raw = g_raw_frame;
}

void State_Yf::ConfigureDepth(const std::string& shm_name, bool disable_depth,
                              const std::string& norm_mode, int delay_frames)
{
    g_shm_name = shm_name;
    g_disable_depth = disable_depth;
    if (norm_mode == "01" || norm_mode == "zero_one") {
        g_norm_mode = NORM_01;
    } else if (norm_mode == "div3" || norm_mode == "div_3") {
        g_norm_mode = NORM_DIV3;
    } else if (norm_mode == "pm0.5" || norm_mode == "pm05") {
        g_norm_mode = NORM_PM05;
    } else {
        spdlog::warn("[State_Yf] unknown depth_norm '{}', using 01", norm_mode);
        g_norm_mode = NORM_01;
    }
    g_depth_delay_frames = std::max(0, delay_frames);
    g_norm_frame.assign(DEPTH_FRAME_DIM, FarNormalized());
}

void State_Yf::ConfigureFixedCommand(bool enabled, float vx, float vy, float wz)
{
    g_fixed_cmd = enabled;
    g_fixed_vx = vx;
    g_fixed_vy = vy;
    g_fixed_wz = wz;
}

// ============================================================================
// 观测项: yf_velocity_command (3)
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(yf_velocity_command)
{
    (void)params;
    if (sim2real::diag.fixed_cmd)
    {
        if (env->episode_length < sim2real::diag.command_start_steps)
            return std::vector<float>{0.0f, 0.0f, 0.0f};
        return std::vector<float>{sim2real::diag.cmd_vx,
                                  sim2real::diag.cmd_vy,
                                  sim2real::diag.cmd_wz};
    }
    if (g_fixed_cmd)
        return std::vector<float>{g_fixed_vx, g_fixed_vy, g_fixed_wz};

    auto& d = env->robot->data;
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

// ============================================================================
// 观测项: yf_depth_image (32x48 = 1536, 行优先, top-down), 归一化深度
// ============================================================================
REGISTER_OBSERVATION(yf_depth_image)
{
    (void)params;

    if (g_disable_depth) {
        return std::vector<float>(DEPTH_FRAME_DIM, FarNormalized());
    }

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
        if (bucket == last_depth_bucket) {
            return g_norm_frame;
        }
        last_depth_bucket = bucket;
    }

    if (g_depth_shm) {
        std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_frame.begin(), g_raw_frame.end(), DEPTH_FAR);
    }

    // 训练口径（ONNX metadata）：调用方补 3~4 个**控制步**延迟。
    // 不能按“相机帧”延迟：yf 相机 30 Hz、策略 50 Hz，3 个相机帧约 100 ms，
    // 比 3 个控制步（60 ms）多 40 ms。这里在每个策略步推进一次 buffer，
    // 与 dx/DepthTraining 的 [-1-delay] 语义一致。
    std::vector<float> latest(DEPTH_FRAME_DIM);
    for (size_t i = 0; i < DEPTH_FRAME_DIM; ++i) {
        latest[i] = NormalizeDepth(g_raw_frame[i]);
    }
    g_norm_frame = latest;

    if (g_depth_delay_frames <= 0) return latest;

    if (env->episode_length.load() == 0) {
        g_depth_ring.clear();
        for (int k = 0; k <= g_depth_delay_frames; ++k)
            g_depth_ring.push_back(latest);
    } else {
        g_depth_ring.push_back(latest);
        while (static_cast<int>(g_depth_ring.size()) > g_depth_delay_frames + 1)
            g_depth_ring.pop_front();
        while (static_cast<int>(g_depth_ring.size()) < g_depth_delay_frames + 1)
            g_depth_ring.push_front(latest);
    }
    return g_depth_ring.front();
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// State_Yf 实现
// ============================================================================
State_Yf::State_Yf(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
        FSMState::lowstate);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string()), articulation);

    // 策略（obs[1,1632] -> actions[1,29]）
    env->alg = std::make_unique<isaaclab::OrtRunner>(
        (policy_dir / "exported" / "policy.onnx").string());

    const std::string shm_name =
        cfg["depth_shm"] ? cfg["depth_shm"].as<std::string>() : "yf_depth_shm";
    const bool disable_depth =
        cfg["disable_depth"] ? cfg["disable_depth"].as<bool>() : false;
    const std::string norm_mode =
        cfg["depth_norm"] ? cfg["depth_norm"].as<std::string>() : "01";
    const int delay_frames =
        cfg["depth_delay_frames"] ? cfg["depth_delay_frames"].as<int>() : 0;
    ConfigureDepth(shm_name, disable_depth, norm_mode, delay_frames);
    if (disable_depth) {
        spdlog::warn("[State_Yf] disable_depth=true -> feeding max-range depth (A/B test)");
    }
    spdlog::info("[State_Yf] depth_shm={} depth_norm={} delay_frames={}",
                 shm_name, norm_mode, delay_frames);

    // 指令模式：默认摇杆/键盘；可选 fixed（用 deploy.yaml 的 fixed_command）
    std::string cmd_mode = cfg["command_mode"]
        ? cfg["command_mode"].as<std::string>() : "keyboard";
    if (cmd_mode == "fixed") {
        float vx = 0.5f, vy = 0.0f, wz = 0.0f;
        if (cfg["fixed_cmd"] && cfg["fixed_cmd"].IsSequence() && cfg["fixed_cmd"].size() == 3) {
            vx = cfg["fixed_cmd"][0].as<float>();
            vy = cfg["fixed_cmd"][1].as<float>();
            wz = cfg["fixed_cmd"][2].as<float>();
        } else if (env->cfg["fixed_command"] && env->cfg["fixed_command"].IsSequence() &&
                   env->cfg["fixed_command"].size() == 3) {
            vx = env->cfg["fixed_command"][0].as<float>();
            vy = env->cfg["fixed_command"][1].as<float>();
            wz = env->cfg["fixed_command"][2].as<float>();
        }
        ConfigureFixedCommand(true, vx, vy, wz);
        spdlog::info("[State_Yf] command_mode=fixed [{:.2f},{:.2f},{:.2f}]", vx, vy, wz);
    } else {
        ConfigureFixedCommand(false, 0.0f, 0.0f, 0.0f);
        spdlog::info("[State_Yf] command_mode={} (joystick/keyboard)", cmd_mode);
    }

    // 安全检测：倾角超限 -> Passive。
    // 训练/deploy 的 max_orientation_angle=1.55，但 C++ 是纯倾角（无骨盆高度项）；
    // 部署兜底给 2.0 rad 裕量，config_yf.yaml 显式设置。
    const float limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 2.0f;
    if (limit > 0.0f) {
        registered_checks.emplace_back(
            std::make_pair(
                [this, limit]() -> bool {
                    const bool bad = isaaclab::mdp::bad_orientation(env.get(), limit);
                    if (bad)
                    {
                        spdlog::info("[State_Yf] bad_orientation limit={:.3f} gravity=({:.3f},{:.3f},{:.3f})",
                                     limit,
                                     env->robot->data.projected_gravity_b[0],
                                     env->robot->data.projected_gravity_b[1],
                                     env->robot->data.projected_gravity_b[2]);
                    }
                    return bad;
                },
                FSMStringMap.right.at("Passive")));
        spdlog::info("[State_Yf] bad_orientation check enabled (limit={:.2f} rad)", limit);
    } else {
        spdlog::info("[State_Yf] bad_orientation check DISABLED (limit={:.2f} rad)", limit);
    }
}

void State_Yf::enter()
{
    AttachDepth(g_shm_name);
    AttachPolicyReady();
    if (sim2real::diag.sim_time_sync)
    {
        AttachSimTime();
        if (g_simtime_shm)
            spdlog::info("[State_Yf] using shared-memory sim clock for timing");
        else
            spdlog::warn("[State_Yf] sim clock shm unavailable; falling back to LowState tick");
    }

    // 清空键盘虚拟摇杆，避免带着上一次的速度指令进入
    FSMState::reset_joystick_request.store(true);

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
    env->reset();
    {
        std::vector<float> zero_action(env->robot->data.joint_ids_map.size(), 0.0f);
        env->action_manager->process_action(zero_action);
        const auto& map = env->robot->data.joint_ids_map;
        for (size_t i = 0; i < map.size(); ++i) {
            lowcmd->msg_.motor_cmd()[map[i]].q() =
                env->robot->data.default_joint_pos[i];
        }
    }

    // 启动前自检：观测维度必须是 1632
    {
        auto obs = env->observation_manager->compute();
        if (obs.count("obs")) {
            const size_t dim = obs["obs"].size();
            if (dim == static_cast<size_t>(OBS_DIM)) {
                spdlog::info("[State_Yf] obs dim OK: {}", dim);
            } else {
                spdlog::error("[State_Yf] obs dim {} != {}, check deploy.yaml term order!",
                              dim, OBS_DIM);
            }
        } else {
            spdlog::error("[State_Yf] observation group 'obs' missing "
                          "(check deploy.yaml; policy.onnx input name is 'obs')");
        }
    }

    spdlog::info("[State_Yf] entered (depth shm '{}'). Gamepad/keyboard: move = velocity command.",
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
        uint32_t next_tick = 0;
        if (sim2real::diag.sim_time_sync)
        {
            next_tick = read_sim_tick();
        }
        int diag_policy_step = 0;
        while (policy_thread_running) {
            if (sim2real::diag.sim_time_sync)
            {
                uint32_t now_tick = 0;
                while (policy_thread_running)
                {
                    now_tick = read_sim_tick();
                    if (now_tick >= next_tick) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (!policy_thread_running) break;
                if (now_tick >= next_tick + step_ms) next_tick = now_tick;
            }
            ++diag_policy_step;
            auto t0 = clock::now();
            try {
                env->step();
            } catch (const std::exception& e) {
                spdlog::error("[State_Yf] policy step error: {}", e.what());
                policy_thread_running = false;
                break;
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
                auto now = clock::now();
                if (next < now) next = now;
                std::this_thread::sleep_until(next);
                next += dt;
            }
        }
    });
}

void State_Yf::run()
{
    auto action = env->action_manager->processed_actions();
    const auto& map = env->robot->data.joint_ids_map;
    const auto& bias = sim2real::diag.q_bias;
    for (size_t i = 0; i < map.size(); ++i) {
        float q_target = action[i];
        if (!bias.empty() && i < bias.size()) q_target -= bias[i];
        lowcmd->msg_.motor_cmd()[map[i]].q() = q_target;
    }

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
        spdlog::info("[State_Yf] hz={:.1f} step={} sim_t={:.3f} depth={} stick=({:.2f},{:.2f},{:.2f}) "
                     "fixed={} cmd=({:.2f},{:.2f},{:.2f}) | |a|max={:.2f} angvel={:.2f} | "
                     "depth min={:.2f} mean={:.2f} far={:.0f}% top={:.2f} bot={:.2f}",
                     g_policy_hz.load(), env->episode_length.load(),
                     (g_simtime_shm ? static_cast<double>(*g_simtime_shm)
                                    : lowstate->msg_.tick() * 1e-3),
                     (g_depth_shm ? 1 : 0), ly, lx, rx,
                     (sim2real::diag.fixed_cmd || g_fixed_cmd) ? 1 : 0,
                     sim2real::diag.fixed_cmd ? sim2real::diag.cmd_vx : (g_fixed_cmd ? g_fixed_vx : ly),
                     sim2real::diag.fixed_cmd ? sim2real::diag.cmd_vy : (g_fixed_cmd ? g_fixed_vy : lx),
                     sim2real::diag.fixed_cmd ? sim2real::diag.cmd_wz : (g_fixed_cmd ? g_fixed_wz : rx),
                     amax, std::sqrt(av[0] * av[0] + av[1] * av[1] + av[2] * av[2]),
                     dmin, dsum / static_cast<float>(DEPTH_FRAME_DIM),
                     100.0f * static_cast<float>(far_n) / static_cast<float>(DEPTH_FRAME_DIM),
                     top_sum / static_cast<float>(w), bot_sum / static_cast<float>(w));
    }
}

void State_Yf::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    DetachDepth();
    DetachSimTime();
    DetachPolicyReady();
}
