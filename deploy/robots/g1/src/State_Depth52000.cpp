#include "State_Depth52000.h"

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
#include <random>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
// ---- 深度契约（params/package/env.yaml camera + noise_pipeline.normalize）----
constexpr int   DEPTH_W = 48;
constexpr int   DEPTH_H = 32;
constexpr float DEPTH_FAR = 3.0f;                 // 量程上限（米），无命中/超量程填此值
constexpr float DEPTH_MIN_DIST = 0.05f;           // 训练 raycaster min_distance：更近的命中丢弃 -> far
constexpr size_t DEPTH_FRAME_DIM = static_cast<size_t>(DEPTH_W) * DEPTH_H;

// ---- 观测契约 ----
// 3*48*32 + 3 + 5*3 + 5*3 + 5*29 + 5*29 + 5*29 = 4608+3+15+15+145+145+145
constexpr int OBS_DIM = 5076;

// ---- 运行期状态 ----
std::string        g_shm_name = "depth52000_shm";
float*             g_depth_shm = nullptr;
size_t             g_depth_bytes = 0;
std::vector<float> g_raw_frame(DEPTH_FRAME_DIM, DEPTH_FAR);
std::vector<float> g_norm_frame(DEPTH_FRAME_DIM, 1.0f);
bool               g_disable_depth = false;
bool               g_depth_noise = false;
int                g_depth_delay_frames = 0;
std::deque<std::vector<float>> g_depth_ring;      // 延迟用（按相机帧入环）
std::vector<float> g_depth_prev;                  // 上一帧内容（变化检测）
std::mt19937       g_rng{std::random_device{}()};
std::atomic<double> g_policy_hz{0.0};

// Optional simulation-time clock published by the MuJoCo simulator (same shm
// names as State_Llp).  Read-only, one float (seconds).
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
bool State_Depth52000::AttachDepth(const std::string& name)
{
    DetachDepth();
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        spdlog::warn("[State_Depth52000] depth shm '{}' not found; feeding max-range depth.", name);
        return false;
    }
    g_depth_bytes = DEPTH_FRAME_DIM * sizeof(float);
    // 校验 shm 大小：尺寸不符（例如误挂 llp 的 64x48 / php 的 106x60）时拒绝 attach，
    // 避免静默截取前 1536 字节当 48x32 深度图（策略会收到错乱图像）。
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        spdlog::warn("[State_Depth52000] fstat depth shm '{}' failed; feeding max-range depth.", name);
        ::close(fd);
        return false;
    }
    if (static_cast<size_t>(st.st_size) != g_depth_bytes) {
        spdlog::warn("[State_Depth52000] depth shm '{}' size {} != {} bytes ({}x{} float32); "
                     "contract mismatch, feeding max-range depth.",
                     name, static_cast<long long>(st.st_size), g_depth_bytes,
                     DEPTH_W, DEPTH_H);
        ::close(fd);
        return false;
    }
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        spdlog::warn("[State_Depth52000] mmap depth shm failed; feeding max-range depth.");
        return false;
    }
    g_depth_shm = static_cast<float*>(p);
    // 延迟缓冲随状态进入清空（首帧填满）
    g_depth_ring.clear();
    g_depth_prev.assign(DEPTH_FRAME_DIM, -1.0f);
    spdlog::info("[State_Depth52000] attached depth shm '{}' ({}x{} float32).",
                 name, DEPTH_W, DEPTH_H);
    return true;
}

void State_Depth52000::DetachDepth()
{
    if (g_depth_shm) {
        munmap(g_depth_shm, g_depth_bytes);
        g_depth_shm = nullptr;
    }
}

void State_Depth52000::ReadRawDepth(std::vector<float>& out_raw)
{
    if (g_depth_shm) {
        std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_frame.begin(), g_raw_frame.end(), DEPTH_FAR);
    }
    out_raw = g_raw_frame;
}

void State_Depth52000::ConfigureDepth(const std::string& shm_name,
                                      bool disable_depth,
                                      bool enable_noise)
{
    g_shm_name = shm_name;
    g_disable_depth = disable_depth;
    g_depth_noise = enable_noise;
}

void State_Depth52000::ConfigureTiming(int depth_delay_frames)
{
    g_depth_delay_frames = std::max(0, depth_delay_frames);
}

// ============================================================================
// 观测项: velocity_command (3)
//   摇杆 -> 机体系（按 deploy.yaml commands 限幅：vx[-2,2] vy[-1.5,1.5] wz[-1.5,1.5]）
//   与训练一致：vel = (lin_vel_x, lin_vel_y, ang_vel_z)
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(depth52000_velocity_command)
{
    (void)params;
    // Diagnostic fixed command (default off keeps the joystick path unchanged).
    if (sim2real::diag.fixed_cmd)
    {
        if (env->episode_length < sim2real::diag.command_start_steps)
            return std::vector<float>{0.0f, 0.0f, 0.0f};
        return std::vector<float>{sim2real::diag.cmd_vx,
                                  sim2real::diag.cmd_vy,
                                  sim2real::diag.cmd_wz};
    }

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
// 观测项: 单帧深度 (32x48, 行优先, top-down), 米 -> clip(0,3)/3 -> [0,1]
//   3 帧历史由 ObservationManager(history_length=3) 负责
// ============================================================================
REGISTER_OBSERVATION(depth52000_depth_image)
{
    (void)params;

    if (g_disable_depth) {
        // A/B 测试：喂“全是量程上限”的深度（归一化后全 1.0）
        return std::vector<float>(DEPTH_FRAME_DIM, 1.0f);
    }

    // Diagnostic: hold each depth frame at a fixed stream rate while the policy
    // runs at 50 Hz (disabled by default: depth_hold_hz == 0).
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

    // 可选：按相机帧的固定延迟（训练噪声含 0~3 帧随机延迟；默认 0）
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
        if (!std::isfinite(d) || d <= 0.0f || d < DEPTH_MIN_DIST) d = DEPTH_FAR;
        if (g_depth_noise) {
            const float sigma = 0.0025f + 0.01f * std::max(d, 0.0f);
            d += sigma * unit_normal(g_rng);
            d *= scale;
        }
        d = std::clamp(d, 0.0f, DEPTH_FAR);
        g_norm_frame[i] = d / DEPTH_FAR;
    }
    return g_norm_frame;
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// State_Depth52000 实现
// ============================================================================
State_Depth52000::State_Depth52000(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
        FSMState::lowstate);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string()), articulation);

    // 策略（observation[1,5076] -> action[1,29]，CNN+Actor 已合并）
    env->alg = std::make_unique<isaaclab::OrtRunner>(
        (policy_dir / "exported" / "actor.onnx").string());

    // 深度配置（config 可选；缺省 = 读 depth52000_shm、不加噪声、不延迟）
    const std::string shm_name =
        cfg["depth_shm"] ? cfg["depth_shm"].as<std::string>() : "depth52000_shm";
    const bool disable_depth =
        cfg["disable_depth"] ? cfg["disable_depth"].as<bool>() : false;
    const bool depth_noise =
        cfg["depth_noise"] ? cfg["depth_noise"].as<bool>() : false;
    ConfigureDepth(shm_name, disable_depth, depth_noise);
    if (disable_depth) {
        spdlog::warn("[State_Depth52000] disable_depth=true -> feeding max-range depth (A/B test)");
    }
    if (cfg["depth_delay_frames"]) {
        ConfigureTiming(cfg["depth_delay_frames"].as<int>());
    } else {
        ConfigureTiming(0);
    }
    spdlog::info("[State_Depth52000] depth_shm={} noise={} delay_frames={}",
                 shm_name, depth_noise ? 1 : 0, g_depth_delay_frames);

    // 安全检测：倾角超限 -> Passive
    const float limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 2.0f;
    registered_checks.emplace_back(
        std::make_pair(
            [this, limit]() -> bool {
                const bool bad = isaaclab::mdp::bad_orientation(env.get(), limit);
                if (bad)
                {
                    spdlog::info("[State_Depth52000] bad_orientation limit={:.3f} gravity=({:.3f},{:.3f},{:.3f})",
                                 limit,
                                 env->robot->data.projected_gravity_b[0],
                                 env->robot->data.projected_gravity_b[1],
                                 env->robot->data.projected_gravity_b[2]);
                }
                return bad;
            },
            FSMStringMap.right.at("Passive")));
}

void State_Depth52000::enter()
{
    AttachDepth(g_shm_name);
    AttachPolicyReady();
    if (sim2real::diag.sim_time_sync)
    {
        AttachSimTime();
        if (g_simtime_shm)
            spdlog::info("[State_Depth52000] using shared-memory sim clock for timing");
        else
            spdlog::warn("[State_Depth52000] sim clock shm unavailable; falling back to LowState tick");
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
    {
        const auto& q = FSMState::lowstate->msg_.imu_state().quaternion();
        spdlog::info("[State_Depth52000] raw imu quat=({:.4f},{:.4f},{:.4f},{:.4f}) projected_g=({:.3f},{:.3f},{:.3f})",
                     q[0], q[1], q[2], q[3],
                     env->robot->data.projected_gravity_b[0],
                     env->robot->data.projected_gravity_b[1],
                     env->robot->data.projected_gravity_b[2]);
    }
    env->reset();
    // Reset leaves the processed action at *zero*, not at q_default.  Seed the
    // action with zero *raw* action so processed_actions = q_default (offset) and
    // write q_default into LowCmd before the policy thread starts.
    {
        std::vector<float> zero_action(env->robot->data.joint_ids_map.size(), 0.0f);
        env->action_manager->process_action(zero_action);
        const auto& map = env->robot->data.joint_ids_map;
        for (size_t i = 0; i < map.size(); ++i) {
            lowcmd->msg_.motor_cmd()[map[i]].q() =
                env->robot->data.default_joint_pos[i];
        }
    }

    // 启动前自检：观测维度必须是 5076，错一位（顺序/历史布局）会静默出错
    {
        auto obs = env->observation_manager->compute();
        if (obs.count("observation")) {
            const size_t dim = obs["observation"].size();
            if (dim == static_cast<size_t>(OBS_DIM)) {
                spdlog::info("[State_Depth52000] obs dim OK: {}", dim);
            } else {
                spdlog::error("[State_Depth52000] obs dim {} != {}, check deploy.yaml term order/history!",
                              dim, OBS_DIM);
            }
        } else {
            spdlog::error("[State_Depth52000] observation group 'observation' missing "
                          "(check deploy.yaml observations nesting; actor.onnx input name is 'observation')");
        }
    }

    spdlog::info("[State_Depth52000] entered (depth shm '{}'). Gamepad/keyboard: move = velocity command.",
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
            // First policy step is at the current state (like the training/Python
            // reset step); subsequent steps are 20 ms of simulation time apart.
            next_tick = read_sim_tick();
        }
        int diag_policy_step = 0;
        while (policy_thread_running) {
            // Diagnostic: gate each policy step on the simulator's clock so the
            // policy runs at exactly 50 Hz of *simulation* time.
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
                spdlog::error("[State_Depth52000] policy step error: {}", e.what());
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

void State_Depth52000::run()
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
        spdlog::info("[State_Depth52000] hz={:.1f} step={} sim_t={:.3f} depth={} stick=({:.2f},{:.2f},{:.2f}) "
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

void State_Depth52000::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    DetachDepth();
    DetachSimTime();
    DetachPolicyReady();
}
