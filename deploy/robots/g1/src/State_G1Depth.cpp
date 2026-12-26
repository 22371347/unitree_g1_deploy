#include "State_G1Depth.h"

#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/terminations.h"
#include "isaaclab/algorithms/algorithms.h"
#include "PhpDepthPreprocess.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
// ---- 观测契约 ----
constexpr int NUM_DOF  = 29;
constexpr int FRAME_DIM = 3 + 3 + 3 + NUM_DOF + NUM_DOF + NUM_DOF;   // 96
constexpr int HIST      = 5;                                          // 帧数（旧->新）
constexpr int LATENT_DIM = 32;
constexpr int OBS_DIM   = HIST * FRAME_DIM + LATENT_DIM;              // 512

// ---- 运行期状态 ----
std::string        g_shm_name = "g1depth_depth_shm";
float*             g_depth_shm = nullptr;
size_t             g_depth_bytes = 0;
std::vector<float> g_raw_depth(static_cast<size_t>(php_depth::RAW_W) * php_depth::RAW_H,
                               php_depth::FAR);
std::vector<float> g_depth_norm;                 // 58*87
std::deque<std::vector<float>> g_hist;           // 5 帧，front=最旧
bool               g_disable_depth = false;
bool               g_command_world_x = false;
int                g_depth_delay_frames = 0;          // 训练延迟：控制步（3~4）
std::deque<std::vector<float>> g_depth_hist;          // 最近 5 个策略步的预处理深度
std::atomic<double> g_policy_hz{0.0};

// Optional simulation-time clock published by unitree_mujoco (llp_simtime_shm).
float* g_simtime_shm = nullptr;
constexpr size_t SIMTIME_BYTES = sizeof(float);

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
    if (g_simtime_shm) {
        munmap(g_simtime_shm, SIMTIME_BYTES);
        g_simtime_shm = nullptr;
    }
}

uint32_t ReadLowStateTick()
{
    std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
    return FSMState::lowstate->msg_.tick();
}

void WaitLowStateTick(uint32_t target_ms)
{
    for (int k = 0; k < 200; ++k) {
        if (ReadLowStateTick() >= target_ms) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

std::unique_ptr<isaaclab::OrtRunner>& backbone()
{
    static std::unique_ptr<isaaclab::OrtRunner> runner;
    return runner;
}

} // anonymous namespace

// ============================================================================
// 深度共享内存
// ============================================================================
bool State_G1Depth::AttachDepth(const std::string& name)
{
    DetachDepth();
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        spdlog::warn("[State_G1Depth] depth shm '{}' not found; using all-far depth.", name);
        return false;
    }
    g_depth_bytes = static_cast<size_t>(php_depth::RAW_W) * php_depth::RAW_H * sizeof(float);
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        spdlog::warn("[State_G1Depth] mmap depth shm failed.");
        return false;
    }
    g_depth_shm = static_cast<float*>(p);
    spdlog::info("[State_G1Depth] attached depth shm '{}' ({}x{}).",
                 name, php_depth::RAW_W, php_depth::RAW_H);
    return true;
}

void State_G1Depth::DetachDepth()
{
    if (g_depth_shm) {
        munmap(g_depth_shm, g_depth_bytes);
        g_depth_shm = nullptr;
    }
}

void State_G1Depth::ReadRawDepth(std::vector<float>& out_raw)
{
    if (g_depth_shm) {
        std::memcpy(g_raw_depth.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_depth.begin(), g_raw_depth.end(), php_depth::FAR);
    }
    out_raw = g_raw_depth;
}

void State_G1Depth::Configure(const std::string& shm_name,
                              bool disable_depth,
                              bool command_world_x,
                              int depth_delay_frames)
{
    g_shm_name = shm_name;
    g_disable_depth = disable_depth;
    g_command_world_x = command_world_x;
    g_depth_delay_frames = std::max(0, depth_delay_frames);
    g_depth_hist.clear();
}

// ============================================================================
// 观测项 g1depth_obs (512)：
//   [ frame0..frame4 (各 96，旧->新) | depth_latent(32) ]
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(g1depth_obs)
{
    auto& d = env->robot->data;

    // ---- 1) 速度指令 (3) ----
    Eigen::Vector3f cmd(0.0f, 0.0f, 0.0f);
    if (g_command_world_x) {
        // 复现审阅包 sim2sim 测试指令：世界 +X 1 m/s -> 机体系 + 航向纠偏。
        // 训练用连续命令，但验收/回归用这条 world +X；它的优先级高于 --cmd。
        const Eigen::Quaternionf& q = d.root_quat_w;   // (w,x,y,z)
        const float yaw = std::atan2(2.0f * (q.w() * q.z() + q.x() * q.y()),
                                     1.0f - 2.0f * (q.y() * q.y() + q.z() * q.z()));
        cmd[0] = std::cos(yaw);
        cmd[1] = -std::sin(yaw);
        cmd[2] = std::clamp(-1.5f * yaw, -0.8f, 0.8f);
    } else if (sim2real::diag.fixed_cmd) {
        // --cmd 是机体系固定指令（stick 模式）；没有训练 world_x 的 yaw 纠偏。
        cmd[0] = sim2real::diag.cmd_vx;
        cmd[1] = sim2real::diag.cmd_vy;
        cmd[2] = sim2real::diag.cmd_wz;
    } else {
        float ly = 0.0f, lx = 0.0f, rx = 0.0f;
        if (d.joystick) {
            ly = d.joystick->ly();
            lx = d.joystick->lx();
            rx = d.joystick->rx();
        }
        const auto r = env->cfg["commands"]["base_velocity"]["ranges"];
        cmd[0] = std::clamp(ly, r["lin_vel_x"][0].as<float>(), r["lin_vel_x"][1].as<float>());
        cmd[1] = std::clamp(-lx, r["lin_vel_y"][0].as<float>(), r["lin_vel_y"][1].as<float>());
        cmd[2] = std::clamp(-rx, r["ang_vel_z"][0].as<float>(), r["ang_vel_z"][1].as<float>());
    }

    // ---- 2) 单帧本体观测 (96) ----
    std::vector<float> frame;
    frame.reserve(FRAME_DIM);
    for (int i = 0; i < 3; ++i) frame.push_back(cmd[i]);
    for (int i = 0; i < 3; ++i) frame.push_back(d.projected_gravity_b[i]);
    for (int i = 0; i < 3; ++i) frame.push_back(d.root_ang_vel_b[i]);
    for (int i = 0; i < NUM_DOF; ++i) frame.push_back(d.joint_pos[i] - d.default_joint_pos[i]);
    for (int i = 0; i < NUM_DOF; ++i) frame.push_back(d.joint_vel[i]);
    {
        auto last = env->action_manager->action();   // 上一帧原始动作（复位为 0）
        for (int i = 0; i < NUM_DOF; ++i) {
            frame.push_back(i < static_cast<int>(last.size()) ? last[i] : 0.0f);
        }
    }

    // ---- 3) 历史 5 帧：复位用首帧填满；之后每步入队、丢最旧 ----
    if (env->episode_length.load() == 0) {
        g_hist.clear();
        for (int k = 0; k < HIST; ++k) g_hist.push_back(frame);
    } else {
        g_hist.push_back(std::move(frame));
        while (static_cast<int>(g_hist.size()) > HIST) g_hist.pop_front();
    }

    std::vector<float> obs;
    obs.reserve(OBS_DIM);
    for (const auto& f : g_hist) obs.insert(obs.end(), f.begin(), f.end());
    if (static_cast<int>(obs.size()) < HIST * FRAME_DIM) {
        // 仅在异常情况下（历史不足）补零，保证维度稳定
        obs.resize(HIST * FRAME_DIM, 0.0f);
    }

    // ---- 4) 深度 latent (32) ----
    if (backbone() && !g_disable_depth) {
        if (g_depth_shm) {
            std::memcpy(g_raw_depth.data(), g_depth_shm, g_depth_bytes);
        } else {
            std::fill(g_raw_depth.begin(), g_raw_depth.end(), php_depth::FAR);
        }
        php_depth::preprocess_depth(g_raw_depth, g_depth_norm);

        // 训练 DepthTrainingPipeline：每个策略步推进一次 buffer，新图在 10 Hz
        // 采集时刻进 buffer，随后按 -1-delay 取 3~4 步前的图。这里用最近 5 步
        // 的预处理深度 ring 精确复现；0 = 不延迟（旧行为/A-B）。
        const int hist_len = 5;
        if (env->episode_length.load() == 0) {
            g_depth_hist.clear();
            for (int k = 0; k < hist_len; ++k) g_depth_hist.push_back(g_depth_norm);
        } else {
            g_depth_hist.push_back(g_depth_norm);
            while (static_cast<int>(g_depth_hist.size()) > hist_len)
                g_depth_hist.pop_front();
            if (static_cast<int>(g_depth_hist.size()) < hist_len) {
                while (static_cast<int>(g_depth_hist.size()) < hist_len)
                    g_depth_hist.push_front(g_depth_norm);
            }
        }
        int delay = std::clamp(g_depth_delay_frames, 0, hist_len - 1);
        const auto& policy_depth = g_depth_hist[hist_len - 1 - delay];
        auto latent = backbone()->act({{"depth_image", policy_depth}});
        if (static_cast<int>(latent.size()) >= LATENT_DIM) {
            obs.insert(obs.end(), latent.begin(), latent.begin() + LATENT_DIM);
        } else {
            obs.insert(obs.end(), LATENT_DIM, 0.0f);
        }
    } else {
        obs.insert(obs.end(), LATENT_DIM, 0.0f);
    }

    return obs;
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// State_G1Depth 实现
// ============================================================================
State_G1Depth::State_G1Depth(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
        FSMState::lowstate);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"), articulation);

    // 学生策略（obs[1,512] -> actions[1,29]）
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "student.onnx");
    // 深度骨干（depth_image[1,58,87] -> depth_latent[1,32]）
    backbone() = std::make_unique<isaaclab::OrtRunner>(
        policy_dir / "exported" / "depth_backbone.onnx");

    const std::string shm_name =
        cfg["depth_shm"] ? cfg["depth_shm"].as<std::string>() : "g1depth_depth_shm";
    const bool disable_depth =
        cfg["disable_depth"] ? cfg["disable_depth"].as<bool>() : false;
    const std::string cmd_mode =
        cfg["command_mode"] ? cfg["command_mode"].as<std::string>() : "stick";
    const bool world_x = (cmd_mode == "world_x");
    const int depth_delay =
        cfg["depth_delay_frames"] ? cfg["depth_delay_frames"].as<int>() : 0;
    Configure(shm_name, disable_depth, world_x, depth_delay);
    if (disable_depth) {
        spdlog::warn("[State_G1Depth] disable_depth=true -> feeding zero depth latent (A/B test)");
    }
    spdlog::info("[State_G1Depth] command_mode={} depth_delay_frames={}",
                 world_x ? "world_x" : "stick", depth_delay);

    // 安全检测：倾角超限 -> Passive
    // 翻箱过程中机体倾角本来就很大（24801 审阅包峰值约 78.8°≈1.38 rad，实际仿真
    // 可能更大），此前这里无论如何都注册检查、缺省 1.0 rad 且 <=0 也不关闭，
    // 导致每次翻越都被切回 Passive 摔倒。现与 State_Zx/State_Yz 同口径：
    // 缺省关闭，只有显式配置 bad_orientation_limit > 0 时才注册。
    const float limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 0.0f;
    if (limit > 0.0f) {
        registered_checks.emplace_back(
            std::make_pair(
                [this, limit]() -> bool {
                    return isaaclab::mdp::bad_orientation(env.get(), limit);
                },
                FSMStringMap.right.at("Passive")));
        spdlog::info("[State_G1Depth] bad_orientation check enabled (limit={:.2f} rad)",
                     limit);
    } else {
        spdlog::info("[State_G1Depth] bad_orientation check DISABLED (limit={})", limit);
    }
}

void State_G1Depth::enter()
{
    AttachDepth(g_shm_name);
    if (sim2real::diag.sim_time_sync) {
        AttachSimTime();
        if (g_simtime_shm)
            spdlog::info("[State_G1Depth] using shared-memory sim clock for timing");
        else
            spdlog::warn("[State_G1Depth] sim clock shm unavailable; using wall-clock timing");
    }

    // set gain（joint_ids_map: policy 顺序 -> 硬件顺序）
    for (int i = 0; i < static_cast<int>(env->robot->data.joint_stiffness.size()); ++i) {
        int hw_idx = static_cast<int>(env->robot->data.joint_ids_map[i]);
        lowcmd->msg_.motor_cmd()[hw_idx].kp() = env->robot->data.joint_stiffness[i];
        lowcmd->msg_.motor_cmd()[hw_idx].kd() = env->robot->data.joint_damping[i];
        lowcmd->msg_.motor_cmd()[hw_idx].dq() = 0;
        lowcmd->msg_.motor_cmd()[hw_idx].tau() = 0;
    }

    env->robot->update();
    env->reset();

    // 启动前自检：观测维度必须是 512
    {
        auto obs = env->observation_manager->compute();
        if (obs.count("obs")) {
            const size_t dim = obs["obs"].size();
            if (dim == static_cast<size_t>(OBS_DIM)) {
                spdlog::info("[State_G1Depth] obs dim OK: {}", dim);
            } else {
                spdlog::error("[State_G1Depth] obs dim {} != {}, check deploy.yaml/obs code!",
                              dim, OBS_DIM);
            }
        }
    }

    spdlog::info("[State_G1Depth] entered (depth shm '{}', 5x96+32).", g_shm_name);

    policy_thread_running = true;
    policy_thread = std::thread([this] {
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        auto next = clock::now() + dt;
        const uint32_t step_ms = static_cast<uint32_t>(
            std::lround(env->step_dt * 1000.0));
        auto read_sim_tick = [&]() -> uint32_t {
            if (g_simtime_shm)
                return static_cast<uint32_t>(
                    std::llround(static_cast<double>(*g_simtime_shm) * 1000.0));
            std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
            return FSMState::lowstate->msg_.tick();
        };
        uint32_t next_tick = read_sim_tick();

        // 预热：用进入时的真实状态重置一次观测缓冲
        env->robot->update();
        env->reset();

        auto last_t0 = clock::now();
        double hz_acc = 0.0;
        int hz_n = 0;
        while (policy_thread_running) {
            if (sim2real::diag.sim_time_sync) {
                uint32_t now_tick = 0;
                while (policy_thread_running) {
                    now_tick = read_sim_tick();
                    if (now_tick >= next_tick) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (!policy_thread_running) break;
                if (now_tick >= next_tick + step_ms) next_tick = now_tick;
                if (sim2real::diag.wait_fresh_lowstate) {
                    WaitLowStateTick(next_tick);
                }
            }
            auto t0 = clock::now();
            try {
                env->step();
            } catch (const std::exception& e) {
                spdlog::error("[State_G1Depth] policy step error: {}", e.what());
                policy_thread_running = false;
                break;
            }
            double inst = std::chrono::duration<double>(t0 - last_t0).count();
            last_t0 = t0;
            if (inst > 1e-6) {
                hz_acc += 1.0 / inst;
                if (++hz_n >= 50) { g_policy_hz.store(hz_acc / hz_n); hz_acc = 0.0; hz_n = 0; }
            }
            if (sim2real::diag.sim_time_sync) {
                next_tick += step_ms;
            } else {
                auto now = clock::now();
                if (next < now) next = now;
                std::this_thread::sleep_until(next);
                next += dt;
            }
        }
    });
}

void State_G1Depth::run()
{
    auto action = env->action_manager->processed_actions();
    const auto& map = env->robot->data.joint_ids_map;
    for (size_t i = 0; i < map.size(); ++i) {
        lowcmd->msg_.motor_cmd()[map[i]].q() = action[i];
    }

    static int dbg_cnt = 0;
    if ((++dbg_cnt % 100) == 0) {
        const auto& av = env->robot->data.root_ang_vel_b;
        float amax = 0.0f;
        for (float a : action) amax = std::max(amax, std::fabs(a));
        // 深度统计（原始米制）
        float dmin = 1e9f, dsum = 0.0f;
        int far_n = 0;
        constexpr size_t N = static_cast<size_t>(php_depth::RAW_W) * php_depth::RAW_H;
        for (size_t i = 0; i < N; ++i) {
            float v = g_raw_depth[i];
            if (!std::isfinite(v)) v = php_depth::FAR;
            dmin = std::min(dmin, v);
            dsum += v;
            if (v >= php_depth::FAR - 1e-3f) ++far_n;
        }
        spdlog::info("[State_G1Depth] hz={:.1f} depth={} cmd_mode={} | |a|max={:.2f} "
                     "angvel={:.2f} | depth min={:.2f} mean={:.2f} far={:.0%}",
                     g_policy_hz.load(), (g_depth_shm ? 1 : 0),
                     g_command_world_x ? "world_x" : "stick",
                     amax, std::sqrt(av[0] * av[0] + av[1] * av[1] + av[2] * av[2]),
                     dmin, dsum / static_cast<float>(N),
                     static_cast<float>(far_n) / static_cast<float>(N));
    }
}

void State_G1Depth::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    DetachDepth();
    DetachSimTime();
}
