#include "State_Zx.h"

#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/terminations.h"
#include "isaaclab/algorithms/algorithms.h"

#include <cnpy.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace
{
// ---- 契约常量（README_部署说明.md §3/§4）----
constexpr int    NUM_DOF  = 29;
constexpr int    PROP_DIM = 96;
constexpr int    FEAT_DIM = 64;
constexpr int    OBS_DIM  = PROP_DIM + FEAT_DIM;   // 160（actor 输入）

constexpr int    DEPTH_W = 48;
constexpr int    DEPTH_H = 32;
constexpr size_t DEPTH_FRAME_DIM = static_cast<size_t>(DEPTH_W) * DEPTH_H;  // 1536
constexpr int    DEPTH_HIST = 4;
constexpr float  DEPTH_FAR = 5.0f;   // 仿真端无效哨兵（>3.0 一律按无效处理）
constexpr float  Z_MIN = 0.3f;
constexpr float  Z_MAX = 3.0f;

// ---- 运行期状态 ----
std::string        g_shm_name = "zx_depth_shm";
float*             g_depth_shm = nullptr;
size_t             g_depth_bytes = 0;
std::vector<float> g_raw(DEPTH_FRAME_DIM, DEPTH_FAR);
std::vector<float> g_frame(DEPTH_FRAME_DIM, 1.0f);      // 当前单帧（预处理后）
std::vector<float> g_hist(DEPTH_HIST * DEPTH_FRAME_DIM, 1.0f);  // 4 帧（旧->新）
bool               g_hist_filled = false;
long               g_last_step = 0;
bool               g_disable_depth = false;

std::unique_ptr<isaaclab::OrtRunner> g_encoder;   // 0-depth.onnx

// 归一化统计量（只取前 PROP_DIM 项）
std::vector<float> g_mean(PROP_DIM, 0.0f);
std::vector<float> g_std(PROP_DIM, 1.0f);
float              g_eps = 0.01f;
bool               g_norm_loaded = false;

// 速度指令模式：false=stick（摇杆），true=const（训练翻越恒 [1,0,0]）
bool  g_cmd_const = true;
float g_cmd_vx = 1.0f, g_cmd_vy = 0.0f, g_cmd_wz = 0.0f;
// 进入 Zx 后先保持 q0（原始 PD），直到收到非零速度指令才启动策略。
// Zx 策略以翻越为主，零指令下仍会缓慢前进；stick 模式需要这个 hold 才能“进入时静止”。
bool  g_hold_until_command = false;
std::atomic<bool> g_zx_policy_started{false};

// 当前实际速度指令（用于观测与调试日志，避免 stick 模式仍打印 const 值）
void CurrentZxCommand(isaaclab::ManagerBasedRLEnv* env, float& vx, float& vy, float& wz)
{
    if (sim2real::diag.fixed_cmd) {
        vx = sim2real::diag.cmd_vx; vy = sim2real::diag.cmd_vy; wz = sim2real::diag.cmd_wz;
        return;
    }
    if (g_cmd_const) {
        vx = g_cmd_vx; vy = g_cmd_vy; wz = g_cmd_wz;
        return;
    }
    float ly = 0.0f, lx = 0.0f, rx = 0.0f;
    if (env->robot->data.joystick) {
        ly = env->robot->data.joystick->ly();
        lx = env->robot->data.joystick->lx();
        rx = env->robot->data.joystick->rx();
    }
    const auto r = env->cfg["commands"]["base_velocity"]["ranges"];
    vx = std::clamp(ly, r["lin_vel_x"][0].as<float>(), r["lin_vel_x"][1].as<float>());
    vy = std::clamp(-lx, r["lin_vel_y"][0].as<float>(), r["lin_vel_y"][1].as<float>());
    wz = std::clamp(-rx, r["ang_vel_z"][0].as<float>(), r["ang_vel_z"][1].as<float>());
}

// 深度统计（run() 调试输出）
std::atomic<float> g_depth_min{0.0f}, g_depth_mean{0.0f}, g_depth_far_frac{0.0f};
std::atomic<double> g_policy_hz{0.0};

void LoadNormalizer(const std::string& path)
{
    cnpy::npz_t npz = cnpy::npz_load(path);
    if (!npz.count("mean") || !npz.count("std")) {
        throw std::runtime_error("[State_Zx] policy_normalizer.npz missing mean/std: " + path);
    }
    const cnpy::NpyArray mean_arr = npz["mean"];
    const cnpy::NpyArray std_arr  = npz["std"];
    if (mean_arr.num_vals < static_cast<size_t>(PROP_DIM) ||
        std_arr.num_vals  < static_cast<size_t>(PROP_DIM)) {
        throw std::runtime_error("[State_Zx] normalizer size < 96");
    }
    const float* pm = mean_arr.data<float>();
    const float* ps = std_arr.data<float>();
    for (int i = 0; i < PROP_DIM; ++i) {
        g_mean[i] = pm[i];
        g_std[i] = ps[i];
    }
    g_eps = 0.01f;
    if (npz.count("eps")) {
        const cnpy::NpyArray eps_arr = npz["eps"];
        if (eps_arr.word_size == 8) {
            g_eps = static_cast<float>(eps_arr.data<double>()[0]);
        } else if (eps_arr.word_size == 4) {
            g_eps = eps_arr.data<float>()[0];
        }
    }
    g_norm_loaded = true;
    spdlog::info("[State_Zx] normalizer loaded (eps={}, mean[0]={:.4f}, std[0]={:.4f})",
                 g_eps, g_mean[0], g_std[0]);
}

} // anonymous namespace

// ============================================================================
// 深度共享内存
// ============================================================================
bool State_Zx::AttachDepth(const std::string& name)
{
    DetachDepth();
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        spdlog::warn("[State_Zx] depth shm '{}' not found; feeding invalid depth (1.0).", name);
        return false;
    }
    g_depth_bytes = DEPTH_FRAME_DIM * sizeof(float);
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        spdlog::warn("[State_Zx] mmap depth shm failed; feeding invalid depth (1.0).");
        return false;
    }
    g_depth_shm = static_cast<float*>(p);
    g_hist_filled = false;
    g_last_step = 0;
    spdlog::info("[State_Zx] attached depth shm '{}' ({}x{} float32).", name, DEPTH_W, DEPTH_H);
    return true;
}

void State_Zx::DetachDepth()
{
    if (g_depth_shm) {
        munmap(g_depth_shm, g_depth_bytes);
        g_depth_shm = nullptr;
    }
}

// ============================================================================
// 观测项: zx_proprio (96)
//   P = [velocity_command(3) | projected_gravity(3) | base_ang_vel(3)
//        | joint_pos_rel(29) | joint_vel(29) | last_action(29)]
//   Pn = (P - mean[:96]) / (std[:96] + eps)
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(zx_proprio)
{
    (void)params;
    auto& d = env->robot->data;

    std::vector<float> P(PROP_DIM, 0.0f);

    // [0,3) velocity_command（期望值，机体系）
    {
        float vx = 0.0f, vy = 0.0f, wz = 0.0f;
        CurrentZxCommand(env, vx, vy, wz);
        P[0] = vx; P[1] = vy; P[2] = wz;
    }

    // [3,6) projected_gravity（pelvis 系；直立约 [0,0,-1]）
    for (int i = 0; i < 3; ++i) P[3 + i] = d.projected_gravity_b[i];
    // [6,9) base_ang_vel（pelvis 系）
    for (int i = 0; i < 3; ++i) P[6 + i] = d.root_ang_vel_b[i];
    // [9,38) joint_pos_rel（policy 顺序）
    for (int i = 0; i < NUM_DOF; ++i) P[9 + i] = d.joint_pos[i] - d.default_joint_pos[i];
    // [38,67) joint_vel（policy 顺序）
    for (int i = 0; i < NUM_DOF; ++i) P[38 + i] = d.joint_vel[i];
    // [67,96) last_action（上一步 actor 原始输出，policy 顺序；reset 后为 0）
    {
        auto last = env->action_manager->action();
        for (int i = 0; i < NUM_DOF; ++i) {
            P[67 + i] = (i < static_cast<int>(last.size())) ? last[i] : 0.0f;
        }
    }

    // 归一化（eps 为 float32）
    std::vector<float> Pn(PROP_DIM);
    for (int i = 0; i < PROP_DIM; ++i) {
        Pn[i] = (P[i] - g_mean[i]) / (g_std[i] + g_eps);
    }
    return Pn;
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// 观测项: zx_depth_feature (64)
//   每 20 ms 策略步推一次 4 帧历史（不看相机是否换了新帧）：
//     首步 / reset: history = [D,D,D,D]
//     之后:         history = [h1,h2,h3,D]
//   D = 预处理后的单帧（0.3<=Z<=3.0 -> (Z-0.3)/2.7，其余填 1.0），32x48 行优先
//   encoder 输入 NCHW：offset (t*32+v)*48+u，t=0 最旧
// ============================================================================
namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(zx_depth_feature)
{
    (void)params;

    // 1) 读原始米制深度（无 shm 时按无效填）
    if (g_depth_shm) {
        std::memcpy(g_raw.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw.begin(), g_raw.end(), DEPTH_FAR);
    }

    // 2) 确定性预处理：有效 -> (Z-0.3)/2.7；零/负/NaN/Inf/过近/过远 -> 1.0
    float dmin = 1e9f, dsum = 0.0f;
    int n_far = 0;
    for (size_t i = 0; i < DEPTH_FRAME_DIM; ++i) {
        const float z = g_raw[i];
        const bool valid = std::isfinite(z) && z >= Z_MIN && z <= Z_MAX;
        g_frame[i] = g_disable_depth ? 1.0f : (valid ? (z - Z_MIN) / (Z_MAX - Z_MIN) : 1.0f);
        if (valid) {
            dmin = std::min(dmin, z);
            dsum += z;
        } else {
            ++n_far;
        }
    }
    const float n_valid = static_cast<float>(DEPTH_FRAME_DIM - n_far);
    g_depth_min.store(n_far < static_cast<int>(DEPTH_FRAME_DIM) ? dmin : 0.0f);
    g_depth_mean.store(n_valid > 0.0f ? dsum / n_valid : 0.0f);
    g_depth_far_frac.store(static_cast<float>(n_far) / static_cast<float>(DEPTH_FRAME_DIM));

    // 3) 深度历史（跟随 50 Hz 策略步；episode_length 每步 +1，reset 归零）
    const long ep = env->episode_length.load();
    if (ep == 0) {
        // 构造探测 / reset：清空历史，返回 4 份当前帧（不推进持久历史）
        g_hist_filled = false;
        g_last_step = 0;
    } else if (g_last_step != ep) {
        g_last_step = ep;
        if (!g_hist_filled) {
            for (int t = 0; t < DEPTH_HIST; ++t) {
                std::memcpy(g_hist.data() + t * DEPTH_FRAME_DIM, g_frame.data(),
                            DEPTH_FRAME_DIM * sizeof(float));
            }
            g_hist_filled = true;
        } else {
            std::memmove(g_hist.data(), g_hist.data() + DEPTH_FRAME_DIM,
                         (DEPTH_HIST - 1) * DEPTH_FRAME_DIM * sizeof(float));
            std::memcpy(g_hist.data() + (DEPTH_HIST - 1) * DEPTH_FRAME_DIM, g_frame.data(),
                        DEPTH_FRAME_DIM * sizeof(float));
        }
    }

    // 4) 编码器 -> F(64)
    if (!g_encoder) {
        return std::vector<float>(FEAT_DIM, 0.0f);
    }

    std::vector<float> enc_in(DEPTH_HIST * DEPTH_FRAME_DIM, 1.0f);
    if (ep == 0) {
        for (int t = 0; t < DEPTH_HIST; ++t) {
            std::memcpy(enc_in.data() + t * DEPTH_FRAME_DIM, g_frame.data(),
                        DEPTH_FRAME_DIM * sizeof(float));
        }
    } else {
        enc_in = g_hist;
    }

    auto feat = g_encoder->act({{"input", enc_in}});
    if (static_cast<int>(feat.size()) < FEAT_DIM) {
        feat.resize(FEAT_DIM, 0.0f);
    } else {
        feat.resize(FEAT_DIM);
    }
    return feat;
}

} // namespace mdp
} // namespace isaaclab

// ============================================================================
// State_Zx 实现
// ============================================================================
State_Zx::State_Zx(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    // 归一化统计量（必须在 env 构造之前加载：构造期 ObservationManager 会探测一次观测）
    LoadNormalizer((policy_dir / "exported" / "policy_normalizer.npz").string());

    // 深度编码器（0-depth.onnx: input[1,4,32,48] -> output[1,64]）
    g_encoder = std::make_unique<isaaclab::OrtRunner>(
        (policy_dir / "exported" / "0-depth.onnx").string());

    // 运行期配置
    g_shm_name = cfg["depth_shm"] ? cfg["depth_shm"].as<std::string>() : "zx_depth_shm";
    g_disable_depth = cfg["disable_depth"] ? cfg["disable_depth"].as<bool>() : false;
    if (g_disable_depth) {
        spdlog::warn("[State_Zx] disable_depth=true -> feeding all-invalid depth (A/B test)");
    }

    const std::string cmd_mode = cfg["command_mode"]
        ? cfg["command_mode"].as<std::string>() : "const";
    g_cmd_const = (cmd_mode != "stick");
    if (cfg["const_vx"]) g_cmd_vx = cfg["const_vx"].as<float>();
    if (cfg["const_vy"]) g_cmd_vy = cfg["const_vy"].as<float>();
    if (cfg["const_wz"]) g_cmd_wz = cfg["const_wz"].as<float>();
    g_hold_until_command = cfg["hold_until_command"]
        ? cfg["hold_until_command"].as<bool>() : false;
    if (g_cmd_const) {
        spdlog::info("[State_Zx] command_mode={} const=[{:.2f},{:.2f},{:.2f}] depth_shm={}",
                     cmd_mode, g_cmd_vx, g_cmd_vy, g_cmd_wz, g_shm_name);
    } else {
        spdlog::info("[State_Zx] command_mode={} (keyboard/joystick) depth_shm={}",
                     cmd_mode, g_shm_name);
    }

    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
        FSMState::lowstate);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string()), articulation);

    // 策略（actor.onnx: input[1,160] -> output[1,29]）
    env->alg = std::make_unique<isaaclab::OrtRunner>(
        (policy_dir / "exported" / "actor.onnx").string());

    // 安全检测：倾角超限 -> Passive（默认关闭：翻越时倾角大，config 里显式打开）
    const float bad_limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 0.0f;
    if (bad_limit > 0.0f) {
        registered_checks.emplace_back(
            std::make_pair(
                [this, bad_limit]() -> bool {
                    return isaaclab::mdp::bad_orientation(env.get(), bad_limit);
                },
                FSMStringMap.right.at("Passive")));
        spdlog::info("[State_Zx] bad_orientation check enabled (limit={:.2f} rad)", bad_limit);
    } else {
        spdlog::info("[State_Zx] bad_orientation check DISABLED (limit={})", bad_limit);
    }
}

void State_Zx::enter()
{
    AttachDepth(g_shm_name);
    g_hist_filled = false;
    g_last_step = 0;
    FSMState::reset_joystick_request.store(true);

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
    // Seed the processed action and the LowCmd q targets with the policy default
    // pose BEFORE the gains become active.  Otherwise the first LowCmd the
    // simulator sees has kp>0 but q=0, which kicks the robot toward straight
    // legs while the policy waits for its first 20 ms sim tick (the same race
    // State_Llp guards against).
    {
        std::vector<float> zero_action(env->robot->data.joint_ids_map.size(), 0.0f);
        env->action_manager->process_action(zero_action);
        const auto& map = env->robot->data.joint_ids_map;
        for (size_t i = 0; i < map.size(); ++i) {
            lowcmd->msg_.motor_cmd()[static_cast<int>(map[i])].q() =
                env->robot->data.default_joint_pos[i];
        }
    }

    // 启动前自检：观测维度必须是 160
    {
        auto obs = env->observation_manager->compute();
        if (obs.count("input")) {
            const size_t dim = obs["input"].size();
            if (dim == static_cast<size_t>(OBS_DIM)) {
                spdlog::info("[State_Zx] obs dim OK: {}", dim);
            } else {
                spdlog::error("[State_Zx] obs dim {} != {}, check deploy.yaml term order!",
                              dim, OBS_DIM);
            }
        }
    }

    // stick + hold_until_command: keep q0 until a non-zero command arrives.
    g_zx_policy_started.store(g_cmd_const || !g_hold_until_command);
    spdlog::info("[State_Zx] entered: depth shm '{}', cmd {}; {}",
                 g_shm_name, g_cmd_const ? "const" : "stick",
                 (g_cmd_const || !g_hold_until_command)
                     ? "policy active"
                     : "holding q0 until non-zero velocity command");

    policy_thread_running = true;
    policy_thread = std::thread([this] {
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        // For stick mode, do not run the policy at all until the user commands a
        // non-zero velocity.  The FSM run() keeps writing the seeded q0 target,
        // so the robot stays at the Zx start pose instead of creeping forward.
        while (policy_thread_running && !g_zx_policy_started.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!policy_thread_running) return;
        auto next = clock::now() + dt;
        const uint32_t step_ms = static_cast<uint32_t>(
            std::lround(env->step_dt * 1000.0));
        auto read_sim_tick = [&]() -> uint32_t {
            std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
            return FSMState::lowstate->msg_.tick();
        };
        uint32_t next_tick = 0;
        if (sim2real::diag.sim_time_sync) {
            const uint32_t now_tick = read_sim_tick();
            next_tick = (now_tick / step_ms + 1) * step_ms;
        }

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
            }
            auto t0 = clock::now();
            try {
                env->step();
            } catch (const std::exception& e) {
                spdlog::error("[State_Zx] policy step error: {}", e.what());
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
                // 固定节拍：落后就丢弃错过的节拍，不补跑
                auto now = clock::now();
                if (next < now) next = now;
                std::this_thread::sleep_until(next);
                next += dt;
            }
        }
    });
}

void State_Zx::run()
{
    auto action = env->action_manager->processed_actions();
    const auto& map = env->robot->data.joint_ids_map;
    for (size_t i = 0; i < map.size(); ++i) {
        lowcmd->msg_.motor_cmd()[map[i]].q() = action[i];
    }

    // Check the command every FSM tick (1 kHz).  While holding, the first
    // non-zero command releases the policy thread.
    float vx = 0.0f, vy = 0.0f, wz = 0.0f;
    CurrentZxCommand(env.get(), vx, vy, wz);
    if (!g_zx_policy_started.load() &&
        (std::fabs(vx) > 1e-3f || std::fabs(vy) > 1e-3f || std::fabs(wz) > 1e-3f)) {
        g_zx_policy_started.store(true);
        spdlog::info("[State_Zx] non-zero command ({:.2f},{:.2f},{:.2f}) -> policy start",
                     vx, vy, wz);
    }

    static int dbg_cnt = 0;
    if ((++dbg_cnt % 100) == 0) {
        const auto& av = env->robot->data.root_ang_vel_b;
        float amax = 0.0f;
        for (float a : action) amax = std::max(amax, std::fabs(a));
        spdlog::info("[State_Zx] hz={:.1f} depth={} cmd=({:.2f},{:.2f},{:.2f}) | "
                     "|a|max={:.2f} angvel={:.2f} | depth min={:.2f} mean={:.2f} invalid={:.2f}",
                     g_policy_hz.load(), (g_depth_shm ? 1 : 0),
                     vx, vy, wz,
                     amax, std::sqrt(av[0] * av[0] + av[1] * av[1] + av[2] * av[2]),
                     g_depth_min.load(), g_depth_mean.load(), g_depth_far_frac.load());
    }
}

void State_Zx::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    DetachDepth();
}
