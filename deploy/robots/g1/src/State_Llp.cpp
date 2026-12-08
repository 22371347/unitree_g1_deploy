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
#include <fcntl.h>
#include <random>
#include <spdlog/spdlog.h>
#include <sys/mman.h>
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
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        spdlog::warn("[State_Llp] mmap depth shm failed; feeding max-range depth.");
        return false;
    }
    g_depth_shm = static_cast<float*>(p);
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
    (void)env;
    (void)params;

    if (g_disable_depth) {
        // A/B 测试：喂"全是量程上限"的深度（归一化后全 1.0）
        return std::vector<float>(DEPTH_FRAME_DIM, 1.0f);
    }

    // 拷贝原始米制深度（无 shm 时填量程上限）
    if (g_depth_shm) {
        std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    } else {
        std::fill(g_raw_frame.begin(), g_raw_frame.end(), DEPTH_FAR);
    }

    float scale = 1.0f;
    std::normal_distribution<float> unit_normal(0.0f, 1.0f);
    if (g_depth_noise) {
        // 训练口径：先按距离加高斯噪声 sigma(d)=0.0025+0.01*d，再整帧尺度抖动 ±2.5%
        std::uniform_real_distribution<float> u_scale(0.975f, 1.025f);
        scale = u_scale(g_rng);
    }

    for (size_t i = 0; i < DEPTH_FRAME_DIM; ++i) {
        float d = g_raw_frame[i];
        if (!std::isfinite(d)) d = DEPTH_FAR;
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

    // 安全检测：倾角超限 -> Passive
    const float limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 1.0f;
    registered_checks.emplace_back(
        std::make_pair(
            [this, limit]() -> bool {
                return isaaclab::mdp::bad_orientation(env.get(), limit);
            },
            FSMStringMap.right.at("Passive")));
}

void State_Llp::enter()
{
    AttachDepth(g_shm_name);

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
        while (policy_thread_running) {
            auto t0 = clock::now();
            try {
                env->step();
            } catch (const std::exception& e) {
                spdlog::error("[State_Llp] policy step error: {}", e.what());
                policy_thread_running = false;
                break;
            }
            double inst = std::chrono::duration<double>(t0 - last_t0).count();
            last_t0 = t0;
            if (inst > 1e-6) {
                hz_acc += 1.0 / inst;
                if (++hz_n >= 50) { g_policy_hz.store(hz_acc / hz_n); hz_acc = 0.0; hz_n = 0; }
            }
            // 固定节拍：落后就丢弃错过的节拍，不补跑
            auto now = clock::now();
            if (next < now) next = now;
            std::this_thread::sleep_until(next);
            next += dt;
        }
    });
}

void State_Llp::run()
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
        spdlog::info("[State_Llp] hz={:.1f} depth={} stick=({:.2f},{:.2f},{:.2f}) | "
                     "|a|max={:.2f} angvel={:.2f} | depth min={:.2f} mean={:.2f} far={:.0%} top={:.2f} bot={:.2f}",
                     g_policy_hz.load(), (g_depth_shm ? 1 : 0), ly, lx, rx,
                     amax, std::sqrt(av[0] * av[0] + av[1] * av[1] + av[2] * av[2]),
                     dmin, dsum / static_cast<float>(DEPTH_FRAME_DIM),
                     static_cast<float>(far_n) / static_cast<float>(DEPTH_FRAME_DIM),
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
}
