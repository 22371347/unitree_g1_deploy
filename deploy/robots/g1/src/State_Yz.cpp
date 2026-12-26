#include "State_Yz.h"

#include "unitree_articulation.h"
#include "isaaclab/algorithms/algorithms.h"
#include "PhpDepthPreprocess.h"

#include <cnpy.h>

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
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace
{
constexpr int    NUM_DOF = 29;
constexpr int    DEPTH_W = 106;
constexpr int    DEPTH_H = 60;
constexpr size_t RAW_FRAME_DIM = static_cast<size_t>(DEPTH_W) * DEPTH_H;  // 6360
constexpr size_t OUT_FRAME_DIM =
    static_cast<size_t>(php_depth::OUT_W) * php_depth::OUT_H;              // 5046
constexpr float  DEPTH_FAR = 3.0f;
constexpr float  DEPTH_GAIN_DEFAULT = 1.05f;

// ---- 11C_lowcmd_controller.py 的固定控制参数（SDK/硬件关节序）----
constexpr double KP[NUM_DOF] = {
    40.17923863450712, 99.09842777666111, 40.17923863450712, 99.09842777666111,
    28.50124619574858, 28.50124619574858,
    40.17923863450712, 99.09842777666111, 40.17923863450712, 99.09842777666111,
    28.50124619574858, 28.50124619574858,
    40.17923863450712, 28.50124619574858, 28.50124619574858,
    14.25062309787429, 14.25062309787429, 14.25062309787429, 14.25062309787429,
    14.25062309787429, 16.77832748089279, 16.77832748089279,
    14.25062309787429, 14.25062309787429, 14.25062309787429, 14.25062309787429,
    14.25062309787429, 16.77832748089279, 16.77832748089279};
constexpr double KD[NUM_DOF] = {
    2.557889775413375, 6.308801853496639, 2.557889775413375, 6.308801853496639,
    1.814445686584846, 1.814445686584846,
    2.557889775413375, 6.308801853496639, 2.557889775413375, 6.308801853496639,
    1.814445686584846, 1.814445686584846,
    2.557889775413375, 1.814445686584846, 1.814445686584846,
    0.907222843292423, 0.907222843292423, 0.907222843292423, 0.907222843292423,
    0.907222843292423, 1.06814150219, 1.06814150219,
    0.907222843292423, 0.907222843292423, 0.907222843292423, 0.907222843292423,
    0.907222843292423, 1.06814150219, 1.06814150219};
constexpr double LOW_LIMIT[NUM_DOF] = {
    -2.5, -2.0, -2.5, 0.0, -0.9, -0.5,
    -2.5, -2.0, -2.5, 0.0, -0.9, -0.5,
    -2.5, -0.5, -0.5,
    -2.5, -1.5, -2.0, 0.0, -1.5, -1.5, -1.5,
    -2.5, -1.5, -2.0, 0.0, -1.5, -1.5, -1.5};
constexpr double HIGH_LIMIT[NUM_DOF] = {
    2.5, 2.0, 2.5, 2.8, 0.6, 0.5,
    2.5, 2.0, 2.5, 2.8, 0.6, 0.5,
    2.5, 0.5, 0.5,
    2.5, 1.5, 2.0, 2.5, 1.5, 1.5, 1.5,
    2.5, 1.5, 2.0, 2.5, 1.5, 1.5, 1.5};
constexpr double EFFORT[NUM_DOF] = {
    88, 139, 88, 139, 35, 35,
    88, 139, 88, 139, 35, 35,
    88, 35, 35,
    25, 25, 25, 25, 25, 5, 5,
    25, 25, 25, 25, 25, 5, 5};
constexpr double DEFAULT_Q[NUM_DOF] = {
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0};

// ---- feedback.npz 表 ----
constexpr int FB_LEN = 2200;
constexpr int FB_OBS = 64;
constexpr int FB_REF = 65;
std::vector<float>  g_K;       // [FB_LEN * 29 * 64]
std::vector<double> g_ref;     // [FB_LEN * 65]
std::vector<float>  g_fb_target;  // [FB_LEN * 29]（weight=0 时未用，保留校验）
bool g_fb_loaded = false;

// ---- 深度共享内存 / 帧处理（106x60 原始平面 z）----
std::string        g_shm_name = "yz_depth_shm";
float*             g_depth_shm = nullptr;
size_t             g_depth_bytes = 0;
std::vector<float> g_raw_frame(RAW_FRAME_DIM, DEPTH_FAR);
std::vector<float> g_last_raw(RAW_FRAME_DIM, -1.0f);
std::deque<std::vector<float>> g_raw_hist;   // 最近 N 个相机帧
std::vector<float> g_z60(RAW_FRAME_DIM, DEPTH_FAR);        // 中值*gain clip(0,3)
std::vector<float> g_depth_norm(OUT_FRAME_DIM, 0.5f);      // 58x87 归一化深度
bool  g_dist_valid = false;
float g_dist = 0.0f;
std::vector<float> g_roi_vals;
std::vector<float> g_med9;

// 仿真就绪握手（与 State_Llp/State_Depth52000 共用 sim shm 名）
uint32_t* g_policy_ready_shm = nullptr;
constexpr size_t POLICY_READY_BYTES = sizeof(uint32_t);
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
    if (g_policy_ready_shm) {
        munmap(g_policy_ready_shm, POLICY_READY_BYTES);
        g_policy_ready_shm = nullptr;
    }
}

inline double ClampD(double v, double lo, double hi)
{
    return std::max(lo, std::min(hi, v));
}

inline double YawDegFromQuat(const Eigen::Quaternionf& q)
{
    const double w = q.w(), x = q.x(), y = q.y(), z = q.z();
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)) * 180.0 / M_PI;
}

// numpy percentile(linear)
double Percentile(std::vector<float>& v, double p)
{
    if (v.empty()) return 0.0;
    const double pos = p * (static_cast<double>(v.size()) - 1.0);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const float vlo = v[lo];
    float vhi = vlo;
    if (hi != lo) {
        std::nth_element(v.begin(), v.begin() + hi, v.end());
        vhi = v[hi];
    }
    return static_cast<double>(vlo) + (static_cast<double>(vhi) - vlo) * frac;
}

// 由 g_z60 计算前方距离：3x3 中值 -> ROI rows 24:42, cols 28:78 ->
// 有效像素 [0.3,3.0] 且 >=20 个 -> 10 分位（否则无效）。
void ComputeFrontDistance()
{
    g_roi_vals.clear();
    g_roi_vals.reserve(18 * 50);
    for (int y = 24; y < 42; ++y) {
        for (int x = 28; x < 78; ++x) {
            float v[9];
            int k = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int yy = std::clamp(y + dy, 0, DEPTH_H - 1);
                    const int xx = std::clamp(x + dx, 0, DEPTH_W - 1);
                    v[k++] = g_z60[static_cast<size_t>(yy) * DEPTH_W + xx];
                }
            }
            std::sort(v, v + 9);
            const float med = v[4];
            if (std::isfinite(med) && med >= 0.3f && med <= 3.0f) {
                g_roi_vals.push_back(med);
            }
        }
    }
    if (g_roi_vals.size() < 20) {
        g_dist_valid = false;
        g_dist = 0.0f;
        return;
    }
    g_dist_valid = true;
    g_dist = static_cast<float>(Percentile(g_roi_vals, 0.10));
}

void LoadFeedbackTable(const std::string& path)
{
    cnpy::npz_t npz = cnpy::npz_load(path);
    if (!npz.count("K") || !npz.count("ref")) {
        throw std::runtime_error("[State_Yz] feedback.npz missing K/ref: " + path);
    }
    const cnpy::NpyArray Karr = npz["K"];
    const cnpy::NpyArray Rarr = npz["ref"];
    if (Karr.num_vals != static_cast<size_t>(FB_LEN) * NUM_DOF * FB_OBS ||
        Rarr.num_vals != static_cast<size_t>(FB_LEN) * FB_REF) {
        throw std::runtime_error("[State_Yz] feedback.npz unexpected sizes");
    }
    g_K.resize(Karr.num_vals);
    if (Karr.word_size == 4) {
        std::memcpy(g_K.data(), Karr.data<float>(), g_K.size() * sizeof(float));
    } else {
        const double* pd = Karr.data<double>();
        for (size_t i = 0; i < g_K.size(); ++i) g_K[i] = static_cast<float>(pd[i]);
    }
    for (float& v : g_K) v = std::clamp(v, -10.0f, 10.0f);

    g_ref.resize(Rarr.num_vals);
    if (Rarr.word_size == 8) {
        std::memcpy(g_ref.data(), Rarr.data<double>(), g_ref.size() * sizeof(double));
    } else {
        const float* pf = Rarr.data<float>();
        for (size_t i = 0; i < g_ref.size(); ++i) g_ref[i] = static_cast<double>(pf[i]);
    }
    if (npz.count("target")) {
        const cnpy::NpyArray Tarr = npz["target"];
        if (Tarr.num_vals == static_cast<size_t>(FB_LEN) * NUM_DOF) {
            g_fb_target.resize(Tarr.num_vals);
            if (Tarr.word_size == 4) {
                std::memcpy(g_fb_target.data(), Tarr.data<float>(),
                            g_fb_target.size() * sizeof(float));
            } else {
                const double* pd = Tarr.data<double>();
                for (size_t i = 0; i < g_fb_target.size(); ++i)
                    g_fb_target[i] = static_cast<float>(pd[i]);
            }
        }
    }
    g_fb_loaded = true;
}

// ---- 深度帧处理（新相机帧入环 -> 中值 -> 增益/clip -> 预处理 + dist）----
void UpdateDepthFromShm(float gain, int median_frames)
{
    if (!g_depth_shm) {
        g_raw_hist.clear();
        g_dist_valid = false;
        std::fill(g_z60.begin(), g_z60.end(), DEPTH_FAR);
        std::fill(g_depth_norm.begin(), g_depth_norm.end(), 0.5f);
        return;
    }
    std::memcpy(g_raw_frame.data(), g_depth_shm, g_depth_bytes);
    // 无效值统一为 far，避免中值被 NaN 污染
    for (size_t i = 0; i < RAW_FRAME_DIM; ++i) {
        float v = g_raw_frame[i];
        if (!std::isfinite(v) || v <= 0.0f) v = DEPTH_FAR;
        g_raw_frame[i] = v;
    }
    if (g_raw_hist.empty() || g_raw_frame != g_last_raw) {
        g_raw_hist.push_back(g_raw_frame);
        const size_t max_n = static_cast<size_t>(std::max(1, median_frames));
        while (g_raw_hist.size() > max_n) g_raw_hist.pop_front();
        g_last_raw = g_raw_frame;
    }
    if (g_raw_hist.empty()) return;
    const size_t n = g_raw_hist.size();
    if (n == 1) {
        for (size_t i = 0; i < RAW_FRAME_DIM; ++i)
            g_z60[i] = std::clamp(g_raw_hist[0][i] * gain, 0.0f, DEPTH_FAR);
    } else if (n == 2) {
        for (size_t i = 0; i < RAW_FRAME_DIM; ++i) {
            const float a = g_raw_hist[0][i], b = g_raw_hist[1][i];
            g_z60[i] = std::clamp(0.5f * (a + b) * gain, 0.0f, DEPTH_FAR);
        }
    } else {
        for (size_t i = 0; i < RAW_FRAME_DIM; ++i) {
            float v[3] = {g_raw_hist[0][i], g_raw_hist[1][i], g_raw_hist[2][i]};
            if (v[0] > v[1]) std::swap(v[0], v[1]);
            if (v[1] > v[2]) std::swap(v[1], v[2]);
            if (v[0] > v[1]) std::swap(v[0], v[1]);
            g_z60[i] = std::clamp(v[1] * gain, 0.0f, DEPTH_FAR);
        }
    }
    ComputeFrontDistance();
    // yz preprocess_depth_z(raw, gaussian_blur=(3,1.0))：crop 后 blur 再 resize
    php_depth::preprocess_depth(g_z60, g_depth_norm, /*apply_gaussian_blur=*/true);
}

} // anonymous namespace

// ============================================================================
// State_Yz::Impl
// ============================================================================
struct State_Yz::Impl
{
    std::unique_ptr<isaaclab::OrtRunner> walk;
    std::unique_ptr<isaaclab::OrtRunner> climb;
    std::shared_ptr<unitree::BaseArticulation<LowState_t::SharedPtr>> art;

    // ---- config ----
    float gate = 0.85f;
    int   climb_steps = 100;
    float depth_gain = DEPTH_GAIN_DEFAULT;
    int   depth_median = 3;
    int   depth_delay_frames = 0;
    float walk_gait[3] = {0.4f, 0.4f, 0.583333f};
    float climb_gait[3] = {0.4f, 0.4f, 0.583333f};
    float gain_early = 0.7f;
    float gain_late = 0.4f;
    float effort_fraction = 0.8f;
    bool  has_heading_target = false;
    float heading_target = 0.0f;

    // ---- runtime ----
    bool running = false;
    std::vector<float> last_action;   // 29
    std::vector<float> desired;       // 29
    std::vector<float> target;        // 29
    std::vector<float> cmd_q;         // 29
    std::vector<float> cmd_tau;       // 29
    bool active = false;
    int  remaining = 0;
    long tick = 0;
    long control_tick = 0;
    std::deque<float> dist_buf;
    std::vector<long> events;
    double heading_integral = 0.0;
    std::chrono::steady_clock::time_point next_ctrl;
    bool policy_ready_set = false;
    bool sim_sync = false;
    bool sim_sync_initialized = false;
    double next_ctrl_sim = 0.0;

    // depth delay ring（按策略步）
    struct DepthSnap {
        std::vector<float> depth;
        bool dist_valid = false;
        float dist = 0.0f;
    };
    std::deque<DepthSnap> depth_ring;

    std::vector<float> obs96;
    std::vector<float> act_out;
    std::vector<float> q_buf;
    std::vector<float> dq_buf;
    // 遥测
    int detect_errors = 0;
    std::chrono::steady_clock::time_point last_policy_time;
    double hz_acc = 0.0;
    int hz_n = 0;
    double policy_hz = 0.0;
    double max_abs_ff = 0.0;
    double max_abs_action = 0.0;

    // ---- 内部方法 ----
    // yz 训练/回归的 LowState 来自 torso_link（course.mjb: d.xquat[b.torso]），
    // 而 Unitree LowState 的 IMU 在 C++ 仿真/实机上对应 pelvis。用腰三关节把
    // pelvis 姿态链接到 torso，gravity 与反馈四元数都必须用 torso 系。
    Eigen::Quaternionf TorsoQuat() const
    {
        const auto& d = art->data;
        Eigen::Quaternionf q = d.root_quat_w;
        q = q * Eigen::Quaternionf(Eigen::AngleAxisf(
                d.joint_pos[12], Eigen::Vector3f::UnitZ()));
        q = q * Eigen::Quaternionf(Eigen::AngleAxisf(
                d.joint_pos[13], Eigen::Vector3f::UnitX()));
        q = q * Eigen::Quaternionf(Eigen::AngleAxisf(
                d.joint_pos[14], Eigen::Vector3f::UnitY()));
        return q.normalized();
    }

    double HeadingTrim(double yaw, double target_deg, float dt = 0.02f)
    {
        const double kp = 0.020, ki = 0.001, bias = -0.12;
        double x = ClampD(target_deg, -15.0, 15.0) - 6.0 - yaw + 180.0;
        double m = std::fmod(x, 360.0);
        if (m < 0) m += 360.0;
        const double error = m - 180.0;
        heading_integral = ClampD(heading_integral + ki * error * dt, -0.25, 0.25);
        return ClampD(bias + heading_integral + kp * error, -0.25, 0.25);
    }

    // feedback.py: tracking(i, st, des, gain, weight=0)
    void ApplyTracking(long i, std::vector<float>& des, double gain)
    {
        if (!g_fb_loaded) return;
        long idx = std::clamp<long>(i, 0, FB_LEN - 1);
        const double* r = &g_ref[static_cast<size_t>(idx) * FB_REF];
        const float* K = &g_K[static_cast<size_t>(idx) * NUM_DOF * FB_OBS];
        const Eigen::Quaternionf q = TorsoQuat();
        const double qr[4] = {r[0], r[1], r[2], r[3]};
        const double qv[4] = {q.w(), q.x(), q.y(), q.z()};
        const double dot = qr[0] * qv[0] + qr[1] * qv[1] + qr[2] * qv[2] + qr[3] * qv[3];
        const double sgn = (dot > 0.0) ? 1.0 : ((dot < 0.0) ? -1.0 : 0.0);
        double err[3];
        err[0] = 2.0 * (qr[0] * qv[1] - qv[0] * qr[1] -
                        (qr[2] * qv[3] - qr[3] * qv[2])) * sgn;
        err[1] = 2.0 * (qr[0] * qv[2] - qv[0] * qr[2] -
                        (qr[3] * qv[1] - qr[1] * qv[3])) * sgn;
        err[2] = 2.0 * (qr[0] * qv[3] - qv[0] * qr[3] -
                        (qr[1] * qv[2] - qr[2] * qv[1])) * sgn;
        double obs[FB_OBS];
        obs[0] = err[0]; obs[1] = err[1]; obs[2] = err[2];
        const auto& d = art->data;
        for (int j = 0; j < NUM_DOF; ++j)
            obs[3 + j] = static_cast<double>(d.joint_pos[j]) - r[4 + j];
        for (int j = 0; j < 3; ++j)
            obs[32 + j] = static_cast<double>(d.root_ang_vel_b[j]) - r[33 + j];
        for (int j = 0; j < NUM_DOF; ++j)
            obs[35 + j] = static_cast<double>(d.joint_vel[j]) - r[36 + j];
        for (int j = 0; j < NUM_DOF; ++j) {
            double acc = 0.0;
            const float* Kj = K + static_cast<size_t>(j) * FB_OBS;
            for (int k = 0; k < FB_OBS; ++k) acc += static_cast<double>(Kj[k]) * obs[k];
            const double corr = ClampD(gain * acc, -0.2, 0.2);
            des[j] = static_cast<float>(static_cast<double>(des[j]) - corr);
        }
    }

    void EvalPolicy(isaaclab::OrtRunner& runner, const float gait[3],
                    const std::vector<float>* depth, std::vector<float>& out)
    {
        const auto& d = art->data;
        obs96.resize(96);
        const Eigen::Vector3f gravity =
            TorsoQuat().conjugate() * Eigen::Vector3f(0.0f, 0.0f, -1.0f);
        for (int i = 0; i < 3; ++i) obs96[i] = gravity[i];
        for (int i = 0; i < 3; ++i) obs96[3 + i] = d.root_ang_vel_b[i];
        for (int i = 0; i < NUM_DOF; ++i)
            obs96[6 + i] = static_cast<float>(d.joint_pos[i] - DEFAULT_Q[i]);
        for (int i = 0; i < NUM_DOF; ++i)
            obs96[35 + i] = d.joint_vel[i];
        for (int i = 0; i < NUM_DOF; ++i)
            obs96[64 + i] = last_action[i];
        obs96[93] = gait[0];
        obs96[94] = gait[1];
        obs96[95] = gait[2];
        std::unordered_map<std::string, std::vector<float>> inputs;
        inputs["obs"] = obs96;
        inputs["student_depth"] = *depth;
        out = runner.act(inputs);
    }

    void PolicyUpdate()
    {
        UpdateDepthFromShm(depth_gain, depth_median);

        const std::vector<float>* depth_ptr = &g_depth_norm;
        bool dist_valid = g_dist_valid;
        float dist = g_dist;
        if (depth_delay_frames > 0) {
            DepthSnap snap;
            snap.depth = g_depth_norm;
            snap.dist_valid = g_dist_valid;
            snap.dist = g_dist;
            depth_ring.push_back(std::move(snap));
            while (static_cast<int>(depth_ring.size()) > depth_delay_frames + 1)
                depth_ring.pop_front();
            const DepthSnap& s = depth_ring.front();
            depth_ptr = &s.depth;
            dist_valid = s.dist_valid;
            dist = s.dist;
        }

        // ---- AutoCore.update 的切换逻辑 ----
        if (remaining == 0) {
            if (dist_valid && dist >= 0.3f && dist <= gate) {
                dist_buf.push_back(dist);
                while (dist_buf.size() > 3) dist_buf.pop_front();
            } else {
                dist_buf.clear();
            }
            if (dist_buf.size() == 3) {
                float mn = dist_buf[0], mx = dist_buf[0];
                for (float v : dist_buf) { mn = std::min(mn, v); mx = std::max(mx, v); }
                if (mx - mn <= 0.08f) {
                    events.push_back(tick);
                    remaining = climb_steps;
                    dist_buf.clear();
                    spdlog::info("[State_Yz] vault trigger: events={} dist={:.3f} tick={}",
                                 events.size(), dist, tick);
                }
            }
        }
        active = remaining > 0;

        // ---- 策略推理（walk / climb）----
        isaaclab::OrtRunner& pol = active ? *climb : *walk;
        const float* gait = active ? climb_gait : walk_gait;
        try {
            EvalPolicy(pol, gait, depth_ptr, act_out);
        } catch (const std::exception& e) {
            spdlog::error("[State_Yz] policy inference error: {}", e.what());
            detect_errors++;
            if (detect_errors >= 3) running = false;
            return;
        }
        if (act_out.size() != static_cast<size_t>(NUM_DOF)) {
            spdlog::error("[State_Yz] policy output size {} != {}", act_out.size(), NUM_DOF);
            detect_errors++;
            if (detect_errors >= 3) running = false;
            return;
        }
        detect_errors = 0;
        for (int i = 0; i < NUM_DOF; ++i) {
            const float a = std::isfinite(act_out[i]) ? act_out[i] : 0.0f;
            last_action[i] = a;
            desired[i] = std::clamp(static_cast<float>(DEFAULT_Q[i]) + a, -2.5f, 2.5f);
            max_abs_action = std::max(max_abs_action, static_cast<double>(std::fabs(a)));
        }

        // ---- 航向修正（同 AutoCore.update）----
        const bool heading_cond =
            (has_heading_target || events.size() >= 3) && !active &&
            (events.empty() || events.size() >= 3) && dist_valid && dist > 1.15f;
        if (heading_cond) {
            const double yaw = YawDegFromQuat(TorsoQuat()) -
                               art->data.joint_pos[12] * 180.0 / M_PI;
            const double target_deg = has_heading_target ? heading_target : 0.0;
            desired[12] = static_cast<float>(static_cast<double>(desired[12]) +
                                             HeadingTrim(yaw, target_deg));
        }

        remaining = std::max(0, remaining - 1);
        tick += 1;
        // 遥测：50 Hz 策略步频率
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last_policy_time).count();
        last_policy_time = now;
        if (dt > 1e-6 && dt < 1.0) {
            hz_acc += 1.0 / dt;
            if (++hz_n >= 50) { policy_hz = hz_acc / hz_n; hz_acc = 0.0; hz_n = 0; }
        }
    }

    void CommandTick()
    {
        const long tk = control_tick;
        const long j = tk / 4;
        std::vector<float> des = desired;
        if (!events.empty() && j >= 140 && j < 510) {
            long phase = tk;
            if (events.size() >= 3) {
                phase = std::min<long>(2199, tk + 4L * (406L - events[2]));
            }
            const double gain = (j >= 290) ? gain_late : gain_early;
            ApplyTracking(phase, des, gain);
        }
        const double rate = active ? 100.0 : 20.0;
        const double step = rate * 0.005;
        for (int i = 0; i < NUM_DOF; ++i) {
            const double d = static_cast<double>(des[i]) - target[i];
            target[i] = static_cast<float>(target[i] + ClampD(d, -step, step));
        }
        const double frac = ClampD(effort_fraction, 0.0, 0.8);
        for (int i = 0; i < NUM_DOF; ++i) {
            const double qc = ClampD(target[i], LOW_LIMIT[i], HIGH_LIMIT[i]);
            const double ff = ClampD((target[i] - qc) * KP[i],
                                     -EFFORT[i] * frac, EFFORT[i] * frac);
            cmd_q[i] = static_cast<float>(qc);
            cmd_tau[i] = static_cast<float>(ff);
            max_abs_ff = std::max(max_abs_ff, std::fabs(ff));
        }
    }

    void ControllerTick()
    {
        art->update();   // 读 LowState（硬件序 q/dq/quat/gyro）
        if (control_tick % 4 == 0) {
            PolicyUpdate();
        }
        if (!running) return;
        CommandTick();
        control_tick++;
    }
};

// ============================================================================
// 深度共享内存（静态接口）
// ============================================================================
bool State_Yz::AttachDepth(const std::string& name)
{
    DetachDepth();
    int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        spdlog::warn("[State_Yz] depth shm '{}' not found; feeding strong fog (all 3 m).", name);
        return false;
    }
    g_depth_bytes = RAW_FRAME_DIM * sizeof(float);
    struct stat st{};
    if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) != g_depth_bytes) {
        spdlog::warn("[State_Yz] depth shm '{}' size mismatch (expect {} bytes = {}x{} float32); "
                     "feeding strong fog.", name, g_depth_bytes, DEPTH_W, DEPTH_H);
        ::close(fd);
        return false;
    }
    void* p = mmap(nullptr, g_depth_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    g_depth_shm = static_cast<float*>(p);
    g_raw_hist.clear();
    g_last_raw.assign(RAW_FRAME_DIM, -1.0f);
    g_dist_valid = false;
    g_dist = 0.0f;
    std::fill(g_z60.begin(), g_z60.end(), DEPTH_FAR);
    std::fill(g_depth_norm.begin(), g_depth_norm.end(), 0.5f);
    spdlog::info("[State_Yz] attached depth shm '{}' ({}x{} float32).", name, DEPTH_W, DEPTH_H);
    return true;
}

void State_Yz::DetachDepth()
{
    if (g_depth_shm) {
        munmap(g_depth_shm, g_depth_bytes);
        g_depth_shm = nullptr;
    }
}

// ============================================================================
// State_Yz
// ============================================================================
State_Yz::State_Yz(int state_mode, std::string state_string)
: FSMState(state_mode, state_string), impl(std::make_unique<Impl>())
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    impl->art = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
        FSMState::lowstate);
    impl->art->data.joint_ids_map.resize(NUM_DOF);
    for (int i = 0; i < NUM_DOF; ++i) impl->art->data.joint_ids_map[i] = static_cast<float>(i);
    impl->art->data.joint_pos.resize(NUM_DOF);
    impl->art->data.joint_vel.resize(NUM_DOF);

    g_shm_name = cfg["depth_shm"] ? cfg["depth_shm"].as<std::string>() : "yz_depth_shm";
    if (cfg["gate"]) impl->gate = cfg["gate"].as<float>();
    if (cfg["climb_steps"]) impl->climb_steps = cfg["climb_steps"].as<int>();
    if (cfg["depth_gain"]) impl->depth_gain = cfg["depth_gain"].as<float>();
    if (cfg["depth_median"]) impl->depth_median = cfg["depth_median"].as<int>();
    if (cfg["depth_delay_frames"]) impl->depth_delay_frames = cfg["depth_delay_frames"].as<int>();
    if (cfg["effort_fraction"]) impl->effort_fraction = cfg["effort_fraction"].as<float>();
    if (cfg["feedback_gains"] && cfg["feedback_gains"].IsSequence() &&
        cfg["feedback_gains"].size() == 2) {
        impl->gain_early = cfg["feedback_gains"][0].as<float>();
        impl->gain_late = cfg["feedback_gains"][1].as<float>();
    }
    auto read_gait = [](const YAML::Node& node, float out[3]) {
        if (node && node.IsSequence() && node.size() == 3) {
            for (int i = 0; i < 3; ++i) out[i] = node[i].as<float>();
            return true;
        }
        return false;
    };
    if (!read_gait(cfg["walk_gait"], impl->walk_gait)) {
        impl->walk_gait[0] = 0.4f; impl->walk_gait[1] = 0.4f; impl->walk_gait[2] = 0.583333f;
    }
    if (!read_gait(cfg["climb_gait"], impl->climb_gait)) {
        impl->climb_gait[0] = 0.4f; impl->climb_gait[1] = 0.4f; impl->climb_gait[2] = 0.583333f;
    }
    if (cfg["heading_target_deg"] && !cfg["heading_target_deg"].IsNull()) {
        impl->has_heading_target = true;
        impl->heading_target = cfg["heading_target_deg"].as<float>();
    }

    // 策略 ONNX（obs[1,96] + student_depth[1,1,58,87] -> actions[1,29]）
    impl->walk = std::make_unique<isaaclab::OrtRunner>(
        (policy_dir / "exported" / "walk.onnx").string());
    impl->climb = std::make_unique<isaaclab::OrtRunner>(
        (policy_dir / "exported" / "climb.onnx").string());

    // 反馈表（11C feedback.npz）
    LoadFeedbackTable((policy_dir / "params" / "feedback.npz").string());

    impl->last_action.assign(NUM_DOF, 0.0f);
    impl->desired.assign(NUM_DOF, 0.0f);
    impl->target.assign(NUM_DOF, 0.0f);
    impl->cmd_q.assign(NUM_DOF, 0.0f);
    impl->cmd_tau.assign(NUM_DOF, 0.0f);

    spdlog::info("[State_Yz] loaded walk/climb ONNX + feedback.npz (K={}x{}x{}, ref={}x{}); "
                 "gate={:.2f} steps={} gain={:.2f} median={} gait=({:.2f},{:.2f},{:.3f})",
                 FB_LEN, NUM_DOF, FB_OBS, FB_LEN, FB_REF,
                 impl->gate, impl->climb_steps, impl->depth_gain, impl->depth_median,
                 impl->walk_gait[0], impl->walk_gait[1], impl->walk_gait[2]);

    // 安全检测：倾角超限 -> Passive（默认关闭，config 显式 >0 才启用）
    const float limit = cfg["bad_orientation_limit"]
        ? cfg["bad_orientation_limit"].as<float>() : 0.0f;
    if (limit > 0.0f) {
        registered_checks.emplace_back(
            std::make_pair(
                [this, limit]() -> bool {
                    // 与 policy 的 projected_gravity 同源：yz 训练/回归用 torso_link。
                    const Eigen::Vector3f g =
                        impl->TorsoQuat().conjugate() * Eigen::Vector3f(0.0f, 0.0f, -1.0f);
                    return std::fabs(std::acos(std::clamp(-g[2], -1.0f, 1.0f))) > limit;
                },
                FSMStringMap.right.at("Passive")));
        spdlog::info("[State_Yz] bad_orientation check enabled (limit={:.2f} rad)", limit);
    } else {
        spdlog::info("[State_Yz] bad_orientation check DISABLED (limit={:.2f} rad)", limit);
    }
}

State_Yz::~State_Yz() = default;

void State_Yz::enter()
{
    AttachDepth(g_shm_name);
    AttachPolicyReady();
    if (sim2real::diag.sim_time_sync) {
        AttachSimTime();
        if (g_simtime_shm)
            spdlog::info("[State_Yz] using shared-memory sim clock for timing");
        else
            spdlog::warn("[State_Yz] sim clock shm unavailable; using wall-clock timing");
    }
    impl->policy_ready_set = false;

    // 读当前状态：target 从实测 q 起步，last_action/desired 清零
    impl->art->update();
    impl->last_action.assign(NUM_DOF, 0.0f);
    impl->desired.assign(NUM_DOF, 0.0f);
    impl->target.assign(NUM_DOF, 0.0f);
    impl->cmd_q.assign(NUM_DOF, 0.0f);
    impl->cmd_tau.assign(NUM_DOF, 0.0f);
    for (int i = 0; i < NUM_DOF; ++i) {
        const float q = impl->art->data.joint_pos[i];
        impl->target[i] = q;
        impl->cmd_q[i] = q;
    }
    impl->active = false;
    impl->remaining = 0;
    impl->tick = 0;
    impl->control_tick = 0;
    impl->dist_buf.clear();
    impl->events.clear();
    impl->heading_integral = 0.0;
    impl->depth_ring.clear();
    impl->detect_errors = 0;
    impl->max_abs_ff = 0.0;
    impl->max_abs_action = 0.0;
    impl->hz_acc = 0.0;
    impl->hz_n = 0;
    impl->policy_hz = 0.0;
    impl->last_policy_time = std::chrono::steady_clock::now();
    impl->sim_sync = (sim2real::diag.sim_time_sync && g_simtime_shm != nullptr);
    impl->sim_sync_initialized = false;
    impl->next_ctrl_sim = 0.0;

    auto& cmds = lowcmd->msg_.motor_cmd();
    for (int i = 0; i < NUM_DOF; ++i) {
        cmds[i].mode() = 1;
        cmds[i].q() = impl->cmd_q[i];
        cmds[i].dq() = 0.0f;
        cmds[i].tau() = 0.0f;
        cmds[i].kp() = static_cast<float>(KP[i]);
        cmds[i].kd() = static_cast<float>(KD[i]);
    }

    impl->next_ctrl = std::chrono::steady_clock::now();
    impl->running = true;

    spdlog::info("[State_Yz] entered (depth shm '{}', walk+climb auto, 50Hz policy / 200Hz PD+FF).",
                 g_shm_name);
    spdlog::info("[State_Yz] gait walk=({:.2f},{:.2f},{:.3f}) climb=({:.2f},{:.2f},{:.3f})",
                 impl->walk_gait[0], impl->walk_gait[1], impl->walk_gait[2],
                 impl->climb_gait[0], impl->climb_gait[1], impl->climb_gait[2]);
}

void State_Yz::run()
{
    if (!impl || !impl->running) return;

    if (impl->sim_sync) {
        // 与 training/regression course.py 一样按仿真时间跑 200 Hz。
        const double now_sim = static_cast<double>(*g_simtime_shm);
        if (!impl->sim_sync_initialized) {
            impl->next_ctrl_sim = now_sim;
            impl->sim_sync_initialized = true;
        }
        int guard = 0;
        while (now_sim + 1e-9 >= impl->next_ctrl_sim && guard++ < 4) {
            if (sim2real::diag.wait_fresh_lowstate) {
                WaitLowStateTick(static_cast<uint32_t>(
                    std::llround(impl->next_ctrl_sim * 1000.0)));
            }
            impl->ControllerTick();
            impl->next_ctrl_sim += 0.005;
            if (!impl->running) break;
        }
        if (now_sim > impl->next_ctrl_sim + 0.05) impl->next_ctrl_sim = now_sim;
    } else {
        const auto now = std::chrono::steady_clock::now();
        // 长时间卡顿后不要补跑一长串 200 Hz tick（同 11C 的 next_ctrl 重置）
        if (now - impl->next_ctrl > std::chrono::milliseconds(100)) {
            impl->next_ctrl = now;
        }
        int guard = 0;
        while (now >= impl->next_ctrl && guard++ < 4) {
            impl->ControllerTick();
            impl->next_ctrl += std::chrono::milliseconds(5);
            if (!impl->running) break;
        }
    }

    auto& cmds = lowcmd->msg_.motor_cmd();
    for (int i = 0; i < NUM_DOF; ++i) {
        cmds[i].mode() = 1;
        cmds[i].q() = impl->cmd_q[i];
        cmds[i].dq() = 0.0f;
        cmds[i].tau() = impl->cmd_tau[i];
        cmds[i].kp() = static_cast<float>(KP[i]);
        cmds[i].kd() = static_cast<float>(KD[i]);
    }

    if (!impl->policy_ready_set && g_policy_ready_shm && impl->control_tick > 0) {
        if (*g_policy_ready_shm == 0) *g_policy_ready_shm = 1;
        impl->policy_ready_set = true;
    }

    static int dbg_cnt = 0;
    if ((++dbg_cnt % 100) == 0) {
        float amax = 0.0f;
        for (float a : impl->last_action) amax = std::max(amax, std::fabs(a));
        const char* mode = impl->active ? "climb" : "walk";
        spdlog::info("[State_Yz] hz={:.1f} mode={} tick={} remaining={} events={} dist={:.3f} "
                     "depth={} |a|max={:.2f} |ff|max={:.2f}",
                     impl->policy_hz, mode, impl->tick, impl->remaining,
                     impl->events.size(), g_dist_valid ? g_dist : -1.0f,
                     (g_depth_shm ? 1 : 0), amax, impl->max_abs_ff);
        impl->max_abs_ff = 0.0;
    }
}

void State_Yz::exit()
{
    if (impl) impl->running = false;
    DetachDepth();
    DetachPolicyReady();
    DetachSimTime();
}
