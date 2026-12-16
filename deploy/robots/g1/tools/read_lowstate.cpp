// Read-only G1 LowState inspector for sim2real diagnostics.
//
// Does not publish LowCmd.  Run it on the robot PC (or a PC connected to the
// robot's DDS network) while the robot is held in FixStand / running Llp.
// It prints the live joint angles vs. the *policy* default_joint_pos and the
// FixStand target, plus IMU gravity.  This is the measurement needed to decide
// whether the real robot has a joint-zero / default-pose offset.
//
// Build: the target `g1_read_lowstate` is added to deploy/robots/g1/CMakeLists.
// Usage:
//   ./g1_read_lowstate --deploy ../config/policy/llp/params/deploy.yaml \
//                      --config ../config/config_llp.yaml --duration 8
//   ./g1_read_lowstate --network enp5s0 --out lowstate.csv --duration 20

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <eigen3/Eigen/Dense>
#include <yaml-cpp/yaml.h>

#include <unitree/dds_wrapper/robots/g1/g1.h>
#include <unitree/robot/channel/channel_factory.hpp>

namespace
{
const std::vector<std::string>& jointNames()
{
    static const std::vector<std::string> names = {
        "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
        "left_ankle_pitch", "left_ankle_roll",
        "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
        "right_ankle_pitch", "right_ankle_roll",
        "waist_yaw", "waist_roll", "waist_pitch",
        "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
        "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
        "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
        "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
    };
    return names;
}

struct Args
{
    std::string network;
    std::string deploy = "../config/policy/llp/params/deploy.yaml";
    std::string config = "../config/config_llp.yaml";
    std::string out;
    double duration = 10.0;
};

Args parseArgs(int argc, char** argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << k << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (k == "--network" || k == "-n") a.network = next();
        else if (k == "--deploy") a.deploy = next();
        else if (k == "--config") a.config = next();
        else if (k == "--out") a.out = next();
        else if (k == "--duration") a.duration = std::stod(next());
        else if (k == "--help" || k == "-h")
        {
            std::cout << "usage: g1_read_lowstate [--network IFACE] [--deploy FILE] "
                         "[--config FILE] [--out CSV] [--duration SEC]\n";
            std::exit(0);
        }
        else { std::cerr << "unknown arg " << k << "\n"; std::exit(1); }
    }
    return a;
}

}  // namespace

int main(int argc, char** argv)
{
    const Args args = parseArgs(argc, argv);

    std::vector<float> q_default(29, 0.0f);
    std::vector<int> policy_to_hw(29);
    for (int i = 0; i < 29; ++i) policy_to_hw[i] = i;
    std::vector<float> fixstand_q(29, 0.0f);
    bool have_fixstand = false;

    try
    {
        const YAML::Node deploy = YAML::LoadFile(args.deploy);
        const auto qd = deploy["default_joint_pos"].as<std::vector<float>>();
        const auto map = deploy["joint_ids_map"].as<std::vector<float>>();
        if (qd.size() != 29 || map.size() != 29)
            throw std::runtime_error("deploy.yaml: default_joint_pos/joint_ids_map must have 29 values");
        q_default = qd;
        for (int i = 0; i < 29; ++i) policy_to_hw[i] = static_cast<int>(map[i]);
    }
    catch (const std::exception& e)
    {
        std::cerr << "failed to read deploy yaml '" << args.deploy << "': " << e.what() << "\n";
        return 1;
    }

    try
    {
        const YAML::Node cfg = YAML::LoadFile(args.config);
        const auto qs = cfg["FSM"]["FixStand"]["qs"].as<std::vector<std::vector<float>>>();
        if (qs.size() >= 2 && qs[1].size() == 29)
        {
            fixstand_q = qs[1];
            have_fixstand = true;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "warning: cannot read FixStand qs from '" << args.config << "': "
                  << e.what() << "\n";
    }

    unitree::robot::ChannelFactory::Instance()->Init(0, args.network);
    auto lowstate = std::make_shared<unitree::robot::g1::subscription::LowState>();
    std::cout << "waiting for rt/lowstate ...\n";
    lowstate->wait_for_connection();
    std::cout << "connected. reading for " << args.duration << " s\n";

    std::ofstream csv;
    if (!args.out.empty())
    {
        csv.open(args.out);
        csv << "t,quat_w,quat_x,quat_y,quat_z,gyro_x,gyro_y,gyro_z,grav_x,grav_y,grav_z";
        for (int i = 0; i < 29; ++i) csv << ",q_policy_" << i;
        for (int i = 0; i < 29; ++i) csv << ",qd_policy_" << i;
        csv << "\n";
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto last_print = t_start;
    auto last_csv = t_start;
    std::vector<double> last_q(29, 0.0), last_qd(29, 0.0);
    Eigen::Vector3d last_grav(0, 0, 0);
    Eigen::Vector3d last_gyro(0, 0, 0);
    Eigen::Quaterniond last_quat(1, 0, 0, 0);
    double max_delta_default = 0.0;
    double max_delta_fix = 0.0;

    while (true)
    {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= args.duration) break;

        std::vector<double> q_hw(29), qd_hw(29);
        double quat[4] = {1, 0, 0, 0};
        double gyro[3] = {0, 0, 0};
        {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            for (int i = 0; i < 29; ++i)
            {
                q_hw[i] = lowstate->msg_.motor_state()[i].q();
                qd_hw[i] = lowstate->msg_.motor_state()[i].dq();
            }
            for (int i = 0; i < 4; ++i)
                quat[i] = lowstate->msg_.imu_state().quaternion()[i];
            for (int i = 0; i < 3; ++i)
                gyro[i] = lowstate->msg_.imu_state().gyroscope()[i];
        }

        Eigen::Quaterniond q_world(quat[0], quat[1], quat[2], quat[3]);
        if (q_world.norm() > 1e-9) q_world.normalize();
        const Eigen::Vector3d grav = q_world.conjugate() * Eigen::Vector3d(0, 0, -1);
        const Eigen::Vector3d gyro_v(gyro[0], gyro[1], gyro[2]);

        for (int p = 0; p < 29; ++p)
        {
            const int h = policy_to_hw[p];
            last_q[p] = q_hw[h];
            last_qd[p] = qd_hw[h];
            max_delta_default = std::max(max_delta_default,
                                         std::fabs(last_q[p] - q_default[p]));
            if (have_fixstand)
                max_delta_fix = std::max(max_delta_fix,
                                         std::fabs(q_hw[h] - fixstand_q[h]));
        }
        last_grav = grav;
        last_gyro = gyro_v;
        last_quat = q_world;

        if (csv.is_open() && std::chrono::duration<double>(now - last_csv).count() >= 0.02)
        {
            csv << elapsed << "," << quat[0] << "," << quat[1] << ","
                << quat[2] << "," << quat[3] << ","
                << gyro[0] << "," << gyro[1] << "," << gyro[2] << ","
                << grav.x() << "," << grav.y() << "," << grav.z();
            for (int p = 0; p < 29; ++p) csv << "," << last_q[p];
            for (int p = 0; p < 29; ++p) csv << "," << last_qd[p];
            csv << "\n";
            last_csv = now;
        }

        if (std::chrono::duration<double>(now - last_print).count() >= 0.5)
        {
            last_print = now;
            std::cout << std::fixed << std::setprecision(4)
                      << "t=" << elapsed
                      << " grav=(" << grav.x() << "," << grav.y() << "," << grav.z() << ")"
                      << " gyro=(" << gyro[0] << "," << gyro[1] << "," << gyro[2] << ")"
                      << " max|q-default|=" << max_delta_default
                      << (have_fixstand ? " max|q-fix|=" + std::to_string(max_delta_fix) : "")
                      << "\n";
            std::cout.flush();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    std::cout << "\n=== q (policy order) vs training default / FixStand target ===\n";
    std::cout << "idx joint                 q_real       q_default    delta_def    fix_target   delta_fix\n";
    for (int p = 0; p < 29; ++p)
    {
        const int h = policy_to_hw[p];
        const int idx = h;
        std::string jname = (idx >= 0 && idx < static_cast<int>(jointNames().size()))
                                ? jointNames()[idx] : "?";
        const double delta = last_q[p] - q_default[p];
        double dfix = 0.0;
        if (have_fixstand) dfix = last_q[p] - fixstand_q[h];
        std::cout << std::setw(3) << p << " " << std::left << std::setw(19) << jname
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(11) << last_q[p] << " "
                  << std::setw(11) << q_default[p] << " "
                  << std::setw(11) << delta << " "
                  << std::setw(11) << (have_fixstand ? fixstand_q[h] : 0.0f) << " "
                  << std::setw(11) << dfix << "\n";
    }
    std::cout << "\nmax |q - q_default| = " << max_delta_default << " rad\n";
    if (have_fixstand) std::cout << "max |q - FixStand| = " << max_delta_fix << " rad\n";
    std::cout << "last gravity = (" << last_grav.x() << ", " << last_grav.y()
              << ", " << last_grav.z() << ")\n";
    std::cout << "last gyro    = (" << last_gyro.x() << ", " << last_gyro.y()
              << ", " << last_gyro.z() << ")\n";
    if (csv.is_open()) csv.close();
    return 0;
}
