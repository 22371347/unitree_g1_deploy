// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <stdint.h>
#include <chrono>
#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <memory>
#include <iomanip>
#include <fstream>
#include <sstream>

#include "sim2real_diag.h"

/* ---------- logger ---------- */
namespace spdlog
{
inline void create_logger(std::string log_path)
{
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto rotating_sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(log_path, 5 * 1024 * 1024, 5);

    std::vector<spdlog::sink_ptr> sinks {console_sink, rotating_sink};
    auto logger = std::make_shared<spdlog::logger>("unitree", sinks.begin(), sinks.end());

    logger->set_pattern("[%Y-%m-%d %H:%M:%S] [%^%l%$] %v");
    logger->flush_on(spdlog::level::info);

    spdlog::set_default_logger(logger);
}

} // namespace spdlog


namespace param
{
inline std::string VERSION = "1.0.0.1";
inline std::filesystem::path bin_path;
inline std::filesystem::path proj_dir;
inline std::filesystem::path config_dir;
inline YAML::Node config;

inline std::filesystem::path get_bin_path() {
    std::vector<char> path(1024);
    ssize_t len = readlink("/proc/self/exe", &path[0], path.size());
    if (len != -1) {
        path[len] = '\0';  // Null-terminate the result
        return std::filesystem::path(&path[0]);
    } else {
        spdlog::error("Failed to get executable path.");
        exit(1);
    }
}

/* ---------- config.yaml ---------- */
inline void load_config_file(std::string config_file_name = "config.yaml")
{
    assert(std::filesystem::exists(bin_path)); // run param::helper before this function
    if(bin_path.parent_path().filename() == "bin" || bin_path.parent_path().filename() == "build")
    {
        proj_dir = bin_path.parent_path().parent_path();
        config_dir = proj_dir / "config";
    }
    else
    {
        proj_dir = bin_path.parent_path();
        config_dir = proj_dir;
    }

    std::string config_file = (config_dir / config_file_name).string();
    if(!std::filesystem::exists(config_file)) {
        spdlog::error("Config file not found: {} (searched in {})", config_file_name, config_dir.string());
        exit(1);
    }
    try {
        config = YAML::LoadFile(config_file);
        spdlog::info("Loaded config file: {}", config_file);
    } catch (const YAML::BadFile& e) {
        spdlog::error("Failed to load {}: {}", config_file, e.what());
        exit(1);
    }
}

inline std::filesystem::path parser_policy_dir(std::filesystem::path policy_dir)
{
    // Load Policy
    if (policy_dir.is_relative()) {
        policy_dir = param::proj_dir / policy_dir;
    }

    // If there is no `exported` folder in this folder,
    // then sort all the folders under this folder and take the last folder
    if (!std::filesystem::exists(policy_dir / "exported")) {
        auto dirs = std::filesystem::directory_iterator(policy_dir);
        std::vector<std::filesystem::path> dir_list;
        for (const auto& entry : dirs) {
            if (entry.is_directory()) {
                dir_list.push_back(entry.path());
            }
        }
        if (!dir_list.empty()) {
            std::sort(dir_list.begin(), dir_list.end());
            // Check if there is an `exported` folder starting from the last folder
            for (auto it = dir_list.rbegin(); it != dir_list.rend(); ++it) {
                if (std::filesystem::exists(*it / "exported")) {
                    policy_dir = *it;
                    break;
                }
            }
        }
    }
    spdlog::info("Policy directory: {}", policy_dir.string());
    return policy_dir;
}

/* ---------- Command Line Parameters ---------- */
namespace po = boost::program_options;

//※ This function must be called at the beginning of main() function
inline po::variables_map helper(int argc, char** argv) 
{
    bin_path = get_bin_path();

    po::options_description desc("Unitree Controller");
    desc.add_options()
        ("help,h", "produce help message")
        ("version,v", "show version")
        ("log", "record log file")
        ("network,n", po::value<std::string>()->default_value(""), "dds network interface")
        ("config,c", po::value<std::string>()->default_value("config.yaml"), "config file name under config/ dir (e.g. --config=config_fight.yaml)")
        // ---- sim2real diagnostics (defaults = normal deployment) ----
        ("cmd", po::value<std::vector<float>>()->multitoken(),
         "fixed velocity command: --cmd vx vy wz (m/s, m/s, rad/s)")
        ("cmd-start-steps", po::value<int>(&sim2real::diag.command_start_steps)->default_value(0),
         "hold zero command for this many policy steps (50 Hz -> 100 = 2 s)")
        ("start-state", po::value<std::string>(&sim2real::diag.start_state)->default_value(""),
         "enter this FSM state immediately after start, e.g. Llp")
        ("duration", po::value<double>(&sim2real::diag.run_duration_s)->default_value(0.0),
         "run this long then exit (s); 0 = run forever")
        ("q-bias-file", po::value<std::string>(),
         "29 comma/space separated joint encoder biases (policy joint order)")
        ("imu-rpy", po::value<std::vector<float>>()->multitoken(),
         "IMU mounting offset in degrees: --imu-rpy roll pitch yaw")
        ("depth-hold-hz", po::value<double>(&sim2real::diag.depth_hold_hz)->default_value(0.0),
         "hold depth frames at this rate (e.g. 30 for 30 fps); 0 = every policy step")
        ("kp-scale", po::value<double>(&sim2real::diag.kp_scale)->default_value(1.0),
         "multiply all joint stiffness gains by this factor")
        ("kd-scale", po::value<double>(&sim2real::diag.kd_scale)->default_value(1.0),
         "multiply all joint damping gains by this factor")
        ("action-delay", po::value<int>(&sim2real::diag.action_delay_steps)->default_value(0),
         "action pipeline delay in policy steps (20 ms each)")
        ("obs-delay", po::value<int>(&sim2real::diag.obs_delay_steps)->default_value(0),
         "observation pipeline delay in policy steps (20 ms each)")
        ("trace", po::value<std::string>(&sim2real::diag.trace_path)->default_value(""),
         "optional controller CSV trace path")
        ("dump-obs", po::value<std::string>(&sim2real::diag.dump_obs_prefix)->default_value(""),
         "dump first policy observation/action to <prefix>_obs.bin and _action.bin")
        ("dump-steps", po::value<int>(&sim2real::diag.dump_steps)->default_value(50),
         "number of policy steps dumped by --dump-obs (obs/action/qtarget/depth)")
        ("zero-action", po::bool_switch(&sim2real::diag.zero_action),
         "ignore policy output and command q_default (plant/PD stand test)")
        ("sim-time-sync", po::bool_switch(&sim2real::diag.sim_time_sync),
         "step the policy on LowState tick (50 Hz sim time) instead of wall clock")
        ("wait-fresh-lowstate", po::bool_switch(&sim2real::diag.wait_fresh_lowstate),
         "with --sim-time-sync: also wait until LowState tick has reached the target tick "
         "(avoid reading a stale async lowstate frame)")
        ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    if (vm.count("cmd"))
    {
        const auto cmd = vm["cmd"].as<std::vector<float>>();
        if (cmd.size() != 3)
        {
            spdlog::error("--cmd needs exactly 3 values: vx vy wz");
            std::exit(1);
        }
        sim2real::diag.fixed_cmd = true;
        sim2real::diag.cmd_vx = cmd[0];
        sim2real::diag.cmd_vy = cmd[1];
        sim2real::diag.cmd_wz = cmd[2];
    }
    if (vm.count("imu-rpy"))
    {
        const auto rpy = vm["imu-rpy"].as<std::vector<float>>();
        if (rpy.size() != 3)
        {
            spdlog::error("--imu-rpy needs exactly 3 values: roll pitch yaw (degrees)");
            std::exit(1);
        }
        sim2real::diag.has_imu_rot = true;
        sim2real::diag.imu_roll_deg = rpy[0];
        sim2real::diag.imu_pitch_deg = rpy[1];
        sim2real::diag.imu_yaw_deg = rpy[2];
    }
    if (vm.count("q-bias-file"))
    {
        const std::string path = vm["q-bias-file"].as<std::string>();
        std::ifstream f(path);
        if (!f)
        {
            spdlog::error("cannot open --q-bias-file '{}'", path);
            std::exit(1);
        }
        std::string line, all;
        while (std::getline(f, line)) { all += line; all += ' '; }
        for (char& c : all) { if (c == ',' || c == '[' || c == ']') c = ' '; }
        std::istringstream iss(all);
        std::vector<float> bias;
        float v;
        while (iss >> v) bias.push_back(v);
        if (bias.size() != 29)
        {
            spdlog::error("--q-bias-file needs 29 values, got {}", bias.size());
            std::exit(1);
        }
        sim2real::diag.q_bias = bias;
        spdlog::info("q_bias loaded from {} (29 values)", path);
    }

    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }
    if (vm.count("version"))
    {
        std::cout << "Version: " << VERSION << std::endl;
        exit(0);
    }

    // 加载指定配置文件（默认 config.yaml，可用 --config 切换不同策略配置，避免复制粘贴）
    load_config_file(vm["config"].as<std::string>());

#ifndef NDEBUG
    spdlog::set_level(spdlog::level::debug);
#else
    spdlog::set_level(spdlog::level::info);
#endif
    if(vm.count("log"))
    {
        std::filesystem::create_directories(proj_dir / "log");
        spdlog::create_logger(proj_dir.string() + "/log/log.txt");
    }

    return vm;
}

}