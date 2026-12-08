#pragma once

#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>

namespace param
{

inline struct SimulationConfig
{
    std::string robot;
    std::filesystem::path robot_scene;

    int domain_id;
    std::string interface;

    int use_joystick;
    std::string joystick_type;
    std::string joystick_device;
    int joystick_bits;

    int print_scene_information;

    int enable_elastic_band;
    int band_attached_link = 0;

    // ---- obstacle preset (runtime, see src/obstacle.h) ----
    //   llp  : 0.4(x) x 5(y) x 0.355(z) m 长方体，近侧边距原点 obstacle_dist
    //          注：训练场景里是 0.6 m 高的箱体、箱心 z=0.055（下埋 0.245 m），
    //          露出地面 0.355 m；与“0.355 m 高、底面贴地”几何完全等价
    //   php  : php_field_terrain.xml（实验室实测地形）
    //   none : 只留平地
    std::string obstacle = "llp";
    double obstacle_dist = 3.0;      // near-edge distance from origin (m)
    double obstacle_thick = 0.4;     // x size (m)
    double obstacle_length = 5.0;    // y size (m)
    double obstacle_height = 0.355;  // z size (m) = 露出地面的有效高度

    void load_from_yaml(const std::string &filename)
    {
        auto cfg = YAML::LoadFile(filename);
        try
        {
            robot = cfg["robot"].as<std::string>();
            robot_scene = cfg["robot_scene"].as<std::string>();
            domain_id = cfg["domain_id"].as<int>();
            interface = cfg["interface"].as<std::string>();
            use_joystick = cfg["use_joystick"].as<int>();
            joystick_type = cfg["joystick_type"].as<std::string>();
            joystick_device = cfg["joystick_device"].as<std::string>();
            joystick_bits = cfg["joystick_bits"].as<int>();
            print_scene_information = cfg["print_scene_information"].as<int>();
            enable_elastic_band = cfg["enable_elastic_band"].as<int>();

            // 可选：障碍物配置（缺省用结构体默认值）
            if (cfg["obstacle"]) obstacle = cfg["obstacle"].as<std::string>();
            if (cfg["obstacle_dist"]) obstacle_dist = cfg["obstacle_dist"].as<double>();
            if (cfg["obstacle_thick"]) obstacle_thick = cfg["obstacle_thick"].as<double>();
            if (cfg["obstacle_length"]) obstacle_length = cfg["obstacle_length"].as<double>();
            if (cfg["obstacle_height"]) obstacle_height = cfg["obstacle_height"].as<double>();
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
            exit(EXIT_FAILURE);
        }
    }
} config;

/* ---------- Command Line Parameters ---------- */
namespace po = boost::program_options;

//※ This function must be called at the beginning of main() function
inline po::variables_map helper(int argc, char** argv)
{
    po::options_description desc("Unitree Mujoco");
    desc.add_options()
        ("help,h", "Show help message")
        ("domain_id,i", po::value<int>(&config.domain_id), "DDS domain ID; -i 0")
        ("network,n", po::value<std::string>(&config.interface), "DDS network interface; -n eth0")
        ("robot,r", po::value<std::string>(&config.robot), "Robot type; -r go2")
        ("scene,s", po::value<std::filesystem::path>(&config.robot_scene), "Robot scene file; -s scene_terrain.xml")
        ("obstacle,o", po::value<std::string>(&config.obstacle), "Obstacle preset: llp | php | none; -o php")
        ("obstacle-dist", po::value<double>(&config.obstacle_dist), "Obstacle near-edge distance from origin (m); --obstacle-dist 3.0")
        ("obstacle-thick", po::value<double>(&config.obstacle_thick), "LLP box thickness (x, m); --obstacle-thick 0.4")
        ("obstacle-length", po::value<double>(&config.obstacle_length), "LLP box length (y, m); --obstacle-length 5.0")
        ("obstacle-height", po::value<double>(&config.obstacle_height), "LLP box height (z, m); --obstacle-height 0.355")
    ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    
    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }

    return vm;
}

}