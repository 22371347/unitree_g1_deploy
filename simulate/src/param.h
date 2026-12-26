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
    //   llp_train : 训练一致的 LLP 箱（0.4x10x0.6，近边 8.017 m，中心 y=-0.118）
    //   php / g1depth : php_obstacle_box.xml 单块越障箱（php_vault_box）
    //   zx   : 治骁 depth_ppo_30000 越障箱（近边 1.99 m，0.713x1.044x0.586）
    //   depth52000 : G1 Depth 52000（InstinctLab transition depth PPO）训练等价箱：
    //          0.4(x 厚) × 10(y 长) × 0.6(z) m，箱心 z=0.055（露出 0.355 m），近边
    //          obstacle_dist（默认 3.0，可用 --obstacle-dist 2.0 复现训练 0.8~2.2 m）
    //   yf   : yf depth4000 训练箱：1.483×0.704×0.660 m，中心 (2.382,-0.147,0.256)，
    //          绕 z 旋转 -96.2°，顶面 0.586 m
    //   yz   : yz G1_A_RC1 单箱：1.346×0.716×0.754 m，中心 (1.944,-0.135,0.377)，
    //          绕 z 旋转 -88.9°，顶面 0.754 m
    //   field（别名 terrain / php_field）: php_field_terrain.xml 实验室实测障碍场
    //          （缓坡→低平台→台阶到 0.60 m 顶部平台→下行台阶→31 cm 箱；两侧栏杆）
    //   surface4（别名 surface / ground4）: surface4_terrain.xml 四块 2x2 m 地面
    //          （沿 +x：草坪 x1-3 → 沙袋 x3-5 → 沙地 x5-7 → 碎石 x7-9）
    //   none : 只留平地
    std::string obstacle = "llp";
    double obstacle_dist = 3.0;      // near-edge distance from origin (m)
    double obstacle_thick = 0.4;     // x size (m)
    double obstacle_length = 5.0;    // y size (m)
    double obstacle_height = 0.355;  // z size (m) = 露出地面的有效高度
    double obstacle_y = 0.0;         // box centre y (m)
    double obstacle_z = -1.0;        // box centre z (m); <0 = bottom on ground

    // ---- PHP 越障箱（-o php；单块长方体 php_vault_box）----
    //   默认：高 0.586 × 沿前进方向宽 0.704 × 横向长 1.482 m
    double php_box_thick = 0.704;    // x size (m)
    double php_box_length = 1.482;   // y size (m) = 横向长
    double php_box_height = 0.586;   // z size (m) = 高
    double php_box_y = 0.0;          // box centre y (m)
    double php_box_z = -1.0;         // box centre z (m); <0 = bottom on ground

    // ---- zx 越障箱（-o zx；治骁 depth_ppo_30000 训练口径）----
    //   README §7：横向宽约 1.044 m、沿行进方向厚约 0.713 m、顶面距地 0.586 m；
    //   “可从骨盆距前侧约 1.99 m、正对箱体的场景开始，以 [1,0,0] 复现训练指令”。
    double zx_box_dist = 1.99;       // near-edge distance from origin (m)
    double zx_box_thick = 0.713;     // x size (m) = 沿行进方向厚
    double zx_box_length = 1.044;    // y size (m) = 横向宽
    double zx_box_height = 0.586;    // z size (m) = 露出地面高
    double zx_box_y = 0.0;           // box centre y (m)
    double zx_box_z = -1.0;          // box centre z (m); <0 = bottom on ground

    // ---- zx depth training-parity options ----
    // The zx stream is rendered through the training depth proxy (848x480
    // source intrinsics -> 48x32) and published after this latency, matching
    // the teammate's config_climb_depth_ppo_30000 (30 Hz, 20 ms).
    double zx_depth_delay_ms = 20.0;

    // ---- diagnostics for the sim2real loco investigation ----
    // Initial pose YAML: root_pos [x,y,z], joints [29 values in model joint order].
    std::string init_pose_file;
    // Optional CSV trace of the robot root/joint state.
    std::string trace_file;
    double trace_hz = 50.0;
    // Hold physics for this many wall-clock seconds while the controller connects
    // and the policy state becomes active (simulates a robot held before release).
    double start_delay_s = 0.0;
    bool hold_until_policy = true;  // manual workflow: hold at init pose until controller kp>0
    bool hold_until_policy_ready = false;
    bool headless = false;
    bool position_servo = false;  // diagnostic: drive precompiled position actuators
    bool depth_sim_time = false;  // schedule depth captures in sim time (pair with --sim-time-sync)
    std::string depth_stream = "llp";  // all | llp | php | g1depth | zx | depth52000 (comma-separated)
    bool sync_pd = false;  // startup/legacy default; auto uses mode1 sync / mode2 async
    bool pd_auto = true;   // auto: mode1 training=5ms sync, mode2 team scene=1kHz async; flags override
    bool force_sync = false;
    bool force_async = false;
    bool no_hold = false;
    bool no_velocity_guard = false;  // A/B: disable the teammate bridge's unilateral velocity guard
    // Refresh MuJoCo sensors (sensordata) after every physics step.  The 1 kHz
    // explicit-PD bridge reads sensordata; after mj_step it still describes the
    // pre-integration state, so without this the PD feedback lags one full step
    // (5 ms at the 5 ms plant).  The teammate simulator does the same refresh.
    // Default on; --no-fwd-after-step keeps the old behaviour for A/B.
    bool no_fwd_after_step = false;
    double policy_ready_settle_ms = 20.0;  // hold after first policy action is signalled
    int bridge_hz = 1000;  // simulated DDS/PD bridge rate (real robot firmware is 1 kHz)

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
            if (cfg["obstacle_y"]) obstacle_y = cfg["obstacle_y"].as<double>();
            if (cfg["obstacle_z"]) obstacle_z = cfg["obstacle_z"].as<double>();
            if (cfg["php_box_thick"]) php_box_thick = cfg["php_box_thick"].as<double>();
            if (cfg["php_box_length"]) php_box_length = cfg["php_box_length"].as<double>();
            if (cfg["php_box_height"]) php_box_height = cfg["php_box_height"].as<double>();
            if (cfg["php_box_y"]) php_box_y = cfg["php_box_y"].as<double>();
            if (cfg["php_box_z"]) php_box_z = cfg["php_box_z"].as<double>();
            if (cfg["zx_box_dist"]) zx_box_dist = cfg["zx_box_dist"].as<double>();
            if (cfg["zx_box_thick"]) zx_box_thick = cfg["zx_box_thick"].as<double>();
            if (cfg["zx_box_length"]) zx_box_length = cfg["zx_box_length"].as<double>();
            if (cfg["zx_box_height"]) zx_box_height = cfg["zx_box_height"].as<double>();
            if (cfg["zx_box_y"]) zx_box_y = cfg["zx_box_y"].as<double>();
            if (cfg["zx_box_z"]) zx_box_z = cfg["zx_box_z"].as<double>();
            if (cfg["zx_depth_delay_ms"]) zx_depth_delay_ms = cfg["zx_depth_delay_ms"].as<double>();
            if (cfg["depth_stream"]) depth_stream = cfg["depth_stream"].as<std::string>();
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
        ("obstacle,o", po::value<std::string>(&config.obstacle), "Obstacle/preset: llp | llp_train | php | zx | g1depth (alias: dx) | depth52000 | yf | yz | field (aliases: terrain, php_field) | surface4 (aliases: surface, ground4) | none; selects the matching training scene/depth when -s/--depth-stream are not given")
        ("obstacle-dist", po::value<double>(&config.obstacle_dist), "Obstacle near-edge distance from origin (m); --obstacle-dist 3.0")
        ("obstacle-thick", po::value<double>(&config.obstacle_thick), "LLP box thickness (x, m); --obstacle-thick 0.4")
        ("obstacle-length", po::value<double>(&config.obstacle_length), "LLP box length (y, m); --obstacle-length 5.0")
        ("obstacle-height", po::value<double>(&config.obstacle_height), "LLP box height (z, m); --obstacle-height 0.355")
        ("obstacle-y", po::value<double>(&config.obstacle_y), "LLP box centre y (m); --obstacle-y -0.118")
        ("obstacle-z", po::value<double>(&config.obstacle_z), "LLP box centre z (m), <0 = bottom on ground; --obstacle-z 0.055")
        ("php-box-thick", po::value<double>(&config.php_box_thick), "PHP box size x (m); --php-box-thick 0.704")
        ("php-box-length", po::value<double>(&config.php_box_length), "PHP box size y (m); --php-box-length 1.482")
        ("php-box-height", po::value<double>(&config.php_box_height), "PHP box size z (m); --php-box-height 0.586")
        ("php-box-y", po::value<double>(&config.php_box_y), "PHP box centre y (m)")
        ("php-box-z", po::value<double>(&config.php_box_z), "PHP box centre z (m), <0 = bottom on ground")
        ("zx-box-dist", po::value<double>(&config.zx_box_dist), "zx box near-edge distance from origin (m); default 1.99")
        ("zx-box-thick", po::value<double>(&config.zx_box_thick), "zx box size x (m); default 0.713")
        ("zx-box-length", po::value<double>(&config.zx_box_length), "zx box size y (m); default 1.044")
        ("zx-box-height", po::value<double>(&config.zx_box_height), "zx box size z (m); default 0.586")
        ("zx-box-y", po::value<double>(&config.zx_box_y), "zx box centre y (m)")
        ("zx-box-z", po::value<double>(&config.zx_box_z), "zx box centre z (m), <0 = bottom on ground")
        ("zx-depth-delay-ms", po::value<double>(&config.zx_depth_delay_ms), "zx depth publish delay (ms); default 20 = training Play delay, 0 = no extra delay")
        ("init-pose", po::value<std::string>(&config.init_pose_file), "initial pose YAML (root_pos + 29 joint values)")
        ("trace", po::value<std::string>(&config.trace_file), "write robot state CSV trace to this path")
        ("trace-hz", po::value<double>(&config.trace_hz), "trace sampling rate (Hz); --trace-hz 50")
        ("start-delay", po::value<double>(&config.start_delay_s), "hold physics for this many seconds after model load")
        ("hold-until-policy", po::value<bool>(&config.hold_until_policy)->default_value(true)->zero_tokens()->implicit_value(true), "keep robot at initial pose until LowCmd kp>0 (default)")
        ("hold-until-policy-ready", po::bool_switch(&config.hold_until_policy_ready), "also wait until the first policy action is written")
        ("headless", po::bool_switch(&config.headless), "skip the interactive viewer rendering loop (depth cameras still run)")
        ("position-servo", po::bool_switch(&config.position_servo), "diagnostic: the MJCF uses <position> actuators; drive them with LowCmd.q (+tau) instead of explicit torque PD")
        ("depth-sim-time", po::bool_switch(&config.depth_sim_time), "schedule depth captures on simulation time; pair with g1_ctrl --sim-time-sync")
        ("depth-stream", po::value<std::string>(&config.depth_stream), "render only these depth streams: all|llp|php|g1depth|zx|depth52000|yf|yz (comma-separated)")
        ("sync-pd", po::bool_switch(&config.force_sync), "force synchronous PD for all states (default: automatic per state)")
        ("async-pd", po::bool_switch(&config.force_async), "force the asynchronous 1 kHz DDS bridge for all states")
        ("no-hold", po::bool_switch(&config.no_hold), "do not hold the robot at the initial pose while waiting for a controller")
        ("no-velocity-guard", po::bool_switch(&config.no_velocity_guard), "disable the teammate bridge speed guard (A/B)")
        ("no-fwd-after-step", po::bool_switch(&config.no_fwd_after_step), "disable the post-step mj_forward sensor refresh (A/B; default: refresh enabled)")
        ("policy-ready-settle-ms", po::value<double>(&config.policy_ready_settle_ms), "hold this many ms after first policy action before releasing physics")
        ("bridge-hz", po::value<int>(&config.bridge_hz), "simulated DDS/PD bridge rate (Hz); default 1000")
    ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (config.force_sync || config.force_async) {
        config.pd_auto = false;
        config.sync_pd = config.force_sync && !config.force_async;
    } else {
        config.pd_auto = true;
        config.sync_pd = false;
    }
    if (config.no_hold) {
        config.hold_until_policy = false;
        config.hold_until_policy_ready = false;
    }

    // Preset -> scene/model/depth default.  The full-version scenes have
    // different robot models and different depth cameras:
    //   zx        : team climb scene (zx_depth, training proxy)
    //   php       : original full-version scene (d435i_depth)
    //   g1depth   : original scene (g1depth_camera); alias dx
    //   field     : original scene (d435i_depth), php_field_terrain.xml 实验室实测障碍场
    //   surface4  : original scene (d435i_depth), surface4_terrain.xml 四块 2x2 m 地面
    //   llp/llp_train: training rev1 model (llp_depth)
    //   depth52000: training rev1 model (depth52000_depth, 48x32 / 3 m / 50 Hz)
    //   yf        : training rev1 model (yf_depth, 48x32 pinhole fx/fy 30 Hz)
    //   yz        : original scene (d435i_depth, 106x60 @ 30 Hz, hide robot)
    // An explicit -s / --depth-stream always wins.
    const bool is_field = (config.obstacle == "field" || config.obstacle == "terrain" ||
                           config.obstacle == "php_field");
    const bool is_surface4 = (config.obstacle == "surface4" || config.obstacle == "surface" ||
                              config.obstacle == "ground4");
    if (!vm.count("scene")) {
        if (config.obstacle == "zx") {
            config.robot_scene = "src/assets/robots/unitree_g1/xmls/scene_climb_v2_zx.xml";
        } else if (config.obstacle == "g1depth" || config.obstacle == "dx") {
            // dx/G1Depth 24801: 新 URDF (torso 6.78) + 0.055 m 手部接触球
            config.robot_scene = "src/assets/robots/unitree_g1/xmls/scene_g1_rev1_handsphere.xml";
        } else if (config.obstacle == "yz") {
            // yz G1_A_RC1: course.mjb 同款 40-body + 0.0204 m 手部接触球
            config.robot_scene = "src/assets/robots/unitree_g1/xmls/scene_g1_rev1_handsphere_yz_contact.xml";
        } else if (config.obstacle == "php" || is_field || is_surface4) {
            config.robot_scene = "src/assets/robots/unitree_g1/xmls/scene_g1.xml";
        } else if (config.obstacle == "llp" || config.obstacle == "llp_train" ||
                   config.obstacle == "depth52000" || config.obstacle == "yf") {
            config.robot_scene = "src/assets/robots/unitree_g1/xmls/scene_g1_rev1.xml";
        }
    }
    if (!vm.count("depth-stream")) {
        if (config.obstacle == "zx") config.depth_stream = "zx";
        else if (config.obstacle == "php" || is_field || is_surface4) config.depth_stream = "php";
        else if (config.obstacle == "g1depth" || config.obstacle == "dx") config.depth_stream = "g1depth";
        else if (config.obstacle == "llp" || config.obstacle == "llp_train") config.depth_stream = "llp";
        else if (config.obstacle == "depth52000") config.depth_stream = "depth52000";
        else if (config.obstacle == "yf") config.depth_stream = "yf";
        else if (config.obstacle == "yz") config.depth_stream = "yz";
        // none: keep the scene's configured depth stream
    }

    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }

    return vm;
}

}