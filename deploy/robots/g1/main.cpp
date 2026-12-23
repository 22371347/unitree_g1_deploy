#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_RLBase.h"
#include "State_Mimic.h"
#include "State_Wbc.h"
#include "State_Php.h"
#include "State_Llp.h"
#include "State_Zx.h"
#include "State_G1Depth.h"
#include "State_Depth52000.h"
#include "State_Yf.h"
#include "State_Yz.h"
#include "State_Fight1.h"
#include "State_Fight2.h"
#include "State_Backflip.h"
#include "g1_health_logger.h"
#include <chrono>
#include <thread>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = std::make_shared<Keyboard>();

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
    usleep(0.2 * 1e6);
    if(!lowcmd_sub->isTimeout())
    {
        spdlog::critical("The other process is using the lowcmd channel, please close it first.");
        unitree::robot::go2::shutdown();
        // exit(0);
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    // Load parameters
    auto vm = param::helper(argc, argv);

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     G1-29dof Controller \n";

    // Unitree DDS Config
    unitree::robot::ChannelFactory::Instance()->Init(0, vm["network"].as<std::string>());

    init_fsm_state();

    // 健康日志配置（可选，读取 config.yaml 的 health_log: 节）
    g1health::G1HealthLogger::initFromConfig(param::config["health_log"]);

    FSMState::lowcmd->msg_.mode_machine() = 5; // 29dof
    if(!FSMState::lowcmd->check_mode_machine(FSMState::lowstate)) {
        spdlog::critical("Unmatched robot type.");
        exit(-1);
    }

    // Initialize FSM; plant-mode handshake is only used with the loopback simulator.
    const bool simulation = (vm["network"].as<std::string>() == "lo");
    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"], simulation);
    int start_state_id = 0;
    if (!sim2real::diag.start_state.empty())
    {
        if (!FSMStringMap.right.count(sim2real::diag.start_state))
        {
            spdlog::error("--start-state '{}' is not registered in this config", sim2real::diag.start_state);
            std::exit(1);
        }
        start_state_id = FSMStringMap.right.at(sim2real::diag.start_state);
    }
    fsm->start(start_state_id);

    std::cout << "Press [L2 + Up] to enter FixStand mode.\n";
    std::cout << "And then press [R2 + A] to start controlling the robot.\n";
    std::cout << "And then press [R1 + A] to custom policy.\n";

    if (sim2real::diag.run_duration_s > 0.0)
    {
        spdlog::info("sim2real diag: running for {:.2f} s", sim2real::diag.run_duration_s);
        std::this_thread::sleep_for(std::chrono::duration<double>(sim2real::diag.run_duration_s));
        spdlog::info("sim2real diag: duration elapsed, exiting");
        spdlog::default_logger()->flush();
        std::_Exit(0);
    }

    while (true)
    {
        sleep(1);
    }
    
    return 0;
}

