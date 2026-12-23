#pragma once

#include "FSM/State_RLBase.h"

#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace isaaclab { class OrtRunner; }

/**
 * State_Yf: yf 同学深度策略（depth.zip / depth4000）。
 *
 * 观测 (1632) 单帧 7 项（ObservationsManager，组名 "obs" = ONNX 输入名）：
 *   depth_image(48x32=1536) | velocity_command(3) | projected_gravity(3)
 *   | base_ang_vel(3) | joint_pos_rel(29) | joint_vel_rel(29) | last_action(29)
 * 动作: q_target = default_joint_pos + 1.0 * action（29 维，yf policy 序）
 * 模型: exported/policy.onnx（input obs[1,1632] -> output actions[1,29]）
 *
 * 深度: 由观测项 yf_depth_image 读取 /dev/shm/yf_depth_shm
 *       （float32, 32x48, 行优先, 米制平面 z, 顶部第一行），
 *       clip(0.3,3.0) 后按 depth_norm 归一化（默认 (d-0.3)/2.7-0.5）。
 *       仿真侧由 unitree_mujoco（-o yf）发布；实机由
 *       scripts/realsense_depth_shm_publisher.py --mode yf 发布。
 */
class State_Yf : public FSMState
{
public:
    State_Yf(int state_mode, std::string state_string);

    void enter();
    void run();
    void exit();

    static bool AttachDepth(const std::string& name);
    static void DetachDepth();
    static void ReadRawDepth(std::vector<float>& out_raw);

    static void ConfigureDepth(const std::string& shm_name, bool disable_depth,
                               const std::string& norm_mode, int delay_frames);
    static void ConfigureFixedCommand(bool enabled, float vx, float vy, float wz);

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;
};

REGISTER_FSM(State_Yf)
