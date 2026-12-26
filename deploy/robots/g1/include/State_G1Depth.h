#pragma once

#include "FSM/State_RLBase.h"

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace isaaclab { class OrtRunner; }

/**
 * State_G1Depth: G1 Vault 深度策略（G1_depth_deploy_24801_review）。
 *
 * 观测 (512) —— **帧优先（frame-major）**：
 *   [ frame0(96) | frame1(96) | frame2(96) | frame3(96) | frame4(96) | latent(32) ]
 *   5 帧从旧到新；复位时用首帧填满 5 帧，复位时 last_action = 0。
 *   单帧 96 = velocity_command(3) | projected_gravity(3) | base_ang_vel(3)
 *           | joint_pos_rel(29) | joint_vel(29) | last_action(29)
 *
 * 动作: q_target = default_joint_pos + 1.0 * action（29 维，policy 顺序）
 * 模型: exported/student.onnx        (obs[1,512] -> actions[1,29]，无 time_step)
 *       exported/depth_backbone.onnx (depth_image[1,58,87] -> depth_latent[1,32])
 *
 * 深度: 与 PHP 同一预处理（PhpDepthPreprocess.h）：
 *   106x60 米制光轴深度 -> crop(2,4,4) 58x98 -> 双三次抗锯齿 58x87
 *   -> clip(0.3,3.0) -> (d-0.3)/2.7-0.5
 *   来源 /dev/shm/g1depth_depth_shm（仿真 10Hz 发布）。
 *
 * 速度指令（command_mode）:
 *   stick   : 摇杆 -> 机体系 (vx, vy, wz)（按 deploy.yaml commands 限幅）
 *   world_x : 复现审阅包 sim2sim 的测试指令：世界 +X 1 m/s
 *             -> 机体系 (cos yaw, -sin yaw, clip(-1.5*yaw, -0.8, 0.8))
 */
class State_G1Depth : public FSMState
{
public:
    State_G1Depth(int state_mode, std::string state_string);

    void enter();
    void run();
    void exit();

    // 深度共享内存
    static bool AttachDepth(const std::string& name);
    static void DetachDepth();
    static void ReadRawDepth(std::vector<float>& out_raw);

    // 由构造函数按 config 设置
    static void Configure(const std::string& shm_name,
                          bool disable_depth,
                          bool command_world_x,
                          int depth_delay_frames = 0);

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;
};

REGISTER_FSM(State_G1Depth)
