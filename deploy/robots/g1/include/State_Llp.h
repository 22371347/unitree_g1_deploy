#pragma once

#include "FSM/State_RLBase.h"

#include <memory>
#include <string>
#include <thread>

namespace isaaclab { class OrtRunner; }

/**
 * State_Llp: LightLP 深度学生策略（C2_8000）。
 *
 * 观测 (12672) = 7 项 × 4 帧（term-major, oldest -> newest）：
 *   depth_image(4×48×64=12288) | velocity_command(12) | projected_gravity(12)
 *   | base_ang_vel(12) | joint_pos_rel(116) | joint_vel(116) | last_action(116)
 *
 * 动作: q_target = default_joint_pos + 1.0 * action（29 维，policy 顺序）
 * 模型: exported/policy.onnx (obs[1,12672] -> action[1,29]，normalizer 已折叠)
 *
 * 深度: 由观测项 llp_depth_image 计算，读取 /dev/shm/llp_depth_shm
 *       （float32, 48x64, 行优先, 米制, 顶部第一行），
 *       clip(0,5)/5 归一化后交给 manager 组成 4 帧历史。
 *       仿真侧由 unitree_mujoco 发布；实机换成同契约的真深度源即可。
 */
class State_Llp : public FSMState
{
public:
    State_Llp(int state_mode, std::string state_string);

    void enter();
    void run();
    void exit();

    // 深度共享内存
    static bool AttachDepth(const std::string& name);
    static void DetachDepth();
    static void ReadRawDepth(std::vector<float>& out_raw);

    // 由构造函数按 config 设置（disable_depth / depth_noise / shm 名）
    static void ConfigureDepth(const std::string& shm_name, bool disable_depth, bool enable_noise);

    // 指令模式 / 深度延迟（对照训练代码）
    struct RuntimeCfg
    {
        bool  world_x = false;          // false: stick（摇杆）；true: world +X（C2 口径）
        bool  constant_body = false;    // true: D50 的 vault 口径（constant + body + A_YAW）；不按 pass_x 归零
        float world_x_vx = 1.0f;        // world_x/constant_body 的前向速度（训练回放 1.0）
        float yaw_k = 0.8f;             // 航向纠偏 P（训练 A_YAW_K，0=关）
        float yaw_clamp = 0.5f;         // wz 限幅
        float yaw_d_gate = 1.5f;        // 距障碍近边 > d_gate 时全增益
        float yaw_band = 0.3f;          // 线性过渡带
        float box_near_x = NAN;         // 障碍近边世界 x（NAN = 无门控，始终纠偏）
        float pass_x = NAN;             // 机器人 x 超过后指令归零（NAN = 不停）
        int   depth_delay_frames = 0;   // 深度延迟（相机帧；训练 C2 = 2~3）
    };
    static void Configure(const RuntimeCfg& cfg);

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;
};

REGISTER_FSM(State_Llp)
