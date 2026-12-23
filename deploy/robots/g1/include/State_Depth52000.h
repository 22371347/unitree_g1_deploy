#pragma once

#include "FSM/State_RLBase.h"

#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace isaaclab { class OrtRunner; }

/**
 * State_Depth52000: G1 Depth 52000（InstinctLab g1_transition_depth_ppo / model_52000）
 *
 * 观测 (5076) = 7 项，term-major（IsaacLab concatenate_terms=false，use_gym_history=false）：
 *   depth_image(3帧×32×48=4608，oldest→newest) | velocity_command(3×1帧)
 *   | projected_gravity(3×5帧) | base_ang_vel(3×5帧)
 *   | joint_pos_rel(29×5帧) | joint_vel(29×5帧) | last_action(29×5帧)
 *
 * 动作: q_target = default_joint_pos + 1.0 * action（29 维，policy 顺序）
 * 模型: exported/actor.onnx（obs[1,5076] -> action[1,29]，CNN+Actor 已合并，无 normalizer）
 *
 * 深度: 由观测项 depth52000_depth_image 计算，读取 /dev/shm/depth52000_shm
 *       （float32, 32x48, 行优先, 米制, 平面 z 深度, 顶部第一行），
 *       clip(0, 3m)/3 归一化到 [0,1]（无命中/贴脸 <0.05m = 最远 1.0），
 *       3 帧历史由 ObservationManager(history_length=3) 负责。
 *       仿真侧由 unitree_mujoco（-o depth52000）发布；
 *       实机由 scripts/realsense_depth_shm_publisher.py --mode depth52000 发布。
 */
class State_Depth52000 : public FSMState
{
public:
    State_Depth52000(int state_mode, std::string state_string);

    void enter();
    void run();
    void exit();

    // 深度共享内存
    static bool AttachDepth(const std::string& name);
    static void DetachDepth();
    static void ReadRawDepth(std::vector<float>& out_raw);

    // 由构造函数按 config 设置（depth_shm / disable_depth / depth_noise）
    static void ConfigureDepth(const std::string& shm_name, bool disable_depth,
                               bool enable_noise);
    // 深度延迟（单位 = 相机帧；0 = 不延迟）
    static void ConfigureTiming(int depth_delay_frames);

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;
};

REGISTER_FSM(State_Depth52000)
