#pragma once

#include "FSM/State_RLBase.h"

#include <memory>
#include <string>
#include <thread>

namespace isaaclab { class OrtRunner; }

/**
 * State_Zx: 治骁 depth_ppo_30000 越障策略（G1 29DoF）。
 *
 * 观测（单帧本体，无历史）：
 *   zx_proprio(96)         = Pn = (P - mean[:96]) / (std[:96] + 0.01)
 *     P = [velocity_command(3) | projected_gravity(3) | base_ang_vel(3)
 *          | joint_pos_rel(29) | joint_vel(29) | last_action(29)]
 *   zx_depth_feature(64)   = 0-depth.onnx( 深度 4 帧 NCHW [1,4,32,48] )
 *   actor 输入 = concat(Pn, F) = 160（组名 "input"，= ONNX 输入名）
 *
 * 动作: q_target = q0 + 1.0 * A（29 维，policy 顺序）
 * 模型: exported/actor.onnx      (input[1,160]      -> output[1,29])
 *       exported/0-depth.onnx    (input[1,4,32,48]  -> output[1,64])
 *       exported/policy_normalizer.npz（mean/std 取前 96 项，eps 0.01）
 *
 * 深度: /dev/shm/<depth_shm>（默认 zx_depth_shm），float32 48x32 行优先、
 *       左上角为原点、米制光轴 Z；由 unitree_mujoco 的 zx_depth 相机发布。
 *       预处理: 0.3<=Z<=3.0 -> (Z-0.3)/2.7，其余（含 0/NaN/超量程/无命中）填 1.0。
 *       4 帧历史跟随 50 Hz 策略步推进（首步 4 帧全为当前图，之后逐帧移位）。
 */
class State_Zx : public FSMState
{
public:
    State_Zx(int state_mode, std::string state_string);

    void enter();
    void run();
    void exit();

    // 深度共享内存
    static bool AttachDepth(const std::string& name);
    static void DetachDepth();

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;
};

REGISTER_FSM(State_Zx)
