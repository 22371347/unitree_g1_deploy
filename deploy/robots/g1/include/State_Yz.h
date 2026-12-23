#pragma once

#include "FSM/State_RLBase.h"

#include <memory>
#include <string>

/**
 * State_Yz: yz 同学策略（G1_A_RC1_SIM / 固定档单箱越障：walk + climb 双策略自动切换）。
 *
 * 深度: 复用 PHP 深度链路（106x60 原始平面 z，/dev/shm/yz_depth_shm @30Hz）：
 *   最近 3 帧相机帧逐像素中值 -> *1.05 -> clip(0,3) ->
 *   PhpDepthPreprocess（crop/blur/resize/归一化 (d-0.3)/2.7-0.5，58x87）；
 *   同时由 60x106 的 z 图（3x3 中值）ROI(rows 24:42, cols 28:78) 10 分位得到
 *   前方距离 dist，用于 walk->climb 自动切换（连续 3 次 <=0.85m 且极差<=0.08）。
 *
 * 观测 (96) 单帧: projected_gravity(3) | base_ang_vel(3) | joint_pos_rel(29)
 *   | joint_vel(29) | last_action(29) | command(3: walk=vel_cmd / climb=gait)
 * 深度输入: student_depth [1,1,58,87]
 * 模型: exported/walk.onnx + exported/climb.onnx（均为 obs+student_depth -> actions[1,29]）
 * 关节序: SDK/硬件序（joint_ids_map = 恒等 0..28）
 *
 * 控制: 50 Hz 策略 + 200 Hz PD/前馈（q/kp/kd/tau，11C 控制器口径）：
 *   target 斜率限幅 20/100 rad/s，关节软限位 clamp，超限部分给 feedforward 力矩
 *   (EFFORT*0.8 饱和)；进入后 140~510 策略步内应用 feedback.npz 的线性反馈修正。
 */
class State_Yz : public FSMState
{
public:
    State_Yz(int state_mode, std::string state_string);
    ~State_Yz();

    void enter();
    void run();
    void exit();

    static bool AttachDepth(const std::string& name);
    static void DetachDepth();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

REGISTER_FSM(State_Yz)
