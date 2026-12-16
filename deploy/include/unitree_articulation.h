// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "isaaclab/assets/articulation/articulation.h"
#include "sim2real_diag.h"
#include <eigen3/Eigen/Geometry>

namespace unitree
{

template <typename LowStatePtr>
class BaseArticulation : public isaaclab::Articulation
{
public:
    BaseArticulation(LowStatePtr lowstate_)
    : lowstate(lowstate_)
    {
        data.joystick = &lowstate->joystick;
    }

    void update() override
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);


        // 调试输出原始 DDS 速度数据（前5个关节）
        /*
        static int call_count = 0;
        call_count++;
        if (call_count % 100 == 0) {
            std::cout << "[DDS raw] joint_vel: ";
            for (int i = 0; i < data.joint_ids_map.size(); ++i) {
                std::cout << lowstate->msg_.motor_state()[i].dq() << " ";
            }
            std::cout << std::endl;
        }
        */

        // base_angular_velocity
        for(int i(0); i<3; i++) {
            data.root_ang_vel_b[i] = lowstate->msg_.imu_state().gyroscope()[i];
        }
        // project_gravity_body
        data.root_quat_w = Eigen::Quaternionf(
            lowstate->msg_.imu_state().quaternion()[0],
            lowstate->msg_.imu_state().quaternion()[1],
            lowstate->msg_.imu_state().quaternion()[2],
            lowstate->msg_.imu_state().quaternion()[3]
        );
        data.projected_gravity_b = data.root_quat_w.conjugate() * data.GRAVITY_VEC_W;
        // joint positions and velocities
        for(int i(0); i< data.joint_ids_map.size(); i++) {
            data.joint_pos[i] = lowstate->msg_.motor_state()[data.joint_ids_map[i]].q();
            data.joint_vel[i] = lowstate->msg_.motor_state()[data.joint_ids_map[i]].dq();
        }

        // ---- diagnostic: encoder zero bias (default off) ----
        if (sim2real::diag.has_q_bias())
        {
            const auto& bias = sim2real::diag.q_bias;
            for (size_t i = 0; i < data.joint_pos.size() && i < bias.size(); ++i)
            {
                data.joint_pos[i] += bias[i];
            }
        }

        // ---- diagnostic: IMU mounting rotation (default off) ----
        if (sim2real::diag.has_imu_rot)
        {
            const float d2r = 3.14159265358979323846f / 180.0f;
            const Eigen::Quaternionf qoff =
                Eigen::AngleAxisf(sim2real::diag.imu_yaw_deg * d2r, Eigen::Vector3f::UnitZ()) *
                Eigen::AngleAxisf(sim2real::diag.imu_pitch_deg * d2r, Eigen::Vector3f::UnitY()) *
                Eigen::AngleAxisf(sim2real::diag.imu_roll_deg * d2r, Eigen::Vector3f::UnitX());
            data.projected_gravity_b = qoff * data.projected_gravity_b;
            data.root_ang_vel_b = qoff * data.root_ang_vel_b;
        }
    }

    LowStatePtr lowstate;
};

}