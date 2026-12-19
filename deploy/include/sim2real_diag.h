// Runtime diagnostics for the G1 sim2real loco investigation.
//
// These switches are deliberately off by default: the normal deployment path is
// bit-for-bit unchanged.  They let the C++ sim2sim reproduce the suspected
// sim2real boundary effects without touching the trained policy.
#pragma once

#include <string>
#include <vector>

namespace sim2real
{

struct DiagConfig
{
    // ---- fixed command (velocity_commands observation) ----
    bool fixed_cmd = false;
    float cmd_vx = 0.0f;   // target vx [m/s]
    float cmd_vy = 0.0f;   // target vy [m/s]
    float cmd_wz = 0.0f;   // target wz [rad/s]
    int command_start_steps = 0;  // hold zero command for this many policy steps

    // ---- joint encoder zero bias ----
    // q_obs = q_sim + q_bias,  q_cmd_sim = q_cmd_policy - q_bias.
    // q_bias is in policy joint order (P1_JOINT_ORDER / deploy.yaml order).
    std::vector<float> q_bias;
    bool has_q_bias() const { return !q_bias.empty(); }

    // ---- IMU / projected_gravity mounting rotation (degrees) ----
    // Measured gravity and angular velocity are rotated by this frame offset.
    bool has_imu_rot = false;
    float imu_roll_deg = 0.0f;
    float imu_pitch_deg = 0.0f;
    float imu_yaw_deg = 0.0f;

    // ---- depth frame-hold ----
    // 0 = disabled (read every policy step); otherwise hold at this rate [Hz].
    double depth_hold_hz = 0.0;
    bool has_depth_hold() const { return depth_hold_hz > 0.0; }

    // ---- actuator gains ----
    double kp_scale = 1.0;
    double kd_scale = 1.0;

    // ---- pipeline delay (policy steps, 20 ms each) ----
    int action_delay_steps = 0;
    int obs_delay_steps = 0;

    // ---- controller run control ----
    std::string start_state;       // e.g. "Llp"; empty = Passive
    double run_duration_s = 0.0;   // 0 = run forever
    std::string trace_path;        // optional controller CSV trace
    std::string dump_obs_prefix;   // optional dump of the first policy obs/action
    int dump_steps = 50;           // how many policy steps to dump (obs/action/depth)
    bool zero_action = false;      // bypass policy and command q_default (stand test)
    bool sim_time_sync = false;    // run policy on LowState tick instead of wall time
    bool wait_fresh_lowstate = false;  // wait until LowState tick >= target before observing
};

inline DiagConfig diag;

}  // namespace sim2real
