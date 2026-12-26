#pragma once

class UnitreeSDK2BridgeBase;

#include <atomic>
#include <mutex>

// Set by the LowCmd bridge as soon as a controller commands a non-zero joint
// stiffness (i.e. an active stance/policy state).  Used by --hold-until-policy
// to keep the robot at its initial pose until the controller is actually ready.
inline std::atomic<bool> g_lowcmd_active{false};

// Serialises the DDS bridge's mjData access with mj_step / mj_forward.
// Without this the 1 kHz bridge can write d->ctrl or read sensordata in the
// middle of a physics step.
inline std::mutex g_mj_mutex;

// Set by the bridge thread; used by the physics thread for synchronous PD.
inline UnitreeSDK2BridgeBase* g_bridge = nullptr;

// Runtime actuator mode: true = compute PD inside the physics step (5 ms);
// false = use the asynchronous 1 kHz DDS bridge (real-robot-like).
inline std::atomic<bool> g_use_sync_pd{false};

// mode 2 (scene/zx): reproduce the teammate bridge's unilateral speed guard
// (zero torque when a joint is at/over its hardware velocity limit and the
// torque would accelerate it further).
inline std::atomic<bool> g_velocity_guard{false};

// Diagnostic: the loaded MJCF already contains <position> actuators (kp/kv
// compiled).  Drive them with LowCmd.q (and LowCmd.tau as feed-forward bias),
// exactly like the teammate training/play MuJoCo sim2sim.  Unlike the
// runtime <motor>-conversion experiment this does not rewrite the actuator
// type or kp/kd at run time.
inline std::atomic<bool> g_position_drive{false};
