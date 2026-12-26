// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// !!! hack code: make glfw_adapter.window_ public
#define private public
#include "glfw_adapter.h"
#undef private

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

#include <mujoco/mujoco.h>
#include "simulate.h"
#include "array_safety.h"
#include "unitree_sdk2_bridge.h"
#include "param.h"
#include "depth_camera.h"
#include "obstacle.h"
#include "sim_release.h"
#include "depth_shm.h"
#include "plant_mode_shm.h"

#define MUJOCO_PLUGIN_DIR "mujoco_plugin"
#define NUM_MOTOR_IDL_GO 20

static plant_mode::Shared* g_plant_mode = nullptr;

// 0 = real/original plant (Passive/FixStand): 0.002 s / Euler / pyramidal / ±25 Nm,
//     1 kHz async DDS PD.
// 1 = training plant (our LLP/D50/D51/C2 policies): 0.005 s / implicitfast /
//     elliptic / impratio 10 / ±50 Nm, 5 ms synchronous explicit PD (training/helper).
static void ApplyPlantMode(mjModel* m, int mode)
{
  if (!m) return;
  // mode 0: original/real plant (Passive/FixStand)
  // mode 1: training plant (LLP/C2/D50): 5 ms implicitfast + elliptic/impratio10
  // mode 2: training/team plant (zx/Velocity/LLP): 5 ms implicitfast +
  //         pyramidal/impratio1 + the asynchronous 1 kHz explicit-PD bridge.
  //         Set explicitly instead of trusting the scene file: the zx scene has
  //         these options but the LLP/D50 scene did not (default 2 ms Euler),
  //         which silently changed the training timestep.
  if (mode == 1) {
    m->opt.timestep = 0.005;
    m->opt.integrator = 3;   // implicitfast
    m->opt.cone = 1;         // elliptic
    m->opt.impratio = 10.0;
  } else if (mode == 0) {
    m->opt.timestep = 0.002;
    m->opt.integrator = 0;   // Euler
    m->opt.cone = 0;         // pyramidal
    m->opt.impratio = 1.0;
  } else if (mode == 2) {
    m->opt.timestep = 0.005;
    m->opt.integrator = 3;   // implicitfast
    m->opt.cone = 0;         // pyramidal
    m->opt.impratio = 1.0;
  }
  m->opt.solver = 2;         // Newton (same in all profiles)
  m->opt.iterations = 100;

  if (mode != 2) {
    const double lim = (mode == 1) ? 50.0 : 25.0;
    for (const char* name : {"right_ankle_pitch", "right_ankle_roll", "waist_roll", "waist_pitch"}) {
      const int ai = mj_name2id(m, mjOBJ_ACTUATOR, name);
      if (ai >= 0) {
        m->actuator_ctrlrange[2 * ai] = -lim;
        m->actuator_ctrlrange[2 * ai + 1] = lim;
      }
    }
  }

  bool use_sync;
  if (param::config.pd_auto) {
    // PD mode is policy/training-specific:
    //   mode 2 (team Velocity/Zx/Recovery) = 1 kHz async;
    //   mode 1 (our LLP/D50/D51/C2) = 5 ms sync explicit PD (helper/training).
    // The zx/Velocity sync jitter was caused by running the team policy on the
    // training mode; the fix is the state-level scene/async, not changing mode 1.
    use_sync = (mode == 1);
  } else {
    use_sync = param::config.force_sync && !param::config.force_async;
  }
  g_use_sync_pd.store(use_sync);
  g_velocity_guard.store(mode == 2 && !param::config.no_velocity_guard);
}

extern "C"
{
#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <sys/errno.h>
#include <unistd.h>
#endif
}

class ElasticBand
{
public:
  ElasticBand(){};
  void Advance(std::vector<double> x, std::vector<double> dx)
  {
    std::vector<double> delta_x = {0.0, 0.0, 0.0};
    delta_x[0] = point_[0] - x[0];
    delta_x[1] = point_[1] - x[1];
    delta_x[2] = point_[2] - x[2];
    double distance = sqrt(delta_x[0] * delta_x[0] + delta_x[1] * delta_x[1] + delta_x[2] * delta_x[2]);

    std::vector<double> direction = {0.0, 0.0, 0.0};
    direction[0] = delta_x[0] / distance;
    direction[1] = delta_x[1] / distance;
    direction[2] = delta_x[2] / distance;

    double v = dx[0] * direction[0] + dx[1] * direction[1] + dx[2] * direction[2];

    f_[0] = (stiffness_ * (distance - length_) - damping_ * v) * direction[0];
    f_[1] = (stiffness_ * (distance - length_) - damping_ * v) * direction[1];
    f_[2] = (stiffness_ * (distance - length_) - damping_ * v) * direction[2];
  }


  double stiffness_ = 200;
  double damping_ = 100;
  std::vector<double> point_ = {0, 0, 3};
  double length_ = 0.0;
  bool enable_ = true;
  std::vector<double> f_ = {0, 0, 0};
};
inline ElasticBand elastic_band;


namespace
{
  namespace mj = ::mujoco;
  namespace mju = ::mujoco::sample_util;

  // constants
  const double syncMisalign = 0.1;       // maximum mis-alignment before re-sync (simulation seconds)
  const double simRefreshFraction = 0.7; // fraction of refresh available for simulation
  const int kErrorLength = 1024;         // load error string length

  // model and data
  mjModel *m = nullptr;
  mjData *d = nullptr;
  float *g_simtime = nullptr;
  uint32_t *g_policy_ready = nullptr;

  // control noise variables
  mjtNum *ctrlnoise = nullptr;

  using Seconds = std::chrono::duration<double>;

  // ---- sim2real diagnostics: initial pose + CSV state trace ----
  std::ofstream g_trace;
  double g_trace_next_time = 0.0;

  void OpenTrace(mjModel *model)
  {
    if (param::config.trace_file.empty()) return;
    g_trace.open(param::config.trace_file, std::ios::out);
    if (!g_trace)
    {
      std::printf("[trace] WARNING: cannot open '%s'\n", param::config.trace_file.c_str());
      return;
    }
    const int njoint = model->nq - 7;
    g_trace << "t,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz";
    for (int i = 0; i < njoint; ++i) g_trace << ",q" << i;
    for (int i = 0; i < njoint; ++i) g_trace << ",qd" << i;
    g_trace << "\n";
    g_trace.flush();
    std::printf("[trace] writing %s at %.1f Hz\n",
                param::config.trace_file.c_str(), param::config.trace_hz);
  }

  void ApplyInitPose(mjModel *model, mjData *data)
  {
    if (param::config.init_pose_file.empty()) return;
    try
    {
      YAML::Node y = YAML::LoadFile(param::config.init_pose_file);
      const auto root = y["root_pos"].as<std::vector<double>>();
      const auto joints = y["joints"].as<std::vector<double>>();
      if (root.size() != 3)
      {
        std::printf("[init-pose] WARNING: root_pos must have 3 values\n");
        return;
      }
      data->qpos[0] = root[0];
      data->qpos[1] = root[1];
      data->qpos[2] = root[2];
      data->qpos[3] = 1.0;
      data->qpos[4] = data->qpos[5] = data->qpos[6] = 0.0;

      const int free_j = mj_name2id(model, mjOBJ_JOINT, "floating_base_joint");
      std::vector<int> hinge_joints;
      for (int j = 0; j < model->njnt; ++j)
      {
        if (j != free_j) hinge_joints.push_back(j);
      }
      if (joints.size() != hinge_joints.size())
      {
        std::printf("[init-pose] WARNING: got %zu joint values, model has %zu\n",
                    joints.size(), hinge_joints.size());
        return;
      }
      for (size_t i = 0; i < hinge_joints.size(); ++i)
      {
        data->qpos[model->jnt_qposadr[hinge_joints[i]]] = joints[i];
      }
      std::fill(data->qvel, data->qvel + model->nv, 0.0);
      std::printf("[init-pose] applied %s (%zu joints, root z=%.3f)\n",
                  param::config.init_pose_file.c_str(), joints.size(), root[2]);
    }
    catch (const std::exception &e)
    {
      std::printf("[init-pose] WARNING: %s\n", e.what());
    }
  }

  void TraceMaybe(mjModel *model, mjData *data)
  {
    if (!g_trace.is_open()) return;
    if (data->time + 1e-9 < g_trace_next_time) return;
    const int njoint = model->nq - 7;
    const double qw = data->qpos[3], qx = data->qpos[4],
                 qy = data->qpos[5], qz = data->qpos[6];
    g_trace << std::setprecision(9)
            << data->time << ',' << data->qpos[0] << ',' << data->qpos[1] << ','
            << data->qpos[2] << ',' << qw << ',' << qx << ',' << qy << ',' << qz
            << ',' << data->qvel[0] << ',' << data->qvel[1] << ',' << data->qvel[2]
            << ',' << data->qvel[3] << ',' << data->qvel[4] << ',' << data->qvel[5];
    for (int i = 0; i < njoint; ++i) g_trace << ',' << data->qpos[7 + i];
    for (int i = 0; i < njoint; ++i) g_trace << ',' << data->qvel[6 + i];
    g_trace << "\n";
    const double hz = param::config.trace_hz > 0.0 ? param::config.trace_hz : 50.0;
    g_trace_next_time = data->time + 1.0 / hz;
  }

  //---------------------------------------- plugin handling -----------------------------------------

  // return the path to the directory containing the current executable
  // used to determine the location of auto-loaded plugin libraries
  std::string getExecutableDir()
  {
#if defined(_WIN32) || defined(__CYGWIN__)
    constexpr char kPathSep = '\\';
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      DWORD buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        DWORD written = GetModuleFileNameA(nullptr, realpath.get(), buf_size);
        if (written < buf_size)
        {
          success = true;
        }
        else if (written == buf_size)
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
        else
        {
          std::cerr << "failed to retrieve executable path: " << GetLastError() << "\n";
          return "";
        }
      }
      return realpath.get();
    }();
#else
    constexpr char kPathSep = '/';
#if defined(__APPLE__)
    std::unique_ptr<char[]> buf(nullptr);
    {
      std::uint32_t buf_size = 0;
      _NSGetExecutablePath(nullptr, &buf_size);
      buf.reset(new char[buf_size]);
      if (!buf)
      {
        std::cerr << "cannot allocate memory to store executable path\n";
        return "";
      }
      if (_NSGetExecutablePath(buf.get(), &buf_size))
      {
        std::cerr << "unexpected error from _NSGetExecutablePath\n";
      }
    }
    const char *path = buf.get();
#else
    const char *path = "/proc/self/exe";
#endif
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      std::uint32_t buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        std::size_t written = readlink(path, realpath.get(), buf_size);
        if (written < buf_size)
        {
          realpath.get()[written] = '\0';
          success = true;
        }
        else if (written == -1)
        {
          if (errno == EINVAL)
          {
            // path is already not a symlink, just use it
            return path;
          }

          std::cerr << "error while resolving executable path: " << strerror(errno) << '\n';
          return "";
        }
        else
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
      }
      return realpath.get();
    }();
#endif

    if (realpath.empty())
    {
      return "";
    }

    for (std::size_t i = realpath.size() - 1; i > 0; --i)
    {
      if (realpath.c_str()[i] == kPathSep)
      {
        return realpath.substr(0, i);
      }
    }

    // don't scan through the entire file system's root
    return "";
  }

  // scan for libraries in the plugin directory to load additional plugins
  void scanPluginLibraries()
  {
    // check and print plugins that are linked directly into the executable
    int nplugin = mjp_pluginCount();
    if (nplugin)
    {
      std::printf("Built-in plugins:\n");
      for (int i = 0; i < nplugin; ++i)
      {
        std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
      }
    }

    // define platform-specific strings
#if defined(_WIN32) || defined(__CYGWIN__)
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif

    // try to open the ${EXECDIR}/plugin directory
    // ${EXECDIR} is the directory containing the simulate binary itself
    const std::string executable_dir = getExecutableDir();
    if (executable_dir.empty())
    {
      return;
    }

    const std::string plugin_dir = getExecutableDir() + sep + MUJOCO_PLUGIN_DIR;
    mj_loadAllPluginLibraries(
        plugin_dir.c_str(), +[](const char *filename, int first, int count)
                            {
        std::printf("Plugins registered by library '%s':\n", filename);
        for (int i = first; i < first + count; ++i) {
          std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
        } });
  }

  //------------------------------------------- simulation -------------------------------------------

  mjModel *LoadModel(const char *file, mj::Simulate &sim)
  {
    // this copy is needed so that the mju::strlen call below compiles
    char filename[mj::Simulate::kMaxFilenameLength];
    mju::strcpy_arr(filename, file);

    // make sure filename is not empty
    if (!filename[0])
    {
      return nullptr;
    }

    // load and compile
    char loadError[kErrorLength] = "";
    mjModel *mnew = 0;
    if (mju::strlen_arr(filename) > 4 &&
        !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                      mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
    {
      mnew = mj_loadModel(filename, nullptr);
      if (!mnew)
      {
        mju::strcpy_arr(loadError, "could not load binary model");
      }
    }
    else
    {
      mnew = mj_loadXML(filename, nullptr, loadError, kErrorLength);
      // remove trailing newline character from loadError
      if (loadError[0])
      {
        int error_length = mju::strlen_arr(loadError);
        if (loadError[error_length - 1] == '\n')
        {
          loadError[error_length - 1] = '\0';
        }
      }
    }

    mju::strcpy_arr(sim.load_error, loadError);

    if (!mnew)
    {
      std::printf("%s\n", loadError);
      return nullptr;
    }

    // compiler warning: print and pause
    if (loadError[0])
    {
      // mj_forward() below will print the warning message
      std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
      sim.run = 0;
    }

    // 障碍物（llp 长方体 / php 地形 / 无）在每次加载模型后重新应用。
    obstacle::Apply(mnew);

    return mnew;
  }

  // simulate in background thread (while rendering in main thread)
  void PhysicsLoop(mj::Simulate &sim)
  {
    // cpu-sim syncronization point
    std::chrono::time_point<mj::Simulate::Clock> syncCPU;
    mjtNum syncSim = 0;
    bool policy_ready_seen = false;
    std::chrono::steady_clock::time_point policy_ready_t0;
    uint32_t last_plant_seq = 0;

    // ChannelFactory::Instance()->Init(0);
    // UnitreeDds ud(d);

    // run until asked to exit
    while (!sim.exitrequest.load())
    {
      if (sim.droploadrequest.load())
      {
        sim.LoadMessage(sim.dropfilename);
        mjModel *mnew = LoadModel(sim.dropfilename, sim);
        sim.droploadrequest.store(false);

        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.dropfilename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          mj_forward(m, d);

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = (mjtNum *)malloc(sizeof(mjtNum) * m->nu);
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      if (sim.uiloadrequest.load())
      {
        sim.uiloadrequest.fetch_sub(1);
        sim.LoadMessage(sim.filename);
        mjModel *mnew = LoadModel(sim.filename, sim);
        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          sim.Load(mnew, dnew, sim.filename);

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          mj_forward(m, d);

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      // sleep for 1 ms or yield, to let main thread run
      //  yield results in busy wait - which has better timing but kills battery life
      if (sim.run && sim.busywait)
      {
        std::this_thread::yield();
      }
      else
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      {
        // lock the sim mutex
        const std::unique_lock<std::recursive_mutex> lock(sim.mtx);

        // run only if model is present
        if (m)
        {
          // Controller-published plant/PD profile (real vs training).
          if (g_plant_mode) {
            const uint32_t seq = g_plant_mode->seq.load(std::memory_order_acquire);
            if (seq != last_plant_seq) {
              const uint32_t mode = g_plant_mode->mode.load(std::memory_order_relaxed);
              {
                std::lock_guard<std::mutex> lock_mj(g_mj_mutex);
                ApplyPlantMode(m, static_cast<int>(mode));
              }
              g_plant_mode->ack.store(seq, std::memory_order_release);
              last_plant_seq = seq;
              sim.speed_changed = true;
            }
          }

          // running (optionally held at the initial pose until a controller
          // commands non-zero joint stiffness, e.g. when Llp becomes active)
          bool held_for_controller =
              param::config.hold_until_policy && !g_lowcmd_active.load();
          if (!held_for_controller && param::config.hold_until_policy_ready &&
              g_policy_ready && *g_policy_ready == 0)
          {
            held_for_controller = true;
          }
          // Give the DDS bridge time to actually apply the first policy action;
          // otherwise the first 5 ms physics step may still use the q_default seed.
          if (param::config.hold_until_policy_ready && g_policy_ready)
          {
            if (*g_policy_ready && !held_for_controller)
            {
              if (!policy_ready_seen)
              {
                policy_ready_seen = true;
                policy_ready_t0 = std::chrono::steady_clock::now();
              }
              const double settle_s = param::config.policy_ready_settle_ms * 1e-3;
              if (std::chrono::duration<double>(std::chrono::steady_clock::now() - policy_ready_t0).count() < settle_s)
                held_for_controller = true;
            }
            else if (!*g_policy_ready)
            {
              policy_ready_seen = false;
            }
          }
          if (sim.run && !held_for_controller)
          {
            bool stepped = false;

            // record cpu time at start of iteration
            const auto startCPU = mj::Simulate::Clock::now();

            // elapsed CPU and simulation time since last sync
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim = d->time - syncSim;

            // inject noise
            if (sim.ctrl_noise_std)
            {
              // convert rate and scale to discrete time (Ornstein–Uhlenbeck)
              mjtNum rate = mju_exp(-m->opt.timestep / mju_max(sim.ctrl_noise_rate, mjMINVAL));
              mjtNum scale = sim.ctrl_noise_std * mju_sqrt(1 - rate * rate);

              for (int i = 0; i < m->nu; i++)
              {
                // update noise
                ctrlnoise[i] = rate * ctrlnoise[i] + scale * mju_standardNormal(nullptr);

                // apply noise
                d->ctrl[i] = ctrlnoise[i];
              }
            }

            // requested slow-down factor
            double slowdown = 100 / sim.percentRealTime[sim.real_time_index];

            // misalignment condition: distance from target sim time is bigger than syncmisalign
            bool misaligned =
                mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > syncMisalign;

            // out-of-sync (for any reason): reset sync times, step
            if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed)
            {
              // re-sync
              syncCPU = startCPU;
              syncSim = d->time;
              sim.speed_changed = false;

              // run single step, let next iteration deal with timing
              {
                std::lock_guard<std::mutex> lock_mj(g_mj_mutex);
                if (g_use_sync_pd.load() && g_bridge)
                    g_bridge->ApplyLowCmd();
                mj_step(m, d);
                // Refresh sensordata after the step (team-sim parity). Without
                // this the 1 kHz explicit-PD bridge reads q/dq from before the
                // integration, adding one full 5 ms plant step of feedback lag.
                if (!param::config.no_fwd_after_step)
                    mj_forward(m, d);
              }
              stepped = true;
            }

            // in-sync: step until ahead of cpu
            else
            {
              bool measured = false;
              mjtNum prevSim = d->time;

              double refreshTime = simRefreshFraction / sim.refresh_rate;

              // step while sim lags behind cpu and within refreshTime
              while (Seconds((d->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                     mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
              {
                // measure slowdown before first step
                if (!measured && elapsedSim)
                {
                  sim.measured_slowdown =
                      std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
                  measured = true;
                }

                // elastic band on base link
                if (param::config.enable_elastic_band == 1)
                {
                  if (elastic_band.enable_)
                  {
                    std::vector<double> x = {d->qpos[0], d->qpos[1], d->qpos[2]};
                    std::vector<double> dx = {d->qvel[0], d->qvel[1], d->qvel[2]};

                    elastic_band.Advance(x, dx);

                    d->xfrc_applied[param::config.band_attached_link] = elastic_band.f_[0];
                    d->xfrc_applied[param::config.band_attached_link + 1] = elastic_band.f_[1];
                    d->xfrc_applied[param::config.band_attached_link + 2] = elastic_band.f_[2];
                  }
                }

                // call mj_step
                {
                  std::lock_guard<std::mutex> lock_mj(g_mj_mutex);
                  if (g_use_sync_pd.load() && g_bridge)
                      g_bridge->ApplyLowCmd();
                  mj_step(m, d);
                  // Refresh sensordata after the step (team-sim parity); the
                  // 1 kHz explicit-PD bridge otherwise sees pre-integration q/dq.
                  if (!param::config.no_fwd_after_step)
                      mj_forward(m, d);
                }
                // Publish sim time immediately after every physics step so the
                // controller's 50 Hz sim-time loop sees 5 ms granularity instead
                // of a coarse jump once per outer loop.
                if (g_simtime) *g_simtime = static_cast<float>(d->time);
                stepped = true;

                // break if reset
                if (d->time < prevSim)
                {
                  break;
                }
              }
            }

            // save current state to history buffer
            if (stepped)
            {
              if (!param::config.headless) sim.AddToHistory();
              // Publish depth from the physics thread (owns mjData here; rate-limited internally).
              depth_camera::MaybeUpdate(m, d);
              TraceMaybe(m, d);
            }
          }

          // paused
          else
          {
            // run mj_forward, to update rendering and joint sliders
            {
              std::lock_guard<std::mutex> lock_mj(g_mj_mutex);
              mj_forward(m, d);
            }
            if (g_simtime) *g_simtime = static_cast<float>(d->time);
            // Still publish depth while the robot is held so the policy/consumer
            // sees a valid image before the first dynamic step.
            depth_camera::MaybeUpdate(m, d);
            sim.speed_changed = true;
          }
          if (g_simtime) *g_simtime = static_cast<float>(d->time);
        }
      } // release std::lock_guard<std::mutex>
    }
  }
} // namespace

//-------------------------------------- physics_thread --------------------------------------------

void PhysicsThread(mj::Simulate *sim, const char *filename)
{
  // request loadmodel if file given (otherwise drag-and-drop)
  if (filename != nullptr)
  {
    sim->LoadMessage(filename);
    m = LoadModel(filename, *sim);
    if (m)
      d = mj_makeData(m);
    if (d)
    {
      if (!param::config.headless)
      {
        // Simulate::Load waits for the render thread to consume loadrequest;
        // in headless mode there is no render loop, so skip the UI handshake.
        sim->Load(m, d, filename);
      }
      ApplyInitPose(m, d);
      OpenTrace(m);
      mj_forward(m, d);
      {
        std::lock_guard<std::mutex> lock_mj(g_mj_mutex);
        ApplyPlantMode(m, 0);  // start in the real-profile while Passive/FixStand
      }

      // allocate ctrlnoise
      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);

      // Set up the depth camera (shared memory + intrinsics), once per model load.
      depth_camera::Init(m);
    }
    else
    {
      sim->LoadMessageClear();
    }
  }

  if (param::config.start_delay_s > 0.0)
  {
    std::printf("[sim] holding physics for %.2f s while controller connects...\n",
                param::config.start_delay_s);
    std::fflush(stdout);
    std::this_thread::sleep_for(
        std::chrono::duration<double>(param::config.start_delay_s));
  }

  PhysicsLoop(*sim);

  // delete everything we allocated
  depth_camera::Shutdown();
  free(ctrlnoise);
  mj_deleteData(d);
  mj_deleteModel(m);

  exit(0);
}

void *UnitreeSdk2BridgeThread(void *arg)
{
  // Wait for mujoco data
  while (true)
  {
    if (d)
    {
      std::cout << "Mujoco data is prepared" << std::endl;
      break;
    }
    usleep(500000);
  }

  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);


  int body_id = mj_name2id(m, mjOBJ_BODY, "torso_link");
  if (body_id < 0) {
    body_id = mj_name2id(m, mjOBJ_BODY, "base_link");
  }
  param::config.band_attached_link = 6 * body_id;
  
  std::unique_ptr<UnitreeSDK2BridgeBase> interface = nullptr;
  if (m->nu > NUM_MOTOR_IDL_GO) {
    interface = std::make_unique<G1Bridge>(m, d);
  } else {
    interface = std::make_unique<Go2Bridge>(m, d);
  }
  g_bridge = interface.get();
  interface->start();
  
  while (true)
  {
    sleep(1);
  }
}
//------------------------------------------ main --------------------------------------------------

// machinery for replacing command line error by a macOS dialog box when running under Rosetta
#if defined(__APPLE__) && defined(__AVX__)
extern void DisplayErrorDialogBox(const char *title, const char *msg);
static const char *rosetta_error_msg = nullptr;
__attribute__((used, visibility("default"))) extern "C" void _mj_rosettaError(const char *msg)
{
  rosetta_error_msg = msg;
}
#endif

// user keyboard callback
void user_key_cb(GLFWwindow* window, int key, int scancode, int act, int mods) {
  if (act==GLFW_PRESS)
  {
    if(param::config.enable_elastic_band == 1) {
      if (key==GLFW_KEY_9) {
        elastic_band.enable_ = !elastic_band.enable_;
      } else if (key==GLFW_KEY_7 || key==GLFW_KEY_UP) {
        elastic_band.length_ -= 0.1;
      } else if (key==GLFW_KEY_8 || key==GLFW_KEY_DOWN) {
        elastic_band.length_ += 0.1;
      }
    }
    if(key==GLFW_KEY_BACKSPACE) {
      mj_resetData(m, d);
      mj_forward(m, d);
    }
  }
}

// run event loop
int main(int argc, char **argv)
{

  // display an error if running on macOS under Rosetta 2
#if defined(__APPLE__) && defined(__AVX__)
  if (rosetta_error_msg)
  {
    DisplayErrorDialogBox("Rosetta 2 is not supported", rosetta_error_msg);
    std::exit(1);
  }
#endif

  // print version, check compatibility
  std::printf("MuJoCo version %s\n", mj_versionString());
  if (mjVERSION_HEADER != mj_version())
  {
    mju_error("Headers and library have different versions");
  }

  // scan for libraries in the plugin directory to load additional plugins
  scanPluginLibraries();

  mjvCamera cam;
  mjv_defaultCamera(&cam);

  mjvOption opt;
  mjv_defaultOption(&opt);

  mjvPerturb pert;
  mjv_defaultPerturb(&pert);

  // Load simulation configuration
  std::filesystem::path proj_dir = std::filesystem::path(getExecutableDir()).parent_path();
  param::config.load_from_yaml(proj_dir / "config.yaml");
  param::helper(argc, argv);
  g_position_drive.store(param::config.position_servo);
  depth_camera::SetSimTimeMode(param::config.depth_sim_time);
  if(param::config.robot_scene.is_relative()) {
    param::config.robot_scene = proj_dir.parent_path() / param::config.robot_scene;
  }
  // Manual-test default: held in the FixStand pose; the agent passes
  // --init-pose simulate/init_pose_llp.yaml when it wants the training default.
  if (param::config.init_pose_file.empty()) {
    param::config.init_pose_file =
        (proj_dir.parent_path() / "simulate" / "init_pose_fixstand.yaml").string();
  }
  std::printf("[sim] depth_stream=%s hold_until_policy=%d hold_ready=%d pd_auto=%d force_sync=%d force_async=%d fwd_after_step=%d position_servo=%d depth_sim_time=%d init_pose=%s\n",
              param::config.depth_stream.c_str(),
              static_cast<int>(param::config.hold_until_policy),
              static_cast<int>(param::config.hold_until_policy_ready),
              static_cast<int>(param::config.pd_auto),
              static_cast<int>(param::config.force_sync),
              static_cast<int>(param::config.force_async),
              static_cast<int>(!param::config.no_fwd_after_step),
              static_cast<int>(param::config.position_servo),
              static_cast<int>(param::config.depth_sim_time),
              param::config.init_pose_file.c_str());
  std::fflush(stdout);

  // simulate object encapsulates the UI
  auto sim = std::make_unique<mj::Simulate>(
    std::make_unique<mj::GlfwAdapter>(),
    &cam, &opt, &pert, /* is_passive = */ false);

  if (param::config.headless)
  {
    // Keep the GLFW window/context (needed for depth) but do not render it.
    glfwHideWindow(static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window_);
  }

  // Publish simulation time for the controller's optional sim-time-sync mode.
  // This avoids the jitter of using the DDS LowState tick for timing.
  static depth_shm::Writer simtime_writer;
  if (simtime_writer.Create("llp_simtime_shm", sizeof(float)))
  {
    *simtime_writer.data() = 0.0f;
    g_simtime = simtime_writer.data();
  }
  static depth_shm::Writer policy_ready_writer;
  if (policy_ready_writer.Create("llp_policy_ready_shm", sizeof(uint32_t)))
  {
    g_policy_ready = reinterpret_cast<uint32_t*>(policy_ready_writer.data());
    *g_policy_ready = 0;
  }

  // Plant/PD mode handshake (real Passive/FixStand vs training policies).
  g_plant_mode = plant_mode::Create();
  if (!g_plant_mode) {
    std::printf("[sim] WARNING: failed to create plant-mode shm; using static plant/PD mode\n");
    std::fflush(stdout);
  }

  // Depth camera: create the hidden offscreen GL context on the main thread
  // (GLFW is initialised by the adapter above) before the physics thread starts;
  // the physics thread takes ownership of it in depth_camera::Init().
  depth_camera::ConfigureStreams(param::config.depth_stream);
  depth_camera::SetZxDepthDelay(param::config.zx_depth_delay_ms * 1e-3);
  depth_camera::PrepareContext();

  std::thread unitree_thread(UnitreeSdk2BridgeThread, nullptr);

  // start physics thread
  std::thread physicsthreadhandle(&PhysicsThread, sim.get(), param::config.robot_scene.c_str());
  // start simulation UI loop (blocking call)
  glfwSetKeyCallback(static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window_,user_key_cb);
  if (param::config.headless)
  {
    // The physics thread is already running.  Just keep the process alive; the
    // viewer's RenderLoop is the main CPU consumer in software GL.
    while (!sim->exitrequest.load())
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }
  else
  {
    sim->RenderLoop();
  }
  physicsthreadhandle.join();

  pthread_exit(NULL);
  return 0;
}
