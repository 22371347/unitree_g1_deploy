#pragma once

// ---------------------------------------------------------------------------
// 运行时障碍物配置（unitree_mujoco）
//
// 场景里同时存在两套障碍物，启动时按 `--obstacle` 二选一（另一套被物理禁用
// + 隐藏），避免同时挡路：
//   · "php" : <include file="php_field_terrain.xml"/> 的实验室实测地形
//             （被 scene_g1.xml 的 anchor body "php_field_anchor" 包住）
//   · "llp" : worldbody 下的单块长方体 "llp_vault_box"
//             默认 0.4(x 厚) × 5(y 长) × 0.355(z 露出地面的有效高)，近侧边距原点 3.0 m
//             （训练里是 0.6 m 高、箱心 z=0.055 下埋 0.245 m，露出部分 0.355 m，等价）
//   · "none": 两套都不启用（纯平地）
//
// 参数来源：simulate/config.yaml 的 obstacle 段，可被命令行覆盖：
//   -o/--obstacle            llp | php | none
//   --obstacle-dist          near-edge 到原点（世界 x=0）的距离，米
//   --obstacle-thick/-length/-height   盒子尺寸（米）
//
// 实现方式：直接改 mjModel 的 geom 字段（编译后的模型可改写），
// 因此不需要为每种障碍生成一份 XML。
// ---------------------------------------------------------------------------

#include <cmath>
#include <cstdio>
#include <string>

#include <mujoco/mujoco.h>

#include "param.h"

namespace obstacle
{

// group 5 在查看器和深度渲染里默认都不可见（mjv_defaultOption 只开 0/1/2）
inline constexpr int kHiddenGroup = 5;

inline void EnableGeom(mjModel* m, int g, bool active)
{
    if (g < 0 || g >= m->ngeom) return;
    m->geom_contype[g] = active ? 1 : 0;
    m->geom_conaffinity[g] = active ? 1 : 0;
    m->geom_group[g] = active ? 0 : kHiddenGroup;
}

inline void EnableBodyGeoms(mjModel* m, const char* body_name, bool active)
{
    const int bid = mj_name2id(m, mjOBJ_BODY, body_name);
    if (bid < 0) {
        std::printf("[obstacle] WARNING: body '%s' not found\n", body_name);
        return;
    }
    const int lo = m->body_geomadr[bid];
    const int n = m->body_geomnum[bid];
    for (int i = 0; i < n; ++i) EnableGeom(m, lo + i, active);
}

// 把 llp 长方体摆到 dist 处（近侧边），并更新 size（半长）。
inline void PlaceLlpBox(mjModel* m, double dist, double thick, double length, double height)
{
    const int g = mj_name2id(m, mjOBJ_GEOM, "llp_vault_box");
    if (g < 0) {
        std::printf("[obstacle] WARNING: geom 'llp_vault_box' not found\n");
        return;
    }
    const double sx = 0.5 * thick;   // 半厚（x）
    const double sy = 0.5 * length;  // 半长（y）
    const double sz = 0.5 * height;  // 半高（z）

    m->geom_size[3 * g + 0] = sx;
    m->geom_size[3 * g + 1] = sy;
    m->geom_size[3 * g + 2] = sz;

    m->geom_pos[3 * g + 0] = dist + sx;  // 近侧边 x = dist
    m->geom_pos[3 * g + 1] = 0.0;
    m->geom_pos[3 * g + 2] = sz;         // 底面贴地

    // geom_size 改过以后必须同步 broadphase 用的包围球半径
    m->geom_rbound[g] = std::sqrt(sx * sx + sy * sy + sz * sz);
}

// 在每一次 LoadModel 之后调用（初载 / 拖放 / 重新加载都会走这里）。
inline void Apply(mjModel* m)
{
    if (!m) return;

    const auto& c = param::config;
    std::string type = c.obstacle.empty() ? "llp" : c.obstacle;

    const int box = mj_name2id(m, mjOBJ_GEOM, "llp_vault_box");

    if (type == "llp") {
        EnableBodyGeoms(m, "php_field_anchor", false);
        PlaceLlpBox(m, c.obstacle_dist, c.obstacle_thick, c.obstacle_length, c.obstacle_height);
        EnableGeom(m, box, true);
        std::printf("[obstacle] llp vault box: %.2f(thick) x %.2f(long) x %.2f(high) m,"
                    " near edge @ x=%.2f m\n",
                    c.obstacle_thick, c.obstacle_length, c.obstacle_height, c.obstacle_dist);
    } else if (type == "php") {
        EnableGeom(m, box, false);
        EnableBodyGeoms(m, "php_field_anchor", true);
        std::printf("[obstacle] php field terrain enabled (llp box hidden)\n");
    } else if (type == "none") {
        EnableGeom(m, box, false);
        EnableBodyGeoms(m, "php_field_anchor", false);
        std::printf("[obstacle] all obstacles disabled (flat ground)\n");
    } else {
        std::printf("[obstacle] WARNING: unknown obstacle '%s' (use llp|php|none); "
                    "falling back to 'llp'\n", type.c_str());
        EnableBodyGeoms(m, "php_field_anchor", false);
        PlaceLlpBox(m, c.obstacle_dist, c.obstacle_thick, c.obstacle_length, c.obstacle_height);
        EnableGeom(m, box, true);
    }
    std::fflush(stdout);
}

}  // namespace obstacle
