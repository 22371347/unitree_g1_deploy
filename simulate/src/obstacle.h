#pragma once

// ---------------------------------------------------------------------------
// 运行时障碍物配置（unitree_mujoco）
//
// 场景里同时存在两套障碍物，启动时按 `--obstacle` 二选一（另一套被物理禁用
// + 隐藏），避免同时挡路：
//   · "php"/"g1depth" : <include file="php_field_terrain.xml"/> 的实验室实测地形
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

// 把一个箱体 geom 摆到 dist 处（近侧边），并更新 size（半长）。
// y_center / z_center: 箱体中心 y / z；z_center < 0 表示“底面贴地”。
inline void PlaceBox(mjModel* m, const char* geom_name,
                     double dist, double thick, double length, double height,
                     double y_center, double z_center)
{
    const int g = mj_name2id(m, mjOBJ_GEOM, geom_name);
    if (g < 0) {
        std::printf("[obstacle] WARNING: geom '%s' not found\n", geom_name);
        return;
    }
    const double sx = 0.5 * thick;   // 半厚（x）
    const double sy = 0.5 * length;  // 半长（y）
    const double sz = 0.5 * height;  // 半高（z）

    m->geom_size[3 * g + 0] = sx;
    m->geom_size[3 * g + 1] = sy;
    m->geom_size[3 * g + 2] = sz;

    m->geom_pos[3 * g + 0] = dist + sx;  // 近侧边 x = dist
    m->geom_pos[3 * g + 1] = y_center;
    m->geom_pos[3 * g + 2] = (z_center >= 0.0) ? z_center : sz;

    // geom_size 改过以后必须同步 broadphase 用的包围球半径
    m->geom_rbound[g] = std::sqrt(sx * sx + sy * sy + sz * sz);
}

inline void PlaceLlpBox(mjModel* m, double dist, double thick, double length, double height,
                        double y_center, double z_center)
{
    PlaceBox(m, "llp_vault_box", dist, thick, length, height, y_center, z_center);
}

// 在每一次 LoadModel 之后调用（初载 / 拖放 / 重新加载都会走这里）。
inline void Apply(mjModel* m)
{
    if (!m) return;

    const auto& c = param::config;
    std::string type = c.obstacle.empty() ? "llp" : c.obstacle;

    const int box = mj_name2id(m, mjOBJ_GEOM, "llp_vault_box");
    const int php = mj_name2id(m, mjOBJ_BODY, "php_field_anchor");
    if (box < 0 && php < 0) {
        // Scene carries its own obstacle (e.g. scene_climb_v2_zx.xml climb_box).
        return;
    }

    if (type == "llp" || type == "llp_train") {
        EnableBodyGeoms(m, "php_field_anchor", false);
        if (type == "llp_train") {
            // 与 LLP 训练（LightLP / G1 vault 24801）完全一致的障碍：
            //   obstacle_size=(0.4, 10.0, 0.6), obstacle_pos=(1.7, 0.5, 0.055)
            //   机器人起点 x=-6.517, y=0.618（yaw≈0）=> 相对：近边 8.017 m，
            //   中心 y=-0.118；箱体中心 z=0.055（埋地 0.245）=> 顶面 0.355 m。
            const double dist = 8.017, y = -0.118, z = 0.055;
            PlaceLlpBox(m, dist, 0.4, 10.0, 0.6, y, z);
            EnableGeom(m, box, true);
            std::printf("[obstacle] llp_train box: 0.40x10.00x0.60 m, top z=%.3f m,"
                        " centre y=%.3f, near edge @ x=%.3f m\n",
                        z + 0.3, y, dist);
        } else {
            PlaceLlpBox(m, c.obstacle_dist, c.obstacle_thick, c.obstacle_length,
                        c.obstacle_height, c.obstacle_y, c.obstacle_z);
            EnableGeom(m, box, true);
            const double top = (c.obstacle_z >= 0.0 ? c.obstacle_z : 0.5 * c.obstacle_height)
                               + 0.5 * c.obstacle_height;
            std::printf("[obstacle] llp vault box: %.2f(thick) x %.2f(long) x %.2f(high) m,"
                        " top z=%.3f m, centre y=%.3f, near edge @ x=%.2f m\n",
                        c.obstacle_thick, c.obstacle_length, c.obstacle_height, top,
                        c.obstacle_y, c.obstacle_dist);
        }
    } else if (type == "php" || type == "g1depth") {
        EnableGeom(m, box, false);
        EnableBodyGeoms(m, "php_field_anchor", true);
        // 单块越障箱（php_obstacle_box.xml）：默认 0.704(x) × 1.482(y) × 0.586(z)
        PlaceBox(m, "php_vault_box", c.obstacle_dist, c.php_box_thick, c.php_box_length,
                 c.php_box_height, c.php_box_y, c.php_box_z);
        const double top = (c.php_box_z >= 0.0 ? c.php_box_z : 0.5 * c.php_box_height)
                           + 0.5 * c.php_box_height;
        std::printf("[obstacle] php vault box: %.3f(thick) x %.3f(long) x %.3f(high) m,"
                    " top z=%.3f m, centre y=%.3f, near edge @ x=%.3f m\n",
                    c.php_box_thick, c.php_box_length, c.php_box_height, top,
                    c.php_box_y, c.obstacle_dist);
    } else if (type == "zx") {
        EnableGeom(m, box, false);
        EnableBodyGeoms(m, "php_field_anchor", true);
        // 治骁 depth_ppo_30000 训练越障箱：
        //   README §7：横向宽 1.044 m、沿行进方向厚 0.713 m、顶面距地 0.586 m；
        //   训练箱体总高 0.66 m，箱底埋入地面（露出 0.586 m，等价于底面贴地高 0.586）。
        //   起点建议：骨盆距前侧约 1.99 m、正对箱体，指令 [1,0,0]。
        PlaceBox(m, "php_vault_box", c.zx_box_dist, c.zx_box_thick, c.zx_box_length,
                 c.zx_box_height, c.zx_box_y, c.zx_box_z);
        const double top = (c.zx_box_z >= 0.0 ? c.zx_box_z : 0.5 * c.zx_box_height)
                           + 0.5 * c.zx_box_height;
        std::printf("[obstacle] zx vault box: %.3f(thick) x %.3f(long) x %.3f(high) m,"
                    " top z=%.3f m, centre y=%.3f, near edge @ x=%.3f m\n",
                    c.zx_box_thick, c.zx_box_length, c.zx_box_height, top,
                    c.zx_box_y, c.zx_box_dist);
    } else if (type == "none") {
        EnableGeom(m, box, false);
        EnableBodyGeoms(m, "php_field_anchor", false);
        std::printf("[obstacle] all obstacles disabled (flat ground)\n");
    } else {
        std::printf("[obstacle] WARNING: unknown obstacle '%s' (use llp|llp_train|php|zx|g1depth|none); "
                    "falling back to 'llp'\n", type.c_str());
        EnableBodyGeoms(m, "php_field_anchor", false);
        PlaceLlpBox(m, c.obstacle_dist, c.obstacle_thick, c.obstacle_length,
                    c.obstacle_height, c.obstacle_y, c.obstacle_z);
        EnableGeom(m, box, true);
    }
    std::fflush(stdout);
}

}  // namespace obstacle
