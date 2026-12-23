#pragma once

// ---------------------------------------------------------------------------
// 运行时障碍物配置（unitree_mujoco）
//
// 场景里同时存在三套障碍物，启动时按 `--obstacle` 三选一（其余套装被物理禁用
// + 隐藏），避免同时挡路：
//   · "llp"/"llp_train" : worldbody 下的单块长方体 "llp_vault_box"
//             默认 0.4(x 厚) × 5(y 长) × 0.355(z 露出地面的有效高)，近侧边距原点 3.0 m
//             （训练里是 0.6 m 高、箱心 z=0.055 下埋 0.245 m，露出部分 0.355 m，等价）
//   · "depth52000" : 与 llp 共用 llp_vault_box，但固定为训练等价几何
//             0.4(x) × 10(y) × 0.6(z) m，箱心 z=0.055（露出 0.355 m），
//             近边距离 = obstacle_dist，中心 y = obstacle_y
//   · "g1depth"/"dx" : 24801 / G1_new_URDF_training_review 训练等价箱
//             与 llp_train 同摆放：0.4(x) × 10(y) × 0.6(z)，箱心 z=0.055（顶 0.355 m），
//             近边距原点 8.017 m，中心 y=-0.118 m
//   · "php"/"zx" : anchor body "php_field_anchor"
//             里 include 的越障箱 "php_vault_box"（php_obstacle_box.xml）
//   · "yf"/"yz" : 与 llp 共用 llp_vault_box，按各自训练箱的绝对位姿摆放（PlaceBoxPose）
//   · "field"（别名 terrain / php_field）: anchor body "field_terrain_anchor"
//             里 include 的实验室实测障碍场 php_field_terrain.xml
//             （缓坡 0→0.235 m → 低平台 → 台阶到 0.60 m 顶部平台 → 下行台阶
//              → 31 cm 箱；两侧全段 80 cm 高栏杆）
//   · "none": 三套都不启用（纯平地；场景自带的障碍如 zx climb_box 不受影响）
//
// 参数来源：simulate/config.yaml 的 obstacle 段，可被命令行覆盖：
//   -o/--obstacle            llp | llp_train | php | zx | g1depth (dx) | field | none
//   --obstacle-dist          near-edge 到原点（世界 x=0）的距离，米
//   --obstacle-thick/-length/-height   盒子尺寸（米）
//
// 实现方式：直接改 mjModel 的 geom 字段（编译后的模型可改写），
// 因此不需要为每种障碍生成一份 XML。
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

#include <mujoco/mujoco.h>

#include "param.h"

namespace obstacle
{

// group 5 在查看器和深度渲染里默认都不可见（mjv_defaultOption 只开 0/1/2）
inline constexpr int kHiddenGroup = 5;

// ---------------------------------------------------------------------------
// 静态碰撞 BVH/AABB 刷新（必须！）
//
// MuJoCo 3.x 在编译时就把「焊死在世界上的静态 body」的 BVH（geom_aabb/bvh_aabb）
// 缓存进 mjModel；mj_setConst 不会重建它。运行时只改 geom_pos/geom_size/geom_quat
// 的话，宽相位仍用旧的包围盒去裁剪候选对 → 新位置/更高/旋转后的箱体根本不会被
// 拿去做窄相位碰撞，表现为「机器人直接穿模、没有任何碰撞反应」（yz 箱顶 0.754 m、
// yf 箱顶 0.586 m 都超出原 llp_vault_box 的编译期 AABB 顶面 0.355 m）。
// 因此每次改完障碍几何都要按当前几何重建静态 body 的 BVH 包围盒。
// ---------------------------------------------------------------------------
inline void RefreshStaticBvh(mjModel* m)
{
    if (!m) return;
    for (int b = 0; b < m->nbody; ++b) {
        // 静态 body：无关节、焊在 world 上（world 自身 body_weldid == 0）
        if (m->body_weldid[b] != 0) continue;
        const int lo = m->body_bvhadr[b];
        const int n = m->body_bvhnum[b];
        if (lo < 0 || n <= 0) continue;
        if (lo + n > m->nbvhstatic) continue;

        double R[9];
        auto leaf_aabb = [&](int g, double out[6]) -> bool {
            if (g < 0 || g >= m->ngeom) return false;
            const double q[4] = {m->geom_quat[4 * g], m->geom_quat[4 * g + 1],
                                 m->geom_quat[4 * g + 2], m->geom_quat[4 * g + 3]};
            mju_quat2Mat(R, q);
            const double cg[3] = {m->geom_aabb[6 * g], m->geom_aabb[6 * g + 1],
                                  m->geom_aabb[6 * g + 2]};
            const double sg[3] = {m->geom_aabb[6 * g + 3], m->geom_aabb[6 * g + 4],
                                  m->geom_aabb[6 * g + 5]};
            for (int i = 0; i < 3; ++i) {
                out[i] = m->geom_pos[3 * g + i] + R[3 * i + 0] * cg[0] +
                         R[3 * i + 1] * cg[1] + R[3 * i + 2] * cg[2];
                out[3 + i] = std::fabs(R[3 * i + 0]) * sg[0] +
                             std::fabs(R[3 * i + 1]) * sg[1] +
                             std::fabs(R[3 * i + 2]) * sg[2];
            }
            return true;
        };

        std::function<void(int)> walk = [&](int node) {
            if (node < lo || node >= lo + n) return;
            const int id = m->bvh_nodeid[node];
            if (id >= 0) {
                double aabb[6];
                if (leaf_aabb(id, aabb)) {
                    for (int k = 0; k < 6; ++k) m->bvh_aabb[6 * node + k] = aabb[k];
                }
                return;
            }
            const int c0 = m->bvh_child[2 * node];
            const int c1 = m->bvh_child[2 * node + 1];
            walk(c0);
            walk(c1);
            if (c0 < lo || c0 >= lo + n || c1 < lo || c1 >= lo + n) return;
            const double* a = &m->bvh_aabb[6 * c0];
            const double* b2 = &m->bvh_aabb[6 * c1];
            for (int i = 0; i < 3; ++i) {
                const double mn = std::min(a[i] - a[3 + i], b2[i] - b2[3 + i]);
                const double mx = std::max(a[i] + a[3 + i], b2[i] + b2[3 + i]);
                m->bvh_aabb[6 * node + i] = 0.5 * (mn + mx);
                m->bvh_aabb[6 * node + 3 + i] = 0.5 * (mx - mn);
            }
        };
        walk(lo);
    }
}

// box geom 的 geom_aabb 在其自身局部系里恒为 (中心 0, 半长 = geom_size)，
// 改过 geom_size 后同步一下（窄相位/raycast 之外的包围盒语义保持一致）。
inline void SyncBoxGeomAabb(mjModel* m, int g)
{
    if (!m || g < 0 || g >= m->ngeom) return;
    if (m->geom_type[g] != mjGEOM_BOX) return;
    for (int i = 0; i < 3; ++i) {
        m->geom_aabb[6 * g + i] = 0.0;
        m->geom_aabb[6 * g + 3 + i] = m->geom_size[3 * g + i];
    }
}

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

    // 朝向归正（若有预设旋转）并清掉“与 body 同 frame”快速路径标记，
    // 否则 MuJoCo 会忽略运行期写入的 geom_quat。
    m->geom_quat[4 * g + 0] = 1.0;
    m->geom_quat[4 * g + 1] = 0.0;
    m->geom_quat[4 * g + 2] = 0.0;
    m->geom_quat[4 * g + 3] = 0.0;
    m->geom_sameframe[g] = mjSAMEFRAME_NONE;

    // geom_size 改过以后必须同步 broadphase 用的包围球半径与 geom_aabb
    m->geom_rbound[g] = std::sqrt(sx * sx + sy * sy + sz * sz);
    SyncBoxGeomAabb(m, g);
}

inline void PlaceLlpBox(mjModel* m, double dist, double thick, double length, double height,
                        double y_center, double z_center)
{
    PlaceBox(m, "llp_vault_box", dist, thick, length, height, y_center, z_center);
}

// 把箱体 geom 摆到显式位姿：中心 pos + 四元数 quat_wxyz + 全尺寸 size（米）。
inline void PlaceBoxPose(mjModel* m, const char* geom_name,
                         const double pos[3], const double quat_wxyz[4],
                         const double size[3])
{
    const int g = mj_name2id(m, mjOBJ_GEOM, geom_name);
    if (g < 0) {
        std::printf("[obstacle] WARNING: geom '%s' not found\n", geom_name);
        return;
    }
    double q[4] = {quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]};
    const double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (qn > 1e-9) {
        for (int i = 0; i < 4; ++i) q[i] /= qn;
    } else {
        q[0] = 1.0; q[1] = q[2] = q[3] = 0.0;
    }
    const double hx = 0.5 * size[0], hy = 0.5 * size[1], hz = 0.5 * size[2];
    for (int i = 0; i < 3; ++i) {
        m->geom_size[3 * g + i] = (i == 0) ? hx : ((i == 1) ? hy : hz);
        m->geom_pos[3 * g + i] = pos[i];
    }
    for (int i = 0; i < 4; ++i) m->geom_quat[4 * g + i] = q[i];
    // 关键：MuJoCo 3.x 用 geom_sameframe 标记“geom 与 body 同朝向”的快速路径；
    // 编译期箱体 quat 为单位四元数 → geom_sameframe=BODYROT/NONE 的快速分支；
    // 只改 geom_quat 而不改 sameframe 时 mj_kinematics 仍把 xmat 当 identity，
    // 实际碰撞/渲染仍是未旋转的箱体（yz/yf 长宽就反了）。必须置 NONE。
    m->geom_sameframe[g] = mjSAMEFRAME_NONE;
    m->geom_rbound[g] = std::sqrt(hx * hx + hy * hy + hz * hz);
    SyncBoxGeomAabb(m, g);
}

// 在每一次 LoadModel 之后调用（初载 / 拖放 / 重新加载都会走这里）。
inline void Apply(mjModel* m)
{
    if (!m) return;

    const auto& c = param::config;
    std::string type = c.obstacle.empty() ? "llp" : c.obstacle;

    const int box = mj_name2id(m, mjOBJ_GEOM, "llp_vault_box");
    const int php = mj_name2id(m, mjOBJ_BODY, "php_field_anchor");
    const int field = mj_name2id(m, mjOBJ_BODY, "field_terrain_anchor");
    const int surface4 = mj_name2id(m, mjOBJ_BODY, "surface4_anchor");
    if (box < 0 && php < 0 && field < 0 && surface4 < 0) {
        // Scene carries its own obstacle (e.g. scene_climb_v2_zx.xml climb_box).
        return;
    }

    // 先关闭所有运行期可选的障碍集合，再按 -o 打开选中的那一套。
    EnableGeom(m, box, false);
    if (php >= 0) EnableBodyGeoms(m, "php_field_anchor", false);
    if (field >= 0) EnableBodyGeoms(m, "field_terrain_anchor", false);
    if (surface4 >= 0) EnableBodyGeoms(m, "surface4_anchor", false);

    if (type == "field" || type == "terrain" || type == "php_field") {
        // 实验室实测障碍场（php_field_terrain.xml）：带栏杆的斜坡-台阶-平台。
        if (field < 0) {
            std::printf("[obstacle] WARNING: body 'field_terrain_anchor' not in this scene; "
                        "field terrain unavailable (flat ground)\n");
        } else {
            EnableBodyGeoms(m, "field_terrain_anchor", true);
            std::printf("[obstacle] field terrain (php_field_terrain.xml): %d geoms enabled"
                        " (ramp 0->0.235 m, low platform, stairs to 0.60 m, 31 cm box, side rails)\n",
                        m->body_geomnum[field]);
        }
    } else if (type == "surface4" || type == "surface" || type == "ground4") {
        // 简易四块 2x2 m 地面（surface4_terrain.xml）：草坪 → 沙袋 → 沙地 → 碎石。
        if (surface4 < 0) {
            std::printf("[obstacle] WARNING: body 'surface4_anchor' not in this scene; "
                        "surface4 terrain unavailable (flat ground)\n");
        } else {
            EnableBodyGeoms(m, "surface4_anchor", true);
            std::printf("[obstacle] surface4 terrain: %d geoms enabled "
                        "(x 1-3 grass, 3-5 sandbag, 5-7 sand, 7-9 gravel; 2x2 m each)\n",
                        m->body_geomnum[surface4]);
        }
    } else if (type == "llp" || type == "llp_train") {
        if (box < 0) {
            std::printf("[obstacle] WARNING: geom 'llp_vault_box' not in this scene\n");
        } else if (type == "llp_train") {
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
    } else if (type == "depth52000") {
        // G1 Depth 52000（InstinctLab transition depth PPO）训练等价箱：
        //   size = (0.4, 10.0, 0.6)，箱心 z=0.055（埋地 0.245，露出 0.355 m）；
        //   训练 reset 把箱体随机放在机器人前 0.8/1.5/2.2 m（y ±0.15, yaw ±8°）。
        //   这里用 --obstacle-dist 控制近边距离（默认 c.obstacle_dist），y = c.obstacle_y。
        if (box < 0) {
            std::printf("[obstacle] WARNING: geom 'llp_vault_box' not in this scene\n");
        } else {
            const double z = 0.055;
            PlaceLlpBox(m, c.obstacle_dist, 0.4, 10.0, 0.6, c.obstacle_y, z);
            EnableGeom(m, box, true);
            std::printf("[obstacle] depth52000 training box: 0.40x10.00x0.60 m, top z=%.3f m,"
                        " centre y=%.3f, near edge @ x=%.3f m\n",
                        z + 0.3, c.obstacle_y, c.obstacle_dist);
        }
    } else if (type == "g1depth" || type == "dx") {
        // G1Depth / dx（G1_new_URDF_training_review，24801）训练越障箱：
        //   control_contract.json box_size=(0.4,10.0,0.6)，箱心 z=0.055（顶面 0.355 m）；
        //   训练起点 robot=(-6.517, 0.618, 0.770)、箱近边 x=1.5、箱心 y=0.5
        //   ⇒ 相对近边 8.017 m、横向偏置 -0.118 m（与 llp_train 同一摆放）。
        if (box < 0) {
            std::printf("[obstacle] WARNING: geom 'llp_vault_box' not in this scene\n");
        } else {
            const double dist = 8.017, y = -0.118, z = 0.055;
            PlaceLlpBox(m, dist, 0.4, 10.0, 0.6, y, z);
            EnableGeom(m, box, true);
            std::printf("[obstacle] g1depth/dx training box: 0.40x10.00x0.60 m, top z=%.3f m,"
                        " centre y=%.3f, near edge @ x=%.3f m\n",
                        z + 0.3, y, dist);
        }
    } else if (type == "php") {
        if (php >= 0) EnableBodyGeoms(m, "php_field_anchor", true);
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
        if (php >= 0) EnableBodyGeoms(m, "php_field_anchor", true);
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
    } else if (type == "yf") {
        // yf depth4000（depth.zip）sim2sim 场景箱体（取自 deploy.yaml box 段）：
        //   size = (1.4831, 0.7045, 0.6600) m，中心 (2.3820, -0.1470, 0.2558)，
        //   quat_wxyz = (0.66756, 0, 0, -0.74456)（绕 z ≈ -96.2°），顶面 0.5858 m。
        if (box < 0) {
            std::printf("[obstacle] WARNING: geom 'llp_vault_box' not in this scene\n");
        } else {
            const double pos[3] = {2.3820229234450854, -0.1469728892757285,
                                   0.2558426856994629};
            const double quat[4] = {0.6675599832607474, 0.0, 0.0, -0.7445560212293706};
            const double size[3] = {1.483146071434021, 0.7044943571090698,
                                    0.6600000262260437};
            PlaceBoxPose(m, "llp_vault_box", pos, quat, size);
            EnableGeom(m, box, true);
            std::printf("[obstacle] yf box: %.3f x %.3f x %.3f m, centre (%.3f,%.3f,%.3f),"
                        " top z=%.3f m (yaw -96.2 deg)\n",
                        size[0], size[1], size[2], pos[0], pos[1], pos[2],
                        pos[2] + 0.5 * size[2]);
        }
    } else if (type == "yz") {
        // yz（G1_A_RC1）单箱（取自 deploy/singlebox_m0.xml：geom climb_single）：
        //   size（半长）= (0.67315, 0.3582, 0.37713735) m，
        //   中心 (1.9439, -0.1354, 0.37713735)，quat_wxyz = (-0.7137053, 0, 0, 0.7004449)，
        //   顶面 0.7543 m。
        if (box < 0) {
            std::printf("[obstacle] WARNING: geom 'llp_vault_box' not in this scene\n");
        } else {
            const double pos[3] = {1.9439, -0.1354, 0.37713735};
            const double quat[4] = {-0.7137053, 0.0, 0.0, 0.7004449};
            const double size[3] = {1.3463, 0.7164, 0.7542747};
            PlaceBoxPose(m, "llp_vault_box", pos, quat, size);
            EnableGeom(m, box, true);
            std::printf("[obstacle] yz single box: %.3f x %.3f x %.3f m, centre (%.3f,%.3f,%.3f),"
                        " top z=%.3f m (yaw -88.9 deg)\n",
                        size[0], size[1], size[2], pos[0], pos[1], pos[2],
                        pos[2] + 0.5 * size[2]);
        }
    } else if (type == "none") {
        std::printf("[obstacle] all obstacles disabled (flat ground)\n");
    } else {
        std::printf("[obstacle] WARNING: unknown obstacle '%s' "
                    "(use llp|llp_train|php|zx|g1depth|dx|depth52000|yf|yz|field|surface4|none); falling back to 'llp'\n",
                    type.c_str());
        PlaceLlpBox(m, c.obstacle_dist, c.obstacle_thick, c.obstacle_length,
                    c.obstacle_height, c.obstacle_y, c.obstacle_z);
        EnableGeom(m, box, true);
    }

    // 改了 geom_pos/size/quat 之后必须重建静态 BVH，否则宽相位还用编译期 AABB
    // 做裁剪，箱体抬高/旋转/移动后会直接穿模（详见 RefreshStaticBvh 注释）。
    RefreshStaticBvh(m);
    std::fflush(stdout);
}

}  // namespace obstacle
