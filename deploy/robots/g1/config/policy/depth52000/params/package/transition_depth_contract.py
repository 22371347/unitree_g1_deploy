"""Ordered observation contracts shared by the depth environment and DAgger."""
# 深度环境与 DAgger 共享的「有序」观测契约（obs 名称与形状需严格按顺序匹配）

# 教师（teacher）策略使用的一组观测项：名称 -> 形状（单元素元组，表示展平后的一维长度）
TEACHER_TERMS = {
    "height_scan": (1581,),          # 高度扫描，1581 维
    "velocity_command": (3,),        # 速度指令，3 维（如 x/y/yaw）
    "projected_gravity": (15,),      # 投影重力向量，15 维
    "base_ang_vel": (15,),           # 基座角速度，15 维
    "joint_pos": (145,),             # 关节位置，145 维
    "joint_vel": (145,),             # 关节速度，145 维
    "last_action": (145,),           # 上一步动作，145 维
}

# 学生（student）策略使用的一组观测项：
# - 用 depth_image (3, 32, 48) 替换教师的 height_scan
# - 其余教师观测项（除 height_scan 外）原样保留，且保持原有顺序
STUDENT_TERMS = {"depth_image": (3, 32, 48), **{
    name: shape for name, shape in TEACHER_TERMS.items() if name != "height_scan"
}}

# 教师观测展平后的总维度：1581+3+15+15+145+145+145 = 2049
TEACHER_OBS_DIM = 2049
# 学生观测总维度：depth_image 3*32*48=4608，加上其余 3+15+15+145+145+145=468，共 5076
STUDENT_OBS_DIM = 5076

# 默认教师检查点（预训练模型权重）路径
DEFAULT_TEACHER_CHECKPOINT = (
    "/root/gpufree-data/InstinctLab/logs/instinct_rl/g1_unified_transition_ppo/"
    "20261109_182619_g1_unified_transition_ppo_unified_vault_yaw_mix_from11506_from20261109_174214/"
    "model_13507.pt"
)


def validate_terms(actual, expected, label):
    """校验实际观测项的顺序与形状是否与期望契约完全一致；不一致则抛出 ValueError。"""
    # 将实际观测项标准化为 (名称, 形状元组) 的列表，保留顺序
    normalized = [(name, tuple(shape)) for name, shape in actual.items()]
    # 与期望契约（按同样方式转为列表）逐项比较：名称、顺序、形状都必须完全一致
    if normalized != list(expected.items()):
        raise ValueError(f"{label} observation contract mismatch: {normalized}; expected {expected}")