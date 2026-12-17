"""Policy joint order and position limits."""

SOFT_JOINT_POS_LIMIT_FACTOR = 0.9
# Preserve the cost at each joint stop when varying the soft limit.
SOFT_LIMIT_PENALTY_MULTIPLIER = (1.0 - 0.9) / (1.0 - SOFT_JOINT_POS_LIMIT_FACTOR)
ISAAC_JOINT_NAMES = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_knee_pitch_joint", "right_knee_pitch_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_elbow_pitch_joint", "right_elbow_pitch_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
)


def control_default_positions(task: str) -> list[float]:
    from .robot import DEFAULT_JOINT_POS

    initial = DEFAULT_JOINT_POS[task]
    return [initial[name] for name in ISAAC_JOINT_NAMES]
