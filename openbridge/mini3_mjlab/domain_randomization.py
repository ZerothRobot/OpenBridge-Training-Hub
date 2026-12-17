"""Shared Mini3 walk/dance uncertainty settings, independent of task resets."""

from __future__ import annotations

import math

MATERIAL_BUCKETS = 64
STATIC_FRICTION_RANGE = (0.6, 1.6)
SLIDING_FRICTION_RANGE = (0.6, 1.2)
RESTITUTION_RANGE = (0.0, 0.5)
FRICTION_TRANSITION_SPEED_M_S = 0.02
TORSO_MASS_SCALE = (0.8, 1.2)
LIMB_MASS_SCALE = (0.8, 1.2)
COM_BODIES = ("waist_yaw_link",)
COM_OFFSET_RANGE = {0: (-0.05, 0.05), 1: (-0.05, 0.05), 2: (-0.08, 0.08)}
DEFAULT_JOINT_POSITION_OFFSET_RAD = (-0.07, 0.07)
GAIN_SCALE = (0.8, 1.2)
ANKLE_KD_SCALE = (0.3, 3.0)
JOINT_PARAMETER_SCALE = (0.7, 1.3)
PUSH_INTERVAL_S = (5.0, 10.0)
PUSH_VELOCITY_RANGE = {
    "x": (-0.25, 0.25), "y": (-0.25, 0.25), "z": (-0.1, 0.1),
    "roll": (-0.26, 0.26), "pitch": (-0.26, 0.26), "yaw": (-0.39, 0.39),
}
MOTOR_DELAY_STEPS = (1, 3)  # At 500 Hz.
WALK_PUSH_VELOCITY_RANGE = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78),
}
WALK_SUSTAINED_FORCE = {
    "force_ranges_n": {"x": (-8.0, 8.0), "y": (-8.0, 8.0), "z": (-4.0, 4.0)},
    "torque_ranges_nm": {"roll": (-1.0, 1.0), "pitch": (-1.0, 1.0), "yaw": (-1.5, 1.5)},
    "duration_range_s": (1.0, 3.0),
    "rest_range_s": (5.0, 10.0),
    "ramp_s": 0.2,
}
IMU_DELAY_S = (0.016, 0.030)
JOINT_VEL_OBS_SCALE = 1.0
# Uniform noise half-widths before observation scaling.
OBSERVATION_NOISE = {
    "base_ang_vel": 0.2, "projected_gravity": 0.05,
    "joint_pos": 0.03, "joint_vel": 1.75,
}


def imu_history_capacity(sample_dt: float) -> int:
    """Keep both interpolation samples even at the maximum IMU lag."""
    return math.ceil(IMU_DELAY_S[1] / sample_dt) + 2
