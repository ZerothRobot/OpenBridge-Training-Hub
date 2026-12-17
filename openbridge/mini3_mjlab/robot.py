"""Mini3 robot configuration."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import mujoco
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg

from .actuator import Mini3MotorActuatorCfg
from .control import SOFT_JOINT_POS_LIMIT_FACTOR
from .motor_parameters import MOTOR_PARAMETERS

ROBOT_MODEL = 'mini3_develop_v2'
ASSET_ROOT = Path(__file__).parent / 'assets' / ROBOT_MODEL
MJCF_PATH = ASSET_ROOT / 'mjcf' / 'mini3.xml'

JOINT_NAMES = (
    'left_hip_pitch_joint',
    'left_hip_roll_joint',
    'left_hip_yaw_joint',
    'left_knee_pitch_joint',
    'left_ankle_pitch_joint',
    'left_ankle_roll_joint',
    'right_hip_pitch_joint',
    'right_hip_roll_joint',
    'right_hip_yaw_joint',
    'right_knee_pitch_joint',
    'right_ankle_pitch_joint',
    'right_ankle_roll_joint',
    'waist_yaw_joint',
    'left_shoulder_pitch_joint',
    'left_shoulder_roll_joint',
    'left_shoulder_yaw_joint',
    'left_elbow_pitch_joint',
    'right_shoulder_pitch_joint',
    'right_shoulder_roll_joint',
    'right_shoulder_yaw_joint',
    'right_elbow_pitch_joint',
)

BODY_NAMES = (
    'base_link',
    'left_hip_pitch_link',
    'left_hip_roll_link',
    'left_hip_yaw_link',
    'left_knee_pitch_link',
    'left_ankle_pitch_link',
    'left_ankle_roll_link',
    'right_hip_pitch_link',
    'right_hip_roll_link',
    'right_hip_yaw_link',
    'right_knee_pitch_link',
    'right_ankle_pitch_link',
    'right_ankle_roll_link',
    'waist_yaw_link',
    'left_shoulder_pitch_link',
    'left_shoulder_roll_link',
    'left_shoulder_yaw_link',
    'left_elbow_pitch_link',
    'right_shoulder_pitch_link',
    'right_shoulder_roll_link',
    'right_shoulder_yaw_link',
    'right_elbow_pitch_link',
)


def motor_type(joint_name: str) -> str:
    if 'hip_pitch' in joint_name or 'knee_pitch' in joint_name:
        return '55d'
    if 'shoulder' in joint_name or 'elbow' in joint_name:
        return '10d'
    return '25d'


STIFFNESS = {
    name: 50.0 if 'ankle_pitch' in name else 45.0 if 'ankle_roll' in name
    else MOTOR_PARAMETERS[motor_type(name)].stiffness
    for name in JOINT_NAMES
}
DAMPING = {
    name: 1.2 if 'ankle' in name else MOTOR_PARAMETERS[motor_type(name)].damping
    for name in JOINT_NAMES
}
EFFORT_LIMIT = {
    name: MOTOR_PARAMETERS[motor_type(name)].peak_torque
    for name in JOINT_NAMES
}
ARMATURE = {
    name: 0.05 if 'ankle' in name else MOTOR_PARAMETERS[motor_type(name)].armature
    for name in JOINT_NAMES
}
FRICTION = {
    name: 0.7 if 'ankle' in name else MOTOR_PARAMETERS[motor_type(name)].frictionloss
    for name in JOINT_NAMES
}
VISCOUS_DAMPING = {
    name: 0.1 if 'ankle' in name else MOTOR_PARAMETERS[motor_type(name)].viscous_damping
    for name in JOINT_NAMES
}


def _default_pose(leg_angle: float) -> dict[str, float]:
    values = dict.fromkeys(JOINT_NAMES, 0.0)
    for side in ('left', 'right'):
        values[f'{side}_hip_pitch_joint'] = -leg_angle
        values[f'{side}_knee_pitch_joint'] = 2 * leg_angle
        values[f'{side}_ankle_pitch_joint'] = -leg_angle
        values[f'{side}_shoulder_roll_joint'] = 0.25 if side == 'left' else -0.25
        values[f'{side}_elbow_pitch_joint'] = 1.0
    return values


DEFAULT_JOINT_POS = {'walk': _default_pose(0.2), 'dance': _default_pose(0.2)}
INITIAL_ROOT_HEIGHT = 0.494


def _load_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


def make_robot_cfg(task: Literal['walk', 'dance'] = 'walk') -> EntityCfg:
    if task not in DEFAULT_JOINT_POS:
        raise ValueError(f'Unknown Mini3 task: {task}')
    actuators = []
    for family, ankles in (('55d', False), ('25d', False), ('10d', False), ('25d', True)):
        names = tuple(n for n in JOINT_NAMES if motor_type(n) == family and ('ankle' in n) == ankles)
        first = names[0]
        actuators.append(Mini3MotorActuatorCfg(
            target_names_expr=names, motor_type=family,
            effort_limit=EFFORT_LIMIT[first],
            stiffness=STIFFNESS[first], damping=DAMPING[first],
            stiffness_by_joint={n: STIFFNESS[n] for n in names} if ankles else None,
            armature=ARMATURE[first], frictionloss=FRICTION[first],
            viscous_damping=VISCOUS_DAMPING[first],
        ))
    return EntityCfg(
        spec_fn=_load_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, INITIAL_ROOT_HEIGHT),
            joint_pos=dict(DEFAULT_JOINT_POS[task]),
            joint_vel={'.*': 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(actuators), soft_joint_pos_limit_factor=SOFT_JOINT_POS_LIMIT_FACTOR,
        ),
        sort_actuators=True,
    )
