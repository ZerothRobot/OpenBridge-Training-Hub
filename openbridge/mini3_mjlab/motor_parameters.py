"""Nominal Mini3 joint motor parameters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MotorParameters:
    stiffness: float
    damping: float
    armature: float
    frictionloss: float
    viscous_damping: float
    peak_torque: float
    no_load_speed_rpm: float
    rated_speed_rpm: float = 120.0


MOTOR_PARAMETERS = {
    "55d": MotorParameters(
        stiffness=60.0, damping=4.5, armature=0.04654, frictionloss=0.477,
        viscous_damping=0.25, peak_torque=55.1, no_load_speed_rpm=174.0,
    ),
    "25d": MotorParameters(
        stiffness=45.0, damping=4.0, armature=0.02649, frictionloss=0.53,
        viscous_damping=0.25, peak_torque=25.1, no_load_speed_rpm=174.0,
    ),
    "10d": MotorParameters(
        stiffness=30.0, damping=2.0, armature=0.004, frictionloss=0.35,
        viscous_damping=0.25, peak_torque=10.1, no_load_speed_rpm=235.0,
    ),
}
