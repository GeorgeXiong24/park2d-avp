from __future__ import annotations

import math

import numpy as np

from .common import (
    G,
    POWER_LEVEL,
    P_REF_PER_KG,
    R_WHEEL,
    STEER_DELTA,
    SUBSTEPS,
    SUB_DT,
    State,
    Vehicle,
    decode_op,
    wrap_angle,
)


def _validate(vehicle: Vehicle, state: State) -> None:
    if vehicle.mass <= 0 or vehicle.wheelbase <= 0 or vehicle.mu <= 0:
        raise ValueError("Vehicle mass, wheelbase, and mu must be positive")
    if vehicle.c_rr < 0 or vehicle.eta_drive <= 0 or not 0 <= vehicle.eta_regen <= 1:
        raise ValueError("Invalid rolling resistance or powertrain efficiency")
    values = (state.x, state.y, state.heading, state.v, state.bearing_deg)
    if not all(math.isfinite(value) for value in values) or state.v < 0:
        raise ValueError("State values must be finite and speed must be non-negative")


def step(vehicle: Vehicle, state: State, op: int) -> tuple[State, float]:
    _validate(vehicle, state)
    power_bin, steer_bin = decode_op(op)
    bearing = float(
        np.clip(
            state.bearing_deg + STEER_DELTA[steer_bin],
            -vehicle.max_steer_deg,
            vehicle.max_steer_deg,
        )
    )
    x, y, heading, speed = state.x, state.y, state.heading, state.v
    energy = 0.0
    steer_ccw = -math.radians(bearing)
    for _ in range(SUBSTEPS):
        next_speed, substep_energy = _longitudinal_substep(
            vehicle, speed, power_bin
        )
        distance = (speed + next_speed) * 0.5 * SUB_DT
        x += distance * math.cos(heading)
        y += distance * math.sin(heading)
        heading += distance / vehicle.wheelbase * math.tan(steer_ccw)
        speed = next_speed
        energy += substep_energy
    return State(x, y, wrap_angle(heading), speed, bearing), energy


def _longitudinal_substep(
    vehicle: Vehicle, speed: float, power_bin: int
) -> tuple[float, float]:
    power = P_REF_PER_KG * vehicle.mass * POWER_LEVEL[power_bin]
    power = min(power, vehicle.p_max)
    force_up = min(
        vehicle.tau_max * vehicle.gear / R_WHEEL,
        vehicle.mu * vehicle.mass * G,
    )
    force = power / max(speed, 0.5)
    if force > 0:
        force = min(force, force_up)
    else:
        force = max(force, -vehicle.mu * vehicle.mass * G)
    next_speed = max(
        0.0,
        speed + (force - vehicle.c_rr * vehicle.mass * G) / vehicle.mass * SUB_DT,
    )
    distance = (speed + next_speed) * 0.5 * SUB_DT
    work = force * distance
    energy = (
        work / vehicle.eta_drive
        if force > 0
        else -vehicle.eta_regen * (-work)
    ) + vehicle.p_aux * SUB_DT
    return next_speed, energy


def power_curve(vehicle: Vehicle, v: float) -> float:
    if not math.isfinite(v) or v < 0:
        raise ValueError("Speed must be finite and non-negative")
    force_up = min(
        vehicle.tau_max * vehicle.gear / R_WHEEL,
        vehicle.mu * vehicle.mass * G,
    )
    return min(vehicle.p_max, force_up * max(v, 0.5))


def bin_energies(vehicle: Vehicle, state: State) -> np.ndarray:
    _validate(vehicle, state)
    values = np.empty(9, dtype=np.float32)
    for power_bin in range(9):
        speed = state.v
        energy = 0.0
        for _ in range(SUBSTEPS):
            speed, substep_energy = _longitudinal_substep(
                vehicle, speed, power_bin
            )
            energy += substep_energy
        values[power_bin] = energy
    return values
