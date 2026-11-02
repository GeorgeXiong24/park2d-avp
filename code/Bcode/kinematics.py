from __future__ import annotations

import math
from dataclasses import dataclass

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
    split_op,
    wrap_angle,
)


def _validate(vehicle: Vehicle, state: State) -> None:
    # Reject invalid physical parameters and state values before integrating motion.
    if vehicle.mass <= 0 or vehicle.wheelbase <= 0 or vehicle.mu <= 0:
        raise ValueError("Vehicle mass, wheelbase, and mu must be positive")
    if vehicle.c_rr < 0 or vehicle.eta_drive <= 0 or not 0 <= vehicle.eta_regen <= 1:
        raise ValueError("Invalid rolling resistance or powertrain efficiency")
    values = (state.x, state.y, state.heading, state.v, state.bearing_deg)
    if not all(math.isfinite(value) for value in values) or state.v < 0:
        raise ValueError("State values must be finite and speed must be non-negative")


@dataclass(frozen=True)
class MotionSegment:
    """One exact constant-curvature integration arc, retained for swept collision checks."""
    start: State
    end: State
    distance: float
    turn: float


def step(vehicle: Vehicle, state: State, op: int, *, trace=None) -> tuple[State, float]:
    # Apply one discrete control over fixed substeps and optionally retain arcs for collision checks.
    _validate(vehicle, state)
    power_bin, steer_bin = split_op(op)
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
        previous = State(x, y, wrap_angle(heading), speed, bearing) if trace is not None else None
        next_speed, substep_energy = _longitudinal_substep(
            vehicle, speed, power_bin
        )
        distance = _travel_distance(vehicle, speed, next_speed, power_bin)
        curvature = math.tan(steer_ccw) / vehicle.wheelbase
        angle = distance * curvature
        if abs(curvature) > 1e-12:
            x += (math.sin(heading + angle) - math.sin(heading)) / curvature
            y += (math.cos(heading) - math.cos(heading + angle)) / curvature
        else:
            x += distance * math.cos(heading)
            y += distance * math.sin(heading)
        heading += angle
        speed = next_speed
        energy += substep_energy
        if trace is not None:
            trace.append(MotionSegment(previous, State(x, y, wrap_angle(heading), speed, bearing), distance, angle))
    return State(x, y, wrap_angle(heading), speed, bearing), energy


def _force(vehicle: Vehicle, speed: float, power_bin: int) -> float:
    # Cap commanded force by both powertrain torque and available tire traction.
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
    return force


def _travel_distance(vehicle: Vehicle, speed: float, next_speed: float, power_bin: int) -> float:
    force = _force(vehicle, speed, power_bin)
    acceleration = force / vehicle.mass - vehicle.c_rr * G
    duration = SUB_DT
    # If braking stops the vehicle within this substep, wait for the remaining time without adding braking work.
    if acceleration < 0 and next_speed == 0:
        duration = min(SUB_DT, speed / -acceleration)
    return (speed + next_speed) * 0.5 * duration


def _longitudinal_substep(
    vehicle: Vehicle, speed: float, power_bin: int
) -> tuple[float, float]:
    force = _force(vehicle, speed, power_bin)
    next_speed = max(
        0.0,
        speed + (force - vehicle.c_rr * vehicle.mass * G) / vehicle.mass * SUB_DT,
    )
    distance = _travel_distance(vehicle, speed, next_speed, power_bin)
    work = force * distance
    energy = (
        work / vehicle.eta_drive
        if force > 0
        else -vehicle.eta_regen * (-work)
    ) + vehicle.p_aux * SUB_DT
    return next_speed, energy


def power_curve(vehicle: Vehicle, v: float) -> float:
    # Return the maximum usable power at this speed under the traction limit.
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
