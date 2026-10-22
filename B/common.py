from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
R_WHEEL = 0.31
SUB_DT = 0.1
SUBSTEPS = 2
DT_OP = 0.2
MAX_OPS = 200
SEQ_LEN = 201
MAX_BAYS = 96
IMG_H, IMG_W = 160, 256
SCALE = 3.5
MARGIN = 4
PATCH = 16
P_REF_PER_KG = 2.5
END, BOS, PAD = 81, 82, 83
N_OUT = 82
PHYS_DIM = 10
STATE_DIM = 6
STEER_DELTA = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
POWER_LEVEL = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.125, 0.25, 0.5, 1.0)


@dataclass
class Bay:
    cx: float
    cy: float
    direct: int
    entry_heading: float
    occupied: bool


@dataclass
class Lot:
    lot_length: float
    lot_width: float
    bay_length: float
    bay_width: float
    aisle_width: float
    bays: list[Bay]
    obstacles: list[dict]
    entrance_mid: tuple[float, float]
    entrance_width: float
    entrance_heading: float
    exit_mid: tuple[float, float]
    exit_width: float


@dataclass
class Vehicle:
    length: float
    width: float
    mass: float
    powertrain: str
    n_cyl: int
    mu: float
    c_rr: float
    p_max: float
    tau_max: float
    omega_rated: float
    gear: float
    eta_drive: float
    eta_regen: float
    p_aux: float
    forewheel_loc: float
    backwheel_loc: float
    max_steer_deg: float

    @property
    def wheelbase(self) -> float:
        return self.length - self.forewheel_loc - self.backwheel_loc


@dataclass
class State:
    x: float
    y: float
    heading: float
    v: float
    bearing_deg: float


def wrap_angle(angle: float) -> float:
    """Normalize an angle to (-pi, pi]."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi else wrapped


def physics_vector(vehicle: Vehicle) -> np.ndarray:
    if vehicle.powertrain not in ("electric", "petrol"):
        raise ValueError(f"Unsupported powertrain: {vehicle.powertrain!r}")
    return np.asarray(
        [
            vehicle.mass / 2000.0,
            vehicle.length / 5.0,
            vehicle.width / 2.0,
            vehicle.wheelbase / 3.0,
            vehicle.max_steer_deg / 40.0,
            vehicle.mu,
            vehicle.c_rr / 0.015,
            vehicle.p_max / 200000.0,
            float(vehicle.powertrain == "electric"),
            vehicle.p_aux / 10000.0,
        ],
        dtype=np.float32,
    )


def state_features(vehicle: Vehicle, state: State) -> np.ndarray:
    center_offset = vehicle.length / 2.0 - vehicle.backwheel_loc
    cx = state.x + center_offset * math.cos(state.heading)
    cy = state.y + center_offset * math.sin(state.heading)
    return np.asarray(
        [
            cx / 70.0,
            cy / 40.0,
            math.cos(state.heading),
            math.sin(state.heading),
            state.v / 3.0,
            state.bearing_deg / 40.0,
        ],
        dtype=np.float32,
    )


def encode_op(power_bin: int, steer_bin: int) -> int:
    if not 0 <= power_bin < 9 or not 0 <= steer_bin < 9:
        raise ValueError("power_bin and steer_bin must be in [0, 8]")
    return power_bin * 9 + steer_bin


def decode_op(op: int) -> tuple[int, int]:
    if not isinstance(op, (int, np.integer)) or not 0 <= int(op) <= 80:
        raise ValueError("Operation token must be an integer in [0, 80]")
    return int(op) // 9, int(op) % 9
