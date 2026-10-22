"""全组共用的常数、数据类和换算。

场地、车辆、样本和两个网络都从这里导入，不要在各自模块里再写一套。
运动学积分在 kinematics.py，碰撞和到达判定在 geometry.py，但阈值和换算以本文件为准。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# 单位：米、秒、千克、瓦、焦。角度在接口处用度，朝向用弧度。

G = 9.81
R_WHEEL = 0.31
SUB_DT = 0.1
SUBSTEPS = 2
DT_OP = SUB_DT * SUBSTEPS
MAX_OPS = 200
SEQ_LEN = MAX_OPS + 1
MAX_BAYS = 96

IMG_H, IMG_W = 160, 256
SCALE = 3.5
MARGIN = 4
PATCH = 16
N_COLS = IMG_W // PATCH
N_ROWS = IMG_H // PATCH
N_PATCH = N_ROWS * N_COLS

P_REF_PER_KG = 2.5
N_BINS = 9
END, BOS, PAD = 81, 82, 83
N_OUT = END + 1
N_TOKENS = PAD + 1

PHYS_DIM = 10
STATE_DIM = 6
BAY_FEAT_DIM = 4
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512

ENERGY_LOSS_WEIGHT = 0.1
SELECT_SOFT_REL = 0.05

STEER_DELTA = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
POWER_LEVEL = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.125, 0.25, 0.5, 1.0)

# 到达：车身中心进车位、车头对齐开口、几乎停住。
ARRIVE_DIST = 0.5
ARRIVE_HEADING = 0.2
ARRIVE_SPEED = 0.1

# 种子分段。测试集不参与任何训练。
MOTION_SEED0 = 0
SELECT_SEED0 = 1_000_000
TEST_SEED0 = 900_000
TEST_SEED_COUNT = 200

LOT_LENGTH = (40.0, 70.0)
LOT_WIDTH = (24.0, 40.0)
BAY_LENGTH = (5.0, 5.5)
BAY_WIDTH = (2.5, 3.0)
AISLE_WIDTH = (7.0, 8.5)
ENTRANCE_CLEARANCE = 6.0

VEHICLE_LENGTH = (3.8, 5.0)
VEHICLE_WIDTH = (1.6, 2.0)
VEHICLE_MASS = (1100.0, 2000.0)
VEHICLE_STEER = (32.0, 40.0)
VEHICLE_MU = (0.7, 0.9)
VEHICLE_C_RR = (0.010, 0.015)
VEHICLE_WHEELBASE = (2.3, 3.1)
FOREWHEEL_LOC = (0.7, 1.0)
BACKWHEEL_LOC = (0.6, 1.1)
PETROL_CYLINDERS = (3, 4, 6, 8)

# physics_vector / state_features / bay_tensors 的归一化除数。
PHYS_MASS_SCALE = 2000.0
PHYS_LENGTH_SCALE = 5.0
PHYS_WIDTH_SCALE = 2.0
PHYS_WHEELBASE_SCALE = 3.0
PHYS_STEER_SCALE = 40.0
PHYS_C_RR_SCALE = 0.015
PHYS_P_MAX_SCALE = 200_000.0
PHYS_P_AUX_SCALE = 10_000.0
STATE_X_SCALE = 70.0
STATE_Y_SCALE = 40.0
STATE_V_SCALE = 3.0
STATE_BEARING_SCALE = 40.0

# 俯视图颜色。渲染和验收用同一套，不要另写。
RENDER_RGB = {
    "outside": (64, 64, 64),
    "ground": (255, 255, 255),
    "free_bay": (70, 110, 230),
    "occupied_bay": (245, 150, 40),
    "target_bay": (40, 180, 70),
    "obstacle": (0, 0, 0),
    "wall": (128, 128, 128),
    "body_rear": (220, 40, 40),
    "body_front": (130, 0, 0),
}
BAY_INSET = 0.3

# 行驶样本 npz 的字段。photo 可以另存为 motion_photo.npy。
MOTION_KEYS = (
    "physics",
    "tokens_in",
    "tokens_out",
    "states",
    "energy9",
    "length",
    "seed",
    "bay_index",
    "expert_energy",
    "noisy",
)


def wrap_angle(angle: float) -> float:
    """把弧度折到 (-pi, pi]。正好等于 -pi 时得到 pi。"""
    wrapped = (angle + math.pi) % (2 * math.pi) - math.pi
    if wrapped <= -math.pi + 1e-12:
        return math.pi
    return wrapped


def _check_bin(index: int, name: str) -> int:
    index = int(index)
    if index < 0 or index >= N_BINS:
        raise ValueError(f"{name}={index} 超出 0–{N_BINS - 1}")
    return index


def test_seeds() -> range:
    """固定测试集 900000–900199。"""
    return range(TEST_SEED0, TEST_SEED0 + TEST_SEED_COUNT)


def wheelbase(vehicle: "Vehicle") -> float:
    return vehicle.wheelbase


def split_op(op: int) -> tuple[int, int]:
    """返回 (power_bin, steer_bin)。只接受 0–80，结束符和补齐不能当操作。"""
    op = int(op)
    if op < 0 or op >= N_BINS * N_BINS:
        raise ValueError(f"操作词 {op} 超出 0–{N_BINS * N_BINS - 1}")
    power_bin, steer_bin = divmod(op, N_BINS)
    return power_bin, steer_bin


def make_op(power_bin: int, steer_bin: int) -> int:
    return _check_bin(power_bin, "power_bin") * N_BINS + _check_bin(steer_bin, "steer_bin")


def nearest_bin(value: float, levels: tuple[float, ...] = STEER_DELTA) -> int:
    return int(np.argmin(np.abs(np.asarray(levels, dtype=np.float64) - value)))


def clip_bearing(bearing_deg: float, max_steer_deg: float) -> float:
    return max(-max_steer_deg, min(max_steer_deg, bearing_deg))


def steer_ccw_rad(bearing_deg: float) -> float:
    """轮胎朝向顺时针为正，自行车模型逆时针为正。"""
    return -math.radians(bearing_deg)


def reference_power(vehicle: "Vehicle") -> float:
    return P_REF_PER_KG * vehicle.mass


def command_power(vehicle: "Vehicle", power_bin: int) -> float:
    """这一档的发动机功率，单位瓦。不超过该车的 p_max。"""
    level = POWER_LEVEL[_check_bin(power_bin, "power_bin")]
    return min(reference_power(vehicle) * level, vehicle.p_max)


def body_center(vehicle: "Vehicle", state: "State") -> tuple[float, float]:
    """车身中心。状态坐标是后轴中点，中心在它前方。"""
    ahead = vehicle.length / 2 - vehicle.backwheel_loc
    return (
        state.x + ahead * math.cos(state.heading),
        state.y + ahead * math.sin(state.heading),
    )


def bay_bounds(lot: "Lot", bay: "Bay") -> tuple[float, float, float, float]:
    """车位轴对齐外框 (x_min, y_min, x_max, y_max)。direct 0 时长边沿 x。"""
    if bay.direct == 0:
        half_x, half_y = lot.bay_length / 2, lot.bay_width / 2
    else:
        half_x, half_y = lot.bay_width / 2, lot.bay_length / 2
    return bay.cx - half_x, bay.cy - half_y, bay.cx + half_x, bay.cy + half_y


def world_to_pixel(x: float, y: float) -> tuple[int, int]:
    """世界坐标到像素 (col, row)。y 越大，row 越小。不做裁剪。"""
    col = math.floor(MARGIN + x * SCALE)
    row = math.floor(IMG_H - MARGIN - y * SCALE)
    return int(col), int(row)


def pixel_center_to_world(col: int, row: int) -> tuple[float, float]:
    x = (col + 0.5 - MARGIN) / SCALE
    y = (IMG_H - MARGIN - row - 0.5) / SCALE
    return x, y


def patch_index(x: float, y: float) -> int:
    """车位中心所在色块，0–159。越界像素先裁到画面内。"""
    col, row = world_to_pixel(x, y)
    col = min(max(col, 0), IMG_W - 1)
    row = min(max(row, 0), IMG_H - 1)
    return (row // PATCH) * N_COLS + (col // PATCH)


def _within(value: float, bounds: tuple[float, float], name: str) -> None:
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{name}={value} 超出 [{low}, {high}]")


def _heading_axis(heading: float) -> str:
    heading = wrap_angle(heading)
    if abs(heading) <= 1e-6 or abs(abs(heading) - math.pi) <= 1e-6:
        return "x"
    if abs(abs(heading) - math.pi / 2) <= 1e-6:
        return "y"
    raise ValueError(f"朝向 {heading} 只能是 0、pi/2、pi 或 -pi/2")


def _rects_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[2] - 1e-9 and b[0] < a[2] - 1e-9 and a[1] < b[3] - 1e-9 and b[1] < a[3] - 1e-9


def _circle_hits_rect(cx: float, cy: float, radius: float, rect: tuple[float, float, float, float]) -> bool:
    nearest_x = min(max(cx, rect[0]), rect[2])
    nearest_y = min(max(cy, rect[1]), rect[3])
    return (cx - nearest_x) ** 2 + (cy - nearest_y) ** 2 < (radius - 1e-9) ** 2


def _obstacle_box(obstacle: dict) -> tuple[float, float, float, float]:
    if obstacle["type"] == "circle":
        return (
            obstacle["cx"] - obstacle["r"],
            obstacle["cy"] - obstacle["r"],
            obstacle["cx"] + obstacle["r"],
            obstacle["cy"] + obstacle["r"],
        )
    return obstacle["x_min"], obstacle["y_min"], obstacle["x_max"], obstacle["y_max"]


def _hits_obstacle(obstacle: dict, rect: tuple[float, float, float, float]) -> bool:
    if obstacle["type"] == "circle":
        return _circle_hits_rect(obstacle["cx"], obstacle["cy"], obstacle["r"], rect)
    return _rects_overlap(_obstacle_box(obstacle), rect)


def _wall_opening(lot: "Lot", mid: tuple, heading: float, width: float, name: str) -> tuple[float, float, float, float]:
    if width <= 0:
        raise ValueError(f"{name}宽度必须为正")
    x, y = mid
    half = width / 2
    if y - half < -1e-9 or y + half > lot.lot_width + 1e-9:
        raise ValueError(f"{name}超出上下边界")
    inward = _heading_axis(heading)
    if inward != "x":
        raise ValueError(f"{name}必须开在左墙或右墙上")
    if abs(x) <= 1e-6 and abs(wrap_angle(heading)) <= 1e-6:
        return 0.0, y - half, ENTRANCE_CLEARANCE, y + half
    if abs(x - lot.lot_length) <= 1e-6 and abs(abs(wrap_angle(heading)) - math.pi) <= 1e-6:
        return lot.lot_length - ENTRANCE_CLEARANCE, y - half, lot.lot_length, y + half
    raise ValueError(f"{name}中点不在左墙或右墙上，或朝向没有指向场内")


def validate_obstacle(obstacle: dict) -> None:
    kind = obstacle.get("type")
    if kind == "circle":
        for key in ("cx", "cy", "r"):
            if key not in obstacle:
                raise ValueError(f"圆形障碍缺少 {key}")
        if obstacle["r"] <= 0:
            raise ValueError("圆形障碍半径必须为正")
        return
    if kind == "rect":
        for key in ("x_min", "y_min", "x_max", "y_max"):
            if key not in obstacle:
                raise ValueError(f"矩形障碍缺少 {key}")
        if obstacle["x_min"] >= obstacle["x_max"] or obstacle["y_min"] >= obstacle["y_max"]:
            raise ValueError("矩形障碍的最小边必须小于最大边")
        return
    raise ValueError("障碍只能是 circle 或 rect")


def validate_lot(lot: "Lot") -> None:
    _within(lot.lot_length, LOT_LENGTH, "lot_length")
    _within(lot.lot_width, LOT_WIDTH, "lot_width")
    _within(lot.bay_length, BAY_LENGTH, "bay_length")
    _within(lot.bay_width, BAY_WIDTH, "bay_width")
    _within(lot.aisle_width, AISLE_WIDTH, "aisle_width")
    if not 1 <= len(lot.bays) <= MAX_BAYS:
        raise ValueError(f"车位数量 {len(lot.bays)} 超出 1–{MAX_BAYS}")
    if len(lot.obstacles) < 1:
        raise ValueError("至少要有一个障碍")
    for obstacle in lot.obstacles:
        validate_obstacle(obstacle)
        box = _obstacle_box(obstacle)
        outside = box[2] <= 0 or box[0] >= lot.lot_length or box[3] <= 0 or box[1] >= lot.lot_width
        if outside:
            raise ValueError("障碍完全在场地外")
    entrance = _wall_opening(lot, lot.entrance_mid, lot.entrance_heading, lot.entrance_width, "入口")
    if lot.exit_width <= 0:
        raise ValueError("出口宽度必须为正")
    _, exit_y = lot.exit_mid
    if exit_y - lot.exit_width / 2 < -1e-9 or exit_y + lot.exit_width / 2 > lot.lot_width + 1e-9:
        raise ValueError("出口超出上下边界")
    boxes = []
    for bay in lot.bays:
        if bay.direct not in (0, 1):
            raise ValueError("direct 只能是 0 或 1")
        axis = _heading_axis(bay.entry_heading)
        if (bay.direct == 0 and axis != "x") or (bay.direct == 1 and axis != "y"):
            raise ValueError(f"车位 ({bay.cx}, {bay.cy}) 的开口方向和 direct 不一致")
        box = bay_bounds(lot, bay)
        if box[0] < -1e-9 or box[1] < -1e-9 or box[2] > lot.lot_length + 1e-9 or box[3] > lot.lot_width + 1e-9:
            raise ValueError(f"车位 ({bay.cx}, {bay.cy}) 超出场地")
        if _rects_overlap(box, entrance):
            raise ValueError(f"车位 ({bay.cx}, {bay.cy}) 挡住入口内侧 {ENTRANCE_CLEARANCE} 米")
        for other in boxes:
            if _rects_overlap(box, other):
                raise ValueError(f"车位 ({bay.cx}, {bay.cy}) 与另一个车位重叠")
        for obstacle in lot.obstacles:
            if _hits_obstacle(obstacle, box):
                raise ValueError(f"车位 ({bay.cx}, {bay.cy}) 与障碍重叠")
        boxes.append(box)
    for obstacle in lot.obstacles:
        if _hits_obstacle(obstacle, entrance):
            raise ValueError(f"障碍挡住入口内侧 {ENTRANCE_CLEARANCE} 米")


def validate_vehicle(vehicle: "Vehicle") -> None:
    _within(vehicle.length, VEHICLE_LENGTH, "length")
    _within(vehicle.width, VEHICLE_WIDTH, "width")
    _within(vehicle.mass, VEHICLE_MASS, "mass")
    _within(vehicle.max_steer_deg, VEHICLE_STEER, "max_steer_deg")
    _within(vehicle.mu, VEHICLE_MU, "mu")
    _within(vehicle.c_rr, VEHICLE_C_RR, "c_rr")
    _within(vehicle.forewheel_loc, FOREWHEEL_LOC, "forewheel_loc")
    _within(vehicle.backwheel_loc, BACKWHEEL_LOC, "backwheel_loc")
    _within(wheelbase(vehicle), VEHICLE_WHEELBASE, "wheelbase")
    if vehicle.powertrain not in ("electric", "petrol"):
        raise ValueError("powertrain 只能是 electric 或 petrol")
    if vehicle.powertrain == "electric" and vehicle.n_cyl != 0:
        raise ValueError("电动车的 n_cyl 应为 0")
    if vehicle.powertrain == "petrol" and vehicle.n_cyl not in PETROL_CYLINDERS:
        raise ValueError(f"汽油车缸数应为 {PETROL_CYLINDERS}")
    if vehicle.p_max <= 0 or vehicle.tau_max <= 0 or vehicle.omega_rated <= 0 or vehicle.gear <= 0:
        raise ValueError("p_max、tau_max、omega_rated、gear 必须为正")
    if vehicle.p_aux < 0:
        raise ValueError("p_aux 不能为负")
    if abs(vehicle.p_max - vehicle.tau_max * vehicle.omega_rated) > 1e-3 * vehicle.p_max:
        raise ValueError("p_max 应等于 tau_max * omega_rated")
    if not 0 < vehicle.eta_drive <= 1 or not 0 <= vehicle.eta_regen <= 1:
        raise ValueError("效率应在 0 到 1 之间，驱动效率不能为 0")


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
    bays: list
    obstacles: list
    entrance_mid: tuple
    entrance_width: float
    entrance_heading: float
    exit_mid: tuple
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
    """(x, y) 是后轴中点。heading 弧度、逆时针为正。bearing_deg 度、顺时针为正。"""

    x: float
    y: float
    heading: float
    v: float
    bearing_deg: float


@dataclass
class Episode:
    """专家一条成功轨迹。ops_label 末尾是 END；无噪声时 ops_exec 与去掉 END 的标签相同。"""

    ops_exec: list
    ops_label: list
    states: list
    energy: float


@dataclass
class Rollout:
    """网络写出的一条操作序列及其执行结果。"""

    ops: list
    states: list
    energy: float
    arrived: bool
    collided: bool


def physics_vector(vehicle: Vehicle) -> np.ndarray:
    electric = 1.0 if vehicle.powertrain == "electric" else 0.0
    values = [
        vehicle.mass / PHYS_MASS_SCALE,
        vehicle.length / PHYS_LENGTH_SCALE,
        vehicle.width / PHYS_WIDTH_SCALE,
        wheelbase(vehicle) / PHYS_WHEELBASE_SCALE,
        vehicle.max_steer_deg / PHYS_STEER_SCALE,
        vehicle.mu,
        vehicle.c_rr / PHYS_C_RR_SCALE,
        vehicle.p_max / PHYS_P_MAX_SCALE,
        electric,
        vehicle.p_aux / PHYS_P_AUX_SCALE,
    ]
    return np.asarray(values, dtype=np.float32)


def state_features(vehicle: Vehicle, state: State) -> np.ndarray:
    """6 个数。位置用车身中心，不是后轴。"""
    cx, cy = body_center(vehicle, state)
    values = [
        cx / STATE_X_SCALE,
        cy / STATE_Y_SCALE,
        math.cos(state.heading),
        math.sin(state.heading),
        state.v / STATE_V_SCALE,
        state.bearing_deg / STATE_BEARING_SCALE,
    ]
    return np.asarray(values, dtype=np.float32)


def bay_tensors(lot: Lot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """选位用的车位特征、色块下标、空车位掩码，长度固定 MAX_BAYS。"""
    if len(lot.bays) > MAX_BAYS:
        raise ValueError(f"车位数量 {len(lot.bays)} 超过 {MAX_BAYS}，不能静默丢掉")
    feat = np.zeros((MAX_BAYS, BAY_FEAT_DIM), dtype=np.float32)
    patch = np.zeros((MAX_BAYS,), dtype=np.int64)
    mask = np.zeros((MAX_BAYS,), dtype=np.float32)
    for index, bay in enumerate(lot.bays[:MAX_BAYS]):
        feat[index] = (
            bay.cx / STATE_X_SCALE,
            bay.cy / STATE_Y_SCALE,
            math.cos(bay.entry_heading),
            math.sin(bay.entry_heading),
        )
        patch[index] = patch_index(bay.cx, bay.cy)
        mask[index] = 0.0 if bay.occupied else 1.0
    return feat, patch, mask
