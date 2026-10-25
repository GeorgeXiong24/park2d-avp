"""角色 A 交付：模块 1、模块 4、共享几何函数。

计划书里对应三个文件，先合在这一份里方便过目，之后可拆到：

- geometry.py  body_center / body_polygon / initial_state / collides / arrived
- lot.py       build_lot / edit_lot
- render.py    render / save_png / animate

Bay / Lot / Vehicle / State 以及常数最终应放到 common.py（M0）。
这里先带一份，使本文件可以单独运行、单独改。

随机生成只用全局 ``np.random``，以便调用方 ``np.random.seed(seed)`` 后可复现。
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

# ---------------------------------------------------------------------------
# 常数（common.py）
# ---------------------------------------------------------------------------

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

LOT_LENGTH_RANGE = (40.0, 70.0)
LOT_WIDTH_RANGE = (24.0, 40.0)
BAY_LENGTH_RANGE = (5.0, 5.5)
BAY_WIDTH_RANGE = (2.5, 3.0)
AISLE_WIDTH_RANGE = (7.0, 8.5)
ENTRANCE_KEEP_M = 6.0
BAY_INSET_M = 0.3
OCCUPIED_FRAC = 0.30

COLOR_OUTSIDE = (64, 64, 64)
COLOR_GROUND = (255, 255, 255)
COLOR_EMPTY = (70, 110, 230)
COLOR_OCCUPIED = (245, 150, 40)
COLOR_TARGET = (40, 180, 70)
COLOR_OBSTACLE = (0, 0, 0)
COLOR_WALL = (128, 128, 128)
COLOR_CAR_REAR = (220, 40, 40)
COLOR_CAR_FRONT = (130, 0, 0)

# 像素中心的世界坐标，所有场地共用同一套网格。
_COL = np.arange(IMG_W, dtype=np.float64)
_ROW = np.arange(IMG_H, dtype=np.float64)
_COL_GRID, _ROW_GRID = np.meshgrid(_COL, _ROW)
_X_WORLD = (_COL_GRID + 0.5 - MARGIN) / SCALE
_Y_WORLD = (IMG_H - MARGIN - _ROW_GRID - 0.5) / SCALE


# ---------------------------------------------------------------------------
# 数据类（common.py）
# ---------------------------------------------------------------------------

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


@dataclass
class State:
    x: float
    y: float
    heading: float
    v: float
    bearing_deg: float


# ---------------------------------------------------------------------------
# 几何（geometry.py）
# ---------------------------------------------------------------------------

def wrap_heading(h: float) -> float:
    """把朝向收到 (-pi, pi]。"""
    return math.atan2(math.sin(h), math.cos(h))


def wheelbase(vehicle: Vehicle) -> float:
    return vehicle.length - vehicle.forewheel_loc - vehicle.backwheel_loc


def body_center(vehicle: Vehicle, state: State) -> tuple[float, float]:
    """车身中心：后轴中点沿车头方向 length/2 - backwheel_loc。"""
    d = vehicle.length / 2.0 - vehicle.backwheel_loc
    c, s = math.cos(state.heading), math.sin(state.heading)
    return state.x + d * c, state.y + d * s


def body_polygon(vehicle: Vehicle, state: State) -> Polygon:
    """车头在后轴前方 wheelbase + forewheel_loc，车尾在后方 backwheel_loc。"""
    c, s = math.cos(state.heading), math.sin(state.heading)
    fx, fy = c, s
    lx, ly = -s, c
    front = wheelbase(vehicle) + vehicle.forewheel_loc
    rear = vehicle.backwheel_loc
    hw = vehicle.width / 2.0
    ax, ay = state.x, state.y
    pts = [
        (ax + front * fx + hw * lx, ay + front * fy + hw * ly),
        (ax + front * fx - hw * lx, ay + front * fy - hw * ly),
        (ax - rear * fx - hw * lx, ay - rear * fy - hw * ly),
        (ax - rear * fx + hw * lx, ay - rear * fy + hw * ly),
    ]
    return Polygon(pts)


def initial_state(lot: Lot, vehicle: Vehicle) -> State:
    """车头朝入口，车尾中点在入口中点内侧 0.1 米，静止、轮胎回正。"""
    h = lot.entrance_heading
    c, s = math.cos(h), math.sin(h)
    d = vehicle.backwheel_loc + 0.1
    mx, my = lot.entrance_mid
    return State(
        x=mx + d * c,
        y=my + d * s,
        heading=wrap_heading(h),
        v=0.0,
        bearing_deg=0.0,
    )


def obstacle_polygon(obs: dict) -> Polygon:
    kind = obs["type"]
    if kind == "circle":
        return Point(obs["cx"], obs["cy"]).buffer(obs["r"], resolution=32)
    if kind == "rect":
        return box(obs["x_min"], obs["y_min"], obs["x_max"], obs["y_max"])
    raise ValueError(f"未知障碍类型: {kind}")


def bay_polygon(lot: Lot, bay: Bay) -> Polygon:
    if bay.direct == 1:
        hx, hy = lot.bay_width / 2.0, lot.bay_length / 2.0
    elif bay.direct == 0:
        hx, hy = lot.bay_length / 2.0, lot.bay_width / 2.0
    else:
        raise ValueError(f"未知 direct: {bay.direct}")
    return box(bay.cx - hx, bay.cy - hy, bay.cx + hx, bay.cy + hy)


def lot_polygon(lot: Lot) -> Polygon:
    return box(0.0, 0.0, lot.lot_length, lot.lot_width)


def entrance_keepout(lot: Lot) -> Polygon:
    """入口内侧 6 米的矩形，沿入口墙整段场地宽度。"""
    if abs(wrap_heading(lot.entrance_heading)) < 0.5:
        return box(0.0, 0.0, ENTRANCE_KEEP_M, lot.lot_width)
    return box(lot.lot_length - ENTRANCE_KEEP_M, 0.0, lot.lot_length, lot.lot_width)


_blockers_cache: dict = {}


def clear_collision_cache() -> None:
    _blockers_cache.clear()


def _blockers_key(lot: Lot, bay_index: int):
    occupied = tuple(b.occupied for b in lot.bays)
    return (id(lot), bay_index, occupied, lot.lot_length, lot.lot_width)


def _prepared_blockers(lot: Lot, bay_index: int):
    key = _blockers_key(lot, bay_index)
    hit = _blockers_cache.get(key)
    if hit is not None:
        return hit
    geoms = [obstacle_polygon(obs) for obs in lot.obstacles]
    for i, bay in enumerate(lot.bays):
        if bay.occupied and i != bay_index:
            geoms.append(bay_polygon(lot, bay))
    if geoms:
        merged = unary_union(geoms)
        prepared = prep(merged)
    else:
        prepared = None
    lot_poly = lot_polygon(lot)
    _blockers_cache[key] = (lot_poly, prepared)
    return lot_poly, prepared


def collides(lot: Lot, vehicle: Vehicle, state: State, bay_index: int) -> bool:
    """车身出场地，或碰到障碍 / 已占用车位（空车位和目标车位可压过）。"""
    if not (0 <= bay_index < len(lot.bays)):
        raise IndexError(f"bay_index 超范围: {bay_index}")
    body = body_polygon(vehicle, state)
    lot_poly, prepared = _prepared_blockers(lot, bay_index)
    if not lot_poly.covers(body):
        return True
    if prepared is not None and prepared.intersects(body):
        return True
    return False


def arrived(lot: Lot, vehicle: Vehicle, state: State, bay_index: int) -> bool:
    if not (0 <= bay_index < len(lot.bays)):
        raise IndexError(f"bay_index 超范围: {bay_index}")
    bay = lot.bays[bay_index]
    cx, cy = body_center(vehicle, state)
    if math.hypot(cx - bay.cx, cy - bay.cy) >= 0.5:
        return False
    if abs(wrap_heading(state.heading - bay.entry_heading)) >= 0.2:
        return False
    if state.v >= 0.1:
        return False
    return True


# ---------------------------------------------------------------------------
# 场地（lot.py）
# ---------------------------------------------------------------------------

def _n_aisles_that_fit(lot_width: float, bay_length: float, aisle_width: float) -> int:
    y1 = 2.0 * bay_length + aisle_width
    y2 = 2.0 * y1
    if y2 <= lot_width + 1e-9:
        return 2
    if y1 <= lot_width + 1e-9:
        return 1
    return 0


def _row_layout(lot_width: float, bay_length: float, aisle_width: float, n_aisles: int):
    """沿 y 布置通道和两侧垂直车位。返回 (rows, aisles)。

    rows: dict(cy, entry_heading, y_min, y_max)
    aisles: dict(y_min, y_max, mid)
    """
    y_need = n_aisles * (2.0 * bay_length + aisle_width)
    pad = (lot_width - y_need) / 2.0
    y = pad
    rows = []
    aisles = []
    for _ in range(n_aisles):
        south_cy = y + bay_length / 2.0
        rows.append(
            {
                "cy": south_cy,
                "entry_heading": math.pi / 2.0,
                "y_min": y,
                "y_max": y + bay_length,
            }
        )
        y += bay_length
        aisles.append({"y_min": y, "y_max": y + aisle_width, "mid": y + aisle_width / 2.0})
        y += aisle_width
        north_cy = y + bay_length / 2.0
        rows.append(
            {
                "cy": north_cy,
                "entry_heading": -math.pi / 2.0,
                "y_min": y,
                "y_max": y + bay_length,
            }
        )
        y += bay_length
    return rows, aisles


def _place_bays(lot_length, lot_width, bay_length, bay_width, aisle_width, n_aisles):
    rows, aisles = _row_layout(lot_width, bay_length, aisle_width, n_aisles)
    usable = lot_length - 2.0 * aisle_width
    n_per_row = int(math.floor(usable / bay_width + 1e-9))
    if n_per_row < 1:
        return [], aisles, 0.0
    bays = []
    x0 = aisle_width + bay_width / 2.0
    for row in rows:
        for k in range(n_per_row):
            cx = x0 + k * bay_width
            bays.append(
                Bay(
                    cx=cx,
                    cy=row["cy"],
                    direct=1,
                    entry_heading=row["entry_heading"],
                    occupied=False,
                )
            )
    slack = usable - n_per_row * bay_width
    return bays, aisles, slack


def _pick_entrance(lot_length, aisle_width, aisles):
    on_left = bool(np.random.rand() < 0.5)
    aisle = aisles[int(np.random.randint(0, len(aisles)))]
    width = float(np.clip(aisle_width * 0.65, 4.0, min(6.0, aisle_width - 0.4)))
    if on_left:
        mid = (0.0, float(aisle["mid"]))
        heading = 0.0
    else:
        mid = (float(lot_length), float(aisle["mid"]))
        heading = math.pi
    return mid, width, heading


def _obs_ok(obs, lot_length, lot_width, aisle_width, keepout, existing, aisles) -> bool:
    g = obstacle_polygon(obs)
    lot_poly = box(0.0, 0.0, lot_length, lot_width)
    if not lot_poly.covers(g):
        return False
    if keepout.intersects(g) and keepout.intersection(g).area > 1e-8:
        return False
    for other in existing:
        if g.intersection(obstacle_polygon(other)).area > 1e-6:
            return False
    connector_left = box(0.0, 0.0, aisle_width, lot_width)
    connector_right = box(lot_length - aisle_width, 0.0, lot_length, lot_width)
    if connector_left.intersection(g).area > 1e-6 or connector_right.intersection(g).area > 1e-6:
        return False
    for a in aisles:
        band = box(aisle_width, a["y_min"], lot_length - aisle_width, a["y_max"])
        if band.intersection(g).area > 1e-6:
            return False
    return True


def _pillar_at(cx, cy):
    if np.random.rand() < 0.5:
        r = float(np.random.uniform(0.3, 0.5))
        return {"type": "circle", "cx": float(cx), "cy": float(cy), "r": r}
    side = float(np.random.uniform(0.6, 1.0))
    h = side / 2.0
    return {
        "type": "rect",
        "x_min": float(cx - h),
        "y_min": float(cy - h),
        "x_max": float(cx + h),
        "y_max": float(cy + h),
    }


def _drop_overlapping_bays(bays, lot_like, obstacles):
    if not obstacles:
        return bays
    geoms = [obstacle_polygon(o) for o in obstacles]
    merged = unary_union(geoms)
    kept = []
    for bay in bays:
        poly = bay_polygon(lot_like, bay)
        if poly.intersection(merged).area > 1e-6:
            continue
        kept.append(bay)
    return kept


def _add_obstacles(bays, lot_length, lot_width, bay_length, bay_width, aisle_width, aisles, keepout):
    """至少一个障碍：排末端柱、替换车位的柱、或替换连续车位的承重墙。"""
    dummy = Lot(
        lot_length=lot_length,
        lot_width=lot_width,
        bay_length=bay_length,
        bay_width=bay_width,
        aisle_width=aisle_width,
        bays=bays,
        obstacles=[],
        entrance_mid=(0.0, 0.0),
        entrance_width=4.0,
        entrance_heading=0.0,
        exit_mid=(0.0, 0.0),
        exit_width=4.0,
    )
    obstacles = []

    n_rows = 2 * _n_aisles_that_fit(lot_width, bay_length, aisle_width)
    n_per_row = len(bays) // n_rows if n_rows else 0

    # 承重墙：替换同一排连续 2–4 个车位。
    if n_per_row >= 3 and len(bays) > 4 and np.random.rand() < 0.45:
        row_i = int(np.random.randint(0, n_rows))
        span = int(np.random.randint(2, min(5, n_per_row)))
        start = int(np.random.randint(0, n_per_row - span + 1))
        idxs = [row_i * n_per_row + start + k for k in range(span)]
        polys = [bay_polygon(dummy, bays[i]) for i in idxs]
        wall = unary_union(polys).bounds
        obs = {
            "type": "rect",
            "x_min": float(wall[0]),
            "y_min": float(wall[1]),
            "x_max": float(wall[2]),
            "y_max": float(wall[3]),
        }
        if _obs_ok(obs, lot_length, lot_width, aisle_width, keepout, obstacles, aisles):
            obstacles.append(obs)

    # 用柱替换 1–2 个车位。
    n_replace = int(np.random.randint(1, 3))
    candidates = list(range(len(bays)))
    np.random.shuffle(candidates)
    for i in candidates:
        if n_replace <= 0:
            break
        bay = bays[i]
        obs = _pillar_at(bay.cx, bay.cy)
        if _obs_ok(obs, lot_length, lot_width, aisle_width, keepout, obstacles, aisles):
            obstacles.append(obs)
            n_replace -= 1

    # 车位排末端：排在车位带里、最后一辆车位外侧的剩余空隙。
    if n_per_row >= 1 and n_rows >= 1:
        used = n_per_row * bay_width
        slack = (lot_length - 2.0 * aisle_width) - used
        if slack >= 0.8:
            for row_i in range(n_rows):
                if np.random.rand() > 0.5:
                    continue
                row_bays = bays[row_i * n_per_row : (row_i + 1) * n_per_row]
                cy = row_bays[0].cy
                cx = aisle_width + used + slack / 2.0
                obs = _pillar_at(cx, cy)
                if _obs_ok(obs, lot_length, lot_width, aisle_width, keepout, obstacles, aisles):
                    obstacles.append(obs)

    if not obstacles:
        # 保底：拿一个离入口较远的车位换成柱。
        if not bays:
            return bays, obstacles
        mid_x = lot_length / 2.0
        far = max(bays, key=lambda b: abs(b.cx - (0.0 if keepout.bounds[0] < 1.0 else lot_length)))
        obs = _pillar_at(far.cx, far.cy)
        obstacles.append(obs)

    bays = _drop_overlapping_bays(bays, dummy, obstacles)
    return bays, obstacles


def _occupy(bays: list[Bay]) -> None:
    if not bays:
        return
    for bay in bays:
        bay.occupied = bool(np.random.rand() < OCCUPIED_FRAC)
    if len(bays) > 1 and all(b.occupied for b in bays):
        bays[int(np.random.randint(0, len(bays)))].occupied = False


def _in_range(value, lo, hi) -> bool:
    return lo - 1e-9 <= value <= hi + 1e-9


def validate_lot(lot: Lot) -> None:
    """验收用：尺寸范围、车位数量、不重叠、入口净空、至少一个障碍。"""
    if not _in_range(lot.lot_length, *LOT_LENGTH_RANGE):
        raise ValueError(f"lot_length 超范围: {lot.lot_length}")
    if not _in_range(lot.lot_width, *LOT_WIDTH_RANGE):
        raise ValueError(f"lot_width 超范围: {lot.lot_width}")
    if not _in_range(lot.bay_length, *BAY_LENGTH_RANGE):
        raise ValueError(f"bay_length 超范围: {lot.bay_length}")
    if not _in_range(lot.bay_width, *BAY_WIDTH_RANGE):
        raise ValueError(f"bay_width 超范围: {lot.bay_width}")
    if not _in_range(lot.aisle_width, *AISLE_WIDTH_RANGE):
        raise ValueError(f"aisle_width 超范围: {lot.aisle_width}")
    n = len(lot.bays)
    if not (1 <= n <= MAX_BAYS):
        raise ValueError(f"车位数超范围: {n}")
    if len(lot.obstacles) < 1:
        raise ValueError("至少需要一个障碍")

    lot_poly = lot_polygon(lot)
    keepout = entrance_keepout(lot)
    bay_polys = []
    for bay in lot.bays:
        poly = bay_polygon(lot, bay)
        if not lot_poly.covers(poly):
            raise ValueError("车位超出场地")
        if keepout.intersection(poly).area > 1e-6:
            raise ValueError("入口内侧 6 米内有车位")
        bay_polys.append(poly)

    for i, poly in enumerate(bay_polys):
        for other in bay_polys[i + 1 :]:
            if poly.intersection(other).area > 1e-6:
                raise ValueError("车位相互重叠")

    for obs in lot.obstacles:
        g = obstacle_polygon(obs)
        if not lot_poly.covers(g):
            raise ValueError("障碍超出场地")
        if keepout.intersection(g).area > 1e-6:
            raise ValueError("入口内侧 6 米内有障碍")
        for poly in bay_polys:
            if poly.intersection(g).area > 1e-6:
                raise ValueError("障碍与车位重叠")

    heading = wrap_heading(lot.entrance_heading)
    if abs(heading) > 0.05 and abs(abs(heading) - math.pi) > 0.05:
        raise ValueError("入口必须在左墙或右墙")


def _assemble_lot(
    lot_length,
    lot_width,
    bay_length,
    bay_width,
    aisle_width,
    n_aisles,
    occupy: bool,
    keep_obstacles=None,
    entrance=None,
) -> Lot:
    bays, aisles, _slack = _place_bays(
        lot_length, lot_width, bay_length, bay_width, aisle_width, n_aisles
    )
    if not bays or not aisles:
        raise ValueError("无法在当前尺寸下排车位")

    if entrance is None:
        mid, width, heading = _pick_entrance(lot_length, aisle_width, aisles)
    else:
        mid, width, heading = entrance
        # 入口仍应对准一条通道；若旧 y 已偏出，改对准最近通道。
        nearest = min(aisles, key=lambda a: abs(a["mid"] - mid[1]))
        if abs(wrap_heading(heading)) < 0.5:
            mid = (0.0, float(nearest["mid"]))
        else:
            mid = (float(lot_length), float(nearest["mid"]))

    dummy_keep = Lot(
        lot_length=lot_length,
        lot_width=lot_width,
        bay_length=bay_length,
        bay_width=bay_width,
        aisle_width=aisle_width,
        bays=[],
        obstacles=[],
        entrance_mid=mid,
        entrance_width=width,
        entrance_heading=heading,
        exit_mid=mid,
        exit_width=width,
    )
    keepout = entrance_keepout(dummy_keep)

    if keep_obstacles is None:
        bays, obstacles = _add_obstacles(
            bays, lot_length, lot_width, bay_length, bay_width, aisle_width, aisles, keepout
        )
    else:
        lot_poly = box(0.0, 0.0, lot_length, lot_width)
        obstacles = []
        for obs in keep_obstacles:
            g = obstacle_polygon(obs)
            if not lot_poly.covers(g):
                continue
            if keepout.intersection(g).area > 1e-6:
                continue
            obstacles.append(obs)
        dummy = replace(dummy_keep, bays=bays, obstacles=obstacles)
        bays = _drop_overlapping_bays(bays, dummy, obstacles)
        if not obstacles:
            bays, obstacles = _add_obstacles(
                bays, lot_length, lot_width, bay_length, bay_width, aisle_width, aisles, keepout
            )

    if occupy:
        _occupy(bays)

    if not (1 <= len(bays) <= MAX_BAYS):
        raise ValueError(f"车位数不合法: {len(bays)}")

    lot = Lot(
        lot_length=float(lot_length),
        lot_width=float(lot_width),
        bay_length=float(bay_length),
        bay_width=float(bay_width),
        aisle_width=float(aisle_width),
        bays=bays,
        obstacles=obstacles,
        entrance_mid=(float(mid[0]), float(mid[1])),
        entrance_width=float(width),
        entrance_heading=float(heading),
        exit_mid=(float(mid[0]), float(mid[1])),
        exit_width=float(width),
    )
    return lot


def build_lot() -> Lot:
    """随机生成一块单层场地。无业务输入，复现靠调用方先设种子。"""
    last_err = None
    for _ in range(40):
        bay_length = float(np.random.uniform(*BAY_LENGTH_RANGE))
        bay_width = float(np.random.uniform(*BAY_WIDTH_RANGE))
        aisle_width = float(np.random.uniform(*AISLE_WIDTH_RANGE))
        y2 = 4.0 * bay_length + 2.0 * aisle_width
        n_aisles = 2 if (y2 <= 40.0 and np.random.rand() < 0.55) else 1
        y_need = n_aisles * (2.0 * bay_length + aisle_width)
        w_lo = max(LOT_WIDTH_RANGE[0], y_need)
        if w_lo > LOT_WIDTH_RANGE[1]:
            n_aisles = 1
            y_need = 2.0 * bay_length + aisle_width
            w_lo = max(LOT_WIDTH_RANGE[0], y_need)
        lot_width = float(np.random.uniform(w_lo, LOT_WIDTH_RANGE[1]))
        lot_length = float(np.random.uniform(*LOT_LENGTH_RANGE))
        try:
            lot = _assemble_lot(
                lot_length,
                lot_width,
                bay_length,
                bay_width,
                aisle_width,
                n_aisles,
                occupy=True,
            )
            validate_lot(lot)
            return lot
        except ValueError as exc:
            last_err = exc
            continue
    raise RuntimeError(f"build_lot 连续失败: {last_err}")


def edit_lot(lot: Lot, edit: dict) -> Lot:
    """手动改场地。超出第六节范围时抛 ValueError。"""
    kind = edit.get("type")
    if kind == "resize":
        new_len = float(edit["lot_length"])
        new_wid = float(edit["lot_width"])
        if not _in_range(new_len, *LOT_LENGTH_RANGE) or not _in_range(new_wid, *LOT_WIDTH_RANGE):
            raise ValueError("resize 超出场地尺寸范围")
        n_aisles = _n_aisles_that_fit(new_wid, lot.bay_length, lot.aisle_width)
        if n_aisles < 1:
            raise ValueError("当前车位和通道尺寸无法放入新的场地宽度")
        new = _assemble_lot(
            new_len,
            new_wid,
            lot.bay_length,
            lot.bay_width,
            lot.aisle_width,
            n_aisles,
            occupy=False,
            keep_obstacles=lot.obstacles,
            entrance=(lot.entrance_mid, lot.entrance_width, lot.entrance_heading),
        )
        validate_lot(new)
        return new

    new = deepcopy(lot)

    if kind == "add_obstacle":
        shape = dict(edit["shape"])
        g = obstacle_polygon(shape)
        if entrance_keepout(new).intersection(g).area > 1e-6:
            raise ValueError("障碍不得压到入口内侧 6 米")
        if not lot_polygon(new).covers(g):
            raise ValueError("障碍超出场地")
        new.obstacles.append(shape)
        new.bays = _drop_overlapping_bays(new.bays, new, [shape])

    elif kind == "remove_obstacle":
        idx = int(edit["index"])
        if not (0 <= idx < len(new.obstacles)):
            raise IndexError("障碍下标超范围")
        if len(new.obstacles) <= 1:
            raise ValueError("至少保留一个障碍")
        new.obstacles.pop(idx)

    elif kind == "set_occupied":
        i = int(edit["bay"])
        if not (0 <= i < len(new.bays)):
            raise IndexError("车位下标超范围")
        new.bays[i].occupied = bool(edit["value"])

    else:
        raise ValueError(f"未知 edit 类型: {kind}")

    validate_lot(new)
    return new


# ---------------------------------------------------------------------------
# 俯视图（render.py）
# ---------------------------------------------------------------------------

def world_to_pixel(x: float, y: float) -> tuple[int, int]:
    col = int(math.floor(MARGIN + x * SCALE))
    row = int(math.floor(IMG_H - MARGIN - y * SCALE))
    return col, row


def _paint_rect(photo, x0, y0, x1, y1, color):
    mask = (_X_WORLD >= x0) & (_X_WORLD <= x1) & (_Y_WORLD >= y0) & (_Y_WORLD <= y1)
    photo[0][mask] = color[0]
    photo[1][mask] = color[1]
    photo[2][mask] = color[2]


def _paint_circle(photo, cx, cy, r, color):
    mask = (_X_WORLD - cx) ** 2 + (_Y_WORLD - cy) ** 2 <= r * r
    photo[0][mask] = color[0]
    photo[1][mask] = color[1]
    photo[2][mask] = color[2]


def _paint_bay(photo, lot: Lot, bay: Bay, color):
    poly = bay_polygon(lot, bay)
    x0, y0, x1, y1 = poly.bounds
    _paint_rect(photo, x0 + BAY_INSET_M, y0 + BAY_INSET_M, x1 - BAY_INSET_M, y1 - BAY_INSET_M, color)


def _opening_ys(lot: Lot, mid: tuple, width: float) -> tuple[float, float]:
    return mid[1] - width / 2.0, mid[1] + width / 2.0


def _paint_walls(photo, lot: Lot):
    c0 = int(np.clip(math.floor(MARGIN + 0.0 * SCALE), 0, IMG_W - 1))
    c1 = int(np.clip(math.floor(MARGIN + lot.lot_length * SCALE), 0, IMG_W - 1))
    r_bottom = int(np.clip(math.floor(IMG_H - MARGIN - 0.0 * SCALE), 0, IMG_H - 1))
    r_top = int(np.clip(math.floor(IMG_H - MARGIN - lot.lot_width * SCALE), 0, IMG_H - 1))
    if r_top > r_bottom:
        r_top, r_bottom = r_bottom, r_top
    if c0 > c1:
        c0, c1 = c1, c0

    wall = np.zeros((IMG_H, IMG_W), dtype=bool)
    wall[r_top, c0 : c1 + 1] = True
    wall[r_bottom, c0 : c1 + 1] = True
    wall[r_top : r_bottom + 1, c0] = True
    wall[r_top : r_bottom + 1, c1] = True

    def clear_gap(mid, width):
        y0, y1 = _opening_ys(lot, mid, width)
        if abs(mid[0]) <= 1e-6:
            col = c0
        else:
            col = c1
        ys = _Y_WORLD[:, col]
        wall[:, col] &= ~((ys >= y0) & (ys <= y1))

    clear_gap(lot.entrance_mid, lot.entrance_width)
    clear_gap(lot.exit_mid, lot.exit_width)

    photo[0][wall] = COLOR_WALL[0]
    photo[1][wall] = COLOR_WALL[1]
    photo[2][wall] = COLOR_WALL[2]


def _paint_car(photo, vehicle: Vehicle, state: State):
    c, s = math.cos(state.heading), math.sin(state.heading)
    fx, fy = c, s
    lx, ly = -s, c
    front = wheelbase(vehicle) + vehicle.forewheel_loc
    rear = vehicle.backwheel_loc
    hw = vehicle.width / 2.0
    ax, ay = state.x, state.y
    corners_x = np.array(
        [
            ax + front * fx + hw * lx,
            ax + front * fx - hw * lx,
            ax - rear * fx - hw * lx,
            ax - rear * fx + hw * lx,
        ]
    )
    corners_y = np.array(
        [
            ay + front * fy + hw * ly,
            ay + front * fy - hw * ly,
            ay - rear * fy - hw * ly,
            ay - rear * fy + hw * ly,
        ]
    )
    col0 = int(np.clip(math.floor(MARGIN + corners_x.min() * SCALE) - 1, 0, IMG_W - 1))
    col1 = int(np.clip(math.floor(MARGIN + corners_x.max() * SCALE) + 1, 0, IMG_W - 1))
    row_a = int(np.clip(math.floor(IMG_H - MARGIN - corners_y.min() * SCALE) + 1, 0, IMG_H - 1))
    row_b = int(np.clip(math.floor(IMG_H - MARGIN - corners_y.max() * SCALE) - 1, 0, IMG_H - 1))
    r0, r1 = min(row_a, row_b), max(row_a, row_b)
    if r1 < r0 or col1 < col0:
        return

    xs = _X_WORLD[r0 : r1 + 1, col0 : col1 + 1]
    ys = _Y_WORLD[r0 : r1 + 1, col0 : col1 + 1]
    dx, dy = xs - ax, ys - ay
    along = dx * fx + dy * fy
    side = dx * lx + dy * ly
    inside = (along >= -rear) & (along <= front) & (np.abs(side) <= hw)
    mid = vehicle.length / 2.0 - vehicle.backwheel_loc
    front_half = inside & (along > mid)
    rear_half = inside & ~front_half

    sl0 = photo[0, r0 : r1 + 1, col0 : col1 + 1]
    sl1 = photo[1, r0 : r1 + 1, col0 : col1 + 1]
    sl2 = photo[2, r0 : r1 + 1, col0 : col1 + 1]
    sl0[rear_half] = COLOR_CAR_REAR[0]
    sl1[rear_half] = COLOR_CAR_REAR[1]
    sl2[rear_half] = COLOR_CAR_REAR[2]
    sl0[front_half] = COLOR_CAR_FRONT[0]
    sl1[front_half] = COLOR_CAR_FRONT[1]
    sl2[front_half] = COLOR_CAR_FRONT[2]


def render(lot: Lot, vehicle: Vehicle, state: State, bay_index: Optional[int] = None) -> np.ndarray:
    """(3, 160, 256) uint8。bay_index 为空时不画绿色目标，给选位网络用。"""
    photo = np.empty((3, IMG_H, IMG_W), dtype=np.uint8)
    photo[0].fill(COLOR_OUTSIDE[0])
    photo[1].fill(COLOR_OUTSIDE[1])
    photo[2].fill(COLOR_OUTSIDE[2])

    inside = (
        (_X_WORLD >= 0.0)
        & (_X_WORLD <= lot.lot_length)
        & (_Y_WORLD >= 0.0)
        & (_Y_WORLD <= lot.lot_width)
    )
    photo[0][inside] = COLOR_GROUND[0]
    photo[1][inside] = COLOR_GROUND[1]
    photo[2][inside] = COLOR_GROUND[2]

    for i, bay in enumerate(lot.bays):
        if bay.occupied:
            continue
        if bay_index is not None and i == bay_index:
            continue
        _paint_bay(photo, lot, bay, COLOR_EMPTY)

    for i, bay in enumerate(lot.bays):
        if bay.occupied:
            _paint_bay(photo, lot, bay, COLOR_OCCUPIED)

    if bay_index is not None:
        if not (0 <= bay_index < len(lot.bays)):
            raise IndexError(f"bay_index 超范围: {bay_index}")
        _paint_bay(photo, lot, lot.bays[bay_index], COLOR_TARGET)

    for obs in lot.obstacles:
        if obs["type"] == "circle":
            _paint_circle(photo, obs["cx"], obs["cy"], obs["r"], COLOR_OBSTACLE)
        else:
            _paint_rect(
                photo,
                obs["x_min"],
                obs["y_min"],
                obs["x_max"],
                obs["y_max"],
                COLOR_OBSTACLE,
            )

    _paint_walls(photo, lot)
    _paint_car(photo, vehicle, state)
    return photo


def save_png(photo: np.ndarray, path: str, upscale: int = 4) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg

    img = np.transpose(photo, (1, 2, 0))
    if upscale != 1:
        img = np.repeat(np.repeat(img, upscale, axis=0), upscale, axis=1)
    mpimg.imsave(path, img)


def animate(lot: Lot, vehicle: Vehicle, states, bay_index: int, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    fig, ax = plt.subplots(
        figsize=(IMG_W / 80.0, IMG_H / 80.0),
        dpi=80 * 4,
    )
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    first = np.transpose(render(lot, vehicle, states[0], bay_index), (1, 2, 0))
    im = ax.imshow(first, interpolation="nearest")
    writer = PillowWriter(fps=max(1, int(round(1.0 / DT_OP))))
    with writer.saving(fig, path, dpi=80 * 4):
        writer.grab_frame()
        for st in states[1:]:
            frame = np.transpose(render(lot, vehicle, st, bay_index), (1, 2, 0))
            im.set_data(frame)
            writer.grab_frame()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 本文件自检（不是 B/C 的模块；用一辆固定的样例车）
# ---------------------------------------------------------------------------

def _demo_vehicle() -> Vehicle:
    return Vehicle(
        length=4.5,
        width=1.8,
        mass=1500.0,
        powertrain="electric",
        n_cyl=0,
        mu=0.8,
        c_rr=0.012,
        p_max=100000.0,
        tau_max=200.0,
        omega_rated=500.0,
        gear=9.0,
        eta_drive=0.88,
        eta_regen=0.6,
        p_aux=400.0,
        forewheel_loc=0.85,
        backwheel_loc=0.80,
        max_steer_deg=36.0,
    )


def _parked_state(lot: Lot, vehicle: Vehicle, bay_index: int) -> State:
    bay = lot.bays[bay_index]
    h = bay.entry_heading
    d = vehicle.length / 2.0 - vehicle.backwheel_loc
    return State(
        x=bay.cx - d * math.cos(h),
        y=bay.cy - d * math.sin(h),
        heading=h,
        v=0.0,
        bearing_deg=0.0,
    )


if __name__ == "__main__":
    import os
    import time

    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    vehicle = _demo_vehicle()

    poly = body_polygon(vehicle, State(0, 0, 0.3, 0, 0))
    area_err = abs(poly.area - vehicle.length * vehicle.width)
    print(f"body_polygon 面积误差 {area_err:.4e}（应接近 0）")

    np.random.seed(0)
    lot = build_lot()
    print(
        f"seed=0 场地 {lot.lot_length:.2f} x {lot.lot_width:.2f} m，"
        f"{len(lot.bays)} 个车位，{sum(b.occupied for b in lot.bays)} 占用，"
        f"{len(lot.obstacles)} 个障碍"
    )
    st0 = initial_state(lot, vehicle)
    free = next(i for i, b in enumerate(lot.bays) if not b.occupied)
    print(f"起点碰撞: {collides(lot, vehicle, st0, free)}（应为 False）")

    parked = _parked_state(lot, vehicle, free)
    print(f"停在空车位中心到达: {arrived(lot, vehicle, parked, free)}（应为 True）")

    occ = next((i for i, b in enumerate(lot.bays) if b.occupied), None)
    if occ is not None:
        on_occ = _parked_state(lot, vehicle, occ)
        print(f"压在已占用车位上碰撞: {collides(lot, vehicle, on_occ, free)}（应为 True）")

    t0 = time.perf_counter()
    photo = render(lot, vehicle, st0, free)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"render {dt_ms:.1f} ms，形状 {photo.shape} {photo.dtype}")

    png_path = os.path.join(out_dir, "role_a_seed0.png")
    save_png(photo, png_path, upscale=4)
    print(f"已写 {png_path}")

    photo_select = render(lot, vehicle, st0, None)
    save_png(photo_select, os.path.join(out_dir, "role_a_seed0_select.png"), upscale=4)

    frames = []
    for k in range(21):
        t = k / 20.0
        frames.append(
            State(
                x=st0.x + t * 8.0 * math.cos(st0.heading),
                y=st0.y + t * 8.0 * math.sin(st0.heading),
                heading=st0.heading,
                v=1.0,
                bearing_deg=0.0,
            )
        )
    gif_path = os.path.join(out_dir, "role_a_demo.gif")
    animate(lot, vehicle, frames, free, gif_path)
    print(f"已写 {gif_path}")
