"""Role A delivery: modules 1 and 4 plus shared geometry functions.

The plan describes three files, combined here for review and optionally split into:

- geometry.py  body_center / body_polygon / initial_state / collides / arrived
- lot.py       build_lot / edit_lot
- render.py    render / save_png / animate

Bay / Lot / Vehicle / State are shared from Bcode.common; A/B/C do not maintain separate types.

Random generation uses global np.random so callers can reproduce scenes with np.random.seed(seed).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import sys
from typing import Optional

import numpy as np
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Bcode.common import (Bay, Lot, Vehicle, State, PHYS_DIM, IMG_H, IMG_W, SCALE,
                         MARGIN, VIEW_X_MIN, MAX_OPS, SEQ_LEN,
                         LAYOUT_VERSION, validate_obstacle,
                         entrance_initial_state, entrance_approach_bounds)
from Bcode.integration import prepare_dependencies
prepare_dependencies()
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep

# ---------------------------------------------------------------------------
# Constants (common.py)
# ---------------------------------------------------------------------------

G = 9.81
R_WHEEL = 0.31
SUB_DT = 0.1
SUBSTEPS = 2
DT_OP = 0.2
MAX_BAYS = 96
PATCH = 16
P_REF_PER_KG = 2.5
END, BOS, PAD = 81, 82, 83
N_OUT = 82
STATE_DIM = 6

LOT_LENGTH_RANGE = (40.0, 70.0)
LOT_WIDTH_RANGE = (24.0, 40.0)
BAY_LENGTH_RANGE = (5.0, 5.5)
BAY_WIDTH_RANGE = (2.5, 3.0)
AISLE_WIDTH_RANGE = (7.0, 8.5)
ENTRANCE_KEEP_M = 6.0
BAY_INSET_M = 0.3
OCCUPIED_FRAC = 0.30
STRUCTURE_BAY_CLEARANCE = 0.35
OBSTACLE_SEPARATION = 0.60

COLOR_OUTSIDE = (64, 64, 64)
COLOR_GROUND = (255, 255, 255)
COLOR_EMPTY = (70, 110, 230)
COLOR_OCCUPIED = (245, 150, 40)
COLOR_TARGET = (40, 180, 70)
COLOR_OBSTACLE = (0, 0, 0)
COLOR_WALL = (128, 128, 128)
COLOR_CAR_REAR = (220, 40, 40)
COLOR_CAR_FRONT = (130, 0, 0)

# World coordinates of pixel centers; all lots use the same grid.
_COL = np.arange(IMG_W, dtype=np.float64)
_ROW = np.arange(IMG_H, dtype=np.float64)
_COL_GRID, _ROW_GRID = np.meshgrid(_COL, _ROW)
_X_WORLD = (_COL_GRID + 0.5 - MARGIN) / SCALE + VIEW_X_MIN
_Y_WORLD = (IMG_H - MARGIN - _ROW_GRID - 0.5) / SCALE


# ---------------------------------------------------------------------------
# Data classes (common.py)
# ---------------------------------------------------------------------------

# All roles share one set of data classes; preserve exports for compatibility with the A interface.


# ---------------------------------------------------------------------------
# Geometry (geometry.py)
# ---------------------------------------------------------------------------

def wrap_heading(h: float) -> float:
    """Wrap heading to (-pi, pi]."""
    return math.atan2(math.sin(h), math.cos(h))


def wheelbase(vehicle: Vehicle) -> float:
    return vehicle.length - vehicle.forewheel_loc - vehicle.backwheel_loc


def body_center(vehicle: Vehicle, state: State) -> tuple[float, float]:
    """Body center: length/2 - backwheel_loc ahead of the rear axle midpoint."""
    d = vehicle.length / 2.0 - vehicle.backwheel_loc
    c, s = math.cos(state.heading), math.sin(state.heading)
    return state.x + d * c, state.y + d * s


def body_polygon(vehicle: Vehicle, state: State) -> Polygon:
    """The front is wheelbase + forewheel_loc ahead of the rear axle; the rear is backwheel_loc behind it."""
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
    """Align the front-edge midpoint with the entrance midpoint; stop with straight wheels and the body outside."""
    return entrance_initial_state(lot, vehicle)


def obstacle_polygon(obs: dict) -> Polygon:
    kind = obs["type"]
    if kind == "circle":
        return Point(obs["cx"], obs["cy"]).buffer(obs["r"], resolution=32)
    if kind == "rect":
        return box(obs["x_min"], obs["y_min"], obs["x_max"], obs["y_max"])
    raise ValueError(f"Unknown obstacle type: {kind}")


def bay_polygon(lot: Lot, bay: Bay) -> Polygon:
    if bay.direct == 1:
        hx, hy = lot.bay_width / 2.0, lot.bay_length / 2.0
    elif bay.direct == 0:
        hx, hy = lot.bay_length / 2.0, lot.bay_width / 2.0
    else:
        raise ValueError(f"Unknown direct: {bay.direct}")
    return box(bay.cx - hx, bay.cy - hy, bay.cx + hx, bay.cy + hy)


def lot_polygon(lot: Lot) -> Polygon:
    return box(0.0, 0.0, lot.lot_length, lot.lot_width)


def entrance_approach(lot: Lot) -> Polygon:
    return box(*entrance_approach_bounds(lot))


def entrance_keepout(lot: Lot) -> Polygon:
    """A six-meter interior entrance strip spanning the entire entrance wall."""
    if abs(wrap_heading(lot.entrance_heading)) < 0.5:
        return box(0.0, 0.0, ENTRANCE_KEEP_M, lot.lot_width)
    return box(lot.lot_length - ENTRANCE_KEEP_M, 0.0, lot.lot_length, lot.lot_width)


COLLISION_CACHE_SIZE = 32
_blockers_cache = OrderedDict()


def clear_collision_cache() -> None:
    _blockers_cache.clear()


def _blockers_key(lot: Lot, bay_index: int):
    obstacles = tuple(tuple(sorted(obs.items())) for obs in lot.obstacles)
    occupied = tuple((b.cx, b.cy, b.direct) for b in lot.bays if b.occupied)
    return (lot.lot_length, lot.lot_width, lot.bay_length, lot.bay_width,
            tuple(lot.entrance_mid), lot.entrance_width, lot.entrance_heading, obstacles, occupied)


def _prepared_blockers(lot: Lot, bay_index: int):
    key = _blockers_key(lot, bay_index)
    hit = _blockers_cache.get(key)
    if hit is not None:
        _blockers_cache.move_to_end(key)
        return hit
    geoms = [obstacle_polygon(obs) for obs in lot.obstacles]
    for i, bay in enumerate(lot.bays):
        if bay.occupied:
            geoms.append(bay_polygon(lot, bay))
    if geoms:
        merged = unary_union(geoms)
        prepared = prep(merged)
    else:
        prepared = None
    lot_poly = lot_polygon(lot).union(entrance_approach(lot)).buffer(1e-8)
    _blockers_cache[key] = (lot_poly, prepared)
    while len(_blockers_cache) > COLLISION_CACHE_SIZE:
        _blockers_cache.popitem(last=False)
    return lot_poly, prepared


def collides(lot: Lot, vehicle: Vehicle, state: State, bay_index: int) -> bool:
    """Allow entry from the external approach corridor; other boundary violations, obstacles, and occupied bays collide."""
    if not (0 <= bay_index < len(lot.bays)):
        raise IndexError(f"bay_index out of range: {bay_index}")
    body = body_polygon(vehicle, state)
    lot_poly, prepared = _prepared_blockers(lot, bay_index)
    if not lot_poly.covers(body):
        return True
    if prepared is not None and prepared.intersects(body):
        return True
    return False


def transition_collides(lot: Lot, vehicle: Vehicle, segments, bay_index: int) -> bool:
    """Conservatively cover the complete rigid-body sweep, including between physics substeps.

    Each corner follows a circular arc. The convex hull of its endpoint rectangles,
    buffered by the maximum corner sagitta, contains that arc and the swept body.
    Subdivision limits arc length to 0.35 m and angle to four degrees, keeping the
    conservative padding small without changing integration or energy accounting.
    """
    if not 0 <= bay_index < len(lot.bays):
        raise IndexError(f'bay_index {bay_index} is outside the lot')
    lot_poly, blockers = _prepared_blockers(lot, bay_index)
    front = vehicle.length - vehicle.backwheel_loc
    corner = math.hypot(max(front, vehicle.backwheel_loc), vehicle.width / 2)
    for segment in segments:
        turn, distance = segment.turn, segment.distance
        radius = abs(distance / turn) + corner if abs(turn) > 1e-12 else 0.
        count = max(1, math.ceil(abs(turn) / math.radians(4)),
                    math.ceil(abs(turn) * radius / .35))
        padding = radius * (2 * math.sin(turn / (4 * count)) ** 2)
        previous = body_polygon(vehicle, segment.start)
        for index in range(1, count + 1):
            fraction = index / count
            heading = segment.start.heading + turn * fraction
            if abs(turn) > 1e-12:
                signed_radius = distance / turn
                x = segment.start.x + signed_radius * (math.sin(heading) - math.sin(segment.start.heading))
                y = segment.start.y + signed_radius * (math.cos(segment.start.heading) - math.cos(heading))
            else:
                x = segment.start.x + (segment.end.x - segment.start.x) * fraction
                y = segment.start.y + (segment.end.y - segment.start.y) * fraction
            current = body_polygon(vehicle, State(x, y, heading, 0., segment.end.bearing_deg))
            sweep = unary_union((previous, current)).convex_hull
            if padding > 0:
                # Shapely's circular buffer is inscribed; enlarge it to cover the exact padding disk.
                sweep = sweep.buffer((padding + 1e-10) / math.cos(math.pi / 64), resolution=16)
            if not lot_poly.covers(sweep) or (blockers is not None and blockers.intersects(sweep)):
                return True
            previous = current
    return False


def arrived(lot: Lot, vehicle: Vehicle, state: State, bay_index: int) -> bool:
    """Require the entire body parked and stopped, with no final heading restriction; occupied bays are invalid."""
    if not (0 <= bay_index < len(lot.bays)):
        raise IndexError(f"bay_index out of range: {bay_index}")
    bay = lot.bays[bay_index]
    if bay.occupied or not 0 <= state.v < 0.1:
        return False
    return bay_polygon(lot, bay).buffer(1e-8).covers(body_polygon(vehicle, state)) and not collides(lot, vehicle, state, bay_index)


# ---------------------------------------------------------------------------
# Lot layout (lot.py)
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
    """Arrange aisles along y with perpendicular bays on both sides. Return (rows, aisles).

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
                "entry_heading": -math.pi / 2.0,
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
                "entry_heading": math.pi / 2.0,
                "y_min": y,
                "y_max": y + bay_length,
            }
        )
        y += bay_length
    return rows, aisles


def _place_bays(lot_length, lot_width, bay_length, bay_width, aisle_width, n_aisles,
                obstacles=()):
    """Fill complete bays around existing structures; never insert pillars between bays."""
    rows, aisles = _row_layout(lot_width, bay_length, aisle_width, n_aisles)
    usable = lot_length - 2.0 * aisle_width
    n_per_row = int(math.floor(usable / bay_width + 1e-9))
    if n_per_row < 1:
        return [], aisles, 0.0
    bays = []
    blocked = unary_union([obstacle_polygon(obs).buffer(STRUCTURE_BAY_CLEARANCE)
                           for obs in obstacles]) if obstacles else None
    x0 = aisle_width + bay_width / 2.0
    for row in rows:
        for k in range(n_per_row):
            cx = x0 + k * bay_width
            if blocked is not None and blocked.intersects(box(
                    cx - bay_width / 2, row['y_min'], cx + bay_width / 2, row['y_max'])):
                continue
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


def _obstacle_fits(obs, region, keepout, existing, gap=OBSTACLE_SEPARATION) -> bool:
    g = obstacle_polygon(obs)
    if not region.covers(g):
        return False
    if keepout.intersects(g):
        return False
    for other in existing:
        if g.distance(obstacle_polygon(other)) < gap:
            return False
    return True


def _rectangle(cx, cy, length, width, role):
    return {
        'type': 'rect', 'role': role,
        'x_min': float(cx - length / 2), 'y_min': float(cy - width / 2),
        'x_max': float(cx + length / 2), 'y_max': float(cy + width / 2),
    }


def _structure_regions(lot_length, aisle_width, rows):
    # Reserve the circulation skeleton before generating structures, without placing bays.
    return [box(aisle_width + .5, row['y_min'] + .4,
                lot_length - aisle_width - .5, row['y_max'] - .4) for row in rows]


def _generate_structures(lot_length, aisle_width, rows, keepout, retained=()):
    """Generate 2-4 large walls/cores first; smaller isolated bay pillars are forbidden."""
    regions = _structure_regions(lot_length, aisle_width, rows)
    region = unary_union(regions)
    obstacles = []
    for obs in retained:
        if obs.get('role') == 'structure' and _obstacle_fits(obs, region, keepout, obstacles):
            obstacles.append(dict(obs))
    target = max(2, len(obstacles)) if retained else int(np.random.randint(2, 5))
    for _ in range(160):
        if len(obstacles) >= target:
            return obstacles
        bounds = regions[int(np.random.randint(len(regions)))].bounds
        if np.random.rand() < .65:
            length = float(np.random.uniform(4.5, min(10., (bounds[2] - bounds[0]) * .38)))
            width = float(np.random.uniform(1.6, min(3.6, bounds[3] - bounds[1])))
            cx = float(np.random.uniform(bounds[0] + length / 2, bounds[2] - length / 2))
            cy = float(np.random.uniform(bounds[1] + width / 2, bounds[3] - width / 2))
            obs = _rectangle(cx, cy, length, width, 'structure')
        else:
            radius = float(np.random.uniform(1.1, min(1.8, (bounds[3] - bounds[1]) / 2)))
            cx = float(np.random.uniform(bounds[0] + radius, bounds[2] - radius))
            cy = float(np.random.uniform(bounds[1] + radius, bounds[3] - radius))
            obs = {'type': 'circle', 'role': 'structure', 'cx': cx, 'cy': cy, 'r': radius}
        if _obstacle_fits(obs, region, keepout, obstacles):
            obstacles.append(obs)
    raise ValueError('Cannot place the requested large building structures')


def _generate_aisle_obstacles(lot_length, aisle_width, aisles, keepout, structures,
                             retained=()):
    """Place separated islands inside aisles, leaving the end connectors unobstructed.

    These regions are only placement limits. Free space is not a car-reachability label.
    """
    regions = [box(aisle_width + .6, a['y_min'] + .3,
                   lot_length - aisle_width - .6, a['y_max'] - .3) for a in aisles]
    region = unary_union(regions)
    obstacles = []
    for obs in retained:
        if obs.get('role') == 'aisle' and _obstacle_fits(
                obs, region, keepout, structures) and all(
                    obstacle_polygon(obs).distance(obstacle_polygon(other)) >= 4.
                    for other in obstacles):
            obstacles.append(dict(obs))
    target = max(1, len(obstacles)) if retained else int(np.random.randint(1, min(4, len(aisles) + 2) + 1))
    for _ in range(160):
        if len(obstacles) >= target:
            return obstacles
        aisle = aisles[int(np.random.randint(len(aisles)))]
        cx = float(np.random.uniform(aisle_width + 2.2, lot_length - aisle_width - 2.2))
        cy = float(aisle['mid'] + np.random.uniform(-.18, .18) * aisle_width)
        if np.random.rand() < .5:
            obs = {'type': 'circle', 'role': 'aisle', 'cx': cx, 'cy': cy,
                   'r': float(np.random.uniform(.55, 1.0))}
        else:
            obs = _rectangle(cx, cy, float(np.random.uniform(1.2, 2.8)),
                             float(np.random.uniform(.9, 1.9)), 'aisle')
        if not _obstacle_fits(obs, region, keepout, structures):
            continue
        if any(obstacle_polygon(obs).distance(obstacle_polygon(other)) < 4.
               for other in obstacles):
            continue
        obstacles.append(obs)
    raise ValueError('Cannot place separated obstacles inside the aisles')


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
    """Validate dimensions, bay count, non-overlap, entrance clearance, and at least one obstacle."""
    if not _in_range(lot.lot_length, *LOT_LENGTH_RANGE):
        raise ValueError(f"lot_length out of range: {lot.lot_length}")
    if not _in_range(lot.lot_width, *LOT_WIDTH_RANGE):
        raise ValueError(f"lot_width out of range: {lot.lot_width}")
    if not _in_range(lot.bay_length, *BAY_LENGTH_RANGE):
        raise ValueError(f"bay_length out of range: {lot.bay_length}")
    if not _in_range(lot.bay_width, *BAY_WIDTH_RANGE):
        raise ValueError(f"bay_width out of range: {lot.bay_width}")
    if not _in_range(lot.aisle_width, *AISLE_WIDTH_RANGE):
        raise ValueError(f"aisle_width out of range: {lot.aisle_width}")
    n = len(lot.bays)
    if not (1 <= n <= MAX_BAYS):
        raise ValueError(f"Bay count out of range: {n}")
    if len(lot.obstacles) < 1:
        raise ValueError("At least one obstacle is required")

    lot_poly = lot_polygon(lot)
    keepout = entrance_keepout(lot)
    bay_polys = []
    for bay in lot.bays:
        poly = bay_polygon(lot, bay)
        if not lot_poly.covers(poly):
            raise ValueError("Bay extends outside the lot")
        if keepout.intersection(poly).area > 1e-6:
            raise ValueError("A bay blocks the six-meter interior entrance clearance")
        bay_polys.append(poly)

    for i, poly in enumerate(bay_polys):
        for other in bay_polys[i + 1 :]:
            if poly.intersection(other).area > 1e-6:
                raise ValueError("Parking bays overlap")

    obstacle_polys = []
    for obs in lot.obstacles:
        validate_obstacle(obs)
        g = obstacle_polygon(obs)
        if not g.is_valid or not math.isfinite(g.area) or g.area <= 0:
            raise ValueError('Obstacle geometry must be finite and valid')
        if not lot_poly.covers(g):
            raise ValueError("Obstacle extends outside the lot")
        if keepout.intersection(g).area > 1e-6:
            raise ValueError("An obstacle blocks the six-meter interior entrance clearance")
        for poly in bay_polys:
            if poly.intersection(g).area > 1e-6:
                raise ValueError("Obstacle overlaps a parking bay")
        if any(g.intersection(other).area > 1e-6 for other in obstacle_polys):
            raise ValueError('Obstacles overlap')
        obstacle_polys.append(g)

    heading = wrap_heading(lot.entrance_heading)
    if abs(heading) > 0.05 and abs(abs(heading) - math.pi) > 0.05:
        raise ValueError("Entrance must be on the left or right wall")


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
    rows, aisles = _row_layout(lot_width, bay_length, aisle_width, n_aisles)
    if not aisles:
        raise ValueError("Cannot arrange bays within the current dimensions")

    if entrance is None:
        mid, width, heading = _pick_entrance(lot_length, aisle_width, aisles)
    else:
        mid, width, heading = entrance
        # Keep the entrance aligned with an aisle; if the old y lies outside, align it with the nearest aisle.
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

    retained = () if keep_obstacles is None else keep_obstacles
    structures = _generate_structures(lot_length, aisle_width, rows, keepout, retained)
    bays, _, _ = _place_bays(lot_length, lot_width, bay_length, bay_width,
                             aisle_width, n_aisles, structures)
    # Small islands are placed only after the complete bays have been arranged.
    islands = _generate_aisle_obstacles(lot_length, aisle_width, aisles, keepout,
                                       structures, retained)
    obstacles = structures + islands

    if occupy:
        _occupy(bays)

    if not (1 <= len(bays) <= MAX_BAYS):
        raise ValueError(f"Invalid bay count: {len(bays)}")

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
    """Generate a random single-level lot; callers seed the RNG for reproducibility."""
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
    raise RuntimeError(f"build_lot failed repeatedly: {last_err}")


def edit_lot(lot: Lot, edit: dict) -> Lot:
    """Edit a lot manually; raise ValueError outside the ranges specified in section 6."""
    kind = edit.get("type")
    if kind == "resize":
        new_len = float(edit["lot_length"])
        new_wid = float(edit["lot_width"])
        if not _in_range(new_len, *LOT_LENGTH_RANGE) or not _in_range(new_wid, *LOT_WIDTH_RANGE):
            raise ValueError("resize exceeds the allowed lot dimensions")
        n_aisles = _n_aisles_that_fit(new_wid, lot.bay_length, lot.aisle_width)
        if n_aisles < 1:
            raise ValueError("Current bay and aisle dimensions do not fit the new lot width")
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
            raise ValueError("Obstacles must not block the six-meter interior entrance clearance")
        if not lot_polygon(new).covers(g):
            raise ValueError("Obstacle extends outside the lot")
        new.obstacles.append(shape)
        new.bays = _drop_overlapping_bays(new.bays, new, [shape])

    elif kind == "remove_obstacle":
        idx = int(edit["index"])
        if not (0 <= idx < len(new.obstacles)):
            raise IndexError("Obstacle index out of range")
        if len(new.obstacles) <= 1:
            raise ValueError("Retain at least one obstacle")
        new.obstacles.pop(idx)

    elif kind == "set_occupied":
        i = int(edit["bay"])
        if not (0 <= i < len(new.bays)):
            raise IndexError("Bay index out of range")
        new.bays[i].occupied = bool(edit["value"])

    else:
        raise ValueError(f"Unknown edit type: {kind}")

    validate_lot(new)
    return new


# ---------------------------------------------------------------------------
# Overhead view (render.py)
# ---------------------------------------------------------------------------

def world_to_pixel(x: float, y: float) -> tuple[int, int]:
    col = int(math.floor(MARGIN + (x - VIEW_X_MIN) * SCALE))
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
    c0 = int(np.clip(world_to_pixel(0.0, 0.0)[0], 0, IMG_W - 1))
    c1 = int(np.clip(world_to_pixel(lot.lot_length, 0.0)[0], 0, IMG_W - 1))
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
    col0 = int(np.clip(world_to_pixel(corners_x.min(), 0.0)[0] - 1, 0, IMG_W - 1))
    col1 = int(np.clip(world_to_pixel(corners_x.max(), 0.0)[0] + 1, 0, IMG_W - 1))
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
    """Return (3, 160, 256) uint8. A None bay_index omits the green target for selection input."""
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
    _paint_rect(photo, *entrance_approach_bounds(lot), COLOR_GROUND)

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
            raise IndexError(f"bay_index out of range: {bay_index}")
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
# Local self-check using a fixed example vehicle, separate from the B/C modules.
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
    print(f"body_polygon area error {area_err:.4e} (expected near zero)")

    np.random.seed(0)
    lot = build_lot()
    print(
        f"seed=0 lot {lot.lot_length:.2f} x {lot.lot_width:.2f} m, "
        f"{len(lot.bays)} bays, {sum(b.occupied for b in lot.bays)} occupied, "
        f"{len(lot.obstacles)} obstacles"
    )
    st0 = initial_state(lot, vehicle)
    free = next(i for i, b in enumerate(lot.bays) if not b.occupied)
    print(f"Initial collision: {collides(lot, vehicle, st0, free)} (expected False)")

    parked = _parked_state(lot, vehicle, free)
    print(f"Arrival at the center of a free bay: {arrived(lot, vehicle, parked, free)} (expected True)")

    occ = next((i for i, b in enumerate(lot.bays) if b.occupied), None)
    if occ is not None:
        on_occ = _parked_state(lot, vehicle, occ)
        print(f"Collision while overlapping an occupied bay: {collides(lot, vehicle, on_occ, free)} (expected True)")

    t0 = time.perf_counter()
    photo = render(lot, vehicle, st0, free)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"render {dt_ms:.1f} ms, shape {photo.shape} {photo.dtype}")

    png_path = os.path.join(out_dir, "role_a_seed0.png")
    save_png(photo, png_path, upscale=4)
    print(f"Written {png_path}")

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
    print(f"Written {gif_path}")
