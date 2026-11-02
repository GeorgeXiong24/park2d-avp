from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .common import (
    END,
    G,
    MAX_OPS,
    POWER_LEVEL,
    P_REF_PER_KG,
    STEER_DELTA,
    Bay,
    Lot,
    State,
    Vehicle,
    Episode,
    make_op,
    wrap_angle,
)
from .kinematics import step


@dataclass(frozen=True)
class ExpertDependencies:
    initial_state: Callable[[Lot, Vehicle], State]
    collides: Callable[[Lot, Vehicle, State, int], bool]
    arrived: Callable[[Lot, Vehicle, State, int], bool]
    transition_collides: Callable


@dataclass
class _Grid:
    points: np.ndarray
    clearance: np.ndarray
    costs: np.ndarray
    parents: np.ndarray
    start_index: int
    nx: int
    ny: int
    cell: float
    lot: Lot

    def position(self, index: int) -> tuple[float, float]:
        row, col = divmod(int(index), self.nx)
        return ((col + 0.5) * self.cell, (row + 0.5) * self.cell)

    def path_to(self, index: int) -> list[int]:
        path = [int(index)]
        while path[-1] != self.start_index:
            parent = int(self.parents[path[-1]])
            if parent < 0:
                return []
            path.append(parent)
        path.reverse()
        return path


def _signed_box_distance(
    x: float, y: float, x_min: float, y_min: float, x_max: float, y_max: float
) -> float:
    dx = max(x_min - x, 0.0, x - x_max)
    dy = max(y_min - y, 0.0, y - y_max)
    outside = math.hypot(dx, dy)
    if outside:
        return outside
    return -min(x - x_min, x_max - x, y - y_min, y_max - y)


def _bay_bounds(lot: Lot, bay: Bay) -> tuple[float, float, float, float]:
    half_x, half_y = (
        (lot.bay_width / 2.0, lot.bay_length / 2.0)
        if bay.direct == 1
        else (lot.bay_length / 2.0, lot.bay_width / 2.0)
    )
    return bay.cx - half_x, bay.cy - half_y, bay.cx + half_x, bay.cy + half_y


def _clearance(lot: Lot, x: float, y: float, blocked_bays: list[Bay]) -> float:
    distance = min(x, y, lot.lot_length - x, lot.lot_width - y)
    for obstacle in lot.obstacles:
        if obstacle.get("type") == "circle":
            distance = min(
                distance,
                math.hypot(x - obstacle["cx"], y - obstacle["cy"]) - obstacle["r"],
            )
        elif obstacle.get("type") == "rect":
            distance = min(
                distance,
                _signed_box_distance(
                    x,
                    y,
                    obstacle["x_min"],
                    obstacle["y_min"],
                    obstacle["x_max"],
                    obstacle["y_max"],
                ),
            )
        else:
            raise ValueError(f"Unsupported obstacle type: {obstacle.get('type')!r}")
    for bay in blocked_bays:
        distance = min(distance, _signed_box_distance(x, y, *_bay_bounds(lot, bay)))
    return distance


def _make_grid(lot: Lot, vehicle: Vehicle, start: State, cell: float = 0.5) -> _Grid:
    # Run weighted Dijkstra over free cells, penalizing narrow clearances and blocking diagonal corner cuts.
    nx = int(math.floor(lot.lot_length / cell))
    ny = int(math.floor(lot.lot_width / cell))
    xx, yy = np.meshgrid((np.arange(nx) + .5) * cell, (np.arange(ny) + .5) * cell)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    x, y = points[:, 0], points[:, 1]
    clearance = np.minimum.reduce((x, y, lot.lot_length - x, lot.lot_width - y))
    blocked_bays = [bay for bay in lot.bays if bay.occupied]
    minimum_clearance = vehicle.width / 2.0 + 0.10
    rectangles = [_bay_bounds(lot, bay) for bay in blocked_bays]
    for obstacle in lot.obstacles:
        if obstacle['type'] == 'circle':
            clearance = np.minimum(clearance, np.hypot(x - obstacle['cx'], y - obstacle['cy']) - obstacle['r'])
        elif obstacle['type'] == 'rect':
            rectangles.append(tuple(obstacle[key] for key in ('x_min', 'y_min', 'x_max', 'y_max')))
        else:
            raise ValueError(f"Unsupported obstacle type: {obstacle['type']}")
    for left, bottom, right, top in rectangles:
        dx = np.maximum(left - x, x - right)
        dy = np.maximum(bottom - y, y - top)
        signed = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)
        clearance = np.minimum(clearance, signed)

    costs = np.full(ny * nx, np.inf, dtype=np.float64)
    parents = np.full(ny * nx, -1, dtype=np.int64)
    # Advance along the initial heading before joining the grid to avoid spurious turns from grid quantization.
    advance = 3.0 if min(start.x, lot.lot_length - start.x) < 1.5 else 1.0
    # When the front is at the entrance and the rear axle outside, enter straight before joining the interior grid.
    if start.x < 0 or start.x > lot.lot_length:
        advance = vehicle.length - vehicle.backwheel_loc + minimum_clearance + cell
    start_index = _nearest_free(points, clearance, start.x + advance * math.cos(start.heading),
                                start.y + advance * math.sin(start.heading), minimum_clearance)
    if start_index < 0:
        raise ValueError("The initial vehicle state has no reachable free grid cell")
    costs[start_index] = 0.0
    queue = [(0.0, start_index)]
    neighbors = tuple(
        (dy, dx, cell * math.hypot(dx, dy))
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if dx or dy
    )
    while queue:
        cost, current = heapq.heappop(queue)
        if cost != costs[current]:
            continue
        row, col = divmod(current, nx)
        for dy, dx, distance in neighbors:
            next_row, next_col = row + dy, col + dx
            if not (0 <= next_row < ny and 0 <= next_col < nx):
                continue
            neighbor = next_row * nx + next_col
            if clearance[neighbor] <= minimum_clearance:
                continue
            if dx and dy and (clearance[row * nx + next_col] <= minimum_clearance or
                             clearance[next_row * nx + col] <= minimum_clearance):
                continue
            clearance_factor = 1.0 + 2.0 * max(
                0.0, 3.0 - clearance[neighbor]
            ) / 3.0
            next_cost = cost + distance * clearance_factor
            if next_cost < costs[neighbor]:
                costs[neighbor] = next_cost
                parents[neighbor] = current
                heapq.heappush(queue, (next_cost, neighbor))
    return _Grid(points, clearance, costs, parents, start_index, nx, ny, cell, lot)


def _nearest_free(
    points: np.ndarray, clearance: np.ndarray, x: float, y: float, minimum: float
) -> int:
    valid = clearance > minimum
    if not np.any(valid):
        return -1
    distances = np.sum((points - (x, y)) ** 2, axis=1)
    distances[~valid] = np.inf
    return int(np.argmin(distances))


def _line_is_free(
    grid: _Grid, start: tuple[float, float], end: tuple[float, float], minimum: float
) -> bool:
    distance = math.dist(start, end)
    count = max(1, math.ceil(distance / (grid.cell / 3.0)))
    for fraction in np.linspace(0.0, 1.0, count + 1):
        x = start[0] + fraction * (end[0] - start[0])
        y = start[1] + fraction * (end[1] - start[1])
        if _clearance(grid.lot, x, y, [bay for bay in grid.lot.bays if bay.occupied]) <= minimum:
            return False
    return True


def _simplify_grid_path(grid: _Grid, indices: list[int], minimum: float) -> list[tuple[float, float]]:
    points = [grid.position(index) for index in indices]
    if len(points) <= 2:
        return points
    simplified = [points[0]]
    anchor = 0
    while anchor < len(points) - 1:
        candidate = len(points) - 1
        while candidate > anchor + 1 and not _line_is_free(
            grid, points[anchor], points[candidate], minimum
        ):
            candidate -= 1
        simplified.append(points[candidate])
        anchor = candidate
    return simplified


def _densify(points: list[tuple[float, float]], spacing: float = 0.25) -> list[tuple[float, float]]:
    dense: list[tuple[float, float]] = []
    for start, end in zip(points, points[1:]):
        distance = math.dist(start, end)
        steps = max(1, math.ceil(distance / spacing))
        dense.extend(
            (
                start[0] + (end[0] - start[0]) * index / steps,
                start[1] + (end[1] - start[1]) * index / steps,
            )
            for index in range(steps)
        )
    if points:
        dense.append(points[-1])
    return dense


def _arc_displacement(heading: float, turn: float, radius: float) -> tuple[float, float]:
    if abs(turn) < 1e-8:
        return 0.0, 0.0
    signed_radius = math.copysign(radius, turn)
    return (
        signed_radius * (math.sin(heading + turn) - math.sin(heading)),
        signed_radius * (-math.cos(heading + turn) + math.cos(heading)),
    )


def _insert_path(grid, vehicle, bay, deps, bay_index, initial):
    from .planning import candidate_paths
    candidates = candidate_paths(grid, vehicle, bay, deps, bay_index, initial)
    return candidates[0] if candidates else None

def _route_is_clear(
    points: list[tuple[float, float]],
    vehicle: Vehicle,
    deps: ExpertDependencies,
    lot: Lot,
    bay_index: int,
    initial: State,
) -> bool:
    # Check waypoint poses with the environment's full-body collision rule before route execution.
    if not points:
        return False
    for index, (x, y) in enumerate(points):
        if index + 1 < len(points):
            next_x, next_y = points[index + 1]
            heading = math.atan2(next_y - y, next_x - x)
        elif len(points) > 1:
            heading = math.atan2(y - points[index - 1][1], x - points[index - 1][0])
        else:
            heading = initial.heading
        state = State(x, y, heading, 0.0, 0.0)
        if deps.collides(lot, vehicle, state, bay_index):
            return False
    return True


def _nearest_bin(values: tuple[float, ...], target: float) -> int:
    return min(range(len(values)), key=lambda index: abs(values[index] - target))


def _route_geometry(
    route: list[tuple[float, float]], nearest: int
) -> tuple[float, float]:
    distance_to_end = sum(
        math.dist(route[index], route[index + 1])
        for index in range(nearest, len(route) - 1)
    )
    previous_heading = math.atan2(
        route[min(nearest + 1, len(route) - 1)][1] - route[nearest][1],
        route[min(nearest + 1, len(route) - 1)][0] - route[nearest][0],
    )
    future = min(len(route) - 1, nearest + 8)
    next_heading = math.atan2(
        route[future][1] - route[nearest][1],
        route[future][0] - route[nearest][0],
    )
    local_distance = max(
        0.25,
        sum(math.dist(route[index], route[index + 1]) for index in range(nearest, future)),
    )
    curvature = abs(wrap_angle(next_heading - previous_heading)) / local_distance
    radius = math.inf if curvature < 1e-6 else 1.0 / curvature
    return distance_to_end, radius


def _tracking_operation(
    vehicle: Vehicle,
    state: State,
    route: list[tuple[float, float]],
    cursor: int,
    approach_index: int,
) -> tuple[int, int]:
    # Use a speed-scaled lookahead for steering, then choose power from curvature and stopping distance.
    nearest = min(
        range(cursor, min(len(route), cursor + 40)),
        key=lambda index: (route[index][0] - state.x) ** 2 + (route[index][1] - state.y) ** 2,
    )
    lookahead = 1.5 + 0.5 * state.v
    remaining = lookahead
    target_index = nearest
    while target_index < len(route) - 1 and remaining > 0:
        remaining -= math.dist(route[target_index], route[target_index + 1])
        target_index += 1
    target = route[target_index]
    alpha = wrap_angle(math.atan2(target[1] - state.y, target[0] - state.x) - state.heading)
    desired_ccw = math.atan(
        2.0 * vehicle.wheelbase * math.sin(alpha) / max(lookahead, 0.1)
    )
    desired_bearing = -math.degrees(desired_ccw)
    desired_increment = desired_bearing - state.bearing_deg
    steer_bin = _nearest_bin(STEER_DELTA, desired_increment)

    distance_to_end, turn_radius = _route_geometry(route, nearest)
    target_speed = min(2.5, math.sqrt(max(0.0, turn_radius)), math.sqrt(2.0 * distance_to_end))
    if nearest >= approach_index:
        target_speed = min(target_speed, 0.8)
    if distance_to_end < .8:
        target_speed = min(target_speed, .3 if distance_to_end > .15 else .12)
    acceleration = float(np.clip(2.0 * (target_speed - state.v), -2.5, 1.0))
    desired_power = (
        vehicle.mass * acceleration + vehicle.c_rr * vehicle.mass * G
    ) * max(state.v, 0.5)
    power_values = tuple(
        min(P_REF_PER_KG * vehicle.mass * level, vehicle.p_max)
        for level in POWER_LEVEL
    )
    power_bin = _nearest_bin(power_values, desired_power)
    return make_op(power_bin, steer_bin), nearest


def _noisy_operation(op: int, probability: float) -> int:
    if probability <= 0 or np.random.random() >= probability:
        return op
    power_bin, steer_bin = op // 9, op % 9
    if np.random.random() < 0.5:
        steer_bin = int(np.clip(steer_bin + np.random.choice((-1, 1)), 0, 8))
    else:
        power_bin = int(np.clip(power_bin + np.random.choice((-1, 1)), 0, 8))
    return make_op(power_bin, steer_bin)


def expert_drive(
    lot: Lot,
    vehicle: Vehicle,
    bay_index: int,
    noise: float = 0.0,
    *,
    deps: ExpertDependencies,
    diagnostics: dict[str, str] | None = None,
    _planning: tuple[State, _Grid] | None = None,
) -> Episode | None:
    # Try ranked candidate routes with closed-loop control and reject any swept transition that collides.
    def fail(reason: str) -> None:
        if diagnostics is not None:
            diagnostics["reason"] = reason

    if not 0.0 <= noise <= 1.0:
        raise ValueError("noise must be in [0, 1]")
    if not 0 <= bay_index < len(lot.bays):
        raise IndexError(f"bay_index {bay_index} is outside the lot")
    if lot.bays[bay_index].occupied:
        fail("occupied_target")
        return None

    initial = _planning[0] if _planning is not None else deps.initial_state(lot, vehicle)
    if deps.collides(lot, vehicle, initial, bay_index):
        fail("initial_collision")
        return None
    if deps.arrived(lot, vehicle, initial, bay_index):
        if diagnostics is not None:
            diagnostics['reason'] = 'arrived'
        return Episode([], [END], [initial], 0.)
    if _planning is None:
        try:
            grid = _make_grid(lot, vehicle, initial)
        except ValueError:
            fail("unreachable_start")
            return None
    else:
        grid = _planning[1]
    from .planning import candidate_paths
    plans = candidate_paths(grid, vehicle, lot.bays[bay_index], deps, bay_index, initial)
    if not plans:
        fail("unreachable_or_blocked")
        return None
    last_reason = "timeout"
    for trial, (route, approach_index) in enumerate(plans):
        states, ops_exec, ops_label = [initial], [], []
        energy, current, cursor = 0., initial, 0
        for _ in range(MAX_OPS):
            label, cursor = _tracking_operation(vehicle, current, route, cursor, approach_index)
            stationary = State(current.x, current.y, current.heading, 0., current.bearing_deg)
            if deps.arrived(lot, vehicle, stationary, bay_index):
                label = make_op(0, _nearest_bin(STEER_DELTA, -current.bearing_deg))
            executed = _noisy_operation(label, noise)
            trace = []
            current, step_energy = step(vehicle, current, executed, trace=trace)
            ops_label.append(label)
            ops_exec.append(executed)
            states.append(current)
            energy += step_energy
            if deps.transition_collides(lot, vehicle, trace, bay_index):
                last_reason = "collision"
                break
            if deps.arrived(lot, vehicle, current, bay_index):
                ops_label.append(END)
                if diagnostics is not None:
                    diagnostics.update(reason="arrived", route_trials=trial + 1)
                return Episode(ops_exec, ops_label, states, energy)
        else:
            last_reason = "timeout"
    fail(last_reason)
    return None


@dataclass
class _ResultCount:
    attempts: int = 0
    successes: int = 0
    failures: dict[str, int] | None = None
    timeouts: int = 0


ExpertReport = dict[str, dict[str, int | float | dict[str, int]]]


def evaluate_expert(
    n_lots: int,
    *,
    build_lot: Callable[[], Lot],
    build_vehicle: Callable[[], Vehicle],
    deps: ExpertDependencies,
    seed0: int = 0,
    progress=None,
) -> ExpertReport:
    """Measure expert success by vehicle size; intended for the 100-lot M2 run."""
    # Re-seed each lot independently so runs are repeatable and failures remain attributable to a seed.
    if n_lots < 1:
        raise ValueError("n_lots must be at least 1")
    grouped = {name: _ResultCount() for name in ("small", "medium", "large")}
    for offset in range(n_lots):
        seed = seed0 + offset
        np.random.seed(seed)
        lot = build_lot()
        vehicle = build_vehicle()
        size = "small" if vehicle.length < 4.2 else "medium" if vehicle.length < 4.6 else "large"
        counts = grouped[size]
        counts.attempts += 1
        if counts.failures is None:
            counts.failures = {}
        available = [index for index, bay in enumerate(lot.bays) if not bay.occupied]
        if not available:
            counts.failures["no_empty_bay"] = counts.failures.get("no_empty_bay", 0) + 1
            continue
        bay_index = int(np.random.choice(available))
        diagnostics: dict[str, str] = {}
        episode = expert_drive(
            lot, vehicle, bay_index, deps=deps, diagnostics=diagnostics
        )
        if episode is None:
            reason = diagnostics.get("reason", "unknown")
            counts.failures[reason] = counts.failures.get(reason, 0) + 1
            if reason == "timeout":
                counts.timeouts += 1
        else:
            counts.successes += 1
        if progress is not None:
            progress(offset + 1, n_lots)

    return {
        name: {
            "attempts": item.attempts,
            "successes": item.successes,
            "failures": item.failures or {},
            "timeouts": item.timeouts,
            "success_rate": item.successes / item.attempts if item.attempts else 0.0,
        }
        for name, item in grouped.items()
    }


def save_expert_report(
    report: ExpertReport,
    path: str | Path = Path(__file__).parent / "data" / "m2_report.json",
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")

