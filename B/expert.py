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
    encode_op,
    wrap_angle,
)
from .kinematics import step


@dataclass(frozen=True)
class ExpertDependencies:
    initial_state: Callable[[Lot, Vehicle], State]
    collides: Callable[[Lot, Vehicle, State, int], bool]
    arrived: Callable[[Lot, Vehicle, State, int], bool]


@dataclass
class Episode:
    ops_exec: list[int]
    ops_label: list[int]
    states: list[State]
    energy: float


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
    nx = int(math.floor(lot.lot_length / cell))
    ny = int(math.floor(lot.lot_width / cell))
    points = np.empty((ny * nx, 2), dtype=np.float64)
    clearance = np.empty(ny * nx, dtype=np.float64)
    blocked_bays = [bay for bay in lot.bays if bay.occupied]
    minimum_clearance = vehicle.width / 2.0 + 0.3
    for row in range(ny):
        for col in range(nx):
            index = row * nx + col
            x, y = (col + 0.5) * cell, (row + 0.5) * cell
            points[index] = (x, y)
            clearance[index] = _clearance(lot, x, y, blocked_bays)

    costs = np.full(ny * nx, np.inf, dtype=np.float64)
    parents = np.full(ny * nx, -1, dtype=np.int64)
    start_index = _nearest_free(points, clearance, start.x, start.y, minimum_clearance)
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
            clearance_factor = 1.0 + 2.0 * max(
                0.0, 1.5 - clearance[neighbor]
            ) / 1.5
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


def _insert_path(
    grid: _Grid,
    vehicle: Vehicle,
    bay: Bay,
    deps: ExpertDependencies,
    bay_index: int,
    initial: State,
) -> tuple[list[tuple[float, float]], int] | None:
    center_offset = vehicle.length / 2.0 - vehicle.backwheel_loc
    target = (
        bay.cx - center_offset * math.cos(bay.entry_heading),
        bay.cy - center_offset * math.sin(bay.entry_heading),
    )
    minimum_clearance = vehicle.width / 2.0 + 0.3
    grid_indices = np.flatnonzero(np.isfinite(grid.costs))
    minimum_radius = 1.1 * vehicle.wheelbase / math.tan(math.radians(vehicle.max_steer_deg))
    turn = wrap_angle(bay.entry_heading - initial.heading)
    turns = [turn]
    if abs(turn) > 1e-5:
        turns.append(turn - math.copysign(2.0 * math.pi, turn))
    candidates: list[tuple[float, list[tuple[float, float]], int]] = []

    for turn_amount in turns:
        for radius in np.arange(minimum_radius, minimum_radius * 2.51, 0.5):
            arc_length = abs(turn_amount) * radius
            arc_end_heading = bay.entry_heading
            arc_end = (
                target[0] - max(0.0, min(4.0, 4.0 - arc_length * 0.1)) * math.cos(arc_end_heading),
                target[1] - max(0.0, min(4.0, 4.0 - arc_length * 0.1)) * math.sin(arc_end_heading),
            )
            arc_start_heading = wrap_angle(arc_end_heading - turn_amount)
            dx, dy = _arc_displacement(arc_start_heading, turn_amount, float(radius))
            arc_start = (arc_end[0] - dx, arc_end[1] - dy)
            distances = np.sum((grid.points[grid_indices] - arc_start) ** 2, axis=1)
            nearest = np.argsort(distances)[:32]
            for local_index in nearest:
                start_index = int(grid_indices[local_index])
                if distances[local_index] > 1.0:
                    continue
                start_point = grid.position(start_index)
                if not _line_is_free(grid, start_point, arc_start, minimum_clearance):
                    continue
                dijkstra_path = grid.path_to(start_index)
                if not dijkstra_path:
                    continue
                route = _simplify_grid_path(grid, dijkstra_path, minimum_clearance)
                if len(route) > 1:
                    approach_heading = math.atan2(
                        route[-1][1] - route[-2][1], route[-1][0] - route[-2][0]
                    )
                    if abs(wrap_angle(arc_start_heading - approach_heading)) > 0.9:
                        continue

                route.extend(_densify([route[-1], arc_start])[1:])
                if abs(turn_amount) > 1e-5:
                    arc_steps = max(1, math.ceil(arc_length / 0.25))
                    signed_curvature = math.copysign(1.0 / radius, turn_amount)
                    steer = -math.degrees(
                        math.atan(vehicle.wheelbase * signed_curvature)
                    )
                    arc_points = []
                    for step_index in range(1, arc_steps + 1):
                        fraction = step_index / arc_steps
                        arc_heading = arc_start_heading + turn_amount * fraction
                        part_x, part_y = _arc_displacement(
                            arc_start_heading, turn_amount * fraction, float(radius)
                        )
                        pose = State(
                            arc_start[0] + part_x,
                            arc_start[1] + part_y,
                            arc_heading,
                            0.0,
                            steer,
                        )
                        if deps.collides(grid.lot, vehicle, pose, bay_index):
                            arc_points = []
                            break
                        arc_points.append((pose.x, pose.y))
                    if not arc_points:
                        continue
                    route.extend(arc_points)
                if not _line_is_free(grid, route[-1], target, minimum_clearance):
                    continue
                approach_start = route[-1]
                final_line = _densify([route[-1], target])[1:]
                route.extend(final_line)
                route = _densify(route)
                if not _route_is_clear(route, vehicle, deps, grid.lot, bay_index, initial):
                    continue
                approach_index = min(
                    range(len(route)),
                    key=lambda index: math.dist(route[index], approach_start),
                )
                candidates.append(
                    (float(grid.costs[start_index]), route, approach_index)
                )

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, selected, approach_index = candidates[0]
    return selected, max(0, approach_index)


def _route_is_clear(
    points: list[tuple[float, float]],
    vehicle: Vehicle,
    deps: ExpertDependencies,
    lot: Lot,
    bay_index: int,
    initial: State,
) -> bool:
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
    nearest = min(
        range(cursor, len(route)),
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
    acceleration = float(np.clip(2.0 * (target_speed - state.v), -2.5, 1.0))
    desired_power = (
        vehicle.mass * acceleration + vehicle.c_rr * vehicle.mass * G
    ) * max(state.v, 0.5)
    power_values = tuple(
        min(P_REF_PER_KG * vehicle.mass * level, vehicle.p_max)
        for level in POWER_LEVEL
    )
    power_bin = _nearest_bin(power_values, desired_power)
    return encode_op(power_bin, steer_bin), nearest


def _noisy_operation(op: int, probability: float) -> int:
    if probability <= 0 or np.random.random() >= probability:
        return op
    power_bin, steer_bin = op // 9, op % 9
    if np.random.random() < 0.5:
        steer_bin = int(np.clip(steer_bin + np.random.choice((-1, 1)), 0, 8))
    else:
        power_bin = int(np.clip(power_bin + np.random.choice((-1, 1)), 0, 8))
    return encode_op(power_bin, steer_bin)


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
    if _planning is None:
        try:
            grid = _make_grid(lot, vehicle, initial)
        except ValueError:
            fail("unreachable_start")
            return None
    else:
        grid = _planning[1]
    planned = _insert_path(
        grid, vehicle, lot.bays[bay_index], deps, bay_index, initial
    )
    if planned is None:
        fail("unreachable_or_blocked")
        return None
    route, approach_index = planned

    states = [initial]
    ops_exec: list[int] = []
    ops_label: list[int] = []
    energy = 0.0
    current = initial
    cursor = 0
    for _ in range(MAX_OPS):
        label, cursor = _tracking_operation(
            vehicle, current, route, cursor, approach_index
        )
        executed = _noisy_operation(label, noise)
        current, step_energy = step(vehicle, current, executed)
        ops_label.append(label)
        ops_exec.append(executed)
        states.append(current)
        energy += step_energy
        if deps.collides(lot, vehicle, current, bay_index):
            fail("collision")
            return None
        if deps.arrived(lot, vehicle, current, bay_index):
            ops_label.append(END)
            if diagnostics is not None:
                diagnostics["reason"] = "arrived"
            return Episode(ops_exec, ops_label, states, energy)
    fail("timeout")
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
) -> ExpertReport:
    """Measure expert success by vehicle size; intended for the 100-lot M2 run."""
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
