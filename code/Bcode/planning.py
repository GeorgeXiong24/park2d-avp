"""Parking candidates with two final headings, approaches from both sides, and varied arc radii and straight segments."""

import math

import numpy as np

from .common import State, wrap_angle


def candidate_paths(grid, vehicle, bay, deps, bay_index, initial, limit=8):
    # Combine a reachable grid prefix with collision-checked terminal parking maneuvers.
    from .expert import (_arc_displacement, _densify, _line_is_free,
                         _route_is_clear, _simplify_grid_path)

    offset = vehicle.length / 2 - vehicle.backwheel_loc
    minimum = vehicle.width / 2 + .10
    radius_min = vehicle.wheelbase / math.tan(math.radians(vehicle.max_steer_deg))
    reachable = np.flatnonzero(np.isfinite(grid.costs))
    if not len(reachable):
        return []
    axis = math.pi / 2 if bay.direct == 1 else 0.
    goals = sorted((axis, wrap_angle(axis + math.pi)),
                   key=lambda h: abs(wrap_angle(h - bay.entry_heading)))
    geometry_candidates = []
    # Allow distance for steering recovery; final heading constructs trajectories but is not an arrival condition.
    for goal_heading in goals:
        target = (bay.cx - offset * math.cos(goal_heading),
                  bay.cy - offset * math.sin(goal_heading))
        for approach in (goal_heading - math.pi / 2, goal_heading + math.pi / 2, goal_heading):
            approach = wrap_angle(approach)
            turn = wrap_angle(goal_heading - approach)
            radii = [radius_min * factor for factor in (1.08, 1.25, 1.5, 1.8)] if abs(turn) > 1e-6 else [radius_min]
            for radius in radii:
                for final_straight in (0., .75, 1.5, 2.25, 3.):
                    arc_end = (target[0] - final_straight * math.cos(goal_heading),
                               target[1] - final_straight * math.sin(goal_heading))
                    dx, dy = _arc_displacement(approach, turn, radius)
                    arc_start = (arc_end[0] - dx, arc_end[1] - dy)
                    lead = 2.5
                    pre = (arc_start[0] - lead * math.cos(approach),
                           arc_start[1] - lead * math.sin(approach))
                    distance2 = np.sum((grid.points[reachable] - pre) ** 2, axis=1)
                    nearby = np.flatnonzero(distance2 < .65**2)
                    if not len(nearby):
                        continue
                    anchors = sorted(nearby, key=lambda i: float(grid.costs[reachable[i]]) + math.sqrt(distance2[i]))[:2]
                    suffix = _densify([pre, arc_start])
                    arc_length = abs(turn) * radius
                    if arc_length:
                        steps = max(1, math.ceil(arc_length / .20))
                        for i in range(1, steps + 1):
                            dx, dy = _arc_displacement(approach, turn * i / steps, radius)
                            suffix.append((arc_start[0] + dx, arc_start[1] + dy))
                    suffix.extend(_densify([arc_end, target])[1:])
                    # Check local parking first to avoid repeatedly building global routes for colliding candidates.
                    if not _route_is_clear(suffix, vehicle, deps, grid.lot, bay_index, initial):
                        continue
                    for local in anchors:
                        anchor = int(reachable[local])
                        start = grid.position(anchor)
                        if not _line_is_free(grid, start, pre, minimum):
                            continue
                        cost = float(grid.costs[anchor]) + math.sqrt(distance2[local]) + lead + arc_length + final_straight
                        geometry_candidates.append((cost, anchor, pre, suffix, goal_heading))

    # Rank valid terminal shapes before constructing and checking their complete routes.
    geometry_candidates.sort(key=lambda item: item[0])
    results = []
    signatures = set()
    for _, anchor, pre, suffix, heading in geometry_candidates:
        indices = grid.path_to(anchor)
        if not indices:
            continue
        prefix = _simplify_grid_path(grid, indices, minimum)
        lead_in = [(initial.x, initial.y)]
        if math.dist(prefix[0], lead_in[0]) > 2.:
            lead_in.append((initial.x + 1.5 * math.cos(initial.heading),
                            initial.y + 1.5 * math.sin(initial.heading)))
        prefix = lead_in + prefix
        prefix.extend(_densify([prefix[-1], pre])[1:])
        route = _densify(prefix + suffix[1:])
        # Duplicate neighboring points make atan2(0,0) produce an incorrect body heading.
        route = [point for i, point in enumerate(route) if i == 0 or math.dist(point, route[i - 1]) > 1e-6]
        if len(route) < 2:
            continue
        first_heading = math.atan2(route[min(4, len(route)-1)][1] - initial.y,
                                   route[min(4, len(route)-1)][0] - initial.x)
        if abs(wrap_angle(first_heading - initial.heading)) > .65:
            continue
        if not _route_is_clear(route, vehicle, deps, grid.lot, bay_index, initial):
            continue
        signature = (round(heading, 2), round(pre[0], 1), round(pre[1], 1))
        if signature in signatures:
            continue
        signatures.add(signature)
        # Slow down only in the final meters; curvature determines speed through turns.
        approach_index = max(0, len(route) - 14)
        results.append((route, approach_index))
        if len(results) >= limit:
            break
    return results
