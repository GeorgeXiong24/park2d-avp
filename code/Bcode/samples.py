from __future__ import annotations

import math
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .common import (
    BOS,
    END,
    IMG_H,
    IMG_W,
    LAYOUT_VERSION,
    COLLISION_VERSION,
    MAX_BAYS,
    PAD,
    PHYS_DIM,
    SEQ_LEN,
    STATE_DIM,
    TEST_SEED0,
    TEST_SEED_COUNT,
    Lot,
    State,
    Vehicle,
    bay_tensors,
    physics_vector,
    state_features,
    observation_metadata,
)
from .expert import (
    Episode,
    ExpertDependencies,
    _Grid,
    _make_grid,
    _nearest_free,
    expert_drive,
)
from .vehicle import build_vehicle


@dataclass(frozen=True)
class SampleDependencies:
    build_lot: Callable[[], Lot]
    initial_state: Callable[[Lot, Vehicle], State]
    collides: Callable[[Lot, Vehicle, State, int], bool]
    arrived: Callable[[Lot, Vehicle, State, int], bool]
    render: Callable[[Lot, Vehicle, State, int | None], np.ndarray]
    transition_collides: Callable

    @property
    def expert(self) -> ExpertDependencies:
        return ExpertDependencies(self.initial_state, self.collides, self.arrived, self.transition_collides)


@dataclass
class MotionBatch:
    photo: np.ndarray
    physics: np.ndarray
    tokens_in: np.ndarray
    tokens_out: np.ndarray
    states: np.ndarray
    energy9: np.ndarray
    length: np.ndarray
    seed: np.ndarray
    bay_index: np.ndarray
    expert_energy: np.ndarray
    noisy: np.ndarray

    def save(self, directory: str | Path = Path(__file__).parent / "data", *, filename="motion.npz") -> None:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        np.save(destination / "motion_photo.npy", self.photo, allow_pickle=False)
        np.savez_compressed(
            destination / filename,
            physics=self.physics,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            states=self.states,
            energy9=self.energy9,
            length=self.length,
            seed=self.seed,
            bay_index=self.bay_index,
            expert_energy=self.expert_energy,
            noisy=self.noisy,
            layout_version=np.int64(LAYOUT_VERSION),
            collision_version=np.int64(COLLISION_VERSION),
            observation=np.asarray(json.dumps(observation_metadata(), sort_keys=True)),
        )


@dataclass
class SelectBatch:
    photo: np.ndarray
    physics: np.ndarray
    bay_feat: np.ndarray
    bay_patch: np.ndarray
    mask: np.ndarray
    cost: np.ndarray
    label: np.ndarray
    seed: np.ndarray

    def save(self, directory: str | Path = Path(__file__).parent / "data") -> None:
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination / "select.npz",
            photo=self.photo,
            physics=self.physics,
            bay_feat=self.bay_feat,
            bay_patch=self.bay_patch,
            mask=self.mask,
            cost=self.cost,
            label=self.label,
            seed=self.seed,
        )


def _validate_photo(photo: np.ndarray, target: str) -> np.ndarray:
    photo = np.asarray(photo)
    if photo.shape != (3, IMG_H, IMG_W) or photo.dtype != np.uint8:
        raise ValueError(
            f"{target} render must return uint8 RGB with shape (3, {IMG_H}, {IMG_W}); "
            f"got {photo.dtype} {photo.shape}"
        )
    return photo


def _episode_rows(
    rows: list[tuple[Lot, Vehicle, int, Episode, int, bool]],
    deps: SampleDependencies,
) -> MotionBatch:
    # Convert successful episodes into padded model inputs, targets, state features, and energy estimates.
    count = len(rows)
    photo = np.empty((count, 3, IMG_H, IMG_W), dtype=np.uint8)
    physics = np.empty((count, PHYS_DIM), dtype=np.float32)
    tokens_in = np.full((count, SEQ_LEN), PAD, dtype=np.int64)
    tokens_out = np.full((count, SEQ_LEN), -100, dtype=np.int64)
    states = np.zeros((count, SEQ_LEN, STATE_DIM), dtype=np.float32)
    energy9 = np.zeros((count, SEQ_LEN, 9), dtype=np.float32)
    lengths = np.empty(count, dtype=np.int64)
    seeds = np.empty(count, dtype=np.int64)
    bay_indices = np.empty(count, dtype=np.int64)
    energies = np.empty(count, dtype=np.float32)
    noisy = np.empty(count, dtype=np.bool_)

    from .kinematics import bin_energies
    from .common import P_REF_PER_KG, DT_OP

    for row, (lot, vehicle, bay_index, episode, seed, is_noisy) in enumerate(rows):
        operation_count = len(episode.ops_exec)
        target_length = operation_count + 1
        if not 1 <= target_length <= SEQ_LEN:
            raise ValueError(f"Episode length {target_length} is outside [1, {SEQ_LEN}]")
        photo[row] = _validate_photo(deps.render(lot, vehicle, episode.states[0], bay_index), "motion")
        physics[row] = physics_vector(vehicle)
        tokens_in[row, 0] = BOS
        tokens_in[row, 1 : operation_count + 1] = episode.ops_exec
        tokens_out[row, :target_length] = episode.ops_label
        lengths[row] = target_length
        seeds[row] = seed
        bay_indices[row] = bay_index
        energies[row] = episode.energy
        noisy[row] = is_noisy
        for time_index, state in enumerate(episode.states):
            states[row, time_index] = state_features(vehicle, state)
            if time_index < operation_count:
                energy9[row, time_index] = bin_energies(vehicle, state) / (
                    P_REF_PER_KG * vehicle.mass * DT_OP
                )
    return MotionBatch(
        photo, physics, tokens_in, tokens_out, states, energy9, lengths,
        seeds, bay_indices, energies, noisy
    )


def _motion_seed_worker(
    arguments: tuple[int, bool, SampleDependencies],
) -> tuple[Lot, Vehicle, int, Episode, int, bool] | None:
    # Generate one deterministic lot and try a few empty bays until an expert episode succeeds.
    seed, noisy, deps = arguments
    np.random.seed(seed)
    lot = deps.build_lot()
    vehicle = build_vehicle()
    empty_bays = [index for index, bay in enumerate(lot.bays) if not bay.occupied]
    if not empty_bays:
        return None
    np.random.shuffle(empty_bays)
    initial = deps.initial_state(lot, vehicle)
    try:
        grid = _make_grid(lot, vehicle, initial)
    except ValueError:
        return None
    for bay_index in empty_bays[:3]:
        episode = expert_drive(
            lot,
            vehicle,
            bay_index,
            noise=0.15 if noisy else 0.0,
            deps=deps.expert,
            _planning=(initial, grid),
        )
        if episode is not None:
            return lot, vehicle, bay_index, episode, seed, noisy
    return None


def _worker_results(function, tasks, workers):
    """Submit a bounded task window in seed order; early termination wastes at most one window."""
    if workers == 1:
        yield from map(function, tasks)
        return
    import os
    count = workers if workers is not None else min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=count) as pool:
        source = iter(tasks)
        while chunk := list(islice(source, count * 2)):
            yield from pool.map(function, chunk)


def _is_training_seed(seed):
    return not TEST_SEED0 <= seed < TEST_SEED0 + TEST_SEED_COUNT


def _motion_seed(seed0, attempt, noisy):
    # Split each block of 20 seeds so both noise classes can enter validation when seed % 10 == 0.
    return seed0 + (attempt // 10) * 20 + attempt % 10 + (10 if noisy else 0)


def _indexed_motion_seed_worker(arguments):
    attempt, seed0, noisy, deps = arguments
    seed = _motion_seed(seed0, attempt, noisy)
    return attempt, _motion_seed_worker((seed, noisy, deps))


def build_motion_samples(
    n_episodes: int,
    seed0: int = 0,
    *,
    deps: SampleDependencies,
    output_dir: str | Path | None = Path(__file__).parent / "data",
    max_seed_attempts: int | None = None,
    workers: int | None = None,
) -> MotionBatch:
    # Balance clean and perturbed demonstrations, then serialize the assembled motion batch if requested.
    if n_episodes < 1:
        raise ValueError("n_episodes must be at least 1")
    if workers is not None and workers < 1:
        raise ValueError("workers must be at least 1 or None")
    if max_seed_attempts is None:
        max_seed_attempts = max(100, n_episodes * 20)
    if max_seed_attempts < 1:
        raise ValueError("max_seed_attempts must be positive")

    def collect(noisy: bool, required: int) -> list[tuple[Lot, Vehicle, int, Episode, int, bool]]:
        if required == 0:
            return []
        tasks = (
            (_motion_seed(seed0, attempt, noisy), noisy, deps)
            for attempt in range(max_seed_attempts)
            if _is_training_seed(_motion_seed(seed0, attempt, noisy))
        )
        results: list[tuple[Lot, Vehicle, int, Episode, int, bool]] = []
        generated = _worker_results(_motion_seed_worker, tasks, workers)
        try:
            for item in generated:
                if item is not None:
                    results.append(item)
                    if len(results) == required:
                        break
        finally:
            generated.close()
        if len(results) != required:
            mode = "noisy" if noisy else "clean"
            raise RuntimeError(
                f"Generated {len(results)} of {required} {mode} motion episodes "
                f"after {max_seed_attempts} seeds"
            )
        return results

    clean_rows = collect(False, (n_episodes + 1) // 2)
    noisy_rows = collect(True, n_episodes // 2)
    rows = [
        clean_rows[index // 2] if index % 2 == 0 else noisy_rows[index // 2]
        for index in range(n_episodes)
    ]
    batch = _episode_rows(rows, deps)
    if output_dir is not None:
        batch.save(output_dir)
    return batch


def _bay_features(lot: Lot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return bay_tensors(lot)


def _bay_route_costs(
    lot: Lot,
    vehicle: Vehicle,
    deps: SampleDependencies,
    grid: _Grid | None = None,
) -> np.ndarray:
    # Use grid reachability as a cheap filter before running expert parking plans for individual bays.
    if grid is None:
        initial = deps.initial_state(lot, vehicle)
        grid = _make_grid(lot, vehicle, initial)
    minimum_clearance = vehicle.width / 2.0 + 0.10
    costs = np.full(MAX_BAYS, np.inf, dtype=np.float32)
    center_offset = vehicle.length / 2.0 - vehicle.backwheel_loc
    for index, bay in enumerate(lot.bays[:MAX_BAYS]):
        if bay.occupied:
            continue
        target_x = bay.cx - (center_offset + 2.0) * math.cos(bay.entry_heading)
        target_y = bay.cy - (center_offset + 2.0) * math.sin(bay.entry_heading)
        grid_index = _nearest_free(
            grid.points,
            grid.clearance,
            target_x,
            target_y,
            minimum_clearance,
        )
        if grid_index >= 0 and math.isfinite(grid.costs[grid_index]):
            costs[index] = grid.costs[grid_index]
    return costs


def _select_seed_worker(
    arguments: tuple[int, SampleDependencies],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    # Score reachable target bays by expert energy and retain the rendered lot plus its feature tensors.
    seed, deps = arguments
    np.random.seed(seed)
    lot = deps.build_lot()
    vehicle = build_vehicle()
    if len(lot.bays) > MAX_BAYS:
        raise ValueError(f"Lot has {len(lot.bays)} bays; maximum is {MAX_BAYS}")
    initial = deps.initial_state(lot, vehicle)
    try:
        grid = _make_grid(lot, vehicle, initial)
    except ValueError:
        return None
    route_costs = _bay_route_costs(lot, vehicle, deps, grid)
    route_order = [
        int(index)
        for index in np.argsort(route_costs)
        if math.isfinite(float(route_costs[index]))
    ]
    costs = np.full(MAX_BAYS, np.inf, dtype=np.float32)
    for offset in range(0, min(18, len(route_order)), 6):
        for bay_index in route_order[offset : offset + 6]:
            episode = expert_drive(
                lot,
                vehicle,
                bay_index,
                noise=0.0,
                deps=deps.expert,
                _planning=(initial, grid),
            )
            if episode is not None:
                costs[bay_index] = episode.energy
        if any(np.isfinite(costs[index]) for index in route_order[offset : offset + 6]):
            break
    if not np.isfinite(costs).any():
        return None
    features, patches, mask = _bay_features(lot)
    photo = _validate_photo(deps.render(lot, vehicle, initial, None), "select")
    return photo, physics_vector(vehicle), features, patches, mask, costs, seed


def build_select_samples(
    n_lots: int,
    seed0: int = 1_000_000,
    *,
    deps: SampleDependencies,
    output_dir: str | Path | None = Path(__file__).parent / "data",
    max_seed_attempts: int | None = None,
    workers: int | None = None,
) -> SelectBatch:
    # Collect valid lots in seed order and label each with the minimum finite expert energy cost.
    if n_lots < 1:
        raise ValueError("n_lots must be at least 1")
    if workers is not None and workers < 1:
        raise ValueError("workers must be at least 1 or None")
    if max_seed_attempts is None:
        max_seed_attempts = max(100, n_lots * 20)
    if max_seed_attempts < 1:
        raise ValueError("max_seed_attempts must be positive")
    tasks = ((seed0 + attempt, deps) for attempt in range(max_seed_attempts) if _is_training_seed(seed0 + attempt))
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    generated = _worker_results(_select_seed_worker, tasks, workers)
    try:
        for item in generated:
            if item is not None:
                rows.append(item)
                if len(rows) == n_lots:
                    break
    finally:
        generated.close()

    if len(rows) != n_lots:
        raise RuntimeError(
            f"Generated {len(rows)} of {n_lots} requested selection samples "
            f"after {max_seed_attempts} seeds"
        )

    photo, physics, bay_feat, bay_patch, mask, cost = (
        np.stack([row[index] for row in rows])
        for index in range(6)
    )
    labels = np.asarray(
        [int(np.argmin(row[5])) for row in rows], dtype=np.int64
    )
    batch = SelectBatch(
        photo,
        physics,
        bay_feat,
        bay_patch,
        mask,
        cost,
        labels,
        np.asarray([row[6] for row in rows], dtype=np.int64),
    )
    if output_dir is not None:
        batch.save(output_dir)
    return batch
