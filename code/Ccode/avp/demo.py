"""Sequential arrivals: plan while stationary, validate fully, and commit occupancy after playback confirmation."""

from dataclasses import asdict, dataclass, field
import math
import time
import numpy as np

from avp.common import (Rollout, IMG_H, IMG_W, MARGIN, SCALE, VIEW_X_MIN,
                        RENDER_RGB, MAX_BAYS, MAX_OPS, State)
from avp.env import build_lot, build_vehicle, initial_state, render, arrived, collides
from avp.select_net import select_bay
from avp.scenes import expert_episode, expert_policy_id
from avp.run import _models, make_report
from avp.tasks import check_cancel, publish
from avp.deployment import validate_deployment, validate_expert_selection
from avp.parking import plan_ranked
from avp.environment_version import environment_id


@dataclass
class Plan:
    ordinal: int
    revision: int
    vehicle: object
    bay: int | None
    rollout: Rollout
    success: bool
    reason: str = ''
    attempted_bays: list = field(default_factory=list)
    planning_s: float = 0.


def paint_vehicle(photo, vehicle, state):
    rows, cols = np.indices((IMG_H, IMG_W))
    x = (cols + .5 - MARGIN) / SCALE + VIEW_X_MIN
    y = (IMG_H - MARGIN - rows - .5) / SCALE
    dx, dy = x - state.x, y - state.y
    along = dx * math.cos(state.heading) + dy * math.sin(state.heading)
    across = -dx * math.sin(state.heading) + dy * math.cos(state.heading)
    body = ((along >= -vehicle.backwheel_loc) & (along <= vehicle.length-vehicle.backwheel_loc)
            & (np.abs(across) <= vehicle.width/2))
    front = body & (along > vehicle.length/2-vehicle.backwheel_loc)
    photo[:, body] = np.asarray(RENDER_RGB['body_rear'])[:, None]
    photo[:, front] = np.asarray(RENDER_RGB['body_front'])[:, None]


class DemoSession:
    def __init__(self, seed=0, count=5, mode='expert', driver=None, selector=None, lot=None):
        if mode not in ('driver', 'expert') or not 1 <= count <= 50:
            raise ValueError('Invalid demo mode; vehicle count must be 1–50')
        rng = np.random.get_state()
        try:
            np.random.seed(seed)
            self.lot = lot if lot is not None else build_lot()
            self.vehicles = [build_vehicle() for _ in range(count)]
        finally:
            np.random.set_state(rng)
        self.mode, self.driver, self.selector = mode, driver, selector
        self.seed = seed
        if mode == 'driver':
            self.driver, self.selector = _models(driver, selector)
        elif selector is not None and (not selector.trained or selector.teacher != 'expert'
                                      or selector.policy_id != expert_policy_id()):
            raise ValueError('Expert mode accepts only energy-selection weights matching the current expert')
        self.index = self.revision = 0
        self.parked = []
        self.energy_records = []
        self._pending = None

    def background(self, vehicle, target=None):
        # The GUI draws the active vehicle; the background contains bays, obstacles, and parked vehicles only.
        photo = render(self.lot, vehicle, State(-100., -100., 0., 0., 0.), target).copy()
        for parked_vehicle, state, _ in self.parked:
            paint_vehicle(photo, parked_vehicle, state)
        return photo

    def plan_next(self, n=16, max_ops=MAX_OPS, threshold=.5, progress=None, cancel=None, *, bay_attempts=3):
        if self._pending is not None:
            raise RuntimeError('Playback of the previous vehicle has not been confirmed')
        if self.index >= len(self.vehicles):
            return None
        check_cancel(cancel)
        started = time.perf_counter()
        if self.mode == 'driver':
            validate_deployment(self.driver, self.selector, n, max_ops)
        elif self.selector is not None:
            validate_expert_selection(self.selector)
        vehicle = self.vehicles[self.index]
        state = initial_state(self.lot, vehicle)
        free = [i for i, bay in enumerate(self.lot.bays) if not bay.occupied]
        publish(progress, kind='demo_vehicle', ordinal=self.index+1, total=len(self.vehicles),
                vehicle=asdict(vehicle), state=asdict(state), preview=self.background(vehicle))
        bay, reason, rollout = None, '', Rollout([], [state], 0., False, False)
        attempted = []
        if not free:
            reason = 'No free parking bays'
        elif self.mode == 'expert':
            episodes = {}
            planning = None
            from avp.env import BACKEND
            if BACKEND == 'real':
                from Bcode.expert import _make_grid
                try:
                    planning = (state, _make_grid(self.lot, vehicle, state))
                except ValueError:
                    planning = False
            for index in free:
                check_cancel(cancel)
                attempted.append(index)
                publish(progress, kind='status', text=f'Vehicle {self.index+1} stationary: expert planning bay {index+1}/{len(self.lot.bays)}')
                episode = expert_episode(self.lot, vehicle, index, planning) if planning is not False else None
                if episode is not None:
                    episodes[index] = episode
            if episodes:
                if self.selector is None:
                    bay = min(episodes, key=lambda i: episodes[i].energy)
                else:
                    reachable = np.zeros(MAX_BAYS, dtype=bool)
                    reachable[list(episodes)] = True
                    bay = select_bay(self.lot, vehicle, self.selector, reachable_mask=reachable)
                episode = episodes[bay]
                rollout = Rollout(episode.ops_label, episode.states, episode.energy, True, False)
            else:
                reason = 'Expert found no successful trajectory; vehicle remains stationary'
        else:
            publish(progress, kind='status', text='Vehicle stationary: driving model checks reachable bays')
            def target(index, attempt, total):
                publish(progress, kind='demo_target', bay=index, preview=self.background(vehicle, index),
                        text=f'Bay {index+1} marked; ranked bay {attempt}/{total}; vehicle stationary during planning')
            result = plan_ranked(self.lot, vehicle, self.driver, self.selector, n, max_ops, threshold,
                                 bay_attempts, progress, cancel, target)
            bay, rollout, reason, attempted = result.bay, result.rollout, result.reason, result.attempted_bays
        success = bool(rollout.arrived and not rollout.collided)
        if self.mode == 'expert' and bay is not None:
            publish(progress, kind='demo_target', bay=bay, preview=self.background(vehicle, bay),
                    text=f'Expert baseline selected bay {bay+1}; trajectory fully validated')
        plan = Plan(self.index+1, self.revision, vehicle, bay, rollout, success, reason,
                    attempted, time.perf_counter()-started)
        self._pending = plan
        return plan

    def commit(self, plan):
        if plan is not self._pending or plan.revision != self.revision or plan.ordinal != self.index+1:
            raise RuntimeError('Demo scene changed or the trajectory was committed twice')
        if plan.success:
            if not math.isfinite(plan.rollout.energy):
                raise ValueError('Parking energy must be finite before committing the vehicle')
            if (plan.bay is None or self.lot.bays[plan.bay].occupied
                    or not arrived(self.lot, plan.vehicle, plan.rollout.states[-1], plan.bay)
                    or collides(self.lot, plan.vehicle, plan.rollout.states[-1], plan.bay)):
                raise RuntimeError('Trajectory does not meet full-body parking conditions at commit time')
            self.parked.append((plan.vehicle, plan.rollout.states[-1], plan.bay))
            self.lot.bays[plan.bay].occupied = True
            self.revision += 1
        energy = float(plan.rollout.energy) if plan.success else 0.
        record = {'ordinal': plan.ordinal, 'bay_index': plan.bay, 'success': plan.success,
                  'energy_J': energy, 'energy_kJ': energy / 1000., 'energy_Wh': energy / 3600.,
                  'reason': plan.reason, 'attempted_bays': list(plan.attempted_bays), 'planning_s': plan.planning_s}
        self.energy_records.append(record)
        self.index += 1
        self._pending = None
        return dict(record)

    def energy_summary(self):
        """Account only for selected trajectories whose playback was confirmed."""
        energy = math.fsum(record['energy_J'] for record in self.energy_records)
        return {'cars': len(self.vehicles), 'processed': self.index, 'successes': len(self.parked),
                'seed': self.seed, 'mode': self.mode, 'environment_id': environment_id(),
                'objective': 'sequential_per_vehicle_energy_ranking',
                'success_rate': len(self.parked) / self.index if self.index else None,
                'mean_energy_kJ': energy / 1000. / len(self.parked) if self.parked else None,
                'total_energy_kJ': energy / 1000., 'total_energy_Wh': energy / 3600.,
                'vehicle_energies': [{**record, 'attempted_bays': list(record['attempted_bays'])} for record in self.energy_records]}


def plan_event(plan):
    return {'kind': 'demo_plan', 'ordinal': plan.ordinal, 'success': plan.success,
            'bay': plan.bay, 'reason': plan.reason, 'states': [asdict(state) for state in plan.rollout.states],
            'ops': list(plan.rollout.ops), 'report': make_report(plan.vehicle, plan.rollout)}
