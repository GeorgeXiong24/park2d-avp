"""Bounded bay fallback shared by deployment, demo, and evaluation."""

from dataclasses import dataclass
import numpy as np

from avp.common import MAX_BAYS, Rollout
from avp.env import initial_state
from avp.drive_net import generate, predict_reachabilities
from avp.select_net import bay_predictions, NoReachableBayError
from avp.tasks import check_cancel


def ranked_bays(lot, vehicle, driver, selector, threshold, cancel=None):
    if not 0 <= threshold <= 1:
        raise ValueError('Reachability threshold must be 0–1')
    probabilities = predict_reachabilities(lot, vehicle, driver, cancel=cancel)
    scores, mask = bay_predictions(lot, vehicle, selector)
    valid = np.flatnonzero((mask > 0) & np.isfinite(probabilities) & (probabilities >= threshold))
    if not len(valid):
        raise NoReachableBayError('Driving model found no free bay above the reachability threshold')
    return valid[np.argsort(-scores[valid], kind='stable')].tolist(), probabilities


@dataclass
class ParkingResult:
    bay: int | None
    rollout: Rollout
    attempted_bays: list
    probability: float | None
    reason: str = ''


def plan_ranked(lot, vehicle, driver, selector, n, max_ops, threshold, bay_attempts=3,
                progress=None, cancel=None, on_target=None):
    if not 1 <= bay_attempts <= MAX_BAYS:
        raise ValueError(f'Bay attempts must be between 1 and {MAX_BAYS}')
    empty = Rollout([], [initial_state(lot, vehicle)], 0., False, False)
    try:
        ranked, probabilities = ranked_bays(lot, vehicle, driver, selector, threshold, cancel)
    except NoReachableBayError as exc:
        return ParkingResult(None, empty, [], None, str(exc))
    attempted = []
    for index in ranked[:bay_attempts]:
        check_cancel(cancel)
        attempted.append(index)
        if on_target is not None:
            on_target(index, len(attempted), min(len(ranked), bay_attempts))
        candidates = generate(lot, vehicle, index, n=n, max_ops=max_ops, net=driver,
                              cancel=cancel, progress=progress)
        successful = [item for item in candidates if item.arrived and not item.collided]
        if successful:
            return ParkingResult(index, min(successful, key=lambda item: item.energy), attempted,
                                 float(probabilities[index]))
    return ParkingResult(attempted[-1], empty, attempted, float(probabilities[attempted[-1]]),
                         f'No successful trajectory in {len(attempted)} ranked bays; vehicle remains stationary')
