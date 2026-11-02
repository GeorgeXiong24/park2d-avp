"""Orchestration, simulation evaluation, and terminal entry point."""

from __future__ import annotations

import numpy as np
import torch

from avp.common import DT_OP, END, MAX_OPS, Rollout, test_seeds
from avp.checkpoints import MODEL_DIR
from avp.drive_net import generate, load_drive, path_length
from avp.env import animate, build_lot, build_vehicle, initial_state
from avp.select_net import NoReachableBayError, load_select
from avp.simulation import policy_id
from avp.deployment import validate_deployment
from avp.parking import plan_ranked, ranked_bays


def make_report(vehicle, rollout):
    executed = [op for op in rollout.ops if op != END]
    time_s = len(executed) * DT_OP
    return {'arrived': bool(rollout.arrived), 'collided': bool(rollout.collided),
            'time_s': time_s, 'energy_kJ': rollout.energy / 1000,
            'aux_kJ': vehicle.p_aux * time_s / 1000,
            'distance_m': path_length(rollout.states), 'n_ops': len(executed)}


def _models(driver, selector):
    driver = driver if driver is not None else load_drive(str(MODEL_DIR / 'drive.pt'))
    selector = selector if selector is not None else load_select(str(MODEL_DIR / 'select.pt'))
    if not driver.motion_trained or not selector.trained:
        raise ValueError('Running requires trained driving and selection models')
    if not driver.reachability_trained:
        raise ValueError('Running requires driving reachability training')
    if selector.teacher != 'driver':
        raise ValueError('Expert energy-selection weights must be transferred to the current driving policy before a neural demo')
    if selector.policy_id and selector.policy_id != policy_id(driver):
        raise ValueError('Selection and driving weights belong to different policies; load matching checkpoints')
    return driver, selector


def _choose_rollout(candidates):
    successful = [item for item in candidates if item.arrived and not item.collided]
    return min(successful, key=lambda item: item.energy) if successful else candidates[0]


def run_once(seed=None, n=16, gif=None, max_ops=MAX_OPS, drive_net=None,
             select_net=None, reach_threshold=0.5, bay_attempts=3):
    driver, selector = _models(drive_net, select_net)
    validate_deployment(driver, selector, n, max_ops)
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    lot, vehicle = build_lot(), build_vehicle()
    result = plan_ranked(lot, vehicle, driver, selector, n, max_ops, reach_threshold, bay_attempts)
    report = make_report(vehicle, result.rollout)
    report.update(bay_index=result.bay, seed=seed, declined=not result.rollout.arrived,
                  reason=result.reason, reach_probability=result.probability,
                  attempted_bays=result.attempted_bays, planning_failed=bool(result.attempted_bays) and not result.rollout.arrived)
    if gif and result.rollout.arrived:
        animate(lot, vehicle, result.rollout.states, result.bay, gif)
    return report


def _size_name(length):
    return 'small' if length < 4.2 else ('medium' if length < 4.6 else 'large')


def evaluate(seeds=None, n=16, max_ops=MAX_OPS, drive_net=None, select_net=None,
             reach_threshold=0.5, bay_attempts=3):
    """Use actual frozen-policy simulations as the selection baseline, matching second-stage training."""
    driver, selector = _models(drive_net, select_net)
    validate_deployment(driver, selector, n, max_ops)
    from avp.common import MAX_BAYS
    if not 1 <= bay_attempts <= MAX_BAYS:
        raise ValueError(f'Bay attempts must be between 1 and {MAX_BAYS}')
    rows = []
    for seed in (test_seeds() if seeds is None else seeds):
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        lot, vehicle = build_lot(), build_vehicle()
        try:
            ranked, _ = ranked_bays(lot, vehicle, driver, selector, reach_threshold)
        except NoReachableBayError:
            ranked = []
        priority = ranked[:bay_attempts]
        free = [index for index, bay in enumerate(lot.bays) if not bay.occupied]
        costs, greedy = {}, {}
        for index in priority + [index for index in free if index not in priority]:
            candidates = generate(lot, vehicle, index, n=n, max_ops=max_ops, net=driver)
            greedy[index] = candidates[0]
            costs[index] = _choose_rollout(candidates)
        empty = Rollout([], [initial_state(lot, vehicle)], 0., False, False)
        successful_priority = [index for index in priority if costs[index].arrived and not costs[index].collided]
        chosen = successful_priority[0] if successful_priority else (priority[-1] if priority else None)
        selected = greedy.get(chosen, empty)
        best_of_n = costs.get(chosen, empty)
        # Run the expert independently of neural rejection, reusing its per-lot planning grid.
        from avp.scenes import expert_episode
        from Bcode.expert import _make_grid
        try:
            planning = (initial_state(lot, vehicle), _make_grid(lot, vehicle, initial_state(lot, vehicle)))
        except ValueError:
            planning = False
        episodes = {}
        for index in free:
            episode = expert_episode(lot, vehicle, index, planning) if planning is not False else None
            if episode is not None:
                episodes[index] = episode
        expert = min(episodes.values(), key=lambda item: item.energy) if episodes else None
        successes = {i: item.energy for i, item in costs.items() if item.arrived and not item.collided}
        rows.append({'seed': int(seed), 'size': _size_name(vehicle.length),
                     'powertrain': vehicle.powertrain, 'chosen': chosen,
                     'selected': selected, 'best_of_n': best_of_n, 'expert': expert,
                     'expert_on_selected': episodes.get(chosen), 'expert_attempted': bool(free),
                     'reach_rejected': not priority, 'first_choice': priority[0] if priority else None,
                     'fallback_success': bool(successful_priority and successful_priority[0] != priority[0]),
                     'optimal': min(successes.values()) if successes else None,
                     'best_bay': min(successes, key=successes.get) if successes else None})
    if not rows:
        raise ValueError('Evaluation seeds must not be empty')
    summary = _summarize(rows)
    summary['search_width'] = n
    summary['bay_attempts'] = bay_attempts
    summary['expert_baseline'] = 'independent_best_successful_expert_bay'
    summary['selection_baseline'] = 'frozen_driver_best_of_n'
    _print_summary(summary, len(rows))
    return summary


def _ratio(energy, expert):
    return energy / expert.energy if expert is not None and expert.energy > 0 else None


def _summarize(rows):
    if not rows:
        raise ValueError('No evaluation samples')
    def rate(flag):
        return sum(bool(flag(row)) for row in rows) / len(rows)
    ratios_g, ratios_n, regrets = [], [], []
    agree, cannot, comparable = 0, 0, 0
    by_size = {name: {'n': 0, 'expert': 0} for name in ('small', 'medium', 'large')}
    by_train = {}
    for row in rows:
        by_size[row['size']]['n'] += 1
        expert_ok = row['expert'] is not None
        matched_expert = row.get('expert_on_selected', row['expert'])
        by_size[row['size']]['expert'] += int(expert_ok)
        greedy_ok = row['selected'].arrived and not row['selected'].collided
        multi_ok = row['best_of_n'].arrived and not row['best_of_n'].collided
        if greedy_ok and matched_expert is not None:
            ratios_g.append(_ratio(row['selected'].energy, matched_expert))
        if multi_ok and matched_expert is not None:
            ratios_n.append(_ratio(row['best_of_n'].energy, matched_expert))
        cannot += int(not multi_ok)
        if row['optimal'] is not None:
            comparable += 1
            agree += int(row['chosen'] == row['best_bay'])
            if multi_ok and row['optimal'] > 0:
                regrets.append(row['best_of_n'].energy / row['optimal'] - 1)
        bucket = by_train.setdefault(row['powertrain'], {'n': 0, 'ok': 0, 'time': 0., 'energy': 0.})
        bucket['n'] += 1
        if multi_ok:
            bucket['ok'] += 1
            bucket['time'] += len([op for op in row['best_of_n'].ops if op != END]) * DT_OP
            bucket['energy'] += row['best_of_n'].energy / 1000
    experts = [row['expert'] for row in rows if row['expert'] is not None]
    attempted_lots = sum(row.get('expert_attempted', True) for row in rows)
    return {'n': len(rows), 'expert_success': rate(lambda row: row['expert'] is not None),
            'expert_attempted_lots': attempted_lots,
            'expert_success_among_attempted': len(experts) / attempted_lots if attempted_lots else None,
            'expert_success_on_rejected_lots': sum(row.get('reach_rejected', row['chosen'] is None) and row['expert'] is not None for row in rows),
            'expert_energy_kJ': _mean([item.energy / 1000 for item in experts]),
            'expert_n_ops': _mean([len(item.ops_exec) for item in experts]),
            'expert_by_size': {name: item['expert'] / item['n'] if item['n'] else None
                               for name, item in by_size.items()},
            'greedy_arrival': rate(lambda row: row['selected'].arrived and not row['selected'].collided),
            'greedy_collision': rate(lambda row: row['selected'].collided),
            'greedy_energy_ratio': _mean(ratios_g),
            'search_arrival': rate(lambda row: row['best_of_n'].arrived and not row['best_of_n'].collided),
            'search_collision': rate(lambda row: row['best_of_n'].collided),
            'search_energy_ratio': _mean(ratios_n), 'select_agree': agree / comparable if comparable else None,
            'matched_expert_energy_comparisons': len([value for value in ratios_n if value is not None]),
            'mean_regret': _mean(regrets), 'regret_samples': len(regrets), 'cannot_enter': cannot / len(rows),
            'declined': rate(lambda row: not (row['best_of_n'].arrived and not row['best_of_n'].collided)),
            'planning_failed': rate(lambda row: row['chosen'] is not None and not (row['best_of_n'].arrived and not row['best_of_n'].collided)),
            'reach_rejected': rate(lambda row: row.get('reach_rejected', row['chosen'] is None)),
            'fallback_success': rate(lambda row: row.get('fallback_success', False)),
            'overall_arrival': rate(lambda row: row['best_of_n'].arrived and not row['best_of_n'].collided),
            'by_powertrain': {kind: {'arrival': item['ok'] / item['n'],
                                    'time_s': item['time'] / item['ok'] if item['ok'] else None,
                                    'energy_kJ': item['energy'] / item['ok'] if item['ok'] else None}
                              for kind, item in by_train.items()}}


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _print_summary(summary, count):
    print(f'Evaluated {count} lots: {summary}')


if __name__ == '__main__':
    from avp.cli import main
    main()
