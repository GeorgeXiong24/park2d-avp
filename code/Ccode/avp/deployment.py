"""Reject deployment when simulated-success and energy labels used different search conditions."""

from avp.common import MAX_OPS
from avp.env import BACKEND
from avp.environment_version import environment_id


SAMPLING_POLICY = 'greedy_plus_temperature_v1'


def sampling_metadata():
    return {'sampling_policy': SAMPLING_POLICY, 'temperature': 1.0}


def _check_conditions(config, name, n, max_ops, policy, teacher):
    if not isinstance(config, dict):
        raise ValueError(f'{name} lacks simulation conditions; regenerate labels and retrain this stage')
    if config.get('environment_id') != environment_id() or config.get('backend') != BACKEND:
        raise ValueError(f'{name} belongs to older collision/environment rules; regenerate labels and retrain')
    if config.get('policy_id') != policy or config.get('teacher', 'driver') != teacher:
        raise ValueError(f'{name} belongs to another teacher/driving policy; load matching weights or retrain')
    if config.get('n') != n or config.get('max_ops') != max_ops:
        raise ValueError(f'{name} was trained with candidates={config.get("n")}, max_ops={config.get("max_ops")}; '
                         f'requested candidates={n}, max_ops={max_ops}. Use the trained settings or regenerate labels and retrain')
    if teacher == 'driver' and any(config.get(key) != value for key, value in sampling_metadata().items()):
        raise ValueError(f'{name} uses unknown/different action sampling; regenerate labels and retrain')


def validate_deployment(driver, selector, n, max_ops):
    if getattr(driver, 'ppo_validated', None) is False:
        raise ValueError('This PPO checkpoint failed its validation success gate; use an accepted PPO best or the pretrained driver')
    if n < 1 or not 1 <= max_ops <= MAX_OPS:
        raise ValueError(f'Deployment requires candidates >= 1 and max_ops between 1 and {MAX_OPS}')
    if not driver.motion_trained or not driver.reachability_trained or not selector.trained:
        raise ValueError('Deploy matching trained motion, reachability and selection weights for the current collision rules')
    from avp.simulation import policy_id
    policy = policy_id(driver)
    _check_conditions(driver.reach_config, 'Driving reachability', n, max_ops, policy, 'driver')
    if selector.teacher != 'driver' or selector.policy_id != policy:
        raise ValueError('Selection weights do not match this driving policy')
    _check_conditions(selector.simulation_config, 'Energy selection', n, max_ops, policy, 'driver')


def validate_expert_selection(selector):
    from avp.scenes import expert_policy_id
    if not selector.trained or selector.teacher != 'expert' or selector.policy_id != expert_policy_id():
        raise ValueError('Expert selection weights do not match the current expert/collision rules')
    _check_conditions(selector.simulation_config, 'Expert energy selection', 1, MAX_OPS, expert_policy_id(), 'expert')
