"""Expert-free, on-policy PPO fine-tuning of an initialized driving policy."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from avp.common import (BOS, PAD, END, D_MODEL, MAX_OPS, STATE_DIM, physics_vector, state_features,
                        DT_OP, SUB_DT, P_REF_PER_KG, R_WHEEL, G, PHYS_MASS_SCALE,
                        PHYS_P_MAX_SCALE, PHYS_P_AUX_SCALE)
from avp.checkpoints import (MODEL_DIR, read_checkpoint, training_state, training_checkpoint,
                             epoch_metadata)
from avp.datasets import DatasetStore, data_identity, atomic_json
from avp.devices import resolve_device, fork_device_rng
from avp.drive_net import _causal_mask, load_drive, save_drive
from avp.env import BACKEND, initial_state, render, step, collides, transition_collides, arrived
from avp.environment_version import environment_id
from avp.reports import restore_history
from avp.scenes import unpack_scene
from avp.tasks import check_cancel, publish, ProgressMeter
from avp.training import training_split, check_training_seeds

PPO_VERSION = 2


class ValueHead(nn.Module):
    """Training-only critic; kept outside DriveNet and its deployment policy fingerprint."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(D_MODEL, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, hidden):
        return self.layers(hidden).squeeze(-1)


def actor_critic(net, critic, photo, physics, tokens, states):
    memory = net.encode(photo, physics)
    hidden = net.token(tokens) + net.pos[:, :tokens.size(1)] + net.state(states)
    decoded = net.decoder(hidden, memory, tgt_mask=_causal_mask(tokens.size(1), tokens.device))
    return net.head(decoded), critic(decoded)


def terminal_reward(success, collision, energy, reference):
    """Linear physical joules with a shared scale, plus success/failure outcome penalties."""
    if not all(math.isfinite(x) for x in (energy, reference)) or reference <= 0:
        raise ValueError('Episode energy and its positive reference must be finite')
    outcome = -2. if collision else (2. if success else -1.)
    return outcome - energy/reference


def energy_reference(data, max_ops):
    """A single conservative energy upper bound for every car, never a per-car reward scale.

    During a positive-force substep, F*v <= min(p_max, reference power), and
    average-speed integration adds at most F^2*dt/(2*m) watts. Braking cannot
    increase net energy. This bound therefore keeps successful returns above
    failures while preserving linear expected joules across different cars.
    """
    physical = np.asarray(data['physics'], dtype=np.float64)
    if physical.ndim != 2 or not np.isfinite(physical).all():
        raise ValueError('PPO requires finite vehicle features')
    mass = physical[:, 0] * PHYS_MASS_SCALE
    eta = physical[:, 15]
    if np.any(mass <= 0) or np.any(eta <= 0) or np.any(physical[:, 5] <= 0):
        raise ValueError('PPO vehicle mass, efficiency and friction must be positive')
    force = np.minimum(physical[:, 12]*1000.*physical[:, 14]*15./R_WHEEL, physical[:, 5]*mass*G)
    power = np.minimum(physical[:, 7]*PHYS_P_MAX_SCALE, mass*P_REF_PER_KG)
    watts = (power + .5*force**2/mass*SUB_DT)/eta + physical[:, 9]*PHYS_P_AUX_SCALE
    return max(1., float(watts.max()) * max_ops * DT_OP * 1.001)


def advantages(values, reward, lam=.95):
    """Undiscounted total-energy objective (gamma=1); all ends are true terminal outcomes."""
    values = np.asarray(values, dtype=np.float32)
    rewards = np.zeros_like(values)
    if np.isscalar(reward):
        if len(values):
            rewards[-1] = reward
    else:
        rewards = np.asarray(reward, dtype=np.float32)
        if rewards.shape != values.shape:
            raise ValueError('Rewards and value predictions must have equal length')
    result = np.zeros_like(values)
    gae, following = 0., 0.
    for i in range(len(values)-1, -1, -1):
        delta = rewards[i] + following - values[i]
        gae = delta + lam * gae
        result[i], following = gae, values[i]
    return result, result + values


@dataclass
class Experience:
    photo: np.ndarray
    physics: np.ndarray
    actions: list
    states: list
    log_probs: list
    values: list
    rewards: list
    success: bool
    collision: bool
    energy: float
    reward: float


def episode(net, critic, lot, vehicle, bay, max_ops, *, greedy=False, cancel=None, reference=1e6):
    return episodes(net, critic, [(lot, vehicle, bay)], max_ops, greedy=greedy,
                    cancel=cancel, reference=reference)[0]


@torch.no_grad()
def episodes(net, critic, cases, max_ops, *, greedy=False, cancel=None, reference=1e6):
    """Batched on-policy inference; geometry stays on CPU and no expert is called.

    Preallocate token/state buffers and transfer sampled actions, log probabilities
    and values together once per step. Finished cases leave the inference batch.
    """
    net.eval(); critic.eval()
    dev = next(net.parameters()).device
    current = [initial_state(lot, vehicle) for lot, vehicle, _ in cases]
    photos = [render(lot, vehicle, state, bay) for (lot, vehicle, bay), state in zip(cases, current)]
    physical = [physics_vector(vehicle) for _, vehicle, _ in cases]
    memory = net.encode(torch.from_numpy(np.stack(photos)).to(dev), torch.from_numpy(np.stack(physical)).to(dev))
    tokens = torch.full((len(cases), max_ops), PAD, dtype=torch.long, device=dev)
    tokens[:, 0] = BOS
    features = torch.zeros((len(cases), max_ops, STATE_DIM), device=dev)
    def potential(lot, bay, s):
        return -min(1., math.hypot(s.x-lot.bays[bay].cx, s.y-lot.bays[bay].cy) / max(lot.lot_length, lot.lot_width))
    phis = [potential(lot, bay, state) for (lot, _, bay), state in zip(cases, current)]
    results = []
    for (lot, vehicle, bay), state, photo, phys in zip(cases, current, photos, physical):
        hit = bool(collides(lot, vehicle, state, bay))
        success = bool(not hit and arrived(lot, vehicle, state, bay))
        results.append(Experience(photo, phys, [], [], [], [], [], success, hit, 0., 0.))
    active = [i for i, e in enumerate(results) if not (e.collision or e.success)]
    for t in range(max_ops):
        check_cancel(cancel)
        if not active:
            break
        indices = torch.tensor(active, dtype=torch.long, device=dev)
        observed = np.stack([state_features(cases[i][1], current[i]) for i in active])
        features[indices, t] = torch.from_numpy(observed).to(dev)
        tok, feat = tokens[indices, :t+1], features[indices, :t+1]
        hidden = net.token(tok) + net.pos[:, :t+1] + net.state(feat)
        decoded = net.decoder(hidden, memory[indices], tgt_mask=_causal_mask(t+1, dev))[:, -1]
        distribution = Categorical(logits=net.head(decoded))
        action = distribution.logits.argmax(-1) if greedy else distribution.sample()
        sampled = torch.stack((action.float(), distribution.log_prob(action), critic(decoded)), dim=1).cpu().tolist()
        if t+1 < max_ops:
            tokens[indices, t+1] = action
        following = []
        for j, i in enumerate(active):
            lot, vehicle, bay = cases[i]
            e, (op, log, value) = results[i], sampled[j]
            op = int(op)
            e.actions.append(op); e.states.append(observed[j]); e.log_probs.append(log); e.values.append(value)
            e.rewards.append(0.)
            if op == END:
                continue
            trace = []
            current[i], consumed = step(vehicle, current[i], op, trace=trace)
            e.energy += consumed
            e.collision = bool(transition_collides(lot, vehicle, trace, bay))
            e.success = bool(not e.collision and arrived(lot, vehicle, current[i], bay))
            new_phi = potential(lot, bay, current[i])
            e.rewards[-1] = -consumed/reference + .25*(new_phi-phis[i])
            phis[i] = new_phi
            if not (e.collision or e.success):
                following.append(i)
        active = following
    for i, e in enumerate(results):
        e.reward = terminal_reward(e.success, e.collision, e.energy, reference)
        if e.rewards:
            # Remove terminal potential. Energy was already charged at each physical step.
            e.rewards[-1] += e.reward + e.energy/reference - .25*phis[i]
    return results


def _case(data, row, target):
    lot, vehicle = unpack_scene(data['scene_json'][row])
    return lot, vehicle, target


class CaseSampler:
    """Balance lot coverage and visit every usable row before a new seeded cycle."""
    def __init__(self, data, indices, seed):
        masks = np.asarray(data['mask'])
        groups = np.asarray(data['scene_seed'] if 'scene_seed' in data else data['seed'])
        self.seed, self.groups, self.free = seed, {}, {}
        for row in indices:
            row = int(row)
            free = np.flatnonzero(masks[row] > 0)
            if len(free):
                self.free[row] = free
                self.groups.setdefault(int(groups[row]), []).append(row)
        self.rows = len(self.free)
        if not self.rows:
            raise ValueError('PPO requires scenes containing free target bays in both split groups')
        self._cycle, self._ordered = None, None

    def take(self, count, offset=0):
        result = []
        while len(result) < count:
            cycle, start = divmod(offset+len(result), self.rows)
            if cycle != self._cycle:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle]))
                groups = [rng.permutation(self.groups[int(group)]) for group in rng.permutation(list(self.groups))]
                # One vehicle from each lot before another round of vehicles from the same lots.
                self._ordered = [int(rows[i]) for i in range(max(map(len, groups))) for rows in groups if i < len(rows)]
                self._cycle = cycle
            rows = self._ordered[start:start+count-len(result)]
            for row in rows:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle, row, 7919]))
                result.append((row, int(rng.choice(self.free[row]))))
        return result


def _cases(data, indices, count, seed, offset=0):
    return CaseSampler(data, indices, seed).take(count, offset)


def _summary(episodes):
    successes = [item for item in episodes if item.success]
    count, rate = len(episodes), len(successes)/len(episodes)
    # Wilson interval shows the uncertainty hidden by a small validation sample.
    denominator = 1.+1.96**2/count
    center = (rate+1.96**2/(2*count))/denominator
    radius = 1.96*math.sqrt(rate*(1-rate)/count+1.96**2/(4*count**2))/denominator
    return {'success_rate': rate, 'success_ci95': [max(0., center-radius), min(1., center+radius)],
            'collision_rate': sum(item.collision for item in episodes)/len(episodes),
            'mean_energy_kJ': float(np.mean([e.energy for e in successes]))/1000 if successes else None,
            'return': float(np.mean([e.reward for e in episodes])), 'episodes': len(episodes)}


def validate(net, critic, data, cases, max_ops, *, progress=None, cancel=None, epoch=0, epochs=1,
             epoch_done=1, baseline=False, rollout_batch=8, reference=1e6):
    results = []
    meter = ProgressMeter(progress, len(cases), phase='ppo', section='baseline' if baseline else 'validation',
                          epoch=epoch, epoch_done=epoch_done, epochs=epochs)
    for start in range(0, len(cases), rollout_batch):
        check_cancel(cancel)
        chunk = cases[start:start+rollout_batch]
        results.extend(episodes(net, critic, [_case(data, row, bay) for row, bay in chunk], max_ops,
                                greedy=True, cancel=cancel, reference=reference))
        meter.update(start+len(chunk))
    summary = _summary(results)
    summary['cases'] = [dict(row=row, target_bay=bay, success=e.success, collision=e.collision,
                              energy_kJ=e.energy/1000.) for (row, bay), e in zip(cases, results)]
    return summary


def energy_gate(validation, anchor, floor):
    """Compare exactly the same successful targets, preventing cheap failure/replacement shortcuts."""
    if validation['success_rate']+1e-12 < floor or validation['mean_energy_kJ'] is None:
        return False, None, 'validation success below gate'
    if not anchor:
        return True, validation['mean_energy_kJ'], 'first qualifying successful population'
    current = {(case['row'], case['target_bay']): case for case in validation['cases']}
    matched = [current[(case['row'], case['target_bay'])] for case in anchor]
    if not all(case['success'] for case in matched):
        return False, None, 'a reference target no longer parks successfully'
    before = float(np.mean([case['energy_kJ'] for case in anchor]))
    after = float(np.mean([case['energy_kJ'] for case in matched]))
    if after > before + max(1e-6, abs(before)*1e-6):
        return False, after, 'matched-target energy exceeds the starting/reference policy'
    return True, after, 'success and matched-energy gates passed'


def _batch(experiences, device):
    length, count = max(len(e.actions) for e in experiences), len(experiences)
    tokens = np.full((count, length), PAD, np.int64)
    actions = np.zeros((count, length), np.int64)
    states = np.zeros((count, length, STATE_DIM), np.float32)
    old_logs, adv, returns, mask = [np.zeros((count, length), np.float32) for _ in range(4)]
    for i, e in enumerate(experiences):
        n = len(e.actions)
        tokens[i, :n] = [BOS] + e.actions[:-1]
        actions[i, :n], states[i, :n], old_logs[i, :n] = e.actions, e.states, e.log_probs
        adv[i, :n], returns[i, :n] = advantages(e.values, e.rewards)
        mask[i, :n] = 1
    arrays = [np.stack([e.photo for e in experiences]), np.stack([e.physics for e in experiences]),
              tokens, states, actions, old_logs, adv, returns, mask]
    return [torch.from_numpy(value).to(device) for value in arrays]


def ppo_loss(logits, values, actions, old_logs, adv, returns, mask):
    valid = mask.bool()
    distribution = Categorical(logits=logits[valid])
    new_logs = distribution.log_prob(actions[valid])
    log_ratio = new_logs - old_logs[valid]
    ratio = log_ratio.exp()
    # Normalize advantages over the rollout, not within one short trajectory/minibatch.
    policy = -torch.minimum(ratio * adv[valid], ratio.clamp(.8, 1.2) * adv[valid]).mean()
    value = .5 * (values[valid] - returns[valid]).square().mean()
    entropy = distribution.entropy().mean()
    total = policy + .5 * value - .001 * entropy
    kl = ((ratio - 1.) - log_ratio).mean().detach()
    return total, kl


def train_ppo(drive_ckpt, dataset_dir, *, epochs=10, episodes_per_epoch=128, update_epochs=4,
              batch_size=2, validation_episodes=64, rollout_batch=8, max_ops=MAX_OPS, lr=1e-5,
              min_success_rate=.8, device=None, ckpt_path=str(MODEL_DIR/'drive.pt'),
              random_seed=0, progress=None, cancel=None, run_root=None):
    """One epoch = fresh on-policy rollouts, PPO updates, fixed held-out validation, and atomic save."""
    if min(epochs, episodes_per_epoch, update_epochs, batch_size, validation_episodes, rollout_batch) < 1:
        raise ValueError('PPO counts and batch size must be positive')
    if not 1 <= max_ops <= MAX_OPS or not 0 <= min_success_rate <= 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('PPO requires operations 1–300, success floor 0–1, and positive finite learning rate')
    dev = resolve_device(device)
    store = DatasetStore.open(dataset_dir, kind='scenes')
    config = store.manifest['config']
    if config.get('environment_id') != environment_id() or config.get('backend') != BACKEND:
        raise ValueError('PPO scenes belong to a different environment')
    data = store.data()
    check_training_seeds(np.asarray(data['seed']))
    check_training_seeds(np.asarray(data['scene_seed']))
    reference = energy_reference(data, max_ops)
    torch.manual_seed(random_seed)
    net = load_drive(drive_ckpt, dev)
    if not net.motion_trained:
        raise ValueError('PPO requires an expert-pretrained driving checkpoint')
    critic = ValueHead().to(dev)
    payload = read_checkpoint(drive_ckpt)
    settings = dict(version=PPO_VERSION, episodes_per_epoch=episodes_per_epoch, update_epochs=update_epochs,
                    batch_size=batch_size, validation_episodes=validation_episodes, rollout_batch=rollout_batch,
                    max_ops=max_ops, lr=lr,
                    min_success_rate=min_success_rate, random_seed=random_seed,
                    gamma=1., gae_lambda=.95, clip=.2, entropy=.001, value_coefficient=.5,
                    reward='linear_shared_joules_v2', energy_reference_J=reference, potential_shaping=.25,
                    validation='fixed_lot_balanced_matched_energy_v2', sampling='lot_balanced_continuous_cycles_v2')
    identity = hashlib.sha256((data_identity(data)+json.dumps(settings, sort_keys=True)).encode()).hexdigest()
    same = payload.get('phase') == 'ppo' and payload.get('data_id') == identity
    if 'ppo_critic' in payload:
        critic.load_state_dict(payload['ppo_critic'])
    # Keep reachability separate and frozen. Any actor update needs fresh simulation labels afterward.
    for parameter in net.reach_head.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(list(p for p in net.parameters() if p.requires_grad) + list(critic.parameters()), lr=lr)
    context = training_state(drive_ckpt, optimizer, 'ppo', identity, dev)
    output = training_checkpoint(ckpt_path, 'ppo', run_root=run_root, progress=progress)
    net.checkpoint_number = 0
    train, val, split = training_split(data, output, 'ppo')
    sampler = CaseSampler(data, train, random_seed)
    validation_sampler = CaseSampler(data, val, random_seed+771)
    fixed = validation_sampler.take(validation_episodes)
    split['ppo_validation_cases'] = [{'row': row, 'target_bay': bay} for row, bay in fixed]
    groups = np.asarray(data['scene_seed'])
    split['ppo_validation_lots'] = len(set(int(groups[row]) for row, _ in fixed))
    split['ppo_usable_training_rows'] = sampler.rows
    atomic_json(split['split_path'], split)
    publish(progress, kind='split', **split)
    # Re-evaluate the loaded policy even on resume: a new run must also protect its
    # actual starting weights, rather than comparing only with an older baseline.
    with fork_device_rng(dev):
        starting = validate(net, critic, data, fixed, max_ops, progress=progress, cancel=cancel,
                            epochs=epochs, baseline=True, rollout_batch=rollout_batch, reference=reference)
    baseline = payload['ppo_baseline'] if same else starting
    anchor = [case for case in starting['cases'] if case['success']]
    original_anchor = [case for case in baseline['cases'] if case['success']]
    floor = max(min_success_rate, baseline['success_rate'], starting['success_rate'], 1./validation_episodes)
    publish(progress, kind='status', text=f'PPO starting success {starting["success_rate"]:.1%}; success gate {floor:.1%}; '
            f'energy compared on {len(anchor)} identical successful targets. No expert trajectories are read.')
    publish(progress, kind='log', text=f'PPO validation: {validation_episodes} attempts across {split["ppo_validation_lots"]} held-out lots. '
            f'Training visits {sampler.rows} usable rows before repeating (not a full dataset pass per epoch). '
            f'Shared energy reference: {reference:.1f} J.')
    if validation_episodes < 64:
        publish(progress, kind='log', text='Small PPO validation sample: use at least 64 attempts for longer training; keep reserved test lots independent.')
    start = int(payload.get('ppo_epochs', 0)) if same else 0
    restore_history(output, drive_ckpt, context, start, 'ppo', progress)
    history = []
    for epoch in range(start+1, start+epochs+1):
        check_cancel(cancel)
        cases = sampler.take(episodes_per_epoch, offset=(epoch-1)*episodes_per_epoch)
        collected = []
        meter = ProgressMeter(progress, len(cases), phase='ppo', section='rollout',
                              epoch=epoch, epoch_done=epoch-start, epochs=epochs)
        for offset in range(0, len(cases), rollout_batch):
            check_cancel(cancel)
            chunk = cases[offset:offset+rollout_batch]
            collected.extend(episodes(net, critic, [_case(data, row, bay) for row, bay in chunk], max_ops,
                                      cancel=cancel, reference=reference))
            meter.update(offset+len(chunk))
        usable = [e for e in collected if e.actions]
        if not usable:
            raise ValueError('All PPO starts were already terminal; generate usable raw scenes')
        raw_adv = np.concatenate([advantages(e.values, e.rewards)[0] for e in usable])
        mean, std = float(raw_adv.mean()), max(float(raw_adv.std()), 1e-6)
        losses, kls = [], []
        meter = ProgressMeter(progress, update_epochs*math.ceil(len(usable)/batch_size), phase='ppo', section='optimization',
                              epoch=epoch, epoch_done=epoch-start, epochs=epochs)
        net.train(); critic.train()
        batch_number, stop = 0, False
        rng = np.random.default_rng(random_seed+epoch)
        for _ in range(update_epochs):
            order = rng.permutation(len(usable))
            for offset in range(0, len(order), batch_size):
                check_cancel(cancel)
                photo, phys, tokens, states, actions, old_logs, adv, returns, mask = _batch(
                    [usable[i] for i in order[offset:offset+batch_size]], dev)
                adv = (adv-mean)/std
                logits, values = actor_critic(net, critic, photo, phys, tokens, states)
                loss, kl = ppo_loss(logits, values, actions, old_logs, adv, returns, mask)
                if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(kl)):
                    raise ValueError('Non-finite PPO objective; incomplete epoch not saved')
                # Early stop before an already excessive policy change receives another update.
                if float(kl) > .03:
                    stop = True
                    break
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters())+list(critic.parameters()), .5, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach())); kls.append(float(kl)); batch_number += 1
                meter.update(batch_number)
            if stop:
                break
        with fork_device_rng(dev):
            validation = validate(net, critic, data, fixed, max_ops, progress=progress, cancel=cancel,
                                  epoch=epoch, epochs=epochs, epoch_done=epoch-start,
                                  rollout_batch=rollout_batch, reference=reference)
        training = _summary(collected)
        accepted, paired_energy, reason = energy_gate(validation, anchor, floor)
        if accepted and same:
            original_ok, _, original_reason = energy_gate(validation, original_anchor, floor)
            if not original_ok:
                accepted, reason = False, 'original task baseline: '+original_reason
        if accepted and not anchor:
            anchor = [case for case in validation['cases'] if case['success']]
        # Linear score on a fixed successful population, separate from overall
        # energy among successes (whose population can change between epochs).
        energy = validation['mean_energy_kJ']
        score = paired_energy if accepted else 1e12
        record = dict(epoch=epoch, loss=float(np.mean(losses)) if losses else None,
                      approx_kl=float(np.mean(kls)) if kls else None, updates=len(losses),
                      train_return=training['return'], val_return=validation['return'],
                      train_success_rate=training['success_rate'], val_success_rate=validation['success_rate'],
                      val_collision_rate=validation['collision_rate'], val_mean_energy_kJ=energy,
                      val_paired_energy_kJ=paired_energy, energy_reference_targets=len(anchor),
                      val_success_ci95=validation['success_ci95'], validation_lots=split['ppo_validation_lots'],
                      train_lots=len(set(int(groups[row]) for row, _ in cases)),
                      training_rows_visited=min(sampler.rows, epoch*episodes_per_epoch),
                      success_floor=floor, accepted=accepted, acceptance_reason=reason)
        net.ppo_epochs, net.ppo_validated = epoch, accepted
        net.reachability_trained, net.reach_config = False, None
        saved = save_drive(net, output, epoch, None, validation_metric=('gated_matched_energy_kJ_v2', score),
                           best_eligible=accepted, metrics=record, ppo_critic=critic.state_dict(),
                           ppo_config=settings, ppo_baseline=baseline, ppo_run_baseline=starting,
                           ppo_energy_anchor=anchor, ppo_validation=validation, **epoch_metadata(optimizer, context))
        history.append(record)
        print(f'PPO epoch {epoch}: validation success {validation["success_rate"]:.1%}, energy {energy} kJ, '
              f'matched energy {paired_energy} kJ; accepted {accepted}: {reason}', flush=True)
        publish(progress, kind='epoch', phase='ppo', done=epoch-start, total=epochs,
                metrics=record, checkpoint=saved, best_checkpoint=net.best_checkpoint)
    warning = None if net.best_checkpoint else 'No epoch passed both success and matched-energy gates. Keep the starting policy; numbered checkpoints are for further training only.'
    if warning:
        publish(progress, kind='log', text=warning)
    return dict(ckpt=saved, best_ckpt=net.best_checkpoint, history=history, baseline=baseline,
                warning=warning, split=split, run_dir=str(Path(output).parent))
