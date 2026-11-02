"""Selection learns energy ranking for successful trajectories; the driving model handles reachability."""

from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from avp.common import MAX_OPS, SELECT_SOFT_REL, D_MODEL, PHYS_DIM, BAY_FEAT_DIM, bay_tensors, physics_vector
from avp.checkpoints import (MODEL_DIR, C_ROOT, read_checkpoint, save_epoch, training_state,
                            epoch_metadata, model_physics_metadata, check_model_physics, training_checkpoint)
from avp.datasets import DatasetStore, data_identity
from avp.drive_net import _batch_index, load_drive, predict_reachabilities
from avp.env import BACKEND, initial_state, render
from avp.simulation import collect_simulations
from avp.training import check_training_seeds, training_split
from avp.environment_version import environment_id
from avp.tasks import check_cancel, publish, ProgressMeter
from avp.reports import restore_history
from avp.devices import resolve_device
from avp.vit import Encoder

SELECT_SCHEMA = 3


class NoReachableBayError(RuntimeError):
    pass


class SelectNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        features = D_MODEL + PHYS_DIM + BAY_FEAT_DIM
        self.head = nn.Sequential(nn.Linear(features, 128), nn.ReLU(), nn.Linear(128, 64),
                                  nn.ReLU(), nn.Linear(64, 1))
        self.trained = False
        self.epochs = self.checkpoint_number = 0
        self.policy_id = self.simulation_config = None
        self.teacher = 'driver'

    def forward(self, photo, physics, bay_feat, bay_patch, mask):
        tokens = self.encoder(photo, physics)[:, 1:]
        index = bay_patch.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
        gathered = tokens.gather(1, index)
        physical = physics.unsqueeze(1).expand(-1, bay_feat.size(1), -1)
        return self.head(torch.cat([gathered, bay_feat, physical], dim=-1)).squeeze(-1).masked_fill(mask <= 0, -1e9)

    outputs = forward

    def load_drive_encoder(self, path):
        driver = load_drive(path)
        self.encoder.load_state_dict(driver.encoder.state_dict())


def select_loss(scores, cost, mask):
    """Compare energy only among at least two successful candidates; failure is not high energy."""
    finite = torch.isfinite(cost) & (mask > 0)
    usable = finite.sum(dim=1) >= 2
    if not bool(usable.any()):
        return None
    cost, scores, finite = cost[usable], scores[usable], finite[usable]
    best = cost.masked_fill(~finite, float('inf')).min(dim=1).values
    tau = (SELECT_SOFT_REL * best.abs()).clamp(min=1e-6)
    target = torch.softmax((-(cost - best[:, None]) / tau[:, None]).masked_fill(~finite, -torch.inf), dim=1)
    # Exclude failed and unknown bays from the softmax denominator to avoid implicit reachability classification.
    logits = scores.masked_fill(~finite, -1e9)
    return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


selection_loss = select_loss


def ranking_metrics(scores, cost, mask):
    finite = torch.isfinite(cost) & (mask > 0)
    usable = finite.sum(dim=1) >= 2
    if not bool(usable.any()):
        return {'agreement': None, 'energy_regret': None, 'ranked_scenes': 0}
    costs, finite = cost[usable], finite[usable]
    chosen = scores[usable].masked_fill(~finite, -torch.inf).argmax(dim=1)
    selected = costs.gather(1, chosen[:, None]).squeeze(1)
    best = costs.masked_fill(~finite, torch.inf).min(dim=1).values
    regret = (selected - best) / best.abs().clamp(min=1e-6)
    return {'agreement': float(torch.isclose(selected, best).float().mean()),
            'energy_regret': float(regret.mean()), 'ranked_scenes': int(usable.sum())}


def _batch(data, rows, device):
    return tuple(torch.from_numpy(np.ascontiguousarray(data[key][rows])).to(device)
                 for key in ('photo', 'physics', 'bay_feat', 'bay_patch', 'mask', 'cost'))


def save_select(net, path, **metadata):
    metric = metadata.pop('validation_metric', None)
    context = ':'.join(str(metadata.get(key, 'manual')) for key in ('training_id', 'phase', 'data_id'))
    saved, best = save_epoch(path, {'kind': 'select', 'role': 'energy_ranking', 'select_schema': SELECT_SCHEMA,
                         'model': net.state_dict(), 'trained': net.trained, 'epoch': net.epochs,
                         'checkpoint_number': net.checkpoint_number, 'policy_id': net.policy_id,
                         'teacher': net.teacher, 'simulation_config': net.simulation_config,
                         'environment_id': environment_id(), **model_physics_metadata(), **metadata},
                         metric=metric, comparison_id=context)
    net.best_checkpoint = best
    net.checkpoint_number = int(saved.rsplit('_', 1)[1].split('.')[0])
    return saved


def train_select(n_lots=3000, epochs=20, batch_size=32,
                 drive_ckpt=str(MODEL_DIR / 'drive.pt'), ckpt_path=str(MODEL_DIR / 'select.pt'),
                 seed0=1_000_000, max_ops=MAX_OPS, device=None, *, n=16,
                 resume=None, cache_path=str(C_ROOT / 'data' / 'simulations.npz'), random_seed=0,
                 dataset_dir=None, teacher='driver', transfer=False, progress=None, cancel=None, run_root=None):
    from avp.simulation import policy_id
    if epochs < 1 or batch_size < 1 or teacher not in ('driver', 'expert'):
        raise ValueError('Epochs and batch size must be positive; teacher must be driver/expert')
    torch.manual_seed(random_seed)
    dev = resolve_device(device)
    driver = None
    if teacher == 'driver':
        driver = load_drive(drive_ckpt, dev)
        if not driver.motion_trained:
            raise ValueError('Complete driving motion training first')
        driver.eval()
        for parameter in driver.parameters():
            parameter.requires_grad_(False)
    if dataset_dir is not None:
        store = DatasetStore.open(dataset_dir, kind='selection')
        data = store.data()
    elif driver is not None:
        data = collect_simulations(driver, n_lots, seed0, n, max_ops, random_seed, cache_path,
                                   progress=progress, cancel=cancel)
    else:
        raise ValueError('Expert training requires a complete expert-label directory')
    config = json.loads(str(data['metadata'].item()))
    if config.get('teacher', 'driver') != teacher:
        raise ValueError('Label teacher does not match')
    if config.get('environment_id', environment_id()) != environment_id() or config.get('backend', BACKEND) != BACKEND:
        raise ValueError('Labels belong to a different environment')
    if driver is not None and config.get('policy_id') != policy_id(driver):
        raise ValueError('Labels belong to another driving policy')
    if teacher == 'expert':
        from avp.scenes import expert_policy_id
        if config.get('policy_id') != expert_policy_id():
            raise ValueError('Expert algorithm changed; regenerate labels')
    check_training_seeds(np.asarray(data['seed']))
    ckpt_path = training_checkpoint(ckpt_path, 'selection', run_root=run_root, progress=progress)
    train, val, split = training_split(data, ckpt_path, 'energy_selection')
    publish(progress, kind='split', **split)
    finite = np.isfinite(np.asarray(data['cost'])) & (np.asarray(data['mask']) > 0)
    train, val = train[finite[train].sum(axis=1) >= 2], val[finite[val].sum(axis=1) >= 2]
    if not len(train) or not len(val):
        raise ValueError('Energy ranking requires scenes with at least two successful bays in both training and validation; add simulations or improve the driver')
    split.update(energy_train_rows=len(train), energy_validation_rows=len(val),
                 energy_train_indices=train.tolist(), energy_validation_indices=val.tolist())
    from avp.datasets import atomic_json
    atomic_json(split['split_path'], split)
    publish(progress, kind='split', **split)
    net = load_select(resume, dev) if resume else SelectNet().to(dev)
    changed_teacher = resume and net.policy_id != config['policy_id']
    if changed_teacher and not transfer:
        raise ValueError('Resume checkpoint belongs to another teacher or driving policy; explicitly enable transfer to reuse parameters')
    if not resume and driver is not None:
        net.encoder.load_state_dict(driver.encoder.state_dict())
    net.policy_id, net.teacher, net.simulation_config = config['policy_id'], teacher, config
    opt = torch.optim.Adam([{'params': net.encoder.parameters(), 'lr': 1e-4},
                            {'params': net.head.parameters(), 'lr': 3e-4}])
    context = training_state(resume, opt, 'energy_selection', data_identity(data), dev)
    if changed_teacher:
        context = training_state(None, opt, 'energy_selection', data_identity(data), dev)
    net.checkpoint_number = 0
    history, saved, start_epoch = [], None, net.epochs
    restore_history(ckpt_path, resume, context, start_epoch, 'selection', progress)
    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        check_cancel(cancel)
        net.train()
        total, used = 0., 0
        meter = ProgressMeter(progress, math.ceil(len(train) / batch_size), phase='selection', section='train',
                              epoch=epoch, epoch_done=epoch-start_epoch, epochs=epochs)
        for batch_number, indices in enumerate(_batch_index(len(train), batch_size, random_seed + epoch), 1):
            check_cancel(cancel)
            batch = _batch(data, train[indices], dev)
            loss = select_loss(net(*batch[:5]), batch[5], batch[4])
            if not bool(torch.isfinite(loss)):
                raise ValueError('Energy-ranking loss is not finite')
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(indices)
            used += len(indices)
            meter.update(batch_number)
        net.eval()
        scores, costs, masks = [], [], []
        with torch.no_grad():
            meter = ProgressMeter(progress, math.ceil(len(val) / batch_size), phase='selection', section='validation',
                                  epoch=epoch, epoch_done=epoch-start_epoch, epochs=epochs)
            for start in range(0, len(val), batch_size):
                check_cancel(cancel)
                batch = _batch(data, val[start:start+batch_size], dev)
                scores.append(net(*batch[:5])); costs.append(batch[5]); masks.append(batch[4])
                meter.update(start // batch_size + 1)
            scores, costs, masks = map(torch.cat, (scores, costs, masks))
            validation = float(select_loss(scores, costs, masks))
            metrics = ranking_metrics(scores, costs, masks)
        if not np.isfinite(validation):
            raise ValueError('Energy-ranking validation loss is not finite; this epoch was not saved')
        net.epochs, net.trained = epoch, True
        record = {'epoch': epoch, 'loss': total/used, 'used': used, 'val_loss': validation,
                  **{'val_' + key: value for key, value in metrics.items()}}
        history.append(record)
        saved = save_select(net, ckpt_path, metrics=record, validation_metric=('val_energy_ranking', validation),
                            **epoch_metadata(opt, context))
        publish(progress, kind='epoch', phase='selection', done=epoch-start_epoch, total=epochs,
                metrics=record, checkpoint=saved, best_checkpoint=net.best_checkpoint)
        print(f"Energy ranking epoch {epoch}, train {record['loss']:.4f}, validation {validation:.4f}")
    return {'ckpt': saved, 'best_ckpt': net.best_checkpoint, 'history': history,
            'used': sum(item['used'] for item in history), 'cache': dataset_dir or cache_path,
            'run_dir': str(Path(saved).parent), 'split': split}


def load_select(path, device=None):
    device = resolve_device(device if device is not None else 'cpu')
    checkpoint = read_checkpoint(path, 'cpu')
    if checkpoint.get('kind') != 'select':
        raise ValueError('Select selection-model weights')
    check_model_physics(checkpoint)
    if checkpoint.get('select_schema') != SELECT_SCHEMA or checkpoint.get('role') != 'energy_ranking':
        raise ValueError('Legacy selection model includes reachability classification; retain the old checkpoint and retrain the energy-ranking model')
    net = SelectNet()
    net.load_state_dict(checkpoint['model'])
    net.trained = bool(checkpoint.get('trained')) and checkpoint.get('environment_id') == environment_id()
    net.epochs = int(checkpoint.get('epoch', 0))
    net.checkpoint_number = int(checkpoint.get('checkpoint_number', 0))
    net.policy_id = checkpoint.get('policy_id')
    net.teacher = checkpoint.get('teacher', 'driver')
    net.simulation_config = checkpoint.get('simulation_config')
    return net.to(device)


@torch.no_grad()
def bay_predictions(lot, vehicle, net=None, device=None):
    model = net if net is not None else load_select(str(MODEL_DIR / 'select.pt'), device)
    feat, patch, mask = bay_tensors(lot)
    if not mask.any():
        raise NoReachableBayError('No free parking bays')
    dev = resolve_device(device) if device is not None else next(model.parameters()).device
    model = model.to(dev)
    state = initial_state(lot, vehicle)
    inputs = (render(lot, vehicle, state, None)[None], physics_vector(vehicle)[None], feat[None], patch[None], mask[None])
    was_training = model.training
    model.eval()
    try:
        scores = model(*[torch.from_numpy(value).to(dev) for value in inputs])[0].cpu().numpy()
        return scores, mask
    finally:
        model.train(was_training)


def select_bay(lot, vehicle, net=None, device=None, reach_threshold=.5, *, drive_net=None, reachable_mask=None):
    if not 0 <= reach_threshold <= 1:
        raise ValueError('Reachability threshold must be 0–1')
    scores, mask = bay_predictions(lot, vehicle, net, device)
    if reachable_mask is None:
        if drive_net is None:
            raise RuntimeError('Reachability filtering must be supplied by the driving model')
        if device is not None:
            drive_net = drive_net.to(resolve_device(device))
        probabilities = predict_reachabilities(lot, vehicle, drive_net)
        reachable_mask = np.isfinite(probabilities) & (probabilities >= reach_threshold)
    reachable_mask = np.asarray(reachable_mask, dtype=bool)
    if reachable_mask.shape != mask.shape:
        raise ValueError('Reachable-bay mask has an invalid shape')
    candidates = np.flatnonzero((mask > 0) & reachable_mask)
    if not len(candidates):
        raise NoReachableBayError('Driving model found no free bay above the reachability threshold')
    return int(candidates[np.argmax(scores[candidates])])
