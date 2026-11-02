"""Freeze driving policy, simulate once, then reuse labels for reachability and energy-selection training."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from avp.common import D_MODEL, MAX_BAYS, MAX_OPS, bay_tensors, physics_vector
from avp.drive_net import _batch_index, drive, load_drive, save_drive
from avp.env import BACKEND, build_lot, build_vehicle, initial_state, render
from avp.checkpoints import C_ROOT, MODEL_DIR, training_state, epoch_metadata, training_checkpoint
from avp.datasets import data_identity
from avp.training import binary_metrics, check_training_seeds, training_split
from avp.environment_version import environment_id
from avp.tasks import check_cancel, publish, ProgressMeter
from avp.reports import restore_history
from avp.devices import fork_device_rng, resolve_device
from avp.deployment import sampling_metadata


def policy_id(model) -> str:
    """The reachability head does not control driving and does not affect simulation-label caching."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not name.startswith("reach_head."):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def simulation_config(model, n_lots, seed0, n, max_ops, random_seed):
    return {'policy_id': policy_id(model), 'backend': BACKEND, 'n_lots': n_lots,
            'seed0': seed0, 'n': n, 'max_ops': max_ops, 'random_seed': random_seed,
            'format': 3, 'rng_policy': 'per_lot_seed_v1', 'environment_id': environment_id(), **sampling_metadata()}


def _export_legacy(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as handle:
            np.savez(handle, **{key: np.asarray(value) for key, value in data.items()})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def collect_simulations(model, n_lots=3000, seed0=1_000_000, n=16,
                        max_ops=MAX_OPS, random_seed=0, cache_path=None, *,
                        dataset_dir=None, save_every=1, progress=None, cancel=None):
    """Commit by lot, recompute only uncommitted batches on restart, and use independent sampling RNG per lot."""
    from avp.datasets import DatasetStore
    if not model.motion_trained:
        raise ValueError('Train the driving model first; random weights cannot generate selection labels')
    if model.ppo_validated is False:
        raise ValueError('PPO checkpoint failed its validation gate; select an accepted best or pretrained policy')
    if n_lots < 2 or n < 1 or not 1 <= max_ops <= MAX_OPS or save_every < 1:
        raise ValueError(f'At least two lots are required; n and save batch must be positive, and max_ops must be 1–{MAX_OPS}')
    seeds = np.arange(seed0, seed0 + n_lots, dtype=np.int64)
    check_training_seeds(seeds)
    config = simulation_config(model, n_lots, seed0, n, max_ops, random_seed)
    if cache_path and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=False) as packed:
            if json.loads(str(packed['metadata'].item())) != config:
                raise ValueError('Simulation cache differs from the current driving weights or settings; choose a new cache_path')
            return {key: packed[key] for key in packed.files}
    writer = None
    folder = Path(dataset_dir) if dataset_dir else (Path(str(cache_path) + '.parts') if cache_path else None)
    if folder is not None:
        writer = (DatasetStore.open(folder, kind='selection', allow_incomplete=True)
                  if (folder / 'manifest.json').is_file() else DatasetStore.create(folder, 'selection', config))
        if writer.manifest['config'] != config:
            raise ValueError('Simulation cache differs from the current driving weights or settings; choose a new dataset directory')
        if writer.manifest['complete']:
            data = writer.data()
            if cache_path:
                _export_legacy(cache_path, data)
            return data
    start_row = writer.rows if writer else 0
    dev = next(model.parameters()).device
    columns = {key: [] for key in ('photo', 'physics', 'bay_feat', 'bay_patch', 'mask', 'cost', 'reach_features', 'seed')}
    was_training = model.training
    model.eval()
    numpy_state = np.random.get_state()
    try:
        with fork_device_rng(dev), torch.no_grad():
            for row in range(start_row, n_lots):
                check_cancel(cancel)
                seed = int(seeds[row])
                np.random.seed(seed)
                torch.manual_seed(random_seed + seed)
                lot, vehicle = build_lot(), build_vehicle()
                state = initial_state(lot, vehicle)
                features, patches, mask = bay_tensors(lot)
                physical = physics_vector(vehicle)
                costs = np.full(MAX_BAYS, np.inf, dtype=np.float32)
                memories = np.zeros((MAX_BAYS, D_MODEL), dtype=np.float32)
                for bay_index in np.flatnonzero(mask):
                    check_cancel(cancel)
                    index = int(bay_index)
                    photo = torch.from_numpy(render(lot, vehicle, state, index)).unsqueeze(0).to(dev)
                    phys = torch.from_numpy(physical).unsqueeze(0).to(dev)
                    encoded = model.encode(photo, phys)
                    memories[index] = encoded[0, 0].cpu().numpy()
                    result = drive(lot, vehicle, index, n=n, max_ops=max_ops, net=model, device=str(dev),
                                   cancel=cancel, encoded_memory=encoded)
                    if result.arrived and not result.collided:
                        if not np.isfinite(result.energy):
                            raise ValueError('Simulation returned non-finite energy')
                        costs[index] = result.energy
                values = (render(lot, vehicle, state, None), physical, features, patches, mask,
                          costs, memories, np.int64(seed))
                for key, value in zip(columns, values):
                    columns[key].append(value)
                if writer and (len(columns['seed']) >= save_every or row + 1 == n_lots):
                    writer.append({key: np.stack(value) for key, value in columns.items()},
                                  progress={'next_row': row + 1})
                    for values in columns.values():
                        values.clear()
                print(f'Simulation {row + 1}/{n_lots}, successful bays {np.isfinite(costs).sum()}/{int(mask.sum())}', flush=True)
                publish(progress, kind='progress', phase='labels', done=row+1, total=n_lots)
    finally:
        np.random.set_state(numpy_state)
        model.train(was_training)
    if writer:
        writer.finish()
        data = writer.data()
    else:
        data = {key: np.stack(value) for key, value in columns.items()}
        data['metadata'] = np.asarray(json.dumps(config, sort_keys=True))
    if cache_path:
        _export_legacy(cache_path, data)
    return data


def selection_training_data(model, dataset_dir):
    from avp.datasets import DatasetStore
    store = DatasetStore.open(dataset_dir, kind='selection')
    config = store.manifest['config']
    if (config.get('teacher', 'driver') != 'driver' or config.get('policy_id') != policy_id(model) or config.get('backend') != BACKEND
            or config.get('environment_id') != environment_id()):
        raise ValueError('Dataset belongs to another driving policy or environment; select matching samples or regenerate')
    data = store.data()
    check_training_seeds(np.asarray(data['seed']))
    return data

def _reach_rows(data, indices):
    valid = data["mask"][indices] > 0
    return data["reach_features"][indices][valid], np.isfinite(data["cost"][indices])[valid].astype(np.float32)


def train_drive_reachability(drive_ckpt, n_lots=3000, epochs=5, batch_size=128,
                            seed0=1_000_000, n=16, max_ops=MAX_OPS, device=None,
                            cache_path=str(C_ROOT / "data" / "simulations.npz"),
                            ckpt_path=str(MODEL_DIR / "drive.pt"), random_seed=0,
                            dataset_dir=None, progress=None, cancel=None, run_root=None):
    """Keep the driving policy unchanged and train its probability head using simulated success and failure."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(random_seed)
    dev = resolve_device(device)
    net = load_drive(drive_ckpt, dev)
    if net.ppo_validated is False:
        raise ValueError('PPO checkpoint failed its validation gate; use an accepted best or pretrained policy')
    data = (selection_training_data(net, dataset_dir) if dataset_dir is not None else
            collect_simulations(net, n_lots, seed0, n, max_ops, random_seed, cache_path))
    ckpt_path = training_checkpoint(ckpt_path, 'reach', run_root=run_root, progress=progress)
    net.checkpoint_number = 0
    train, val, split = training_split(data, ckpt_path, 'reachability')
    publish(progress, kind='split', **split)
    x, y = _reach_rows(data, train)
    vx, vy = _reach_rows(data, val)
    if len(np.unique(y)) < 2:
        raise ValueError("Reachability training requires both successful and failed simulations; add lots or improve the driver")
    if len(vy) == 0:
        raise ValueError("Validation lots have no free bays; cannot validate reachability")
    opt = torch.optim.Adam(net.reach_head.parameters(), lr=3e-4)
    context = training_state(drive_ckpt, opt, 'reachability', data_identity(data), dev)
    history = []
    saved = None
    start_epoch = net.reach_epochs
    restore_history(ckpt_path, drive_ckpt, context, start_epoch, 'reachability', progress)
    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        check_cancel(cancel)
        net.reach_head.train()
        train_total, train_count = 0., 0
        meter = ProgressMeter(progress, math.ceil(len(y) / batch_size), phase='reachability', section='train',
                              epoch=epoch, epoch_done=epoch-start_epoch, epochs=epochs)
        for batch_number, rows in enumerate(_batch_index(len(y), batch_size, random_seed + epoch), 1):
            check_cancel(cancel)
            logits = net.reach_head(torch.from_numpy(x[rows]).to(dev)).squeeze(-1)
            targets = torch.from_numpy(y[rows]).to(dev)
            # Do not use pos_weight; learn the actual simulated success probability.
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Reachability loss is not finite; this epoch was not saved")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.reach_head.parameters(), 1.0)
            opt.step()
            train_total += float(loss.detach()) * len(rows)
            train_count += len(rows)
            meter.update(batch_number)
        net.reach_head.eval()
        with torch.no_grad():
            parts = []
            meter = ProgressMeter(progress, math.ceil(len(vy) / batch_size), phase='reachability', section='validation',
                                  epoch=epoch, epoch_done=epoch-start_epoch, epochs=epochs)
            for start in range(0, len(vy), batch_size):
                check_cancel(cancel)
                parts.append(net.reach_head(torch.from_numpy(vx[start:start + batch_size]).to(dev)).squeeze(-1))
                meter.update(start // batch_size + 1)
            all_logits = torch.cat(parts)
            labels = torch.from_numpy(vy).to(dev)
            bce = float(F.binary_cross_entropy_with_logits(all_logits, labels))
            metrics = binary_metrics(all_logits, labels)
        if not np.isfinite(bce):
            raise ValueError('Reachability validation loss is not finite; this epoch was not saved')
        net.reach_epochs = epoch
        net.reachability_trained = True
        net.reach_config = json.loads(str(data["metadata"].item()))
        record = {"epoch": epoch, "train": train_total / train_count,
                  "train_bce": train_total / train_count, "val_bce": bce,
                  **{"val_" + key: value for key, value in metrics.items()}}
        history.append(record)
        saved = save_drive(net, ckpt_path, net.motion_epochs, None,
                           validation_metric=('val_bce', bce), reach_metrics=record,
                           **epoch_metadata(opt, context))
        print(f"Reachability epoch {epoch}, training BCE {record['train_bce']:.4f}, validation BCE {bce:.4f}, accuracy {metrics['accuracy']:.3f}, recall {metrics['recall']}")
        publish(progress, kind='epoch', phase='reachability', done=len(history), total=epochs,
                metrics=record, checkpoint=saved, best_checkpoint=net.best_checkpoint)
    return {"ckpt": saved, "best_ckpt": net.best_checkpoint, "history": history, "positive": int(y.sum()),
            "negative": int((1 - y).sum()), "cache": dataset_dir or cache_path,
            'run_dir': str(Path(saved).parent), 'split': split}

