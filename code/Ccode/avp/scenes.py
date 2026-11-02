"""Target-free scenes and complete teacher-bound labels; existing directories are retained."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from avp.common import (Bay, Lot, Vehicle, D_MODEL, MAX_BAYS, MAX_OPS, LAYOUT_VERSION,
                        physics_vector, bay_tensors)
from avp.datasets import DatasetStore, file_hash, new_dataset
from avp.env import BACKEND, build_lot, build_vehicle, initial_state, render
from avp.environment_version import environment_id, source_fingerprint
from avp.tasks import check_cancel, publish
from avp.devices import fork_device_rng
from avp.training import check_training_seeds
from avp.deployment import sampling_metadata

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / 'training_datasets'
JSON_CAPACITY = 32768


def pack_scene(lot, vehicle):
    text = json.dumps({'lot': asdict(lot), 'vehicle': asdict(vehicle)}, sort_keys=True)
    if len(text) > JSON_CAPACITY:
        raise ValueError('Scene exceeds serialization capacity; no data was truncated')
    return text


def unpack_scene(text):
    data = json.loads(str(text))
    lot = data['lot']
    lot['bays'] = [Bay(**bay) for bay in lot['bays']]
    lot['entrance_mid'], lot['exit_mid'] = tuple(lot['entrance_mid']), tuple(lot['exit_mid'])
    return Lot(**lot), Vehicle(**data['vehicle'])


def generate_scenes(n_lots=1000, vehicles_per_lot=3, batch_size=16, seed0=1_000_000,
                    output_parent=DATA_ROOT, resume=None, progress=None, cancel=None):
    if n_lots < 2 or vehicles_per_lot < 1 or batch_size < 1:
        raise ValueError('At least two lots are required; vehicle count and save batch must be positive')
    config = {'n_lots': n_lots, 'vehicles_per_lot': vehicles_per_lot,
              'n_rows': n_lots * vehicles_per_lot, 'seed0': seed0,
              'backend': BACKEND, 'environment_id': environment_id(),
              'layout_version': LAYOUT_VERSION,
              'generator_id': source_fingerprint(__file__), 'format': 1}
    if resume:
        writer = DatasetStore.open(resume, kind='scenes', allow_incomplete=True)
        config = writer.manifest['config']
        if (config['environment_id'] != environment_id() or config['backend'] != BACKEND
                or config.get('generator_id') != source_fingerprint(__file__)):
            raise ValueError('Environment changed; create a new scene dataset')
        n_lots, vehicles_per_lot, seed0 = (config[key] for key in ('n_lots', 'vehicles_per_lot', 'seed0'))
    else:
        check_training_seeds(np.arange(seed0, seed0 + n_lots * vehicles_per_lot, dtype=np.int64))
        writer = new_dataset(output_parent, 'scenes', config)
    publish(progress, kind='dataset', phase='scenes', path=str(writer.path))
    if writer.manifest['complete']:
        return str(writer.path)
    columns = {key: [] for key in ('photo', 'physics', 'bay_feat', 'bay_patch', 'mask',
                                   'scene_json', 'scene_seed', 'vehicle_seed', 'seed')}
    numpy_state = np.random.get_state()
    cached_seed, cached_lot = None, None
    try:
        for row in range(writer.rows, config['n_rows']):
            check_cancel(cancel)
            scene_seed = seed0 + row // vehicles_per_lot
            vehicle_seed = seed0 + 10_000_000 + row
            if cached_seed != scene_seed:
                np.random.seed(scene_seed)
                cached_lot, cached_seed = build_lot(), scene_seed
            lot = cached_lot
            np.random.seed(vehicle_seed)
            vehicle = build_vehicle()
            features, patches, mask = bay_tensors(lot)
            photo = render(lot, vehicle, initial_state(lot, vehicle), None)
            values = (photo, physics_vector(vehicle), features, patches, mask,
                      pack_scene(lot, vehicle), np.int64(scene_seed), np.int64(vehicle_seed), np.int64(seed0 + row))
            for key, value in zip(columns, values):
                columns[key].append(value)
            if len(columns['seed']) >= batch_size or row + 1 == config['n_rows']:
                arrays = {key: (np.asarray(values, dtype=f'U{JSON_CAPACITY}') if key == 'scene_json'
                                else np.stack(values)) for key, values in columns.items()}
                writer.append(arrays, progress={'next_row': row + 1})
                for values in columns.values():
                    values.clear()
                publish(progress, kind='progress', phase='scenes', done=writer.rows,
                        total=config['n_rows'], path=str(writer.path), preview=photo, physical=physics_vector(vehicle))
    finally:
        np.random.set_state(numpy_state)
    writer.finish()
    return str(writer.path)


def expert_policy_id():
    files = ['Bcode/expert.py', 'Bcode/planning.py']
    text = environment_id() + ''.join(source_fingerprint(ROOT / name) for name in files)
    return 'expert:' + hashlib.sha256(text.encode()).hexdigest()


def expert_episode(lot, vehicle, bay_index, planning=None):
    from Bcode.expert import ExpertDependencies, expert_drive as run_expert
    from avp.env import collides, arrived, transition_collides
    deps = ExpertDependencies(initial_state, collides, arrived, transition_collides)
    return run_expert(lot, vehicle, bay_index, deps=deps, _planning=planning)


def label_scenes(source, *, teacher='driver', drive_ckpt=None, n=16, max_ops=MAX_OPS,
                 device='cpu', output_parent=DATA_ROOT, progress=None, cancel=None,
                 random_seed=0):
    """Cache by scene dataset and teacher fingerprint; attempt every free bay without labeling untried bays as failures."""
    from avp.drive_net import load_drive, drive
    from avp.simulation import policy_id
    if teacher not in ('driver', 'expert') or n < 1 or not 1 <= max_ops <= MAX_OPS:
        raise ValueError(f'Teacher must be driver/expert; candidates must be positive and operations 1–{MAX_OPS}')
    scene_store = DatasetStore.open(source, kind='scenes')
    source_config = scene_store.manifest['config']
    if source_config['environment_id'] != environment_id() or source_config['backend'] != BACKEND:
        raise ValueError('Scene dataset belongs to a different environment version; regenerate it')
    scenes = scene_store.data()
    check_training_seeds(np.asarray(scenes['scene_seed']))
    driver = None
    if teacher == 'driver':
        if not drive_ckpt:
            raise ValueError('A neural teacher requires trained driving weights')
        driver = load_drive(drive_ckpt, torch.device(device))
        if not driver.motion_trained:
            raise ValueError('Driving motion has not been trained')
        if driver.ppo_validated is False:
            raise ValueError('PPO checkpoint failed its validation gate; select an accepted best checkpoint or the pretrained policy')
        driver.eval()
    config = {'teacher': teacher, 'policy_id': policy_id(driver) if driver is not None else expert_policy_id(),
              'backend': BACKEND, 'environment_id': environment_id(), 'source_dataset_id': scenes.dataset_id,
              'n_lots': source_config['n_lots'], 'n_rows': len(scenes['seed']),
              'n': n if teacher == 'driver' else 1, 'max_ops': max_ops if teacher == 'driver' else MAX_OPS,
              'random_seed': random_seed, 'format': 4, 'rng_policy': 'per_scene_vehicle_v1'}
    config['generator_id'] = source_fingerprint(__file__)
    config.update(sampling_metadata())
    writer = None
    # Match all metadata to avoid reusing energy or success labels from another driving policy.
    for manifest_path in sorted(Path(output_parent).glob('selection_*/manifest.json')):
        candidate = json.loads(manifest_path.read_text(encoding='utf-8'))
        if candidate.get('config') == config:
            writer = DatasetStore.open(manifest_path.parent, kind='selection', allow_incomplete=True)
            if writer.manifest['complete']:
                break
    if writer is None:
        writer = new_dataset(output_parent, 'selection', config)
    publish(progress, kind='dataset', phase='labels', path=str(writer.path))
    if writer.manifest['complete']:
        return str(writer.path)
    dev = next(driver.parameters()).device if driver is not None else torch.device('cpu')
    with fork_device_rng(dev), torch.no_grad():
        for row in range(writer.rows, len(scenes['seed'])):
            check_cancel(cancel)
            lot, vehicle = unpack_scene(scenes['scene_json'][row])
            state = initial_state(lot, vehicle)
            mask = np.asarray(scenes['mask'][row])
            costs = np.full(MAX_BAYS, np.inf, dtype=np.float32)
            memories = np.zeros((MAX_BAYS, D_MODEL), dtype=np.float32)
            planning = None
            if teacher == 'expert' and BACKEND == 'real':
                from Bcode.expert import _make_grid
                try:
                    planning = (state, _make_grid(lot, vehicle, state))
                except ValueError:
                    planning = False
            for index in np.flatnonzero(mask):
                check_cancel(cancel)
                index = int(index)
                if driver is not None:
                    torch.manual_seed(random_seed + int(scenes['vehicle_seed'][row]) + index)
                    photo = torch.from_numpy(render(lot, vehicle, state, index))[None].to(dev)
                    phys = torch.from_numpy(physics_vector(vehicle))[None].to(dev)
                    encoded = driver.encode(photo, phys)
                    memories[index] = encoded[0, 0].cpu().numpy()
                    result = drive(lot, vehicle, index, n=n, max_ops=max_ops, net=driver, cancel=cancel,
                                   encoded_memory=encoded)
                    energy = result.energy if result.arrived and not result.collided else None
                else:
                    episode = expert_episode(lot, vehicle, index, planning) if planning is not False else None
                    energy = episode.energy if episode is not None else None
                if energy is not None:
                    if not np.isfinite(energy):
                        raise ValueError('Simulated energy is not finite')
                    costs[index] = energy
                publish(progress, kind='status', phase='labels',
                        text=f'Labeling scene {row+1}/{len(scenes["seed"])}; bay {index+1}/{len(lot.bays)}')
            arrays = {key: np.asarray(scenes[key][row])[None] for key in (
                'photo', 'physics', 'bay_feat', 'bay_patch', 'mask', 'seed', 'scene_seed', 'vehicle_seed')}
            arrays.update(cost=costs[None], reach_features=memories[None], attempted=mask[None].copy())
            writer.append(arrays, progress={'next_row': row + 1})
            publish(progress, kind='progress', phase='labels', done=row+1, total=len(scenes['seed']),
                    preview=arrays['photo'][0], physical=arrays['physics'][0], path=str(writer.path))
    writer.finish()
    return str(writer.path)


def dataset_summary(path):
    from avp.training import training_split
    store = DatasetStore.open(path)
    data = store.data()
    _, _, split = training_split(data)
    return {'dataset_kind': store.manifest['kind'], 'rows': store.rows, 'dataset_id': data.dataset_id,
            'path': str(store.path.resolve()), **split, 'preview': np.asarray(data['photo'][0]),
            'physical': np.asarray(data['physics'][0])}
