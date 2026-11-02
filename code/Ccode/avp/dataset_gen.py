"""Generate expert motion samples in batches, saving seed cursors for both noise classes after each commit."""

from pathlib import Path

from Bcode.common import LAYOUT_VERSION, COLLISION_VERSION
from Bcode.samples import (_episode_rows, _indexed_motion_seed_worker, _is_training_seed,
                          _motion_seed, _worker_results)
from avp.datasets import DatasetStore, file_hash, new_dataset
from avp.env import BACKEND, arrived, build_lot, collides, initial_state, render, transition_collides
from avp.environment_version import environment_id, source_fingerprint
from avp.tasks import check_cancel, publish

ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / 'training_datasets'


def motion_dependencies():
    from Bcode.samples import SampleDependencies
    return SampleDependencies(build_lot, initial_state, collides, arrived, render, transition_collides)


def generate_motion_dataset(n_episodes=4000, batch_size=32, seed0=0, workers=2,
                            output_parent=DATASET_ROOT, resume=None, max_seed_attempts=None,
                            progress=None, cancel=None):
    if n_episodes < 1 or batch_size < 1 or workers < 1:
        raise ValueError('Sample count, save batch, and worker count must be positive')
    if max_seed_attempts is not None and max_seed_attempts < 1:
        raise ValueError('Maximum seed attempts must be positive')
    expert_id = ':'.join(source_fingerprint(path) for path in (
        ROOT / 'Bcode' / 'expert.py', ROOT / 'Bcode' / 'planning.py',
        ROOT / 'Bcode' / 'samples.py', Path(__file__)))
    if resume:
        store = DatasetStore.open(resume, kind='motion', allow_incomplete=True)
        config = store.manifest['config']
        if config['environment_id'] != environment_id() or config['expert_id'] != expert_id or config['backend'] != BACKEND:
            raise ValueError('Expert or environment changed; create a new directory instead of resuming the old dataset')
        n_episodes, seed0 = config['n_episodes'], config['seed0']
        max_seed_attempts = config['max_seed_attempts']
    else:
        max_seed_attempts = max_seed_attempts or max(100, n_episodes * 20)
        config = {'n_episodes': n_episodes, 'seed0': seed0, 'backend': BACKEND,
                  'layout_version': LAYOUT_VERSION,
                  'collision_version': COLLISION_VERSION,
                  'environment_id': environment_id(), 'expert_id': expert_id,
                  'noise': .15, 'max_seed_attempts': max_seed_attempts}
        store = new_dataset(output_parent, 'motion', config)
    print(f'Dataset directory: {store.path}', flush=True)
    publish(progress, kind='dataset', path=str(store.path), phase='motion')
    if store.manifest['complete']:
        return str(store.path)
    dependencies = motion_dependencies()
    cursors = {'clean_attempt': 0, 'noisy_attempt': 0, **store.manifest['progress']}

    def collect(noisy, count, attempt0):
        if not count:
            return [], attempt0
        tasks = ((attempt, seed0, noisy, dependencies) for attempt in range(attempt0, max_seed_attempts)
                 if _is_training_seed(_motion_seed(seed0, attempt, noisy)))
        stream = _worker_results(_indexed_motion_seed_worker, tasks, workers)
        found, next_attempt = [], attempt0
        try:
            for attempt, item in stream:
                check_cancel(cancel)
                next_attempt = attempt + 1
                if item is not None:
                    found.append(item)
                    if len(found) == count:
                        break
        finally:
            stream.close()
        if len(found) != count:
            raise RuntimeError('Not enough successful expert samples; committed batches are retained and generation can continue with --resume after investigation')
        return found, next_attempt

    while store.rows < n_episodes:
        check_cancel(cancel)
        flags = [bool(index % 2) for index in range(store.rows, min(store.rows + batch_size, n_episodes))]
        clean, clean_cursor = collect(False, flags.count(False), cursors['clean_attempt'])
        noisy, noisy_cursor = collect(True, flags.count(True), cursors['noisy_attempt'])
        clean, noisy = iter(clean), iter(noisy)
        rows = [next(noisy) if flag else next(clean) for flag in flags]
        batch = _episode_rows(rows, dependencies)
        cursors = {'clean_attempt': clean_cursor, 'noisy_attempt': noisy_cursor}
        store.append({name: getattr(batch, name) for name in batch.__dataclass_fields__}, progress=cursors)
        print(f'Saved {store.rows}/{n_episodes} motion samples in batches', flush=True)
        publish(progress, kind='progress', phase='motion', done=store.rows, total=n_episodes,
                preview=batch.photo[-1], physical=batch.physics[-1], path=str(store.path))
    store.finish()
    return str(store.path)
