"""Independent GUI worker entry point; the window does not import training models or run inference on its main thread."""

import json
import sys
import time
import traceback
from pathlib import Path

from avp.common import MAX_OPS
from avp.devices import resolve_device
from avp.tasks import TaskCancelled, check_cancel


class QueueLog:
    def __init__(self, emit):
        self.emit, self.buffer = emit, ''

    def write(self, value):
        self.buffer += value
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            if line.strip():
                self.emit({'kind': 'log', 'text': line[-4000:]})
        return len(value)

    def flush(self):
        pass


def labels_for(path, config, emit, cancelled):
    from avp.datasets import DatasetStore
    from avp.scenes import label_scenes
    store = DatasetStore.open(path)
    if store.manifest['kind'] == 'selection':
        return str(store.path)
    if store.manifest['kind'] != 'scenes':
        raise ValueError('Select a scene dataset or complete simulation-label directory')
    return label_scenes(path, teacher=config.get('teacher', 'driver'), drive_ckpt=config.get('drive_weights'),
                        n=config.get('candidates', 16), max_ops=config.get('max_ops', MAX_OPS),
                        output_parent=config['dataset_root'], device=config.get('device', 'cpu'),
                        progress=emit, cancel=cancelled, random_seed=config.get('seed', 0))


def run_job(action, config, emit, cancelled, acknowledge=None):
    import torch
    config = dict(config)
    torch.set_num_threads(config.get('threads', 2))
    if 'device' in config:
        expert_only = action == 'demo' and config.get('mode') == 'expert' and not config.get('select_weights')
        device = torch.device('cpu') if expert_only else resolve_device(config['device'])
        config['device'] = str(device)
        name = 'CPU' if device.type == 'cpu' else getattr(torch, device.type).get_device_name(device)
        emit({'kind': 'log', 'text': f'Compute device: {device} ({name})'})
        if expert_only:
            emit({'kind': 'log', 'text': 'Expert-only demo uses CPU; Device applies when a neural model is loaded.'})
    from avp.tasks import publish
    if action == 'motion':
        from avp.dataset_gen import generate_motion_dataset
        return {'dataset': generate_motion_dataset(config['count'], batch_size=config['save_batch'],
                   seed0=config['seed'], workers=config['workers'], output_parent=config['dataset_root'],
                   resume=config.get('resume'), progress=emit, cancel=cancelled)}
    if action == 'scenes':
        from avp.scenes import generate_scenes
        return {'dataset': generate_scenes(config['count'], config['vehicles'], config['save_batch'],
                   config['seed'], config['dataset_root'], config.get('resume'), emit, cancelled)}
    if action == 'inspect':
        from avp.scenes import dataset_summary
        summary = dataset_summary(config['dataset'])
        publish(emit, kind='dataset_info', **summary)
        return {key: value for key, value in summary.items() if key not in ('preview', 'physical')}
    if action == 'preview':
        import numpy as np
        from dataclasses import asdict
        from avp.env import build_lot, build_vehicle, render, initial_state
        np.random.seed(config.get('seed', 0))
        lot, vehicle = build_lot(), build_vehicle()
        target = next((i for i, bay in enumerate(lot.bays) if not bay.occupied), None) if config.get('target') else None
        publish(emit, kind='preview', preview=render(lot, vehicle, initial_state(lot, vehicle), target),
                vehicle=asdict(vehicle), target=target)
        return {'seed': config.get('seed', 0)}
    if action == 'drive':
        from avp.checkpoints import new_training_run
        from avp.drive_net import train_drive
        from avp.simulation import train_drive_reachability
        stage = config['stage']
        result = {}
        weights = config.get('weights')
        output = new_training_run(config['models_dir'], 'drive')
        result['run_dir'] = str(output)
        publish(emit, kind='training_run', phase='drive', path=str(output))
        if stage in ('motion', 'both'):
            result['motion'] = train_drive(config['motion_dataset'], epochs=config['epochs'],
                    batch_size=config['batch_size'], device=config['device'], resume=weights,
                    ckpt_path=str(output / 'drive.pt'), random_seed=config['seed'],
                    progress=emit, cancel=cancelled, run_root=output)
            weights = result['motion']['best_ckpt']
        if stage == 'ppo':
            from avp.ppo import train_ppo
            result['ppo'] = train_ppo(weights, config['ppo_dataset'], epochs=config['ppo_epochs'],
                    episodes_per_epoch=config['ppo_episodes'], update_epochs=config['ppo_updates'],
                    batch_size=config['ppo_batch'], validation_episodes=config['ppo_validation'],
                    rollout_batch=config.get('ppo_rollout_batch', 8),
                    max_ops=config['max_ops'], lr=config['ppo_lr'], min_success_rate=config['ppo_min_success'],
                    device=config['device'], random_seed=config['seed'], ckpt_path=str(output/'drive.pt'),
                    progress=emit, cancel=cancelled, run_root=output)
            weights = result['ppo']['best_ckpt']
            result['warning'] = result['ppo']['warning']
        if stage in ('reachability', 'both'):
            check_cancel(cancelled)
            if not weights:
                raise ValueError('The reachability stage requires driving motion weights')
            label_config = {**config, 'teacher': 'driver', 'drive_weights': weights}
            labels = labels_for(config['reach_dataset'], label_config, emit, cancelled)
            result['reachability'] = train_drive_reachability(weights, dataset_dir=labels,
                    epochs=config['reach_epochs'], batch_size=config['reach_batch'], device=config['device'],
                    ckpt_path=str(output / 'drive.pt'), random_seed=config['seed'],
                    progress=emit, cancel=cancelled, run_root=output)
            result['labels'] = labels
            weights = result['reachability']['best_ckpt']
        result['best_ckpt'] = weights
        return result
    if action == 'selection':
        from avp.select_net import train_select
        labels = labels_for(config['dataset'], config, emit, cancelled)
        result = train_select(drive_ckpt=config.get('drive_weights'), dataset_dir=labels,
                  teacher=config['teacher'], resume=config.get('weights'), transfer=config.get('transfer', False),
                  epochs=config['epochs'], batch_size=config['batch_size'], device=config['device'],
                  ckpt_path=str(Path(config['models_dir']) / 'select.pt'), random_seed=config['seed'],
                  progress=emit, cancel=cancelled)
        result['labels'] = labels
        return result
    if action == 'demo':
        from avp.drive_net import load_drive
        from avp.select_net import load_select
        from avp.demo import DemoSession, plan_event
        driver = load_drive(config['drive_weights'], config['device']) if config['mode'] == 'driver' else None
        selector = load_select(config['select_weights'], config['device']) if config.get('select_weights') else None
        torch.manual_seed(config['seed'])
        session = DemoSession(config['seed'], config['count'], config['mode'], driver, selector)
        for _ in range(config['count']):
            check_cancel(cancelled)
            plan = session.plan_next(config['candidates'], config['max_ops'], config['threshold'], emit, cancelled,
                                     bay_attempts=config.get('bay_attempts', 3))
            if acknowledge is not None:
                acknowledge.clear()
            emit(plan_event(plan))
            if acknowledge is not None:
                while not acknowledge.wait(.1):
                    check_cancel(cancelled)
            check_cancel(cancelled)
            record = session.commit(plan)
            summary = session.energy_summary()
            publish(emit, kind='demo_committed', done=session.index, total=config['count'],
                    successes=summary['successes'], energy_record=record,
                    total_energy_kJ=summary['total_energy_kJ'], total_energy_Wh=summary['total_energy_Wh'],
                    preview=session.background(plan.vehicle))
        return {'mode': config['mode'], **session.energy_summary()}
    raise ValueError('Unknown task')


def worker_main(action, config, events, cancel_event, acknowledge):
    def emit(event):
        events.put(event)
    previous_stdout, previous_stderr = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = QueueLog(emit)
    try:
        emit({'kind': 'status', 'text': 'Loading compute components…'})
        result = run_job(action, config, emit, cancel_event.is_set, acknowledge)
        emit({'kind': 'completed', 'result': result})
    except TaskCancelled as exc:
        emit({'kind': 'cancelled', 'text': str(exc)})
    except Exception as exc:
        emit({'kind': 'log', 'text': traceback.format_exc()})
        emit({'kind': 'error', 'text': str(exc)})
    finally:
        sys.stdout, sys.stderr = previous_stdout, previous_stderr


class JobController:
    def __init__(self):
        import multiprocessing
        self.context = multiprocessing.get_context('spawn')
        self.process = self.events = self.cancel_event = self.acknowledge = None

    @property
    def running(self):
        return self.process is not None and self.process.is_alive()

    def start(self, action, config):
        if self.running:
            raise RuntimeError('The current task has not finished')
        self.dispose()
        self.events = self.context.Queue()
        self.cancel_event, self.acknowledge = self.context.Event(), self.context.Event()
        self.process = self.context.Process(target=worker_main,
                    args=(action, config, self.events, self.cancel_event, self.acknowledge))
        self.process.start()

    def cancel(self):
        if self.cancel_event is not None:
            self.cancel_event.set()

    def dispose(self):
        if self.process is not None and not self.process.is_alive():
            self.process.join(timeout=0)
            self.process.close()
            self.process = None
        if self.events is not None and self.process is None:
            self.events.close()
            self.events = None
