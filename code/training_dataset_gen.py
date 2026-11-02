"""Create a new dataset directory or explicitly resume a committed generation task."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Ccode'))

from avp.common import MAX_OPS
from avp.devices import DEVICE_CHOICES, resolve_device

def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate sharded samples with 18 vehicle features; existing datasets are retained')
    parser.add_argument('--kind', choices=('motion', 'scenes', 'selection'))
    parser.add_argument('--vehicles-per-lot', type=int, default=3)
    parser.add_argument('--source', help='Raw selection-scene directory to label with the selected teacher')
    parser.add_argument('--teacher', choices=('driver', 'expert'), default='driver')
    parser.add_argument('--samples', type=int, help='Motion sample count; default 4000')
    parser.add_argument('--lots', type=int, help='Parking lots: default 1000 for raw scenes, 3000 for direct simulation')
    parser.add_argument('--batch-size', type=int, help='Rows per save; default 32 motion samples or 1 simulation lot')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, help='Initial motion seed; default 0')
    parser.add_argument('--sim-seed', type=int, help='Initial simulation lot seed; default 1000000')
    parser.add_argument('--random-seed', type=int, help='Simulation sampling seed; default 0')
    parser.add_argument('--candidates', type=int, help='Candidates per bay; default 16')
    parser.add_argument('--max-ops', type=int, help=f'Maximum operations per candidate; default {MAX_OPS}')
    parser.add_argument('--weights', help='Trained driving weights, required only for neural selection simulation')
    parser.add_argument('--device', choices=DEVICE_CHOICES, default='cpu')
    parser.add_argument('--output-parent', default=str(ROOT / 'training_datasets'))
    parser.add_argument('--resume', help='Existing sharded dataset; only this option resumes a previous generation task')
    args = parser.parse_args(argv)
    try:
        saved_config = None
        if args.resume:
            manifest = json.loads((Path(args.resume) / 'manifest.json').read_text(encoding='utf-8-sig'))
            if args.kind is not None and args.kind != manifest['kind']:
                raise ValueError('Resume directory has a different dataset kind')
            args.kind, saved_config = manifest['kind'], manifest['config']
        if args.kind is None:
            answer = input('Dataset type [1 motion / 2 selection simulation / 3 raw selection scenes]: ').strip()
            args.kind = {'1': 'motion', '2': 'selection', '3': 'scenes'}.get(answer)
            if args.kind is None:
                raise ValueError('Choose 1, 2, or 3')
        if args.workers < 1 or (args.batch_size is not None and args.batch_size < 1):
            raise ValueError('Worker count and save batch must be positive')
        if args.kind == 'motion':
            from avp.dataset_gen import generate_motion_dataset
            if saved_config:
                if args.samples is not None and args.samples != saved_config['n_episodes']:
                    raise ValueError('Cannot change the original sample count while resuming')
                if args.seed is not None and args.seed != saved_config['seed0']:
                    raise ValueError('Cannot change seeds while resuming')
            path = generate_motion_dataset(n_episodes=args.samples if args.samples is not None else 4000,
                    batch_size=args.batch_size or 32, seed0=args.seed or 0, workers=args.workers,
                    output_parent=args.output_parent, resume=args.resume)
        elif args.kind == 'scenes':
            from avp.scenes import generate_scenes
            path = generate_scenes(args.lots or 1000, args.vehicles_per_lot, args.batch_size or 16,
                      args.sim_seed if args.sim_seed is not None else 1_000_000,
                      args.output_parent, args.resume)
        elif args.source:
            from avp.scenes import label_scenes
            path = label_scenes(args.source, teacher=args.teacher, drive_ckpt=args.weights,
                      n=args.candidates or 16, max_ops=args.max_ops if args.max_ops is not None else MAX_OPS, device=args.device,
                      output_parent=args.output_parent, random_seed=args.random_seed or 0)
        else:
            if args.teacher == 'expert':
                raise ValueError('For expert labels, generate --kind scenes first, then use --kind selection --source SCENE_DIRECTORY --teacher expert')
            import torch
            from avp.checkpoints import prompt_checkpoint
            from avp.drive_net import load_drive
            from avp.simulation import collect_simulations, simulation_config
            from avp.datasets import new_dataset
            weights = args.weights or prompt_checkpoint('trained driving', required=True)
            model = load_drive(weights, resolve_device(args.device))
            if not model.motion_trained:
                raise ValueError('Complete driving motion training first')
            defaults = {'n_lots': 3000, 'seed0': 1_000_000, 'n': 16, 'max_ops': MAX_OPS, 'random_seed': 0}
            supplied = {'n_lots': args.lots, 'seed0': args.sim_seed, 'n': args.candidates,
                        'max_ops': args.max_ops, 'random_seed': args.random_seed}
            values = {}
            for key, value in supplied.items():
                if saved_config is not None and value is not None and value != saved_config[key]:
                    raise ValueError(f'Cannot change while resuming: {key}')
                values[key] = value if value is not None else (saved_config[key] if saved_config else defaults[key])
            if values['n_lots'] < 2 or values['n'] < 1 or not 1 <= values['max_ops'] <= MAX_OPS:
                raise ValueError(f'At least two lots are required; candidates must be positive and maximum operations 1–{MAX_OPS}')
            if args.resume:
                path = args.resume
            else:
                config = simulation_config(model, values['n_lots'], values['seed0'], values['n'], values['max_ops'], values['random_seed'])
                path = str(new_dataset(args.output_parent, 'selection', config).path)
            print(f'Dataset directory: {path}', flush=True)
            collect_simulations(model, **values, dataset_dir=path, save_every=args.batch_size or 1)
        print(f'Generation complete; use this dataset directory for training: {path}', flush=True)
        return str(path)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f'Generation incomplete: {exc}') from exc


if __name__ == '__main__':
    main()
