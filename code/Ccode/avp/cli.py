"""Unified interactive entry point; explicitly choose weights and datasets, keeping generation separate from training."""

import argparse
from pathlib import Path

from avp.checkpoints import C_ROOT, MODEL_DIR, prompt_checkpoint, resolve_checkpoint
from avp.common import MAX_OPS, MAX_BAYS
from avp.devices import DEVICE_CHOICES, resolve_device


def parser():
    result = argparse.ArgumentParser(description='Generate sharded samples, then train driving motion, driving reachability, and energy selection')
    result.add_argument('command', nargs='?', choices=('make-motion', 'train-drive', 'train-ppo', 'calibrate', 'train-select', 'run', 'evaluate'))
    result.add_argument('--dataset-dir', help='Complete training dataset directory')
    result.add_argument('--weights', help='Resume checkpoint; none starts training from scratch')
    result.add_argument('--drive-weights', help='Frozen driving weights used for selection training')
    result.add_argument('--teacher', choices=('driver', 'expert'), default='driver')
    result.add_argument('--transfer', action='store_true', help='Allow transferring selection parameters when changing teachers')
    result.add_argument('--models-dir', default=str(MODEL_DIR), help='Checkpoint parent; each training run creates a new subdirectory')
    result.add_argument('--dataset-root', default=str(C_ROOT.parent / 'training_datasets'))
    result.add_argument('--data', help='Legacy option: training requires a directory; prefer --dataset-dir')
    result.add_argument('--epochs', type=int)
    result.add_argument('--reach-epochs', type=int, default=5)
    result.add_argument('--batch-size', type=int)
    result.add_argument('--samples', type=int, default=4000)
    result.add_argument('--workers', type=int, default=2)
    result.add_argument('--candidates', type=int, default=16)
    result.add_argument('--max-ops', type=int, default=MAX_OPS)
    result.add_argument('--bay-attempts', type=int, default=3, help='Maximum ranked bays to try; each uses its own calibrated candidate budget')
    result.add_argument('--seed', type=int, default=0)
    result.add_argument('--device', choices=DEVICE_CHOICES)
    result.add_argument('--threshold', type=float, default=.5)
    result.add_argument('--gif')
    result.add_argument('--episodes-per-epoch', type=int, default=128)
    result.add_argument('--ppo-updates', type=int, default=4)
    result.add_argument('--validation-episodes', type=int, default=64)
    result.add_argument('--rollout-batch', type=int, default=8, help='Parallel neural inference batch for PPO simulation, separate from optimizer trajectory batch')
    result.add_argument('--ppo-lr', type=float, default=1e-5)
    result.add_argument('--min-success-rate', type=float, default=.8)
    return result


def weights_input(value, label, required=False):
    if value is None:
        return prompt_checkpoint(label, required=required)
    if value.strip().lower() in ('', 'none', 'new', 'n', 'no'):
        if required:
            raise ValueError(f'This stage requires trained {label} weights')
        return None
    return str(resolve_checkpoint(value.strip().strip('"').strip("'")))


def dataset_input(value=None):
    while True:
        raw = value if value is not None else input('Enter the training dataset directory: ')
        path = Path(raw.strip().strip('"').strip("'")).expanduser()
        if raw.strip() and path.is_dir():
            return str(path.resolve())
        if value is not None:
            raise ValueError('Training accepts a dataset directory containing manifest.json, not an individual npz file')
        print('Directory not found; try again.')


def main(argv=None):
    args = parser().parse_args(argv)
    for name in ('epochs', 'reach_epochs', 'batch_size', 'samples', 'workers', 'candidates'):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise SystemExit(f'{name} must be positive')
    if not 1 <= args.max_ops <= MAX_OPS or not 0 <= args.threshold <= 1:
        raise SystemExit(f'max-ops must be 1–{MAX_OPS} and threshold must be 0–1')
    if not 1 <= args.bay_attempts <= MAX_BAYS:
        raise SystemExit(f'bay-attempts must be 1–{MAX_BAYS}')
    if args.command is None:
        print('1 Train driving motion\n2 Train energy selection\n3 Run one parking episode\n4 Evaluate\n5 Train driving reachability\n6 Generate motion samples\n7 PPO energy fine-tuning')
        args.command = {'1':'train-drive', '2':'train-select', '3':'run', '4':'evaluate',
                        '5':'calibrate', '6':'make-motion', '7':'train-ppo'}.get(input('Choose an option: ').strip())
        if args.command is None:
            raise SystemExit('Invalid selection')
    try:
        if args.command == 'make-motion':
            if args.data is not None:
                raise ValueError('To retain existing samples, use training_dataset_gen.py or choose a parent with --dataset-root')
            from avp.dataset_gen import generate_motion_dataset
            result = generate_motion_dataset(args.samples, batch_size=args.batch_size or 32,
                                              seed0=args.seed, workers=args.workers,
                                              output_parent=args.dataset_root)
        elif args.command == 'train-drive':
            resume = weights_input(args.weights, 'driving')
            folder = dataset_input(args.dataset_dir or args.data)
            from avp.drive_net import train_drive
            result = train_drive(folder, epochs=args.epochs or 30, batch_size=args.batch_size or 16,
                                 device=args.device, resume=resume, random_seed=args.seed,
                                 ckpt_path=str(Path(args.models_dir) / 'drive.pt'))
            print('Motion training complete. Generate selection labels with training_dataset_gen.py, then train reachability and energy selection.')
        elif args.command == 'train-ppo':
            from avp.ppo import train_ppo
            weights = weights_input(args.weights, 'pretrained driving', required=True)
            result = train_ppo(weights, dataset_input(args.dataset_dir or args.data),
                    epochs=args.epochs or 10, episodes_per_epoch=args.episodes_per_epoch,
                    update_epochs=args.ppo_updates, validation_episodes=args.validation_episodes,
                    rollout_batch=args.rollout_batch,
                    batch_size=args.batch_size or 2, max_ops=args.max_ops, lr=args.ppo_lr,
                    min_success_rate=args.min_success_rate, device=args.device, random_seed=args.seed,
                    ckpt_path=str(Path(args.models_dir)/'drive.pt'))
        elif args.command == 'calibrate':
            weights = weights_input(args.weights, 'driving', required=True)
            folder = dataset_input(args.dataset_dir or args.data)
            from avp.simulation import train_drive_reachability
            result = train_drive_reachability(weights, dataset_dir=folder,
                       epochs=args.epochs or args.reach_epochs, batch_size=args.batch_size or 128,
                       device=args.device, ckpt_path=str(Path(args.models_dir) / 'drive.pt'), random_seed=args.seed)
        elif args.command == 'train-select':
            driver = weights_input(args.drive_weights, 'trained driving', required=True) if args.teacher == 'driver' else None
            resume = weights_input(args.weights, 'selection')
            folder = dataset_input(args.dataset_dir or args.data)
            from avp.select_net import train_select
            result = train_select(epochs=args.epochs or 20, batch_size=args.batch_size or 32,
                       drive_ckpt=driver, resume=resume, dataset_dir=folder,
                       ckpt_path=str(Path(args.models_dir) / 'select.pt'),
                       device=args.device, random_seed=args.seed, teacher=args.teacher, transfer=args.transfer)
            # The trainer records teacher provenance; expert data does not require driving weights.
        else:
            drive_path = prompt_checkpoint('driving', required=True)
            select_path = prompt_checkpoint('selection', required=True)
            from avp.drive_net import load_drive
            from avp.select_net import load_select
            from avp.run import evaluate, run_once
            import torch
            dev = resolve_device(args.device or 'cpu')
            driver, selector = load_drive(drive_path, dev), load_select(select_path, dev)
            if args.command == 'run':
                result = run_once(seed=args.seed, n=args.candidates, gif=args.gif,
                         max_ops=args.max_ops, drive_net=driver, select_net=selector,
                         reach_threshold=args.threshold, bay_attempts=args.bay_attempts)
            else:
                result = evaluate(n=args.candidates, max_ops=args.max_ops, drive_net=driver,
                                  select_net=selector, reach_threshold=args.threshold, bay_attempts=args.bay_attempts)
        print(result)
        return result
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f'Action incomplete: {exc}') from exc


if __name__ == '__main__':
    main()
