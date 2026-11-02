"""Numbered checkpoints, bounded retention, and startup weight selection; output defaults to Ccode."""

from pathlib import Path
from datetime import datetime
import re
import math
import uuid

import torch
from avp.devices import cpu_payload
from avp.reports import append_history

C_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = C_ROOT / "models"
RECENT_CHECKPOINTS = 5


def new_training_run(parent, phase):
    """Allocate a unique directory for one training invocation, including resumes."""
    parent = Path(parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        name = f'{phase}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}'
        directory = parent / name
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            continue


def training_checkpoint(base, phase, *, run_root=None, progress=None):
    """Group stages under a fresh run root, or allocate a standalone training run."""
    base = Path(base).expanduser()
    if run_root is None:
        directory = new_training_run(base.parent, phase)
    else:
        directory = Path(run_root).expanduser().resolve() / phase
        directory.mkdir(parents=True, exist_ok=False)
    path = directory / base.name
    if progress is None:
        print(f'Training output directory: {directory}', flush=True)
    else:
        progress({'kind': 'training_run', 'phase': phase, 'path': str(directory)})
    return str(path)


def series_files(base) -> list[Path]:
    base = Path(base)
    pattern = re.compile(re.escape(base.stem) + r"_(\d+)\.pt$")
    found = [(int(match.group(1)), path) for path in base.parent.glob(base.stem + "_*.pt")
             if (match := pattern.fullmatch(path.name))]
    return [path for _, path in sorted(found)]


def save_numbered(base, payload: dict) -> str:
    """Keep the latest five files per model series; prune only after a successful save."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    files = series_files(base)
    previous = int(files[-1].stem.rsplit("_", 1)[1]) if files else 0
    number = max(previous, int(payload.get("checkpoint_number", 0))) + 1
    path = base.with_name(f"{base.stem}_{number:06d}.pt")
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(cpu_payload({**payload, "checkpoint_number": number}), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    for old in series_files(base)[:-RECENT_CHECKPOINTS]:
        old.unlink()
    return str(path)


def save_epoch(base, payload, *, metric=None, comparison_id=None):
    """Keep five recent checkpoints plus the lowest-validation-loss best for this run."""
    if metric is None:
        return save_numbered(base, payload), None
    name, score = metric
    score = float(score)
    if not math.isfinite(score):
        raise ValueError('Validation metric is not finite; cannot update the best checkpoint')
    payload = {**payload, 'comparison_id': comparison_id,
               'validation_metric': {'name': name, 'value': score, 'mode': 'min'}}
    saved = save_numbered(base, payload)
    base = Path(base)
    best = base.with_name(base.stem + '_best.pt')
    previous = read_checkpoint(best) if best.is_file() else None
    same_task = previous is not None and previous.get('comparison_id') == comparison_id
    old_metric = previous.get('validation_metric', {}) if same_task else {}
    better = old_metric.get('name') != name or score < old_metric.get('value', float('inf'))
    if better and payload.get('best_eligible', True):
        number = int(Path(saved).stem.rsplit('_', 1)[1])
        content = {**payload, 'checkpoint_number': number, 'comparison_id': comparison_id,
                   'validation_metric': {'name': name, 'value': score, 'mode': 'min'}}
        temporary = best.with_suffix('.pt.tmp')
        try:
            torch.save(cpu_payload(content), temporary)
            temporary.replace(best)
        finally:
            temporary.unlink(missing_ok=True)
    append_history(base, payload, saved)
    return saved, str(best) if best.is_file() else None


def training_state(resume, optimizer, phase, data_id, device='cpu'):
    """Restore optimizer and RNG state for the same task; reuse only model weights when data or stage changes."""
    checkpoint = read_checkpoint(resume, 'cpu') if resume else {}
    same_task = checkpoint.get('phase') == phase and checkpoint.get('data_id') == data_id
    training_id = checkpoint.get('training_id') if same_task else None
    if same_task and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        previous_device = checkpoint.get('training_device')
        current_device = next(parameter for group in optimizer.param_groups for parameter in group['params']).device
        if previous_device is not None:
            previous = torch.device(previous_device)
            if previous.type != current_device.type or (previous.index is not None and previous.index != current_device.index):
                print(f'Resuming on {current_device}; model and optimizer states transferred from {previous_device}.', flush=True)
        if 'torch_rng' in checkpoint:
            torch.set_rng_state(checkpoint['torch_rng'].cpu())
        active = torch.device(device).type
        states = checkpoint.get(active + '_rng') if active in ('cuda', 'xpu') else None
        backend = getattr(torch, active, None)
        if states and backend is not None and backend.is_available():
            for index, state in enumerate(states[:backend.device_count()]):
                backend.set_rng_state(state.cpu(), index)
    return {'phase': phase, 'data_id': data_id, 'training_id': training_id or uuid.uuid4().hex}


def epoch_metadata(optimizer, context):
    parameter = next(parameter for group in optimizer.param_groups for parameter in group['params'])
    device = parameter.device
    states = {name + '_rng': getattr(torch, name).get_rng_state_all() if device.type == name else []
              for name in ('cuda', 'xpu')}
    return {**context, 'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
            'training_device': str(device), **states}


def model_physics_metadata():
    from avp.common import PHYS_DIM, PHYSICS_SCHEMA_VERSION, PHYSICS_FEATURES, observation_metadata
    return {'phys_dim': PHYS_DIM, 'physics_schema': PHYSICS_SCHEMA_VERSION,
            'physics_features': list(PHYSICS_FEATURES), 'observation': observation_metadata()}


def check_model_physics(checkpoint):
    expected = model_physics_metadata()
    weight = checkpoint.get('model', {}).get('encoder.phys.weight')
    if weight is None or weight.ndim != 2 or weight.shape[1] != expected['phys_dim']:
        raise ValueError('Vehicle input now has 18 features; retain old 10-feature weights and retrain using new samples')
    if 'physics_features' in checkpoint and checkpoint['physics_features'] != expected['physics_features']:
        raise ValueError('Checkpoint vehicle-feature order differs from the current version')
    if 'physics_schema' in checkpoint and checkpoint['physics_schema'] != expected['physics_schema']:
        raise ValueError('Vehicle-feature version is incompatible')
    if checkpoint.get('observation') != expected['observation']:
        raise ValueError('Checkpoint start or imaging rules are incompatible: the front midpoint now aligns with the entrance; retrain using new samples')


def resolve_checkpoint(path) -> Path:
    """Prefer an exact file; drive.pt/select.pt may resolve to the latest numbered checkpoint."""
    path = Path(path).expanduser()
    if path.is_file():
        return path
    files = series_files(path)
    if files:
        return files[-1]
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def read_checkpoint(path, device="cpu") -> dict:
    checkpoint = torch.load(resolve_checkpoint(path), map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Weights must be a training checkpoint containing the model field")
    return checkpoint


def prompt_checkpoint(label: str, *, required: bool = False, input_fn=None):
    """Prompt at the interactive entry point; low-level training APIs do not block automated calls."""
    ask = input_fn or input
    while True:
        answer = ask(f"Load {label} model weights? [y/n]: ").strip().lower()
        if answer in ("y", "yes", "1"):
            while True:
                path = ask("Enter the checkpoint file path: ").strip().strip('"').strip("'")
                try:
                    return str(resolve_checkpoint(path))
                except FileNotFoundError as exc:
                    print(exc)
        elif answer in ("n", "no", "0"):
            if required:
                raise ValueError(f"This action requires trained {label} weights; complete that training first")
            return None
        else:
            print("Enter y/yes or n/no")
