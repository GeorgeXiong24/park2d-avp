"""Module 5: autoregressive operation generation from the initial image, selecting among candidates at deployment."""

from __future__ import annotations

import math
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from avp.checkpoints import (MODEL_DIR, read_checkpoint, save_epoch, training_state,
                             epoch_metadata, model_physics_metadata, check_model_physics, training_checkpoint)
from avp.datasets import data_identity, load_dataset, row_blocks
from avp.environment_version import environment_id
from avp.tasks import check_cancel, publish, ProgressMeter
from avp.reports import restore_history
from avp.devices import resolve_device

from avp.common import (
    BOS,
    D_FF,
    D_MODEL,
    DT_OP,
    END,
    LAYOUT_VERSION,
    COLLISION_VERSION,
    MAX_OPS,
    ENERGY_LOSS_WEIGHT,
    N_BINS,
    N_HEADS,
    N_LAYERS,
    N_OUT,
    N_TOKENS,
    PAD,
    SEQ_LEN,
    STATE_DIM,
    PHYS_DIM,
    Episode,
    Rollout,
    make_op,
    physics_vector,
    reference_power,
    state_features,
    observation_metadata,
)
from avp.env import arrived, collides, expert_drive, initial_state, render, step, transition_collides
from avp.vit import Encoder


def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.full((length, length), float("-inf"), device=device), diagonal=1)


class DriveNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.token = nn.Embedding(N_TOKENS, D_MODEL, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, D_MODEL))
        self.state = nn.Linear(STATE_DIM, D_MODEL)
        layer = nn.TransformerDecoderLayer(
            D_MODEL,
            N_HEADS,
            D_FF,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="relu",
        )
        self.decoder = nn.TransformerDecoder(layer, N_LAYERS)
        self.head = nn.Linear(D_MODEL, N_OUT)
        self.reach_head = nn.Sequential(nn.Linear(D_MODEL, 64), nn.ReLU(), nn.Linear(64, 1))
        self.motion_trained = False
        self.reachability_trained = False
        self.motion_epochs = 0
        self.reach_epochs = 0
        self.checkpoint_number = 0
        self.reach_config = None
        self.ppo_epochs = 0
        self.ppo_validated = None
        nn.init.trunc_normal_(self.pos, std=0.02)

    def encode(self, photo: torch.Tensor, physics: torch.Tensor) -> torch.Tensor:
        return self.encoder(photo, physics)

    def decode(self, memory: torch.Tensor, tokens: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        length = tokens.size(1)
        hidden = self.token(tokens) + self.pos[:, :length] + self.state(states)
        mask = _causal_mask(length, hidden.device)
        return self.head(self.decoder(hidden, memory, tgt_mask=mask))

    def forward(self, photo, physics, tokens, states) -> torch.Tensor:
        return self.decode(self.encode(photo, physics), tokens, states)

    def reach_logits(self, memory: torch.Tensor) -> torch.Tensor:
        return self.reach_head(memory[:, 0]).squeeze(-1)


def motion_loss(logits: torch.Tensor, tokens_out: torch.Tensor, energy9: torch.Tensor) -> torch.Tensor:
    """Cross-entropy targets expert actions; the energy term penalizes power bins consuming more than the expert step. END uses cross-entropy only."""
    ce = F.cross_entropy(logits.transpose(1, 2), tokens_out, ignore_index=-100)
    classes = torch.arange(END, device=logits.device)
    power_bins = torch.div(classes, N_BINS, rounding_mode="floor")
    candidate = energy9[:, :, power_bins]
    expert = tokens_out.clamp(0, END - 1)
    expert_bin = torch.div(expert, N_BINS, rounding_mode="floor").unsqueeze(-1)
    expert_energy = energy9.gather(2, expert_bin)
    excess = (candidate - expert_energy).clamp(min=0)
    probs = logits.softmax(dim=-1)[:, :, :END]
    per_step = (probs * excess).sum(dim=-1)
    valid = (tokens_out >= 0) & (tokens_out < END)
    if not bool(valid.any()):
        return ce
    return ce + ENERGY_LOSS_WEIGHT * per_step[valid].mean()


def save_drive(net: DriveNet, path: str, epoch: int, val_ce: float | None, **metadata) -> str:
    metric = metadata.pop('validation_metric', ('val_ce', val_ce) if val_ce is not None else None)
    context = ':'.join(str(metadata.get(key, 'manual')) for key in ('training_id', 'phase', 'data_id'))
    saved, best = save_epoch(path, {
        "kind": "drive", "model": net.state_dict(), "epoch": epoch, "val_ce": val_ce,
        "motion_trained": net.motion_trained, "reachability_trained": net.reachability_trained,
        "motion_epochs": net.motion_epochs, "reach_epochs": net.reach_epochs,
        "checkpoint_number": net.checkpoint_number, "reach_config": net.reach_config, **metadata,
        "ppo_epochs": net.ppo_epochs, "ppo_validated": net.ppo_validated,
        "environment_id": environment_id(),
        **model_physics_metadata(),
    }, metric=metric, comparison_id=context)
    net.best_checkpoint = best
    net.checkpoint_number = int(os.path.basename(saved).rsplit("_", 1)[1].split(".")[0])
    return saved


def load_drive(path: str, device: torch.device | None = None) -> DriveNet:
    device = resolve_device(device if device is not None else 'cpu')
    net = DriveNet()
    checkpoint = read_checkpoint(path, 'cpu')
    if checkpoint.get("kind", "drive") != "drive":
        raise ValueError("Select driving-model weights, not selection weights")
    check_model_physics(checkpoint)
    position = checkpoint['model'].get('pos')
    if position is not None and position.shape != net.pos.shape:
        raise ValueError(f'Driving checkpoint sequence length is incompatible with the {MAX_OPS}-operation model; '
                         'retain the old weights and retrain using newly generated motion samples')
    missing, unexpected = net.load_state_dict(checkpoint["model"], strict=False)
    # Legacy checkpoints may omit only the added reachability head; other structural mismatches remain errors.
    if unexpected or any(not key.startswith("reach_head.") for key in missing):
        raise ValueError(f"Driving checkpoint structure is incompatible: missing={missing}, unexpected={unexpected}")
    net.motion_trained = bool(checkpoint.get("motion_trained", checkpoint.get("epoch", 0) > 0))
    net.reachability_trained = (bool(checkpoint.get("reachability_trained", False)) and not missing
                               and checkpoint.get("environment_id") == environment_id())
    net.motion_epochs = int(checkpoint.get("motion_epochs", checkpoint.get("epoch", 0)))
    net.reach_epochs = int(checkpoint.get("reach_epochs", 0))
    net.checkpoint_number = int(checkpoint.get("checkpoint_number", 0))
    net.reach_config = checkpoint.get("reach_config")
    net.ppo_epochs = int(checkpoint.get('ppo_epochs', 0))
    net.ppo_validated = checkpoint.get('ppo_validated')
    return net.to(device)


def _batch_index(count: int, batch_size: int, seed: int):
    order = np.arange(count)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    for start in range(0, count, batch_size):
        yield order[start : start + batch_size]


def train_drive(
    motion_npz: str,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 3e-4,
    device: str | None = None,
    ckpt_path: str = str(MODEL_DIR / "drive.pt"),
    resume: str | None = None,
    random_seed: int = 0,
    progress=None,
    cancel=None,
    run_root=None,
) -> dict:
    """Teacher-forced training. motion_npz must contain photo, physics, tokens_in, tokens_out, states, energy9, and seed."""
    data = load_motion(motion_npz)
    dev = resolve_device(device)
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(random_seed)
    net = load_drive(resume, dev) if resume else DriveNet().to(dev)
    # Changing the driving policy invalidates old success probabilities; recalibration is required.
    net.reachability_trained = False
    net.reach_config = None
    net.ppo_epochs = 0
    net.ppo_validated = None
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    context = training_state(resume, opt, 'motion', data_identity(data), dev)
    ckpt_path = training_checkpoint(ckpt_path, 'motion', run_root=run_root, progress=progress)
    net.checkpoint_number = 0
    from avp.training import training_split
    train_index, val_index, split = training_split(data, ckpt_path, 'motion')
    publish(progress, kind='split', **split)
    history = []
    last_val = None
    start_epoch = net.motion_epochs
    restore_history(ckpt_path, resume, context, start_epoch, 'motion', progress)
    saved = None
    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        check_cancel(cancel)
        net.train()
        total, seen = 0.0, 0
        meter = ProgressMeter(progress, math.ceil(len(train_index) / batch_size), phase='motion', section='train',
                              epoch=epoch, epoch_done=epoch-start_epoch, epochs=epochs)
        for batch_number, index in enumerate(_batch_index(len(train_index), batch_size, seed=random_seed + epoch), 1):
            check_cancel(cancel)
            rows = train_index[index]
            loss = _loss_on_rows(net, data, rows, dev)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Driving loss is not finite; this epoch was not saved")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(rows)
            seen += len(rows)
            meter.update(batch_number)
        train_loss = total / max(seen, 1)
        last_val = _mean_loss(net, data, val_index, batch_size, dev, progress=progress, cancel=cancel,
                              epoch=epoch, epoch_done=epoch-start_epoch, epochs=epochs) if len(val_index) else None
        history.append({"epoch": epoch, "train": train_loss, "val_ce": last_val})
        val_text = f"{last_val:.4f}" if last_val is not None else "N/A"
        print(f"Driving epoch {epoch}  train {train_loss:.4f}  validation CE {val_text}")
        net.motion_trained = True
        net.motion_epochs = epoch
        saved = save_drive(net, ckpt_path, epoch, last_val, metrics=history[-1], **epoch_metadata(opt, context))
        publish(progress, kind='epoch', phase='motion', done=epoch-start_epoch, total=epochs,
                metrics=history[-1], checkpoint=saved, best_checkpoint=net.best_checkpoint)
    return {"ckpt": saved, "best_ckpt": net.best_checkpoint, "history": history, "val_ce": last_val,
            'run_dir': str(Path(saved).parent), 'split': split}


def _loss_on_rows(net: DriveNet, data: dict, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    photo = torch.from_numpy(np.ascontiguousarray(data["photo"][rows])).to(device)
    physics = torch.from_numpy(data["physics"][rows]).to(device)
    tokens_in = torch.from_numpy(data["tokens_in"][rows]).to(device)
    tokens_out = torch.from_numpy(data["tokens_out"][rows]).to(device)
    states = torch.from_numpy(data["states"][rows]).to(device)
    energy9 = torch.from_numpy(data["energy9"][rows]).to(device)
    logits = net(photo, physics, tokens_in, states)
    return motion_loss(logits, tokens_out, energy9)


@torch.no_grad()
def _mean_loss(net, data, rows, batch_size, device, *, progress=None, cancel=None,
               epoch=None, epoch_done=1, epochs=1) -> float:
    net.eval()
    total, seen = 0.0, 0
    # Validate cross-entropy separately so the energy term does not obscure changes in action prediction.
    meter = ProgressMeter(progress, math.ceil(len(rows) / batch_size), phase='motion', section='validation',
                          epoch=epoch, epoch_done=epoch_done, epochs=epochs)
    for start in range(0, len(rows), batch_size):
        check_cancel(cancel)
        batch = rows[start : start + batch_size]
        photo = torch.from_numpy(np.ascontiguousarray(data["photo"][batch])).to(device)
        physics = torch.from_numpy(data["physics"][batch]).to(device)
        tokens_in = torch.from_numpy(data["tokens_in"][batch]).to(device)
        tokens_out = torch.from_numpy(data["tokens_out"][batch]).to(device)
        states = torch.from_numpy(data["states"][batch]).to(device)
        logits = net(photo, physics, tokens_in, states)
        ce = F.cross_entropy(logits.transpose(1, 2), tokens_out, ignore_index=-100, reduction='sum')
        total += float(ce)
        seen += int((tokens_out != -100).sum())
        meter.update(start // batch_size + 1)
    return total / max(seen, 1)


def load_motion(path: str) -> dict:
    from pathlib import Path
    source = Path(path)
    if source.is_dir() and (source / 'manifest.json').is_file():
        data = load_dataset(source, 'motion')
        config = data.store.manifest['config']
        from avp.env import BACKEND
        if config.get('environment_id') != environment_id() or config.get('backend') != BACKEND:
            raise ValueError('Motion dataset belongs to an older or different environment/layout; '
                             'retain it and generate a new dataset. Old driving weights may be used for parameter transfer')
    else:
        source = source / 'motion.npz' if source.is_dir() else source
        with np.load(source) as packed:
            data = {key: packed[key] for key in packed.files}
        photo_path = source.parent / 'motion_photo.npy'
        if 'photo' not in data and photo_path.is_file():
            data['photo'] = np.load(photo_path, mmap_mode='r')
    required = ("photo", "physics", "tokens_in", "tokens_out", "states", "energy9", "seed")
    if any(key not in data for key in required):
        raise ValueError(f"Motion data must contain {required}")
    count = len(data["seed"])
    if data['physics'].shape != (count, PHYS_DIM):
        raise ValueError('Training data requires 18 vehicle features; retain old samples and generate a new dataset with training_dataset_gen.py')
    if not hasattr(data, 'dataset_id'):
        if 'observation' not in data or json.loads(str(data['observation'].item())) != observation_metadata():
            raise ValueError('Legacy motion samples lack compatible start and imaging versions; regenerate front-aligned entrance samples')
        if 'layout_version' not in data or int(data['layout_version'].item()) != LAYOUT_VERSION:
            raise ValueError('Motion samples lack the current building/aisle layout version; '
                             'retain them and generate a new dataset with training_dataset_gen.py')
        if 'collision_version' not in data or int(data['collision_version'].item()) != COLLISION_VERSION:
            raise ValueError('Motion samples lack swept-body collision validation; retain old files and generate new samples')
    shapes = {"photo": (count, 3, 160, 256), "physics": (count, PHYS_DIM),
              "tokens_in": (count, SEQ_LEN), "tokens_out": (count, SEQ_LEN),
              "states": (count, SEQ_LEN, STATE_DIM), "energy9": (count, SEQ_LEN, 9)}
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} must have shape {shape}, got {data[key].shape}; "
                             f"regenerate motion samples for the current {MAX_OPS}-operation limit")
    for key in ("physics", "states", "energy9"):
        if data[key].dtype != np.float32:
            raise ValueError(f"{key} must be a finite float32 array")
    for key in ("tokens_in", "tokens_out"):
        if data[key].dtype != np.int64:
            raise ValueError(f"{key} must be an int64 array")
    if data["photo"].dtype not in (np.dtype("uint8"), np.dtype("float32")):
        raise ValueError("photo must be uint8 or float32")
    # Validate each shard once. In particular, isfinite(states/energy9/photo) must not
    # implicitly concatenate a large training dataset into RAM.
    inspected = [key for key in required[:-1] if key != 'photo' or data['photo'].dtype == np.float32]
    for block in row_blocks(data, inspected):
        for key in ("physics", "states", "energy9"):
            if not np.isfinite(block[key]).all():
                raise ValueError(f"{key} must be a finite float32 array")
        if 'photo' in block and not np.isfinite(block['photo']).all():
            raise ValueError('photo contains non-finite values')
        incoming, outgoing = block['tokens_in'], block['tokens_out']
        if not np.all((incoming >= 0) & (incoming < N_TOKENS)):
            raise ValueError('tokens_in contains out-of-range token IDs')
        if np.any(incoming[:, 0] != BOS):
            raise ValueError('Each motion sample must start with BOS')
        if not np.all((outgoing == -100) | ((outgoing >= 0) & (outgoing <= END))):
            raise ValueError('tokens_out may contain only operations, END, and -100')
        if np.any(np.all(outgoing == -100, axis=1)):
            raise ValueError('Motion samples must contain supervised labels')
    return data


def bin_energies(vehicle, state) -> np.ndarray:
    """One-step energy for nine power bins, divided by p_ref * dt; steering increment is zero."""
    scale = reference_power(vehicle) * DT_OP
    values = []
    for power_bin in range(9):
        _, energy = step(vehicle, state, make_op(power_bin, 4))
        values.append(energy / scale)
    return np.asarray(values, dtype=np.float32)


def episode_to_arrays(episode: Episode, vehicle) -> dict:
    ops_exec = episode.ops_exec
    ops_label = episode.ops_label
    length = len(ops_label)
    tokens_in = np.full((SEQ_LEN,), PAD, dtype=np.int64)
    tokens_out = np.full((SEQ_LEN,), -100, dtype=np.int64)
    states = np.zeros((SEQ_LEN, STATE_DIM), dtype=np.float32)
    energy9 = np.zeros((SEQ_LEN, 9), dtype=np.float32)
    tokens_in[0] = BOS
    tokens_in[1 : len(ops_exec) + 1] = np.asarray(ops_exec, dtype=np.int64)
    tokens_out[:length] = np.asarray(ops_label, dtype=np.int64)
    for t, raw in enumerate(episode.states[:length]):
        states[t] = state_features(vehicle, raw)
        if t < length - 1:
            energy9[t] = bin_energies(vehicle, raw)
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "states": states,
        "energy9": energy9,
        "length": np.int64(length),
        "expert_energy": np.float32(episode.energy),
    }


def make_motion_file(path: str, n: int, seed0: int = 0, noise: float = 0.0) -> str:
    """Generate target-marked expert samples in the selected environment; skip seeds with no successful trajectory."""
    from avp.env import build_lot, build_vehicle
    if n < 1 or not 0 <= noise <= 1:
        raise ValueError("Sample count must be positive; noise must be 0–1")

    photos, physics, seeds, bays, noisy = [], [], [], [], []
    columns = {key: [] for key in ("tokens_in", "tokens_out", "states", "energy9", "length", "expert_energy")}
    seed = seed0
    while len(seeds) < n and seed < seed0 + n * 20:
        from avp.training import check_training_seeds
        check_training_seeds([seed])
        np.random.seed(seed)
        lot = build_lot()
        vehicle = build_vehicle()
        free = [i for i, bay in enumerate(lot.bays) if not bay.occupied]
        np.random.shuffle(free)
        episode = None
        chosen = None
        for bay_index in free[:3]:
            episode = expert_drive(lot, vehicle, bay_index, noise=noise)
            if episode is not None:
                chosen = bay_index
                break
        seed += 1
        if episode is None:
            continue
        state = episode.states[0]
        photos.append(render(lot, vehicle, state, chosen))
        physics.append(physics_vector(vehicle))
        seeds.append(seed - 1)
        bays.append(chosen)
        noisy.append(noise > 0)
        arrays = episode_to_arrays(episode, vehicle)
        for key, value in arrays.items():
            columns[key].append(value)
    if len(seeds) < n:
        raise RuntimeError(f"Generated only {len(seeds)} / {n} motion samples; expert success rate is too low")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(
        path,
        photo=np.stack(photos),
        physics=np.stack(physics),
        seed=np.asarray(seeds, dtype=np.int64),
        bay_index=np.asarray(bays, dtype=np.int64),
        noisy=np.asarray(noisy),
        layout_version=np.int64(LAYOUT_VERSION),
        collision_version=np.int64(COLLISION_VERSION),
        observation=np.asarray(json.dumps(observation_metadata(), sort_keys=True)),
        **{key: np.stack(value) for key, value in columns.items()},
    )
    return path


@torch.no_grad()
def generate(
    lot,
    vehicle,
    bay_index: int,
    n: int = 1,
    temperature: float = 1.0,
    max_ops: int = MAX_OPS,
    net: DriveNet | None = None,
    device: str | None = None,
    cancel=None,
    encoded_memory=None,
    progress=None,
) -> list[Rollout]:
    """Candidate 0 uses greedy tokens; the rest use temperature sampling. Encode the initial image once."""
    if n < 1 or not 0 <= max_ops <= MAX_OPS or temperature <= 0:
        raise ValueError(f"n must be positive, max_ops must be 0–{MAX_OPS}, and temperature must be positive")
    if not 0 <= bay_index < len(lot.bays) or lot.bays[bay_index].occupied:
        raise ValueError("Target must be a valid free bay")
    model = net if net is not None else load_drive(str(MODEL_DIR / "drive.pt"))
    dev = resolve_device(device) if device else next(model.parameters()).device
    model = model.to(dev)
    was_training = model.training
    model.eval()
    state0 = initial_state(lot, vehicle)
    if encoded_memory is None:
        photo = torch.from_numpy(render(lot, vehicle, state0, bay_index)).unsqueeze(0).to(dev)
        physics = torch.from_numpy(physics_vector(vehicle)).unsqueeze(0).to(dev)
        encoded_memory = model.encode(photo, physics)
    elif (encoded_memory.ndim != 3 or encoded_memory.shape[0] != 1
          or encoded_memory.shape[-1] != D_MODEL or encoded_memory.device != next(model.parameters()).device):
        raise ValueError('Cached target-image memory must match the frozen driving model and device')
    memory = encoded_memory.expand(n, -1, -1)
    tokens = torch.full((n, 1), BOS, dtype=torch.long, device=dev)
    features = torch.from_numpy(state_features(vehicle, state0)).to(dev).view(1, 1, -1).expand(n, 1, -1).clone()
    current = [state0 for _ in range(n)]
    ops: list[list[int]] = [[] for _ in range(n)]
    states = [[state0] for _ in range(n)]
    energy = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    collided = np.zeros(n, dtype=bool)
    if collides(lot, vehicle, state0, bay_index):
        collided[:] = True
        active[:] = False
    reached = np.full(n, arrived(lot, vehicle, state0, bay_index), dtype=bool)
    active[reached] = False
    meter = ProgressMeter(progress, max_ops, phase='planning', section='actions', epoch=None, epoch_done=1, epochs=1)
    for operation_index in range(max_ops):
        check_cancel(cancel)
        if not active.any():
            break
        logits = model.decode(memory, tokens, features)[:, -1]
        # One accelerator-to-CPU transfer per step, rather than one synchronization per candidate.
        chosen = _choose(logits, temperature).cpu().tolist()
        nxt = [PAD] * n
        for i in range(n):
            if not active[i]:
                continue
            op = int(chosen[i])
            ops[i].append(op)
            nxt[i] = op
            if op == END:
                active[i] = False
                continue
            trace = []
            current[i], step_energy = step(vehicle, current[i], op, trace=trace)
            energy[i] += step_energy
            states[i].append(current[i])
            if transition_collides(lot, vehicle, trace, bay_index):
                collided[i] = True
                active[i] = False
            elif arrived(lot, vehicle, current[i], bay_index):
                reached[i] = True
                active[i] = False
        new_feat = torch.from_numpy(np.stack([state_features(vehicle, state) for state in current])).to(dev)
        tokens = torch.cat([tokens, torch.tensor(nxt, dtype=torch.long, device=dev).unsqueeze(1)], dim=1)
        features = torch.cat([features, new_feat.unsqueeze(1)], dim=1)
        meter.update(operation_index + 1)
    rollouts = []
    for i in range(n):
        rollouts.append(
            Rollout(
                ops=ops[i],
                states=states[i],
                energy=float(energy[i]),
                arrived=arrived(lot, vehicle, current[i], bay_index) and not collided[i],
                collided=bool(collided[i]),
            )
        )
    model.train(was_training)
    return rollouts


def _choose(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    chosen = torch.empty(logits.size(0), dtype=torch.long, device=logits.device)
    chosen[0] = logits[0].argmax()
    if logits.size(0) == 1:
        return chosen
    sample = torch.multinomial(torch.softmax(logits[1:] / temperature, dim=-1), 1).squeeze(1)
    chosen[1:] = sample
    return chosen


def drive(
    lot,
    vehicle,
    bay_index: int,
    n: int = 16,
    max_ops: int = MAX_OPS,
    net: DriveNet | None = None,
    device: str | None = None,
    cancel=None,
    encoded_memory=None,
) -> Rollout:
    rollouts = generate(lot, vehicle, bay_index, n=n, max_ops=max_ops, net=net, device=device,
                        cancel=cancel, encoded_memory=encoded_memory)
    success = [item for item in rollouts if item.arrived and not item.collided]
    if success:
        return min(success, key=lambda item: item.energy)
    return rollouts[0]


def path_length(states) -> float:
    return math.fsum(
        math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(states, states[1:])
    )


@torch.no_grad()
def predict_reachability(lot, vehicle, bay_index: int, net: DriveNet | None = None) -> float:
    """Predict current driving-policy success probability; this is not proof of geometric unreachability."""
    model = net if net is not None else load_drive(str(MODEL_DIR / "drive.pt"))
    if not model.reachability_trained:
        raise RuntimeError("Reachability head has not been calibrated; run calibrate first")
    if not 0 <= bay_index < len(lot.bays) or lot.bays[bay_index].occupied:
        raise ValueError("Target must be a valid free bay")
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        state = initial_state(lot, vehicle)
        photo = torch.from_numpy(render(lot, vehicle, state, bay_index)).unsqueeze(0).to(dev)
        physics = torch.from_numpy(physics_vector(vehicle)).unsqueeze(0).to(dev)
        return float(model.reach_logits(model.encode(photo, physics)).sigmoid().item())
    finally:
        model.train(was_training)


@torch.no_grad()
def predict_reachabilities(lot, vehicle, net, batch_size=8, cancel=None):
    """Batch target-marked images through the driving model; the selection network has no reachability head."""
    from avp.common import MAX_BAYS
    if not net.motion_trained or not net.reachability_trained:
        raise RuntimeError('Both driving motion and reachability heads must be trained')
    if batch_size < 1:
        raise ValueError('Reachability batch size must be positive')
    probabilities = np.full(MAX_BAYS, np.nan, dtype=np.float32)
    indices = [i for i, bay in enumerate(lot.bays) if not bay.occupied]
    if len(lot.bays) > MAX_BAYS:
        raise ValueError('Bay count exceeds the model limit')
    dev = next(net.parameters()).device
    state = initial_state(lot, vehicle)
    was_training = net.training
    net.eval()
    try:
        for start in range(0, len(indices), batch_size):
            check_cancel(cancel)
            rows = indices[start:start+batch_size]
            photo = torch.from_numpy(np.stack([render(lot, vehicle, state, index) for index in rows])).to(dev)
            phys = torch.from_numpy(np.repeat(physics_vector(vehicle)[None], len(rows), axis=0)).to(dev)
            probabilities[rows] = net.reach_logits(net.encode(photo, phys)).sigmoid().cpu().numpy()
    finally:
        net.train(was_training)
    return probabilities
