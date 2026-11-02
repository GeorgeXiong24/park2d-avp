"""Shared training constraints; separate validation groups and the reserved test set by lot seed."""

import numpy as np
import torch

from avp.common import TEST_SEED0, TEST_SEED_COUNT


def check_training_seeds(seeds):
    values = np.asarray(seeds)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("seed must be a one-dimensional integer array")
    if ((values >= TEST_SEED0) & (values < TEST_SEED0 + TEST_SEED_COUNT)).any():
        raise ValueError("Training data includes reserved test seeds 900000–900199")


def seed_split(seeds):
    check_training_seeds(seeds)
    seeds = np.asarray(seeds)
    unique = np.unique(seeds)
    if len(unique) < 2:
        raise ValueError("At least two distinct lot seeds are required to split training and validation")
    validation = unique[unique % 10 == 0]
    if len(validation) == 0:
        validation = unique[:1]
    elif len(validation) == len(unique):
        validation = unique[:max(1, len(unique) // 10)]
    is_val = np.isin(seeds, validation)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def training_split(data, checkpoint_path=None, phase='training'):
    """Keep every vehicle sharing a lot in one split to avoid background leakage."""
    key = 'scene_seed' if 'scene_seed' in data else 'seed'
    train, val = seed_split(data[key])
    report = {'group_key': key, 'train_rows': len(train), 'validation_rows': len(val),
              'train_groups': np.unique(np.asarray(data[key])[train]).tolist(),
              'validation_groups': np.unique(np.asarray(data[key])[val]).tolist(), 'phase': phase}
    if checkpoint_path is not None:
        from pathlib import Path
        from avp.datasets import atomic_json, data_identity
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        report['dataset_id'] = data_identity(data)
        report['dataset_directory'] = str(data.store.path.resolve()) if hasattr(data, 'store') else None
        report['train_indices'] = train.tolist()
        report['validation_indices'] = val.tolist()
        split_path = path.with_name(path.stem + '_split.json')
        atomic_json(split_path, report)
        report['split_path'] = str(split_path)
    return train, val, report


def binary_metrics(logits, labels):
    """Report positive recall so predicting failure everywhere cannot hide behind high accuracy."""
    predicted, positive = logits >= 0, labels > 0
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    tn = int((~predicted & ~positive).sum())
    return {"accuracy": (tp + tn) / len(labels),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "brier": float(((torch.sigmoid(logits) - labels.float()) ** 2).mean()),
            "positive": tp + fn, "negative": fp + tn}
