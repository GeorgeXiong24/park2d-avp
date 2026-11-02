"""Appendable, resumable sharded datasets; atomically update the manifest after committing a shard."""

from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from avp.common import PHYS_DIM, PHYSICS_SCHEMA_VERSION, PHYSICS_FEATURES, observation_metadata


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def physics_metadata():
    return {'version': PHYSICS_SCHEMA_VERSION, 'features': list(PHYSICS_FEATURES), 'dim': PHYS_DIM}


def new_dataset(parent, kind, config):
    """Create a new directory by default; never overwrite an old dataset, and require an explicit resume directory."""
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    path = Path(parent) / f'{kind}_{stamp}_{uuid.uuid4().hex[:8]}'
    return DatasetStore.create(path, kind, config)


class DatasetStore:
    def __init__(self, path, manifest):
        self.path = Path(path)
        self.manifest = manifest
        self._verified = set()
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self.cache_budget = 64 * 1024 * 1024

    @classmethod
    def create(cls, path, kind, config):
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            raise ValueError('New dataset directory must be empty; use --resume to continue generation')
        path.mkdir(parents=True, exist_ok=True)
        (path / 'chunks').mkdir(exist_ok=True)
        manifest = {'format': 1, 'dataset_id': uuid.uuid4().hex, 'kind': kind,
                    'physics': physics_metadata(), 'observation': observation_metadata(), 'config': config, 'rows': 0,
                    'complete': False, 'chunks': [], 'columns': {}, 'progress': {}}
        atomic_json(path / 'manifest.json', manifest)
        return cls(path, manifest)

    @classmethod
    def open(cls, path, *, kind=None, allow_incomplete=False):
        path = Path(path)
        try:
            manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8-sig'))
        except FileNotFoundError as exc:
            raise ValueError(f'Dataset manifest not found: {path / "manifest.json"}') from exc
        if manifest.get('format') != 1 or manifest.get('physics') != physics_metadata():
            raise ValueError('Dataset feature version is incompatible; generate new 18-feature samples with training_dataset_gen.py')
        if manifest.get('observation') != observation_metadata():
            raise ValueError('Dataset start or image rules changed; retain old samples and regenerate front-aligned entrance samples')
        if kind is not None and manifest.get('kind') != kind:
            raise ValueError(f'Expected a {kind} dataset directory, got {manifest.get("kind")}')
        if not allow_incomplete and not manifest.get('complete'):
            raise ValueError('Dataset is incomplete; continue with training_dataset_gen.py --resume first')
        if sum(part['rows'] for part in manifest['chunks']) != manifest['rows']:
            raise ValueError('Dataset manifest row counts are inconsistent')
        return cls(path, manifest)

    @property
    def rows(self):
        return self.manifest['rows']

    def append(self, arrays, *, progress=None):
        if self.manifest['complete']:
            raise ValueError('A complete dataset cannot be appended; create a new directory')
        arrays = {key: np.asarray(value) for key, value in arrays.items()}
        if not arrays or any(value.ndim == 0 for value in arrays.values()):
            raise ValueError('Every shard field must have a sample dimension')
        rows = len(next(iter(arrays.values())))
        if rows < 1 or any(len(value) != rows for value in arrays.values()):
            raise ValueError('Shard fields must have equal, nonzero row counts')
        if 'physics' not in arrays or arrays['physics'].shape != (rows, PHYS_DIM):
            raise ValueError(f'Each sample requires {PHYS_DIM} vehicle features')
        columns = {key: {'dtype': value.dtype.str, 'tail': list(value.shape[1:])}
                   for key, value in arrays.items()}
        if self.manifest['columns'] and columns != self.manifest['columns']:
            raise ValueError('New shard fields, shapes, or dtypes differ from existing shards')
        index = len(self.manifest['chunks']) + 1
        relative = f'chunks/batch_{index:06d}.npz'
        destination = self.path / relative
        temporary = destination.with_suffix('.npz.tmp')
        try:
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, **arrays)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        # Orphan shards absent from the manifest may be recomputed on resume; committed shards are never rewritten.
        updated = {**self.manifest, 'rows': self.rows + rows, 'columns': columns,
                   'chunks': self.manifest['chunks'] + [{'path': relative, 'rows': rows,
                                                         'sha256': file_hash(destination)}],
                   'progress': progress if progress is not None else self.manifest['progress']}
        atomic_json(self.path / 'manifest.json', updated)
        self.manifest = updated
        return destination

    def finish(self):
        config = self.manifest['config']
        expected = config.get('n_rows', config.get('n_episodes' if self.manifest['kind'] == 'motion' else 'n_lots'))
        if expected is not None and self.rows != expected:
            raise ValueError(f'Only {self.rows}/{expected} samples are ready; cannot mark the dataset complete')
        if not self.rows:
            raise ValueError('Cannot commit an empty dataset')
        updated = {**self.manifest, 'complete': True}
        atomic_json(self.path / 'manifest.json', updated)
        self.manifest = updated

    def field(self, part_index, key):
        part = self.manifest['chunks'][part_index]
        cache_key = (part_index, key)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]
        path = self.path / part['path']
        if part_index not in self._verified:
            if file_hash(path) != part['sha256']:
                raise ValueError(f'Shard integrity check failed: {path}')
            self._verified.add(part_index)
        with np.load(path, allow_pickle=False) as packed:
            value = packed[key]
        spec = self.manifest['columns'][key]
        if value.shape != (part['rows'], *spec['tail']) or value.dtype.str != spec['dtype']:
            raise ValueError(f'Shard field does not match its manifest: {path} / {key}')
        if value.nbytes <= self.cache_budget:
            while self._cache and self._cache_bytes + value.nbytes > self.cache_budget:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
            self._cache[cache_key] = value
            self._cache_bytes += value.nbytes
        return value

    def data(self):
        return ShardedDataset(self)


class ShardedArray(NDArrayOperatorsMixin):
    def __init__(self, store, key):
        self.store, self.key = store, key
        spec = store.manifest['columns'][key]
        self.shape = (store.rows, *spec['tail'])
        self.dtype = np.dtype(spec['dtype'])
        self.ends = np.cumsum([part['rows'] for part in store.manifest['chunks']])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if isinstance(index, tuple):
            if not index:
                return np.asarray(self)
            # Select shards by the row selector first; a column selection must not load every row.
            row, *tail = index
            if (row is Ellipsis or row is None or
                    any(not isinstance(item, (int, np.integer, slice)) for item in tail)):
                return np.asarray(self)[index]
            selected = self[row]
            return selected[tuple(tail)] if np.isscalar(row) else selected[(slice(None), *tail)]
        scalar = np.isscalar(index)
        rows = np.arange(len(self))[index] if isinstance(index, slice) else np.asarray(index)
        if rows.dtype == bool:
            if rows.shape != (len(self),):
                raise IndexError('Boolean index has an invalid length')
            rows = np.flatnonzero(rows)
        rows = np.atleast_1d(rows).astype(np.int64)
        if rows.ndim != 1:
            raise IndexError('Sharded arrays support only one-dimensional row indices')
        rows = np.where(rows < 0, rows + len(self), rows)
        if ((rows < 0) | (rows >= len(self))).any():
            raise IndexError('Sample index is out of range')
        result = np.empty((len(rows), *self.shape[1:]), dtype=self.dtype)
        parts = np.searchsorted(self.ends, rows, side='right')
        for part_index in np.unique(parts):
            selected = np.flatnonzero(parts == part_index)
            start = 0 if part_index == 0 else self.ends[part_index - 1]
            result[selected] = self.store.field(int(part_index), self.key)[rows[selected] - start]
        return result[0] if scalar else result

    def __array__(self, dtype=None, copy=None):
        value = self[:]
        return value.astype(dtype, copy=False) if dtype is not None else value

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        converted = [np.asarray(value) if isinstance(value, ShardedArray) else value for value in inputs]
        return getattr(ufunc, method)(*converted, **kwargs)

    def sum(self, *args, **kwargs):
        return np.asarray(self).sum(*args, **kwargs)


class ShardedDataset(Mapping):
    def __init__(self, store):
        self.store = store
        self._fields = {}
        self.dataset_id = store.manifest['dataset_id']

    def __getitem__(self, key):
        if key == 'metadata':
            return np.asarray(json.dumps(self.store.manifest['config'], sort_keys=True))
        if key not in self.store.manifest['columns']:
            raise KeyError(key)
        if key not in self._fields:
            self._fields[key] = ShardedArray(self.store, key)
        return self._fields[key]

    def __iter__(self):
        return iter((*self.store.manifest['columns'], 'metadata'))

    def __len__(self):
        return len(self.store.manifest['columns']) + 1


def load_dataset(path, kind):
    return DatasetStore.open(path, kind=kind).data()


def row_blocks(data, keys, block_rows=128):
    """Inspect bounded row blocks, preserving shard integrity checks without materializing columns."""
    if isinstance(data, ShardedDataset):
        for part in range(len(data.store.manifest['chunks'])):
            # Load each field once per shard, including when a shard spans several validation blocks.
            fields = {key: data.store.field(part, key) for key in keys}
            count = data.store.manifest['chunks'][part]['rows']
            for start in range(0, count, block_rows):
                yield {key: value[start:start+block_rows] for key, value in fields.items()}
    else:
        for start in range(0, len(data[keys[0]]), block_rows):
            yield {key: data[key][start:start+block_rows] for key in keys}


def data_identity(data):
    if isinstance(data, ShardedDataset):
        return data.dataset_id
    digest = hashlib.sha256()
    for key in ('metadata', 'seed', 'physics', 'cost', 'tokens_out'):
        if key in data:
            value = np.asarray(data[key])
            digest.update(key.encode())
            digest.update(value.tobytes())
    return digest.hexdigest()
