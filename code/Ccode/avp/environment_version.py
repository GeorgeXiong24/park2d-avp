"""Environment fingerprints invalidate simulation caches and reachability calibration when rules change."""

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COMPATIBILITY_FILE = Path(__file__).with_name('localization_compatibility.json')


def _localization_versions():
    if not COMPATIBILITY_FILE.is_file():
        return {}
    return json.loads(COMPATIBILITY_FILE.read_text(encoding='utf-8'))


def source_fingerprint(path):
    """Preserve exact audited compatibility anchors; hash other edits normally."""
    path = Path(path).resolve()
    current = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        return current
    anchor = _localization_versions().get('sources', {}).get(name, {})
    return anchor.get('original', current) if anchor.get('english') == current else current


def environment_id():
    root = Path(__file__).resolve().parents[2]
    files = ['Bcode/common.py', 'Bcode/kinematics.py', 'Ccode/avp/drive_net.py',
             'Ccode/avp/common.py', 'Ccode/avp/env.py', 'Ccode/avp/vit.py']
    backend = os.environ.get('AVP_ENV', 'real')
    if backend != 'real':
        raise ValueError('This runtime distribution supports AVP_ENV=real only')
    files += ['Acode/role_a.py', 'Bcode/vehicle.py']
    digest = hashlib.sha256(backend.encode())
    hashes = {}
    for name in files:
        digest.update(name.encode())
        content = (root / name).read_bytes()
        digest.update(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    anchor = _localization_versions().get('environments', {}).get(backend, {})
    if anchor.get('english_sources') == hashes:
        return anchor['original_id']
    return digest.hexdigest()
