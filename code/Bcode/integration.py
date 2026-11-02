"""Default A/B integration using serializable module-level functions."""

from pathlib import Path
import sys


def prepare_dependencies():
    # Support local project dependencies; a regular virtual environment does not need this path.
    root = Path(__file__).resolve().parents[1]
    for folder in (root / '.deps', root / 'Ccode' / '.deps'):
        if folder.is_dir() and str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def default_dependencies():
    prepare_dependencies()
    from Acode import role_a
    from .samples import SampleDependencies
    return SampleDependencies(role_a.build_lot, role_a.initial_state, role_a.collides,
                              role_a.arrived, role_a.render, role_a.transition_collides)
