"""Bcode.common is the single source of shared objects; avp.common remains a compatibility import."""

from pathlib import Path
import sys

_project_root = str(Path(__file__).resolve().parents[2])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from Bcode.common import *  # noqa: F401,F403
