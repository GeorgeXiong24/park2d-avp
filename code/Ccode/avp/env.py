"""A/B adapter for the real parking environment."""

import importlib
import os
from pathlib import Path
import sys

BACKEND = os.environ.get("AVP_ENV", "real").lower()
if BACKEND == "real":
    local_dependencies = Path(__file__).resolve().parents[1] / ".deps"
    if local_dependencies.is_dir():
        sys.path.insert(0, str(local_dependencies))
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        geometry = importlib.import_module("Acode.role_a")
        vehicle_module = importlib.import_module("Bcode.vehicle")
        kinematics = importlib.import_module("Bcode.kinematics")
        expert_module = importlib.import_module("Bcode.expert")
    except ImportError as exc:
        raise ImportError("The real environment requires adjacent Acode/role_a.py, Bcode, and their dependencies") from exc
    animate = geometry.animate
    arrived = geometry.arrived
    build_lot = geometry.build_lot
    collides = geometry.collides
    transition_collides = geometry.transition_collides
    initial_state = geometry.initial_state
    render = geometry.render
    step = kinematics.step
    build_vehicle = vehicle_module.build_vehicle
    _dependencies = expert_module.ExpertDependencies(initial_state, collides, arrived, transition_collides)

    def expert_drive(lot, vehicle, bay_index, noise=0.0):
        return expert_module.expert_drive(lot, vehicle, bay_index, noise=noise, deps=_dependencies)
else:
    raise ValueError("This runtime distribution supports AVP_ENV=real only")

__all__ = ["animate", "arrived", "build_lot", "build_vehicle", "collides",
           "expert_drive", "initial_state", "render", "step", "transition_collides", "BACKEND"]
