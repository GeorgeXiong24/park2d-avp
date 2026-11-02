from __future__ import annotations

import numpy as np

from .common import Vehicle


def build_vehicle() -> Vehicle:
    """Generate one reproducible vehicle using NumPy's current random state."""
    # Sample body dimensions first; the length fraction drives several correlated parameters.
    length = float(np.random.uniform(3.8, 5.0))
    length_fraction = (length - 3.8) / 1.2
    width = float(np.clip(1.6 + 0.4 * length_fraction + np.random.normal(0, 0.06), 1.6, 2.0))
    powertrain = "electric" if np.random.random() < 0.4 else "petrol"

    mass = 1100.0 + 750.0 * length_fraction + float(np.random.normal(0, 70))
    # Powertrain branches use distinct efficiency, accessory-load, and engine parameters.
    if powertrain == "electric":
        mass += 150.0
    mass = float(np.clip(mass, 1100.0, 2000.0))

    wheelbase = float(np.random.uniform(2.3, min(3.1, length - 1.3)))
    fore_min = max(0.7, length - wheelbase - 1.1)
    fore_max = min(1.0, length - wheelbase - 0.6)
    forewheel_loc = float(np.random.uniform(fore_min, fore_max))
    backwheel_loc = length - wheelbase - forewheel_loc

    max_steer_deg = float(np.clip(40.0 - 8.0 * length_fraction + np.random.normal(0, 1.0), 32.0, 40.0))
    if powertrain == "electric":
        n_cyl = 0
        p_min = 70000.0
        omega_rated = float(np.random.uniform(400.0, 700.0))
        gear = float(np.random.uniform(8.0, 10.0))
        eta_drive = 0.88
        eta_regen = 0.6
        p_aux = float(np.random.uniform(300.0, 600.0))
    else:
        cylinder_options = (3, 4) if length_fraction < 0.5 else (4, 6, 8)
        n_cyl = int(np.random.choice(cylinder_options))
        p_min = 60000.0
        omega_rated = float(np.random.uniform(550.0, 650.0))
        gear = float(np.random.uniform(12.0, 15.0))
        eta_drive = 0.25
        eta_regen = 0.0
        p_aux = float(1300.0 * n_cyl * np.random.uniform(0.9, 1.1))

    # Derive peak torque from power and rated angular speed to preserve the drivetrain invariant.
    p_max = float(np.clip(p_min + (250000.0 - p_min) * length_fraction + np.random.normal(0, 8000), p_min, 250000.0))
    tau_max = p_max / omega_rated
    return Vehicle(
        length=length,
        width=width,
        mass=mass,
        powertrain=powertrain,
        n_cyl=n_cyl,
        mu=float(np.random.uniform(0.7, 0.9)),
        c_rr=float(np.random.uniform(0.010, 0.015)),
        p_max=p_max,
        tau_max=tau_max,
        omega_rated=omega_rated,
        gear=gear,
        eta_drive=eta_drive,
        eta_regen=eta_regen,
        p_aux=p_aux,
        forewheel_loc=forewheel_loc,
        backwheel_loc=backwheel_loc,
        max_steer_deg=max_steer_deg,
    )
