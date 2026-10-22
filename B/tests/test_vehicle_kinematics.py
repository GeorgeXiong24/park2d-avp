import math
import unittest

import numpy as np

from B.common import State, Vehicle, physics_vector
from B.kinematics import bin_energies, power_curve, step
from B.vehicle import build_vehicle


def make_vehicle(powertrain="electric"):
    return Vehicle(
        length=4.4,
        width=1.8,
        mass=1600.0,
        powertrain=powertrain,
        n_cyl=0 if powertrain == "electric" else 4,
        mu=0.8,
        c_rr=0.012,
        p_max=150000.0,
        tau_max=300.0,
        omega_rated=500.0,
        gear=9.0,
        eta_drive=0.88 if powertrain == "electric" else 0.25,
        eta_regen=0.6 if powertrain == "electric" else 0.0,
        p_aux=400.0 if powertrain == "electric" else 5200.0,
        forewheel_loc=0.9,
        backwheel_loc=0.8,
        max_steer_deg=36.0,
    )


class VehicleTests(unittest.TestCase):
    def test_vehicle_ranges_and_powertrain_parameters(self):
        np.random.seed(73)
        vehicles = [build_vehicle() for _ in range(1000)]
        self.assertTrue(all(3.8 <= vehicle.length <= 5.0 for vehicle in vehicles))
        self.assertTrue(all(1.6 <= vehicle.width <= 2.0 for vehicle in vehicles))
        self.assertTrue(all(1100 <= vehicle.mass <= 2000 for vehicle in vehicles))
        self.assertTrue(all(2.3 <= vehicle.wheelbase <= 3.1 for vehicle in vehicles))
        self.assertTrue(all(32 <= vehicle.max_steer_deg <= 40 for vehicle in vehicles))
        self.assertTrue(
            all(
                math.isclose(vehicle.tau_max * vehicle.omega_rated, vehicle.p_max)
                for vehicle in vehicles
            )
        )
        self.assertGreater(sum(vehicle.powertrain == "electric" for vehicle in vehicles), 300)
        self.assertGreater(sum(vehicle.powertrain == "petrol" for vehicle in vehicles), 300)
        self.assertTrue(all(vehicle.n_cyl == 0 for vehicle in vehicles if vehicle.powertrain == "electric"))
        self.assertTrue(all(vehicle.n_cyl in (3, 4, 6, 8) for vehicle in vehicles if vehicle.powertrain == "petrol"))

    def test_feature_and_power_curve_shapes(self):
        vehicle = make_vehicle()
        self.assertEqual(physics_vector(vehicle).shape, (10,))
        self.assertGreater(power_curve(vehicle, 2.0), 0)
        with self.assertRaises(ValueError):
            power_curve(vehicle, -1.0)

    def test_vehicle_generation_is_seed_reproducible(self):
        np.random.seed(991)
        first = build_vehicle()
        np.random.seed(991)
        second = build_vehicle()
        self.assertEqual(first, second)


class KinematicsTests(unittest.TestCase):
    def test_full_lock_turn_radius(self):
        vehicle = make_vehicle()
        initial = State(0.0, 0.0, 0.0, 1.0, vehicle.max_steer_deg)
        result, _ = step(vehicle, initial, 4)
        chord = math.hypot(result.x - initial.x, result.y - initial.y)
        angle = abs(result.heading - initial.heading)
        measured_radius = chord / (2.0 * math.sin(angle / 2.0))
        expected_radius = vehicle.wheelbase / math.tan(math.radians(vehicle.max_steer_deg))
        self.assertAlmostEqual(measured_radius / expected_radius, 1.0, delta=0.02)

    def test_coasting_steering_clamp_and_no_reverse(self):
        vehicle = make_vehicle()
        initial = State(0.0, 0.0, 0.0, 1.0, 30.0)
        coasting, _ = step(vehicle, initial, 4 * 9 + 8)
        self.assertAlmostEqual((initial.v - coasting.v) / 0.2, vehicle.c_rr * 9.81, places=6)
        self.assertEqual(coasting.bearing_deg, vehicle.max_steer_deg)
        stopped, _ = step(vehicle, State(0, 0, 0, 0, 0), 0)
        self.assertEqual(stopped.v, 0.0)

    def test_starting_power_levels_and_energy_reuse(self):
        vehicle = make_vehicle()
        stopped = State(0.0, 0.0, 0.0, 0.0, 0.0)
        for power_bin in range(5):
            state, _ = step(vehicle, stopped, power_bin * 9 + 4)
            self.assertEqual(state.v, 0.0)
        for power_bin in range(5, 9):
            state, _ = step(vehicle, stopped, power_bin * 9 + 4)
            self.assertGreater(state.v, 0.0)

        moving = State(0.0, 0.0, 0.0, 2.0, 0.0)
        values = bin_energies(vehicle, moving)
        for power_bin in range(9):
            _, energy = step(vehicle, moving, power_bin * 9 + 4)
            self.assertAlmostEqual(float(values[power_bin]), energy, places=3)

    def test_regeneration_only_for_electric_powertrain(self):
        moving = State(0.0, 0.0, 0.0, 2.0, 0.0)
        _, electric_energy = step(make_vehicle("electric"), moving, 4)
        _, petrol_energy = step(make_vehicle("petrol"), moving, 4)
        self.assertLess(electric_energy, 0.0)
        self.assertGreater(petrol_energy, 0.0)


if __name__ == "__main__":
    unittest.main()
