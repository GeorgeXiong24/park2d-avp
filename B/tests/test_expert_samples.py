import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from B.common import Bay, Lot, MOTION_KEYS, State, Vehicle
from B.expert import ExpertDependencies, expert_drive
from B.samples import (
    SampleDependencies,
    build_motion_samples,
    build_select_samples,
)


def vehicle():
    return Vehicle(
        length=4.4,
        width=1.8,
        mass=1600.0,
        powertrain="electric",
        n_cyl=0,
        mu=0.8,
        c_rr=0.012,
        p_max=150000.0,
        tau_max=300.0,
        omega_rated=500.0,
        gear=9.0,
        eta_drive=0.88,
        eta_regen=0.6,
        p_aux=400.0,
        forewheel_loc=0.9,
        backwheel_loc=0.8,
        max_steer_deg=36.0,
    )


def lot():
    return Lot(
        lot_length=40.0,
        lot_width=24.0,
        bay_length=5.0,
        bay_width=2.7,
        aisle_width=7.5,
        bays=[Bay(17.0, 12.0, 1, 0.0, False)],
        obstacles=[],
        entrance_mid=(1.0, 12.0),
        entrance_width=4.0,
        entrance_heading=0.0,
        exit_mid=(1.0, 12.0),
        exit_width=4.0,
    )


def build_test_lot():
    return lot()


def render_test_lot(_lot, _target):
    return np.zeros((3, 160, 256), dtype=np.uint8)


def initial_state(_lot, _vehicle):
    return State(3.0, 12.0, 0.0, 0.0, 0.0)


def collides(current_lot, current_vehicle, state, _bay_index):
    offset = current_vehicle.length / 2 - current_vehicle.backwheel_loc
    center_x = state.x + offset * math.cos(state.heading)
    center_y = state.y + offset * math.sin(state.heading)
    half_x = current_vehicle.length / 2 * abs(math.cos(state.heading)) + current_vehicle.width / 2 * abs(math.sin(state.heading))
    half_y = current_vehicle.length / 2 * abs(math.sin(state.heading)) + current_vehicle.width / 2 * abs(math.cos(state.heading))
    return (
        center_x - half_x < 0
        or center_y - half_y < 0
        or center_x + half_x > current_lot.lot_length
        or center_y + half_y > current_lot.lot_width
    )


def arrived(_lot, current_vehicle, state, bay_index):
    target = _lot.bays[bay_index]
    offset = current_vehicle.length / 2 - current_vehicle.backwheel_loc
    center_x = state.x + offset * math.cos(state.heading)
    center_y = state.y + offset * math.sin(state.heading)
    heading_error = math.atan2(
        math.sin(state.heading - target.entry_heading),
        math.cos(state.heading - target.entry_heading),
    )
    return (
        math.hypot(center_x - target.cx, center_y - target.cy) < 0.5
        and abs(heading_error) < 0.2
        and state.v < 0.1
    )


class ExpertTests(unittest.TestCase):
    def test_expert_drives_simple_straight_in_bay(self):
        dependencies = ExpertDependencies(initial_state, collides, arrived)
        episode = expert_drive(lot(), vehicle(), 0, deps=dependencies)
        self.assertIsNotNone(episode)
        assert episode is not None
        self.assertEqual(episode.ops_label[-1], 81)
        self.assertEqual(len(episode.ops_label), len(episode.ops_exec) + 1)
        self.assertEqual(len(episode.states), len(episode.ops_exec) + 1)
        self.assertTrue(arrived(lot(), vehicle(), episode.states[-1], 0))

    def test_expert_follows_a_turning_approach(self):
        parking_lot = lot()
        parking_lot.bays = [Bay(20.0, 15.0, 1, math.pi / 2, False)]
        episode = expert_drive(
            parking_lot,
            vehicle(),
            0,
            deps=ExpertDependencies(initial_state, collides, arrived),
        )
        self.assertIsNotNone(episode)
        assert episode is not None
        self.assertTrue(arrived(parking_lot, vehicle(), episode.states[-1], 0))

    def test_sample_shapes_masks_and_persistence_stay_in_b(self):
        dependencies = SampleDependencies(
            build_lot=build_test_lot,
            initial_state=initial_state,
            collides=collides,
            arrived=arrived,
            render=render_test_lot,
        )
        batch = build_motion_samples(
            1, deps=dependencies, output_dir=None, workers=2
        )
        self.assertEqual(batch.photo.shape, (1, 3, 160, 256))
        self.assertEqual(batch.physics.shape, (1, 10))
        self.assertEqual(batch.tokens_in.shape, (1, 201))
        self.assertEqual(batch.tokens_out.shape, (1, 201))
        self.assertEqual(batch.states.shape, (1, 201, 6))
        self.assertEqual(batch.energy9.shape, (1, 201, 9))
        self.assertEqual(batch.tokens_in[0, 0], 82)
        operation_count = batch.length[0] - 1
        np.testing.assert_array_equal(
            batch.tokens_in[0, 1 : operation_count + 1],
            batch.tokens_out[0, :operation_count],
        )
        self.assertEqual(batch.tokens_out[0, operation_count], 81)
        with tempfile.TemporaryDirectory() as directory:
            batch.save(directory)
            with np.load(Path(directory) / "motion.npz") as archive:
                self.assertEqual(set(archive.files), set(MOTION_KEYS))
            self.assertTrue((Path(directory) / "motion_photo.npy").is_file())

    def test_select_sample_label_and_shapes(self):
        dependencies = SampleDependencies(
            build_lot=build_test_lot,
            initial_state=initial_state,
            collides=collides,
            arrived=arrived,
            render=render_test_lot,
        )
        batch = build_select_samples(
            1, deps=dependencies, output_dir=None, workers=1
        )
        self.assertEqual(batch.photo.shape, (1, 3, 160, 256))
        self.assertEqual(batch.bay_feat.shape, (1, 96, 4))
        self.assertEqual(batch.bay_patch.shape, (1, 96))
        self.assertEqual(batch.mask.shape, (1, 96))
        self.assertEqual(batch.cost.shape, (1, 96))
        self.assertEqual(batch.label[0], 0)
        self.assertTrue(np.isfinite(batch.cost[0, 0]))
        self.assertEqual(batch.mask[0, 0], 1.0)


if __name__ == "__main__":
    unittest.main()
