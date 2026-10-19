"""
Regression test suite for Phase 4 dataset acceleration violation root cause.

Root cause analysis:
1. Dynamic enforcement in Phases 1-2 produces trajectories satisfying:
   ||v(t)|| <= 8.0 m/s and ||a(t)|| <= 15.0 m/s^2
   with physical duration T = s * T_raw (often 6.0 to 18.0 seconds for tracks in 20x20x10m arena).
2. Trajectories have N = 100 waypoints, meaning the true physical time step is
   dt = T / (N - 1) = T / 99 in [0.06s, 0.19s], NOT 0.05s.
3. HDF5 serialization in DataGenerator previously omitted trajectory durations/timestamps,
   saving only [x, y, z, vx, vy, vz].
4. Downstream audit and loss functions assuming hardcoded dt = 0.05 calculated:
   acc = dv / 0.05 = (dv / dt_true) * (dt_true / 0.05)
   which artificially amplified acceleration by up to 3.8x (57.77 m/s^2).
5. When durations/timestamps are serialized and used in the audit and losses,
   max acceleration is confirmed <= 15.0 m/s^2.
"""

import sys
import numpy as np
import pytest
import h5py
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from environment.race_track import RaceTrack
from training.data_generator import DataGenerator


class TestDatasetAccelerationRootCause:

    def test_naive_dt_causes_artificial_acceleration_violation(self):
        """Reproduce the root cause mathematically:
        A physically valid trajectory (a <= 15 m/s^2) with T > 5s appears to violate
        the 15 m/s^2 limit if audited with a naive hardcoded dt = 0.05s.
        """
        gen = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0, num_waypoints=100)
        track = RaceTrack.generate_random_track(
            num_gates=5, arena_size=(20.0, 20.0, 10.0), min_gate_distance=3.0, seed=42
        )
        traj = gen.generate_trajectory(track, num_waypoints=100)

        # 1. True physical metrics using true timestamps
        assert traj.max_velocity <= 8.0 + 1e-2, f"True max velocity {traj.max_velocity} exceeds 8.0 m/s"
        assert traj.max_acceleration <= 15.0 + 1e-2, f"True max acceleration {traj.max_acceleration} exceeds 15.0 m/s^2"
        assert traj.duration > 5.0, f"Expected duration > 5.0s, got {traj.duration}"

        # 2. Naive calculation with dt = 0.05 (the bug in audit_dataset.py)
        naive_dt = 0.05
        vel = traj.velocities
        naive_acc = np.diff(vel, axis=0) / naive_dt
        naive_max_acc = float(np.max(np.linalg.norm(naive_acc, axis=1)))

        # Naive acceleration exceeds 15.0 m/s^2 because traj.duration / 5.0 > 1.0
        assert naive_max_acc > 15.0, (
            f"Expected naive acceleration to exceed 15.0 m/s^2, got {naive_max_acc:.2f}"
        )

        # 3. Correct calculation with true dt matches true acceleration <= 15.0 m/s^2
        true_dt = traj.duration / (len(traj) - 1)
        correct_acc = np.diff(vel, axis=0) / true_dt
        correct_max_acc = float(np.max(np.linalg.norm(correct_acc, axis=1)))
        assert correct_max_acc <= 15.0 + 1e-2, (
            f"Correct acceleration {correct_max_acc:.2f} exceeds 15.0 m/s^2"
        )

    def test_hdf5_serialization_preserves_durations(self, tmp_path):
        """Verify that DataGenerator stores durations in HDF5 and deserialization preserves them."""
        config = {
            "environment": {"num_gates": 5, "gate_width": 1.5, "gate_height": 1.5, "arena_size": [20.0, 20.0, 10.0]},
            "trajectory": {"num_waypoints": 100, "max_velocity": 8.0, "max_acceleration": 15.0},
            "data_generation": {
                "num_tracks": 5,
                "train_split": 0.6,
                "val_split": 0.2,
                "test_split": 0.2,
                "images_per_gate": 2,
                "image_size": 64,
                "output_dir": str(tmp_path),
            },
            "perturbation": {
                "position_sigma": {"small": 0.5, "medium": 1.0, "large": 2.0},
                "rotation_sigma": {"small": 5.0, "medium": 15.0, "large": 30.0},
                "seed": 42,
            },
        }

        generator = DataGenerator(config)
        generator.generate_all(num_tracks=5, max_visual_tracks=2)

        # Check that trajectory_adaptation_train.h5 contains durations dataset
        h5_path = tmp_path / "trajectory_adaptation_train.h5"
        assert h5_path.exists()

        with h5py.File(h5_path, "r") as f:
            assert "durations" in f, "HDF5 missing 'durations' dataset!"
            durations = np.array(f["durations"])
            trajs = np.array(f["target_trajectories"])

            assert len(durations) == len(trajs)
            assert np.all(durations > 0.0)

            # Verify that with stored durations, every trajectory strictly satisfies dynamic limits
            for i in range(len(trajs)):
                pos = trajs[i, :, :3]
                vel = trajs[i, :, 3:6]
                dur = float(durations[i])
                t = np.linspace(0, dur, len(pos))

                traj_obj = Trajectory(positions=pos, velocities=vel, timestamps=t)
                assert traj_obj.max_velocity <= 8.0 + 1e-2, f"Track {i} velocity {traj_obj.max_velocity:.2f} > 8.0"
                assert traj_obj.max_acceleration <= 15.0 + 1e-2, f"Track {i} acceleration {traj_obj.max_acceleration:.2f} > 15.0"
