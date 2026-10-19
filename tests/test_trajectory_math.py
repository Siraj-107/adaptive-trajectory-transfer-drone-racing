"""
Unit and integration tests for trajectory mathematics and dynamic feasibility.

Validates:
1. Resampling derivative consistency (no artificial derivative explosion).
2. Physical time scaling laws:
   - v -> v / s
   - a -> a / s^2
   - j -> j / s^3
   - Spatial path invariance: p'(t') == p(t)
3. Dynamic limits enforcement (strict satisfaction of v_max <= 8.0, a_max <= 15.0).
4. MinSnap reference trajectory generation compliance across tracks.
5. Kinematic consistency between positions and velocities.
"""

import sys
import os
import numpy as np
import pytest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from environment.race_track import RaceTrack
from environment.gate import Gate


class TestTrajectoryMath:

    @pytest.fixture
    def sample_trajectory(self):
        """Generate a known smooth sinusoidal 3D trajectory."""
        T = 5.0
        N = 100
        t = np.linspace(0, T, N)
        # 3D curve with analytical derivatives
        # p(t) = [2*cos(t), 2*sin(t), 0.5*t]
        # v(t) = [-2*sin(t), 2*cos(t), 0.5] -> |v(t)| = sqrt(4 + 0.25) = 2.0615 m/s
        # a(t) = [-2*cos(t), -2*sin(t), 0]   -> |a(t)| = 2.0 m/s^2
        positions = np.stack([2.0 * np.cos(t), 2.0 * np.sin(t), 0.5 * t], axis=1)
        velocities = np.stack([-2.0 * np.sin(t), 2.0 * np.cos(t), np.full_like(t, 0.5)], axis=1)
        return Trajectory(positions=positions, velocities=velocities, timestamps=t)

    def test_resampling_derivative_invariance(self, sample_trajectory):
        """Resampling from 100 to 200 or 50 waypoints must preserve physical velocity."""
        orig_v_max = sample_trajectory.max_velocity
        orig_a_max = sample_trajectory.max_acceleration

        # Resample to 200 points
        resampled_200 = sample_trajectory.resample(200)
        res_v_max = resampled_200.max_velocity
        res_a_max = resampled_200.max_acceleration

        # Before fix, res_v_max was multiplied by T (5x error -> ~10 m/s instead of ~2 m/s)
        assert np.isclose(res_v_max, orig_v_max, rtol=0.08), (
            f"Resampled velocity {res_v_max:.3f} deviates from original {orig_v_max:.3f}"
        )
        assert np.isclose(res_a_max, orig_a_max, rtol=0.15), (
            f"Resampled acceleration {res_a_max:.3f} deviates from original {orig_a_max:.3f}"
        )

        # Duration and endpoints must match exactly
        assert np.isclose(resampled_200.duration, sample_trajectory.duration, atol=1e-6)
        assert np.allclose(resampled_200.positions[0], sample_trajectory.positions[0], atol=1e-4)
        assert np.allclose(resampled_200.positions[-1], sample_trajectory.positions[-1], atol=1e-4)

    def test_time_scaling_laws(self, sample_trajectory):
        """Verify the exact physics scaling laws under time dilation s = 2.0."""
        s = 2.0
        scaled = sample_trajectory.apply_time_scaling(s)

        # 1. Spatial positions must remain IDENTICAL
        assert np.allclose(scaled.positions, sample_trajectory.positions, atol=1e-10)

        # 2. Total duration must double
        assert np.isclose(scaled.duration, s * sample_trajectory.duration, rtol=1e-6)

        # 3. Velocities must scale as 1/s
        expected_v_max = sample_trajectory.max_velocity / s
        assert np.isclose(scaled.max_velocity, expected_v_max, rtol=0.02)

        # 4. Accelerations must scale as 1/s^2
        expected_a_max = sample_trajectory.max_acceleration / (s ** 2)
        assert np.isclose(scaled.max_acceleration, expected_a_max, rtol=0.05)

        # 5. Jerk must scale as 1/s^3
        orig_jerk = np.max(np.linalg.norm(sample_trajectory.compute_jerk(), axis=1))
        scaled_jerk = np.max(np.linalg.norm(scaled.compute_jerk(), axis=1))
        expected_jerk = orig_jerk / (s ** 3)
        assert np.isclose(scaled_jerk, expected_jerk, rtol=0.08)

    def test_enforce_dynamic_limits_active(self):
        """A trajectory with high speed and acceleration must be scaled strictly below limits."""
        # Fast trajectory: T = 1.0s, radius = 2.0m -> v = 12.56 m/s, a = 78.9 m/s^2
        t = np.linspace(0, 1.0, 100)
        positions = np.stack([2.0 * np.cos(2 * np.pi * t), 2.0 * np.sin(2 * np.pi * t), t], axis=1)
        traj = Trajectory(positions=positions, timestamps=t)

        assert traj.max_velocity > 8.0
        assert traj.max_acceleration > 15.0

        feasible_traj, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0)

        assert s > 1.0
        assert feasible_traj.max_velocity <= 8.0 + 1e-3, (
            f"Scaled velocity {feasible_traj.max_velocity} exceeds 8.0 m/s limit"
        )
        assert feasible_traj.max_acceleration <= 15.0 + 1e-3, (
            f"Scaled acceleration {feasible_traj.max_acceleration} exceeds 15.0 m/s^2 limit"
        )
        # Positions are identical in 3D space
        assert np.allclose(feasible_traj.positions, traj.positions)

    def test_min_snap_generator_compliance(self):
        """Trajectories from MinSnapTrajectoryGenerator must strictly satisfy physical bounds."""
        gen = MinSnapTrajectoryGenerator(
            max_velocity=8.0,
            max_acceleration=15.0,
            num_waypoints=100,
        )

        for seed in [10, 42, 99]:
            track = RaceTrack.generate_random_track(
                num_gates=5,
                arena_size=(20.0, 20.0, 10.0),
                min_gate_distance=3.0,
                seed=seed,
            )
            traj = gen.generate_trajectory(track, num_waypoints=100)

            # Assert strict physics compliance
            assert traj.max_velocity <= 8.0 + 1e-2, (
                f"Seed {seed}: Peak velocity {traj.max_velocity:.2f} > 8.0 m/s"
            )
            assert traj.max_acceleration <= 15.0 + 1e-2, (
                f"Seed {seed}: Peak acceleration {traj.max_acceleration:.2f} > 15.0 m/s^2"
            )

            # Check that trajectory passes near each gate center
            gate_positions = np.array([g.position for g in track.gates])
            for gi, gp in enumerate(gate_positions):
                dists = np.linalg.norm(traj.positions - gp, axis=1)
                min_dist = np.min(dists)
                assert min_dist < 0.5, (
                    f"Seed {seed}: Trajectory misses gate {gi} by {min_dist:.2f}m"
                )

    def test_kinematic_consistency(self, sample_trajectory):
        """Stored velocities must match the numerical derivative of positions."""
        metrics = sample_trajectory.check_kinematic_consistency()
        assert metrics["mean_discrepancy"] < 0.05, (
            f"Velocity discrepancy too high: {metrics['mean_discrepancy']:.4f} m/s"
        )
