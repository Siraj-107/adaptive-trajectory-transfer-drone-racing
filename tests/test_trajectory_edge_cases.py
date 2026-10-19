"""
Phase 2 Trajectory Edge-Case Validation Test Suite.

Comprehensive validation under extreme conditions:
1. Extreme gate configurations (very close spacing 0.5-1.0m, maximum displacement,
   large rotations up to 30 deg, mixed perturbations, gate counts 4, 5, 6, 8).
2. Very short and very long trajectory durations, minimum valid waypoints (N=2),
   and composition order invariance (resample -> scale vs scale -> resample).
3. Scale factor edge cases (s=1.0, 2.0, 10.0, small s=0.05, invalid values s<=0, NaN, Inf).
4. Dynamic limit enforcement across 5 feasibility regimes:
   - Already feasible
   - Velocity-limited
   - Acceleration-limited
   - Both velocity and acceleration limited
   - Extremely infeasible
5. Physical consistency and tight numerical tolerance checking.
"""

import sys
import os
import numpy as np
import pytest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator, Waypoint
from environment.race_track import RaceTrack
from environment.gate import Gate


class TestExtremeGateConfigurations:
    """Task 1: Extreme Gate Configurations."""

    @pytest.fixture
    def generator(self):
        return MinSnapTrajectoryGenerator(
            max_velocity=8.0,
            max_acceleration=15.0,
            num_waypoints=100,
        )

    @pytest.mark.parametrize("spacing", [0.5, 0.75, 1.0])
    def test_close_gates(self, generator, spacing):
        """Test trajectories through very close gates (spacing 0.5 - 1.0 m)."""
        # Form an S-curve track with tight spacing
        pts = np.array([
            [5.0, 5.0, 2.0],
            [5.0 + spacing, 5.0, 2.0],
            [5.0 + spacing, 5.0 + spacing, 2.5],
            [5.0 + 2 * spacing, 5.0 + spacing, 2.5],
        ])
        traj = generator.generate(pts)

        # Dynamic limits
        assert traj.max_velocity <= 8.0 + 1e-3, f"Velocity {traj.max_velocity} exceeds 8.0 m/s"
        assert traj.max_acceleration <= 15.0 + 1e-3, f"Acceleration {traj.max_acceleration} exceeds 15.0 m/s²"

        # Sanity checks
        assert not np.any(np.isnan(traj.positions)), "Positions contain NaN"
        assert not np.any(np.isnan(traj.velocities)), "Velocities contain NaN"
        assert not np.any(np.isinf(traj.positions)), "Positions contain Inf"
        assert not np.any(np.isinf(traj.velocities)), "Velocities contain Inf"
        assert traj.duration > 0, "Trajectory duration must be positive"
        assert traj.n_waypoints == 100, f"Expected 100 waypoints, got {traj.n_waypoints}"

        # Gate ordering check: closest waypoint indices should increase monotonically
        closest_indices = [int(np.argmin(np.linalg.norm(traj.positions - p, axis=1))) for p in pts]
        for i in range(len(closest_indices) - 1):
            assert closest_indices[i] <= closest_indices[i + 1], (
                f"Gate passage out of order: gate {i} at {closest_indices[i]} vs gate {i+1} at {closest_indices[i+1]}"
            )

    def test_maximum_practical_gate_displacement(self, generator):
        """Test with gates spanning across the 20x20x10 m arena."""
        pts = np.array([
            [3.0, 3.0, 2.0],
            [17.0, 3.5, 8.0],
            [16.5, 16.5, 2.5],
            [3.5, 16.5, 7.5],
        ])
        traj = generator.generate(pts)

        assert traj.max_velocity <= 8.0 + 1e-3
        assert traj.max_acceleration <= 15.0 + 1e-3
        assert traj.duration > 0
        assert not np.any(np.isnan(traj.positions))

        # Check strictly bounded inside arena [0, 20] x [0, 20] x [0, 10]
        assert np.all(traj.positions[:, 0] >= 0.0) and np.all(traj.positions[:, 0] <= 20.0)
        assert np.all(traj.positions[:, 1] >= 0.0) and np.all(traj.positions[:, 1] <= 20.0)
        assert np.all(traj.positions[:, 2] >= 0.0) and np.all(traj.positions[:, 2] <= 10.0)

    @pytest.mark.parametrize("rot_deg", [10.0, 20.0, 30.0])
    def test_large_gate_rotations(self, generator, rot_deg):
        """Test with gate approach normals rotated up to 30 degrees."""
        pts = np.array([
            [3.0, 3.0, 2.0],
            [7.0, 5.0, 3.0],
            [12.0, 9.0, 3.5],
            [16.0, 15.0, 4.0],
        ])
        theta = np.deg2rad(rot_deg)
        normals = np.array([
            [np.cos(theta), np.sin(theta), 0.0],
            [np.cos(-theta), np.sin(-theta), 0.0],
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, np.cos(theta), np.sin(theta)],
        ])
        # Normalize normals
        normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

        traj = generator.generate(pts, normals)
        assert traj.max_velocity <= 8.0 + 1e-3
        assert traj.max_acceleration <= 15.0 + 1e-3
        assert traj.duration > 0
        assert not np.any(np.isnan(traj.positions))

    def test_mixed_perturbations(self, generator):
        """Test simultaneous large displacement and rotation perturbations."""
        base_track = RaceTrack.generate_random_track(
            num_gates=5,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=2.5,
            seed=123,
        )
        perturbed_track = base_track.perturb(
            position_sigma=1.5,
            rotation_sigma_deg=30.0,
            seed=123,
        )
        traj = generator.generate_trajectory(perturbed_track, num_waypoints=100)

        assert traj.max_velocity <= 8.0 + 1e-3
        assert traj.max_acceleration <= 15.0 + 1e-3
        assert traj.duration > 0
        assert not np.any(np.isnan(traj.positions))
        assert not np.any(np.isnan(traj.velocities))

    @pytest.mark.parametrize("gate_count", [4, 5, 6, 8])
    def test_different_gate_counts(self, generator, gate_count):
        """Verify dynamic limit compliance across gate counts 4, 5, 6, 8."""
        track = RaceTrack.generate_random_track(
            num_gates=gate_count,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=2.0,
            seed=42 + gate_count,
        )
        traj = generator.generate_trajectory(track, num_waypoints=100)

        assert traj.max_velocity <= 8.0 + 1e-3
        assert traj.max_acceleration <= 15.0 + 1e-3
        assert traj.duration > 0
        assert traj.n_waypoints == 100
        assert not np.any(np.isnan(traj.positions))

        # Gate ordering check
        gate_pos = np.array([g.position for g in track.gates])
        closest_indices = [int(np.argmin(np.linalg.norm(traj.positions - gp, axis=1))) for gp in gate_pos]
        for i in range(len(closest_indices) - 1):
            assert closest_indices[i] <= closest_indices[i + 1]


class TestTrajectoryDurationAndTimeEdgeCases:
    """Task 2: Duration, Waypoints, and Resample/Scaling Commutativity."""

    def test_minimum_valid_waypoints(self):
        """Test trajectory with exactly 2 waypoints (minimum valid)."""
        pos = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]])
        t = np.array([0.0, 2.0])
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.n_waypoints == 2
        assert traj.duration == 2.0
        assert np.allclose(traj.positions, pos)

        # Resample from 2 to 100 points
        r100 = traj.resample(100)
        assert r100.n_waypoints == 100
        assert np.isclose(r100.duration, 2.0)
        assert np.allclose(r100.positions[0], pos[0], atol=1e-5)
        assert np.allclose(r100.positions[-1], pos[-1], atol=1e-5)

    def test_very_short_duration(self):
        """Test very short duration (T = 0.05 s) dynamic limit scaling."""
        t = np.linspace(0, 0.05, 100)
        pos = np.stack([np.cos(2 * np.pi * t / 0.05), np.sin(2 * np.pi * t / 0.05), t], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        # Original speed is huge (~125 m/s)
        assert traj.max_velocity > 50.0
        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0)

        assert s > 10.0
        assert feasible.max_velocity <= 8.0 + 1e-3
        assert feasible.max_acceleration <= 15.0 + 1e-3
        assert feasible.duration > 0.05
        assert np.allclose(feasible.positions, traj.positions)

    def test_very_long_duration(self):
        """Test very long duration (T = 500 s). Already feasible, should remain unscaled."""
        t = np.linspace(0, 500.0, 100)
        pos = np.linspace([0, 0, 1], [10, 10, 5], 100)
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.max_velocity < 1.0
        assert traj.max_acceleration < 0.1
        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0)

        assert np.isclose(s, 1.0)
        assert np.isclose(feasible.duration, 500.0)

    def test_resampling_and_time_scaling_order(self):
        """Verify composition order: (scale -> resample) vs (resample -> scale)."""
        T = 4.0
        t = np.linspace(0, T, 80)
        pos = np.stack([3.0 * np.cos(t), 3.0 * np.sin(t), 0.5 * t], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)
        s = 2.5

        # Path A: scale then resample
        traj_a = traj.apply_time_scaling(s).resample(120)

        # Path B: resample then scale
        traj_b = traj.resample(120).apply_time_scaling(s)

        # Both should have identical duration
        assert np.isclose(traj_a.duration, s * T, atol=1e-5)
        assert np.isclose(traj_b.duration, s * T, atol=1e-5)

        # Positions and velocities should match closely
        assert np.allclose(traj_a.positions, traj_b.positions, atol=0.02)
        assert np.allclose(traj_a.velocities, traj_b.velocities, atol=0.05)
        assert np.isclose(traj_a.max_velocity, traj_b.max_velocity, rtol=0.05)
        assert np.isclose(traj_a.max_acceleration, traj_b.max_acceleration, rtol=0.08)


class TestScaleFactorEdgeCases:
    """Task 3: Scale Factor Edge Cases."""

    @pytest.fixture
    def test_traj(self):
        t = np.linspace(0, 4.0, 100)
        pos = np.stack([2.0 * np.cos(t), 2.0 * np.sin(t), 0.5 * t], axis=1)
        vel = np.stack([-2.0 * np.sin(t), 2.0 * np.cos(t), np.full_like(t, 0.5)], axis=1)
        return Trajectory(positions=pos, velocities=vel, timestamps=t)

    @pytest.mark.parametrize("s", [1.0, 2.0, 10.0, 0.05])
    def test_valid_scale_factors(self, test_traj, s):
        """Test exact mathematical scaling across different positive s factors."""
        scaled = test_traj.apply_time_scaling(s)

        # Duration scales as s * T
        assert np.isclose(scaled.duration, s * test_traj.duration, rtol=1e-6)

        # Positions are invariant
        assert np.allclose(scaled.positions, test_traj.positions, atol=1e-10)

        # Velocity scales as v / s
        expected_v = test_traj.max_velocity / s
        assert np.isclose(scaled.max_velocity, expected_v, rtol=1e-3)

        # Acceleration scales as a / s^2
        expected_a = test_traj.max_acceleration / (s ** 2)
        assert np.isclose(scaled.max_acceleration, expected_a, rtol=1e-3)

        # Jerk scales as j / s^3
        j_orig = np.max(np.linalg.norm(test_traj.compute_jerk(), axis=1))
        j_scaled = np.max(np.linalg.norm(scaled.compute_jerk(), axis=1))
        assert np.isclose(j_scaled, j_orig / (s ** 3), rtol=0.02)

    @pytest.mark.parametrize("invalid_s", [0.0, -1.0, -0.01, float("nan"), float("inf"), -float("inf")])
    def test_invalid_scale_factors_rejected(self, test_traj, invalid_s):
        """Verify invalid values s <= 0, NaN, Inf raise ValueError."""
        with pytest.raises(ValueError):
            test_traj.apply_time_scaling(invalid_s)


class TestDynamicLimitRegimes:
    """Task 4: Dynamic Limit Edge Cases (5 Regimes)."""

    def test_regime1_already_feasible(self):
        """Regime 1: Already feasible trajectory -> s = 1.0, unchanged."""
        t = np.linspace(0, 10.0, 100)
        pos = np.stack([np.cos(0.5 * t), np.sin(0.5 * t), 0.2 * t], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.max_velocity < 8.0
        assert traj.max_acceleration < 15.0

        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0)
        assert s == 1.0
        assert np.isclose(feasible.duration, traj.duration)
        assert np.allclose(feasible.velocities, traj.velocities)

    def test_regime2_velocity_limited(self):
        """Regime 2: Velocity > 8.0 m/s but Acceleration <= 15.0 m/s²."""
        # Straight line motion with constant high speed: v = 16.0 m/s, a ~ 0
        t = np.linspace(0, 2.0, 100)
        pos = np.stack([16.0 * t, np.zeros_like(t), np.ones_like(t)], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.max_velocity > 15.0
        assert traj.max_acceleration < 2.0

        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0, safety_margin=1.0)
        expected_s = traj.max_velocity / 8.0
        assert np.isclose(s, expected_s, rtol=1e-3)
        assert feasible.max_velocity <= 8.0 + 1e-4

    def test_regime3_acceleration_limited(self):
        """Regime 3: Velocity <= 8.0 m/s but Acceleration > 15.0 m/s²."""
        # Tight circle at moderate speed: r = 0.5m, omega = 7.0 rad/s -> v = 3.5 m/s, a = omega^2 * r = 24.5 m/s^2
        t = np.linspace(0, 2.0, 200)
        omega = 7.0
        pos = np.stack([0.5 * np.cos(omega * t), 0.5 * np.sin(omega * t), 0.5 * t], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.max_velocity <= 8.0
        assert traj.max_acceleration > 20.0

        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0, safety_margin=1.0)
        expected_s = np.sqrt(traj.max_acceleration / 15.0)
        assert np.isclose(s, expected_s, rtol=1e-3)
        assert feasible.max_acceleration <= 15.0 + 1e-3
        assert feasible.max_velocity <= 8.0 + 1e-3

    def test_regime4_both_limited(self):
        """Regime 4: Both Velocity > 8.0 m/s and Acceleration > 15.0 m/s²."""
        # Fast tight circle: r = 2.0m, omega = 6.0 rad/s -> v = 12.0 m/s, a = 72.0 m/s^2
        t = np.linspace(0, 2.0, 200)
        omega = 6.0
        pos = np.stack([2.0 * np.cos(omega * t), 2.0 * np.sin(omega * t), t], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.max_velocity > 8.0
        assert traj.max_acceleration > 15.0

        s_v = traj.max_velocity / 8.0
        s_a = np.sqrt(traj.max_acceleration / 15.0)
        expected_s = max(s_v, s_a)

        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0, safety_margin=1.0)
        assert np.isclose(s, expected_s, rtol=1e-3)
        assert feasible.max_velocity <= 8.0 + 1e-3
        assert feasible.max_acceleration <= 15.0 + 1e-3

    def test_regime5_extremely_infeasible(self):
        """Regime 5: Extremely infeasible (e.g., v ~ 80 m/s, a ~ 1000 m/s²)."""
        t = np.linspace(0, 0.2, 100)
        pos = np.stack([10.0 * np.cos(40.0 * t), 10.0 * np.sin(40.0 * t), 5.0 * t], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        assert traj.max_velocity > 70.0
        assert traj.max_acceleration > 800.0

        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0, safety_margin=1.02)
        assert s > 8.0
        assert feasible.max_velocity <= 8.0 + 1e-3
        assert feasible.max_acceleration <= 15.0 + 1e-3
        assert np.allclose(feasible.positions, traj.positions)  # Spatial path preserved


class TestNumericalTolerance:
    """Task 5: Numerical Tolerance."""

    def test_tolerance_magnitude(self):
        """Verify that numerical gradient discretization error stays strictly under 1e-3."""
        # Construct trajectory right at the limit: v = 8.0 m/s, a = 15.0 m/s^2
        t = np.linspace(0, 2.0, 200)
        pos = np.stack([8.0 * t, np.zeros_like(t), np.zeros_like(t)], axis=1)
        traj = Trajectory(positions=pos, timestamps=t)

        # Enforce limits with safety_margin = 1.0
        feasible, s = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0, safety_margin=1.0)

        # Numerical tolerance should be well within 1e-4
        assert feasible.max_velocity <= 8.0 + 1e-4
        assert feasible.max_acceleration <= 15.0 + 1e-4
