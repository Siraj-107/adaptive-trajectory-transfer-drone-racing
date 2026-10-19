"""
Regression tests for remaining critical bugs in Adaptive Trajectory Transfer:

1. Collision Checker segment-to-box distance:
   Verifies that dense parametric sampling correctly finds the true interior quadratic minimum
   when a segment does not cross any box face planes.

2. Continuous segment clearance:
   Verifies that compute_min_clearances reflects continuous segment-to-bar distances,
   preventing inconsistency between clearance reporting and collision detection.

3. Dynamic limits enforcement upon trajectory resampling:
   Verifies that generate_trajectory strictly enforces max_velocity and max_acceleration
   even when resampled to different waypoint counts (e.g., 50 or 200).

4. Turn-aware segment time allocation:
   Verifies that tracks requiring sharp turns allocate sufficient transition time,
   preventing cubic spline overshoot and gate frame clipping.

5. Benchmark success criteria and platform encoding stability:
   Verifies consistent safety evaluation and error-free execution on Windows standard encoding.
"""

import sys
import numpy as np
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator, Trajectory
from core.collision_checker import CollisionChecker
from core.adaptation_pipeline import AdaptationPipeline
from evaluation.benchmark import BenchmarkSuite
from evaluation.metrics import TrajectoryMetrics


class TestCollisionCheckerCriticalBugs:
    """Regression tests for collision checker distance calculation and clearance."""

    def test_segment_to_box_min_dist_interior_quadratic_minimum(self):
        """Segment entirely in an exterior octant that never crosses any coordinate face planes
        must have its interior minimum distance found via dense parametric sampling."""
        checker = CollisionChecker()
        bar_center = np.array([0.0, 0.0, 0.0])
        bar_half_ext = np.array([1.0, 1.0, 1.0])

        # Both endpoints are strictly in the octant x > 1, y > 1, z > 1
        # Neither endpoint crosses any face plane x=1, y=1, z=1
        p0 = np.array([1.1, 1.8, 1.1])
        p1 = np.array([1.8, 1.1, 1.1])

        # Distance at t=0: sqrt((0.1)^2 + (0.8)^2 + (0.1)^2) = sqrt(0.66) ≈ 0.8124
        # Distance at t=1: sqrt((0.8)^2 + (0.1)^2 + (0.1)^2) = sqrt(0.66) ≈ 0.8124
        # At midpoint t=0.5: pt = [1.45, 1.45, 1.1], clamped=[1, 1, 1]
        # Distance at t=0.5: sqrt((0.45)^2 + (0.45)^2 + (0.1)^2) = sqrt(0.415) ≈ 0.6442
        min_dist = checker._segment_to_box_min_dist(p0, p1, bar_center, bar_half_ext)

        assert min_dist < 0.70, (
            f"Expected interior minimum distance < 0.70m, but got {min_dist:.4f}m. "
            f"Endpoint-only sampling failed to find the quadratic interior minimum."
        )
        assert np.isclose(min_dist, np.sqrt(0.415), atol=0.01)

    def test_compute_min_clearances_includes_segment_clearance(self):
        """compute_min_clearances must evaluate continuous segment distance, not just discrete waypoints."""
        gate = Gate(
            position=np.array([0.0, 0.0, 5.0]),
            orientation=np.array([0.0, 0.0, 0.0, 1.0]),  # facing +Z
            width=1.5,
            height=1.5,
            thickness=0.1,
            gate_id=0,
        )
        track = RaceTrack(gates=[gate])

        # Discrete waypoints at z=4.0 and z=6.0 are far from the gate plane (z=5.0)
        # and positioned at x=0.60 (clearance to bar inner edge at x=0.70 is 0.10m).
        # At z=4.0 and z=6.0, distance to bar is > 1.0m.
        # But the segment crosses at z=5.0 where distance to bar is ~0.10m.
        positions = np.array([
            [0.60, 0.0, 4.0],
            [0.60, 0.0, 6.0],
        ])

        checker = CollisionChecker(drone_radius=0.15)
        clearances = checker.compute_min_clearances(positions, track)

        # Discrete-only check would report ~1.0m (distance from waypoints at z=4,6)
        # Segment check correctly reports ~0.10m
        assert clearances[0] < 0.20, (
            f"Clearance was {clearances[0]:.4f}m; expected < 0.20m based on segment crossing."
        )


class TestDynamicLimitsResampling:
    """Regression tests for dynamic limit enforcement upon resampling."""

    def test_resampled_trajectory_strictly_obeys_dynamic_limits(self):
        """MinSnapTrajectoryGenerator.generate_trajectory must enforce dynamic limits
        even when resampled to different waypoint counts (50 and 200)."""
        gen = MinSnapTrajectoryGenerator(
            max_velocity=8.0,
            max_acceleration=15.0,
            num_waypoints=100,
        )
        track = RaceTrack.generate_random_track(num_gates=5, seed=1000)

        for n_pts in [50, 150, 200]:
            traj = gen.generate_trajectory(track, num_waypoints=n_pts)
            assert traj.n_waypoints == n_pts

            speeds = np.linalg.norm(traj.velocities, axis=1)
            max_v = float(np.max(speeds))
            acc = traj.compute_accelerations()
            max_a = float(np.max(np.linalg.norm(acc, axis=1)))

            assert max_v <= 8.0 + 1e-3, f"At {n_pts} waypoints, max velocity {max_v:.3f} > 8.0 m/s"
            assert max_a <= 15.0 + 1e-2, f"At {n_pts} waypoints, max acceleration {max_a:.3f} > 15.0 m/s²"


class TestTurnAwareTrajectoryGeneration:
    """Regression tests for turn-aware segment time allocation."""

    def test_turn_aware_allocation_prevents_frame_collision(self):
        """Tracks with sharp gate transitions must allocate turn-aware segment durations,
        preventing cubic spline bulging and frame collisions."""
        gen = MinSnapTrajectoryGenerator(
            max_velocity=8.0,
            max_acceleration=15.0,
            num_waypoints=100,
        )
        checker = CollisionChecker(drone_radius=0.15)
        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100)

        track = RaceTrack.generate_random(num_gates=5, seed=1001)
        pert_track = track.randomize_gates(sigma_pos=0.5, sigma_rot=5.0, seed=1002)

        raw = gen.generate_trajectory(pert_track, num_waypoints=100)
        proj_res = pipeline.projector.project(raw, pert_track)
        traj = proj_res.trajectory if proj_res.success else raw
        traj, _ = traj.enforce_dynamic_limits(8.0, 15.0)

        report = checker.check_trajectory(traj, pert_track)

        # Must pass all gates in monotonic order with high pass rate
        assert report.gate_pass_rate == 1.0, f"Gate pass rate {report.gate_pass_rate} < 1.0"
        assert report.gate_passages == [0, 1, 2, 3, 4]


class TestBenchmarkSuiteConsistency:
    """Regression tests for benchmark evaluation suite consistency and platform robustness."""

    def test_benchmark_runs_without_encoding_errors(self):
        """BenchmarkSuite must execute cleanly without UnicodeEncodeError on standard terminals."""
        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100)
        suite = BenchmarkSuite(pipeline=pipeline, output_dir="results/test_regression")

        # Run 2 test tracks
        results = suite.run_benchmark(
            num_eval_tracks=2,
            methods=["minsnap_replan"],
            perturbation_levels=["small"],
            seed_start=2000,
        )

        assert "small" in results
        assert "minsnap_replan" in results["small"]
        agg = results["small"]["minsnap_replan"]
        assert "gate_pass_rate" in agg
        assert "success_rate_all_gates" in agg
        assert "complete_lap_success_rate" in agg
        assert "collision_rate" in agg

    def test_metrics_distinguish_gate_pass_complete_lap_and_safety(self):
        """TrajectoryMetrics must distinguish pure gate passage from collision-free
        complete lap success and overall dynamic safety."""
        gate = Gate(
            position=np.array([0.0, 0.0, 5.0]),
            orientation=np.array([0.0, 0.0, 0.0, 1.0]),
            width=1.5,
            height=1.5,
            thickness=0.1,
            gate_id=0,
        )
        track = RaceTrack(gates=[gate])
        checker = CollisionChecker(drone_radius=0.15)

        # 1. Clean center passage (100% gate pass, 0 collisions -> complete lap success, is_safe)
        clean_traj = Trajectory(
            positions=np.array([
                [0.0, 0.0, 4.0],
                [0.0, 0.0, 5.0],
                [0.0, 0.0, 6.0],
            ]),
            timestamps=np.array([0.0, 1.0, 2.0]),
        )
        res_clean = TrajectoryMetrics.evaluate_single(
            adapted_traj=clean_traj,
            gt_traj=None,
            track=track,
            checker=checker,
        )
        assert res_clean.gate_pass_rate == 1.0
        assert res_clean.has_collision is False
        assert res_clean.complete_lap_success is True
        assert res_clean.all_gates_passed is True
        assert res_clean.is_safe is True

        # 2. Frame-clipping passage: crosses aperture plane through bar (hits top bar at y=0.75)
        clip_traj = Trajectory(
            positions=np.array([
                [0.0, 0.75, 4.0],
                [0.0, 0.75, 5.0],  # Right on top bar material!
                [0.0, 0.75, 6.0],
            ]),
            timestamps=np.array([0.0, 1.0, 2.0]),
        )
        res_clip = TrajectoryMetrics.evaluate_single(
            adapted_traj=clip_traj,
            gt_traj=None,
            track=track,
            checker=checker,
        )
        assert res_clip.has_collision is True
        assert res_clip.complete_lap_success is False
        assert res_clip.all_gates_passed is False
        assert res_clip.is_safe is False

