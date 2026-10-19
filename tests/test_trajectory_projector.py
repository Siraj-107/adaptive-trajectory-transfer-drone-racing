"""
Unit and integration tests for TrajectoryProjector and Phase 5 Stage B tasks.

Covers:
1. Gate constraints (forward traversal, sequential order, aperture clearance).
2. Collision prevention (frame clearance).
3. Infeasible cases (arena boundary violations, excessive gates, degenerate trajectories).
4. Dynamic limits enforcement (velocity <= 8.0 m/s, acceleration <= 15.0 m/s^2).
5. Latency measurement.
6. Baseline minsnap_replan evaluation.
"""

import sys
import os
import time
import numpy as np
import pytest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from core.trajectory_projector import TrajectoryProjector, ProjectionResult
from core.collision_checker import CollisionChecker
from core.adaptation_pipeline import AdaptationPipeline
from evaluation.benchmark import BenchmarkSuite
from evaluation.metrics import TrajectoryMetrics


class TestTrajectoryProjector:

    @pytest.fixture
    def setup_projector_and_track(self):
        """Standard test track with 5 gates and raw trajectory."""
        track = RaceTrack.generate_random_track(
            num_gates=5,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=3.0,
            seed=42,
        )
        gen = MinSnapTrajectoryGenerator(
            max_velocity=8.0,
            max_acceleration=15.0,
            num_waypoints=100,
        )
        raw_traj = gen.generate_trajectory(track, num_waypoints=100)
        projector = TrajectoryProjector(
            min_clearance=0.20,
            delta_crossing=0.15,
            w_tracking=1.0,
            w_smoothness=4.0,
            w_jerk=1.0,
            max_iterations=80,
            tolerance=0.05,
        )
        checker = CollisionChecker()
        return projector, track, raw_traj, checker

    def test_gate_constraints_satisfied(self, setup_projector_and_track):
        """Projected trajectory must enforce forward, ordered gate crossings within apertures."""
        projector, track, raw_traj, checker = setup_projector_and_track

        result: ProjectionResult = projector.project(raw_traj, track)

        assert result.success is True, f"Projection failed: {result.details}"
        assert len(result.gate_indices) == track.num_gates
        # Monotonic chronological order
        for i in range(len(result.gate_indices) - 1):
            assert result.gate_indices[i] < result.gate_indices[i + 1], (
                f"Gate indices not strictly monotonic: {result.gate_indices}"
            )

        # Check gate crossings with CollisionChecker
        proj_traj = result.trajectory
        report = checker.check_trajectory(proj_traj, track)

        # Gate pass rate should be 1.0 (all 5 gates passed in order)
        assert report.gate_pass_rate == 1.0, (
            f"Expected pass rate 1.0, got {report.gate_pass_rate} (passed: {report.gate_passages})"
        )
        assert report.gate_passages == list(range(track.num_gates)), (
            f"Passed gates {report.gate_passages} does not match expected {list(range(track.num_gates))}"
        )

    def test_projector_aperture_clearance(self, setup_projector_and_track):
        """Crossing points must lie within the aperture bounds minus clearance."""
        projector, track, raw_traj, _ = setup_projector_and_track

        result = projector.project(raw_traj, track)
        assert result.success is True

        positions = result.trajectory.positions

        for gi, gate in enumerate(track.gates):
            k = result.gate_indices[gi]
            # Entry and exit points
            p_entry = positions[k]
            p_exit = positions[k + 1]

            # Ray and normal
            ray = p_exit - p_entry
            denom = np.dot(gate.normal, ray)
            assert denom > 0, f"Gate {gi} traversal ray not along normal: {denom}"

            # Calculate intersection
            t = np.dot(gate.normal, gate.position - p_entry) / denom
            hit = p_entry + t * ray

            # Transform to gate local coordinates
            R = gate.rotation_matrix
            local_hit = R.T @ (hit - gate.position)

            eff_hw = (gate.width / 2.0) - projector.min_clearance + 0.05  # with tolerance
            eff_hh = (gate.height / 2.0) - projector.min_clearance + 0.05

            assert abs(local_hit[0]) <= eff_hw, (
                f"Gate {gi} local X {local_hit[0]:.3f} exceeds effective half-width {eff_hw:.3f}"
            )
            assert abs(local_hit[1]) <= eff_hh, (
                f"Gate {gi} local Y {local_hit[1]:.3f} exceeds effective half-height {eff_hh:.3f}"
            )

    def test_infeasible_gate_outside_arena(self):
        """Projector must detect and report infeasibility if a gate is outside arena bounds."""
        projector = TrajectoryProjector()
        # Gate far outside arena
        out_gate = Gate(position=np.array([50.0, 0.0, 2.0]), orientation=np.array([0.0, 0.0, 0.0, 1.0]))
        bad_track = RaceTrack(gates=[out_gate])
        traj = Trajectory(positions=np.zeros((100, 3)))

        result = projector.project(traj, bad_track)
        assert result.success is False
        assert "outside arena" in result.details.lower()

    def test_infeasible_too_few_waypoints(self):
        """Projector must gracefully reject trajectories with insufficient waypoints."""
        projector = TrajectoryProjector()
        track = RaceTrack.generate_random_track(num_gates=5, seed=1)
        tiny_traj = Trajectory(positions=np.zeros((2, 3)))

        result = projector.project(tiny_traj, track)
        assert result.success is False
        assert "too few waypoints" in result.details.lower()

    def test_infeasible_excessive_gates_count(self):
        """Projector must reject cases where gate count exceeds waypoint capacity."""
        projector = TrajectoryProjector()
        track = RaceTrack.generate_random_track(num_gates=40, seed=1)
        traj = Trajectory(positions=np.zeros((50, 3)))

        result = projector.project(traj, track)
        assert result.success is False
        assert "too many gates" in result.details.lower()

    def test_empty_track_handles_cleanly(self):
        """Empty track should return cleanly with success."""
        projector = TrajectoryProjector()
        empty_track = RaceTrack(gates=[])
        traj = Trajectory(positions=np.zeros((20, 3)))

        result = projector.project(traj, empty_track)
        assert result.success is True
        assert len(result.gate_indices) == 0

    def test_dynamic_limits_after_pipeline_integration(self):
        """Full pipeline with projector must strictly enforce max velocity and acceleration."""
        pipeline = AdaptationPipeline(
            num_gates=5,
            num_waypoints=100,
            max_velocity=8.0,
            max_acceleration=15.0,
        )
        orig_track = RaceTrack.generate_random_track(num_gates=5, seed=77)
        pert_track = orig_track.randomize_gates(sigma_pos=1.0, sigma_rot=15.0, seed=78)

        gen = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0, num_waypoints=100)
        orig_traj = gen.generate_trajectory(orig_track, num_waypoints=100)

        output = pipeline.adapt(
            previous_trajectory=orig_traj,
            previous_track=orig_track,
            current_track=pert_track,
            mode="geometric_only",
            use_projector=True,
            run_safety_check=True,
        )

        adapted = output.adapted_trajectory
        # Strict dynamic feasibility
        assert adapted.max_velocity <= 8.0 + 1e-2, (
            f"Velocity limit exceeded: {adapted.max_velocity:.2f} > 8.0 m/s"
        )
        assert adapted.max_acceleration <= 15.0 + 1e-2, (
            f"Acceleration limit exceeded: {adapted.max_acceleration:.2f} > 15.0 m/s^2"
        )

        # Intermediate report
        inter = output["intermediate"]
        assert "projection_success" in inter
        assert "projection_latency_ms" in inter

    def test_projector_latency_measured(self, setup_projector_and_track):
        """Latency must be measured, positive, and fast (< 200 ms)."""
        projector, track, raw_traj, _ = setup_projector_and_track

        result = projector.project(raw_traj, track)
        assert result.latency_ms > 0.0
        assert result.latency_ms < 200.0, f"Latency too high: {result.latency_ms:.1f} ms"

    def test_minsnap_replan_baseline_evaluation(self):
        """BenchmarkSuite must support minsnap_replan and produce valid metrics."""
        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100)
        suite = BenchmarkSuite(pipeline=pipeline)

        orig_track, pert_track, orig_traj, gt_traj = suite.generate_eval_case(
            num_gates=5, pos_sigma=0.5, rot_sigma=5.0, seed=123
        )

        res = suite.evaluate_case(
            orig_track=orig_track,
            pert_track=pert_track,
            orig_traj=orig_traj,
            gt_target_traj=gt_traj,
            method="minsnap_replan",
        )

        assert res.is_dynamically_feasible is True
        assert res.max_velocity <= 8.0 + 1e-2
        assert res.max_acceleration <= 15.0 + 1e-2
        assert res.inference_time_ms >= 0.0

    def test_waypoint_arena_bounds_enforced(self, setup_projector_and_track):
        """Projector must pull out-of-bound waypoints back within arena boundaries."""
        projector, track, raw_traj, _ = setup_projector_and_track

        # Deliberately push some waypoints far outside the 20x20x10 arena [-10, 10]
        corrupted_positions = raw_traj.positions.copy()
        corrupted_positions[10:15, 0] = 13.5  # Outside +10m bound
        corrupted_positions[25:30, 1] = -12.8 # Outside -10m bound
        corrupted_positions[40:45, 2] = 11.2  # Outside +10m ceiling

        corrupted_traj = Trajectory(
            positions=corrupted_positions,
            timestamps=raw_traj.timestamps.copy(),
        )

        result = projector.project(corrupted_traj, track)
        assert result.success is True, f"Projection failed: {result.details}"

        # Verify all waypoints are strictly within [bounds - margin]
        proj_positions = result.trajectory.positions
        half_x = projector.arena_size[0] / 2.0 - projector.arena_margin
        half_y = projector.arena_size[1] / 2.0 - projector.arena_margin
        z_max = projector.arena_size[2] - projector.arena_margin
        tol = projector.tolerance

        assert np.all(proj_positions[:, 0] >= -half_x - tol), "Waypoints violated min X arena bound"
        assert np.all(proj_positions[:, 0] <= half_x + tol), "Waypoints violated max X arena bound"
        assert np.all(proj_positions[:, 1] >= -half_y - tol), "Waypoints violated min Y arena bound"
        assert np.all(proj_positions[:, 1] <= half_y + tol), "Waypoints violated max Y arena bound"
        assert np.all(proj_positions[:, 2] >= 0.20 - tol), "Waypoints violated min Z arena floor"
        assert np.all(proj_positions[:, 2] <= z_max + tol), "Waypoints violated max Z arena ceiling"

    def test_projector_preserves_monotonic_order_with_perturbed_gates(self):
        """Monotonic gate order must be preserved across multiple perturbed tracks."""
        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100)
        projector = pipeline.projector
        checker = CollisionChecker()

        for seed in [101, 202, 303]:
            track = RaceTrack.generate_random_track(num_gates=5, seed=seed)
            gen = MinSnapTrajectoryGenerator(num_waypoints=100)
            traj = gen.generate_trajectory(track)

            res = projector.project(traj, track)
            assert res.success is True
            # Monotonicity check
            indices = res.gate_indices
            assert len(indices) == 5
            for i in range(len(indices) - 1):
                assert indices[i] < indices[i + 1]

            # CollisionChecker verification of ordered gate passages
            report = checker.check_trajectory(res.trajectory, track)
            assert report.gate_passages == [0, 1, 2, 3, 4]

    # =======================================================================
    #  Phase 5 Stage D — Approach / Departure Corridor Tests
    # =======================================================================

    def test_approach_exit_corridor_satisfied(self, setup_projector_and_track):
        """Approach (k-1) and departure (k+2) waypoints must respect corridor constraints."""
        projector, track, raw_traj, checker = setup_projector_and_track
        result = projector.project(raw_traj, track)
        assert result.success is True

        positions = result.trajectory.positions
        for gi, gate in enumerate(track.gates):
            k = result.gate_indices[gi]
            k_app = k - 1
            k_dep = k + 2
            center = gate.position
            normal = gate.normal
            R = gate.rotation_matrix
            eff_hw = (gate.width / 2.0) - projector.min_clearance + 0.05
            eff_hh = (gate.height / 2.0) - projector.min_clearance + 0.05

            # Approach waypoint must be upstream of the gate plane
            if k_app >= 0:
                p_app = positions[k_app]
                norm_disp_app = np.dot(normal, p_app - center)
                assert norm_disp_app <= -projector.delta_crossing + 0.05, (
                    f"Gate {gi} approach waypoint {k_app} not upstream: {norm_disp_app:.3f}"
                )
                local_app = R.T @ (p_app - center)
                assert abs(local_app[0]) <= eff_hw, f"Gate {gi} approach X out of corridor: {local_app[0]:.3f}"
                assert abs(local_app[1]) <= eff_hh, f"Gate {gi} approach Y out of corridor: {local_app[1]:.3f}"

            # Departure waypoint must be downstream of the gate plane
            if k_dep < len(positions):
                p_dep = positions[k_dep]
                norm_disp_dep = np.dot(normal, p_dep - center)
                assert norm_disp_dep >= projector.delta_crossing - 0.05, (
                    f"Gate {gi} departure waypoint {k_dep} not downstream: {norm_disp_dep:.3f}"
                )
                local_dep = R.T @ (p_dep - center)
                assert abs(local_dep[0]) <= eff_hw, f"Gate {gi} departure X out of corridor: {local_dep[0]:.3f}"
                assert abs(local_dep[1]) <= eff_hh, f"Gate {gi} departure Y out of corridor: {local_dep[1]:.3f}"

    def test_corridor_prevents_oblique_approach_collision(self):
        """An oblique approach trajectory that clips the gate frame without corridor
        must be successfully projected to satisfy safe clearance without frame collision."""
        gate = Gate(
            position=np.array([0.0, 0.0, 5.0]),
            orientation=np.array([0.0, 0.0, 0.0, 1.0]),  # normal along +Z
            width=1.5,
            height=1.5,
            thickness=0.1,
            gate_id=0,
        )
        track = RaceTrack(gates=[gate])

        # Synthesize an oblique trajectory where waypoints near the gate plane bank into the frame
        N = 20
        positions = np.zeros((N, 3))
        positions[:, 2] = np.linspace(2.0, 8.0, N)
        positions[:, 0] = np.sin(np.linspace(0, np.pi, N)) * 0.85
        positions[:, 1] = 0.0

        raw_traj = Trajectory(positions=positions)
        checker = CollisionChecker(drone_radius=0.15)

        # Unprojected trajectory hits the frame bar
        raw_rep = checker.check_trajectory(raw_traj, track)
        assert len(raw_rep.gate_collisions) > 0, "Synthesized raw trajectory must have a collision to test fix"

        # Corridor project
        projector = TrajectoryProjector(min_clearance=0.20, delta_crossing=0.15, delta_corridor=0.25)
        res = projector.project(raw_traj, track)
        assert res.success is True, f"Corridor projection failed: {res.details}"

        # Projected trajectory must clear the frame
        proj_rep = checker.check_trajectory(res.trajectory, track)
        assert 0 not in proj_rep.gate_collisions, (
            f"Corridor projection failed to eliminate frame collision: {proj_rep.gate_collisions}"
        )
        assert 0 in proj_rep.gate_passages, "Gate passage must be achieved"

    def test_closely_spaced_gates_corridor(self):
        """Closely spaced gates (2.5m apart) must be projected preserving monotonicity and limits."""
        track = RaceTrack.generate_random_track(
            num_gates=4,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=2.5,
            seed=999,
        )
        gen = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0, num_waypoints=100)
        raw_traj = gen.generate_trajectory(track)

        projector = TrajectoryProjector(min_clearance=0.20)
        res = projector.project(raw_traj, track)
        assert res.success is True
        assert len(res.gate_indices) == 4
        # Verify strict order
        for i in range(3):
            assert res.gate_indices[i] < res.gate_indices[i + 1]

        # Enforce dynamic limits and check safety
        feasible_traj, s = res.trajectory.enforce_dynamic_limits(8.0, 15.0)
        assert feasible_traj.max_velocity <= 8.0 + 1e-2
        assert feasible_traj.max_acceleration <= 15.0 + 1e-2

    def test_rotated_gates_corridor(self):
        """Gates with large 3D rotations must converge and enforce valid passage."""
        g0 = Gate.from_euler(position=np.array([-3.0, 0.0, 3.0]), euler_rpy=np.array([0.4, 0.3, -1.2]), gate_id=0)
        g1 = Gate.from_euler(position=np.array([0.0, 3.0, 5.0]), euler_rpy=np.array([-0.3, 0.4, 0.8]), gate_id=1)
        g2 = Gate.from_euler(position=np.array([3.0, 0.0, 7.0]), euler_rpy=np.array([0.2, -0.4, 2.1]), gate_id=2)
        track = RaceTrack(gates=[g0, g1, g2])

        gen = MinSnapTrajectoryGenerator(num_waypoints=80)
        raw = gen.generate_trajectory(track)

        projector = TrajectoryProjector()
        res = projector.project(raw, track)
        assert res.success is True, f"Failed on rotated gates: {res.details}"

        checker = CollisionChecker()
        rep = checker.check_trajectory(res.trajectory, track)
        assert rep.gate_pass_rate > 0.0


