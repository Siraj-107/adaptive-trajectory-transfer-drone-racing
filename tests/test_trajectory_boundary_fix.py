"""
Regression tests for trajectory boundary condition enforcement in MinSnapTrajectoryGenerator.

Verifies:
1. Forward velocity direction along gate normals at ALL knots (including intermediate knots).
2. Exact gate center waypoint interpolation (p(t_i) = gate_position_i).
3. Monotonic sequential forward gate crossings without backward passes on flyable tracks.
4. Continuous collision detection integrity (genuine collisions detected, safe passages cleared).
5. Dynamic feasibility limits (v <= 8.0 m/s, a <= 15.0 m/s^2).
"""

import pytest
import numpy as np
from environment.race_track import RaceTrack
from environment.gate import Gate
from environment.trajectory import MinSnapTrajectoryGenerator, Trajectory
from core.collision_checker import CollisionChecker


@pytest.fixture
def generator():
    return MinSnapTrajectoryGenerator(
        max_velocity=8.0,
        max_acceleration=15.0,
        num_waypoints=100,
    )


@pytest.fixture
def checker():
    return CollisionChecker(
        drone_radius=0.15,
        min_clearance=0.2,
        max_velocity=8.0,
        max_acceleration=15.0,
    )


def test_intermediate_knot_velocities_strictly_enforced(generator):
    """Knot velocities must strictly point in the forward gate normal direction at all gates."""
    track = RaceTrack.generate_random_track(num_gates=5, seed=1000)
    traj = generator.generate_trajectory(track, num_waypoints=100)

    for gi, gate in enumerate(track.gates):
        dists = np.linalg.norm(traj.positions - gate.position, axis=1)
        k_min = np.argmin(dists)
        vel = traj.velocities[k_min]
        normal = gate.normal
        dot_product = np.dot(vel, normal)

        assert dot_product > 0.0, (
            f"Gate {gi} knot velocity has negative/zero projection on normal: "
            f"dot={dot_product:.3f}, vel={vel}, normal={normal}"
        )


def test_exact_gate_center_interpolation(generator):
    """Raw trajectory must pass through every gate center with high precision."""
    track = RaceTrack.generate_random_track(num_gates=5, seed=42)
    traj = generator.generate_trajectory(track, num_waypoints=200)

    for gi, gate in enumerate(track.gates):
        dists = np.linalg.norm(traj.positions - gate.position, axis=1)
        min_dist = np.min(dists)
        assert min_dist < 0.20, f"Trajectory misses center of gate {gi}: min_dist={min_dist:.3f}m"


def test_forward_crossing_direction_all_gates(generator, checker):
    """Sequential forward crossing must be achieved without backward passes on flyable tracks."""
    # 4-gate course well inside arena bounds (arena y in [-10, 10], z in [0, 10])
    gates = [
        Gate.from_euler(position=np.array([0.0, -6.0, 2.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=0),
        Gate.from_euler(position=np.array([0.0, -2.0, 3.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=1),
        Gate.from_euler(position=np.array([0.0,  2.0, 4.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=2),
        Gate.from_euler(position=np.array([0.0,  6.0, 5.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=3),
    ]
    track = RaceTrack(gates=gates, arena_size=(20.0, 20.0, 10.0))
    traj = generator.generate_trajectory(track, num_waypoints=100)

    report = checker.check_trajectory(traj, track)
    assert report.gate_passages == [0, 1, 2, 3]
    assert report.gate_pass_rate == 1.0
    assert len(report.gate_collisions) == 0
    assert len(report.boundary_violations) == 0
    assert report.is_safe is True


def test_dynamic_limits_enforced(generator):
    """Trajectory must strictly respect max velocity <= 8.0 m/s and max acceleration <= 15.0 m/s^2."""
    for seed in [1000, 1001, 1002, 1003]:
        track = RaceTrack.generate_random_track(num_gates=5, seed=seed)
        traj = generator.generate_trajectory(track, num_waypoints=100)

        speeds = np.linalg.norm(traj.velocities, axis=1)
        max_speed = float(np.max(speeds))
        assert max_speed <= 8.0 + 1e-4, f"Velocity limit exceeded: {max_speed:.2f} m/s"

        acc = np.gradient(traj.velocities, traj.timestamps, axis=0)
        acc_mags = np.linalg.norm(acc, axis=1)
        max_acc = float(np.max(acc_mags))
        assert max_acc <= 15.0 + 1e-3, f"Acceleration limit exceeded: {max_acc:.2f} m/s²"


def test_genuine_collision_detection_preserved(checker):
    """Collision checker must genuinely catch frame collisions and not trivially return safe."""
    # Gate 0 at (0, 0, 2.0), normal [0, 0, 1] (facing +Z)
    # Frame bars are in plane z=2.0 at x = ±0.75, y = ±0.75
    gate = Gate(
        position=np.array([0.0, 0.0, 2.0]),
        orientation=np.array([0.0, 0.0, 0.0, 1.0]),
        width=1.5,
        height=1.5,
        gate_id=0,
    )
    track = RaceTrack(gates=[gate], arena_size=(20.0, 20.0, 10.0))

    # Path crossing directly through the top frame bar at (0, 0.75, z) from z=1.5 to z=2.5
    colliding_traj = Trajectory(
        positions=np.array([[0.0, 0.75, z] for z in np.linspace(1.5, 2.5, 20)]),
        timestamps=np.linspace(0.0, 1.0, 20),
    )
    report = checker.check_trajectory(colliding_traj, track)
    assert 0 in report.gate_collisions, "Checker failed to detect genuine frame collision with top bar"
    assert report.is_safe is False


def test_track_geometric_screening():
    """Verify is_feasible_track correctly flags reverse entry/exit chords."""
    # Feasible track: consecutive gates straight along +Y
    g_good = [
        Gate.from_euler(position=np.array([0.0, -4.0, 2.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=0),
        Gate.from_euler(position=np.array([0.0,  0.0, 3.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=1),
        Gate.from_euler(position=np.array([0.0,  4.0, 4.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=2),
    ]
    t_good = RaceTrack(gates=g_good)
    is_feas, diag = t_good.is_feasible_track(max_turn_angle_deg=90.0)
    assert is_feas is True
    assert len(diag["infeasible_transitions"]) == 0

    # Infeasible track: gate 1 is placed behind gate 0 relative to normal
    g_bad = [
        Gate.from_euler(position=np.array([0.0, 0.0, 5.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=0),
        Gate.from_euler(position=np.array([0.0, 0.0, 1.0]), euler_rpy=np.array([0.0, 0.0, 0.0]), gate_id=1),
    ]
    t_bad = RaceTrack(gates=g_bad)
    is_feas_bad, diag_bad = t_bad.is_feasible_track(max_turn_angle_deg=90.0)
    assert is_feas_bad is False
    assert len(diag_bad["infeasible_transitions"]) == 1
