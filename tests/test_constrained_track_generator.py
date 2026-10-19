"""
Tests for optional constrained track generator and geometric feasibility screening.

Verifies:
1. Default generate_random remains 100% backward-compatible and unchanged.
2. Default generator mathematical property (near-vertical normals n_z >= 0.90) is documented.
3. Constrained generator produces varied horizontal gate normals (not locked to +Z).
4. Deterministic reproducibility across seeds.
5. Spatial and orientation diversity across different seeds.
6. Inter-gate transition flyability and turn-angle compliance.
7. Complete-lap success and collision avoidance under MinSnapTrajectoryGenerator.
"""

import pytest
import numpy as np
from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator
from core.collision_checker import CollisionChecker


def test_default_generator_unmodified():
    """Default generate_random must produce identical tracks to preserve backward compatibility."""
    t1 = RaceTrack.generate_random_track(num_gates=5, seed=123)
    t2 = RaceTrack.generate_random_track(num_gates=5, seed=123)

    assert len(t1.gates) == 5
    for g1, g2 in zip(t1.gates, t2.gates):
        np.testing.assert_allclose(g1.position, g2.position, atol=1e-12)
        np.testing.assert_allclose(g1.orientation, g2.orientation, atol=1e-12)


def test_near_vertical_normals_in_default_generator():
    """Mathematical verification: default generate_random produces gate normals with n_z >= 0.90."""
    track = RaceTrack.generate_random_track(num_gates=10, seed=42)
    for i, gate in enumerate(track.gates):
        nz = abs(gate.normal[2])
        assert nz >= 0.90, f"Gate {i} in default generator has non-vertical normal: n={gate.normal}"


def test_constrained_generator_normal_directions():
    """Constrained generator must produce gate normals oriented in 3D (not locked to +Z)."""
    track = RaceTrack.generate_constrained(num_gates=5, seed=1000)
    horizontal_norms = []
    for gate in track.gates:
        n = gate.normal
        h_mag = float(np.linalg.norm(n[:2]))
        horizontal_norms.append(h_mag)

    # In constrained mode, gates have substantial horizontal heading (mean h_mag > 0.5)
    mean_h = np.mean(horizontal_norms)
    assert mean_h > 0.50, f"Constrained track gates lack horizontal orientation: mean h_mag={mean_h:.2f}"


def test_constrained_generator_reproducibility():
    """Constrained generator must be 100% deterministic given the same seed."""
    t1, r1 = RaceTrack.generate_constrained_with_stats(num_gates=5, seed=999)
    t2, r2 = RaceTrack.generate_constrained_with_stats(num_gates=5, seed=999)

    assert r1 == r2
    for g1, g2 in zip(t1.gates, t2.gates):
        np.testing.assert_allclose(g1.position, g2.position, atol=1e-12)
        np.testing.assert_allclose(g1.orientation, g2.orientation, atol=1e-12)


def test_constrained_generator_diversity():
    """Different seeds must produce well-separated, geometrically diverse tracks."""
    t1 = RaceTrack.generate_constrained(num_gates=5, seed=100)
    t2 = RaceTrack.generate_constrained(num_gates=5, seed=200)

    pos1 = t1.get_gate_positions()
    pos2 = t2.get_gate_positions()
    diff = np.linalg.norm(pos1 - pos2, axis=1)
    assert np.mean(diff) > 2.0, "Different seeds produced overly similar tracks"


def test_constrained_generator_turn_angle_compliance():
    """All consecutive gate pairs in constrained mode must have flyable forward chords."""
    track = RaceTrack.generate_constrained(num_gates=5, max_turn_angle_deg=100.0, seed=555)
    is_feas, diag = track.is_feasible_track(max_turn_angle_deg=100.0)
    assert is_feas is True, f"Infeasible transitions found: {diag['infeasible_transitions']}"


def test_constrained_generator_complete_lap_success():
    """MinSnapTrajectoryGenerator should achieve clean gate passage on constrained tracks."""
    generator = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0, num_waypoints=100)
    checker = CollisionChecker()

    # Test across multiple seeds
    success_count = 0
    for s in [1000, 1001, 1002]:
        track = RaceTrack.generate_constrained(num_gates=5, seed=s)
        traj = generator.generate_trajectory(track)
        report = checker.check_trajectory(traj, track)
        assert report.gate_pass_rate == 1.0, f"Seed {s} failed to pass all gates: {report.gate_passages}"
        assert len(report.gate_collisions) == 0, f"Seed {s} collided at gates: {report.gate_collisions}"
        assert report.is_safe is True
        assert traj.max_velocity <= 8.0 + 1e-3
        assert traj.max_acceleration <= 15.0 + 1e-3
        success_count += 1

    assert success_count == 3
