"""
Integration tests for the adaptation pipeline and physical dynamic feasibility.

Validates that adapted trajectories strictly satisfy:
- max_velocity <= 8.0 m/s
- max_acceleration <= 15.0 m/s^2
under both geometric baseline and ML modes across perturbed tracks.
"""

import sys
import os
import numpy as np
import pytest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator
from core.adaptation_pipeline import AdaptationPipeline
from evaluation.metrics import TrajectoryMetrics


class TestAdaptationPipeline:

    @pytest.fixture
    def setup_tracks(self):
        """Create reference and perturbed race tracks."""
        num_gates = 5
        orig_track = RaceTrack.generate_random_track(
            num_gates=num_gates,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=3.0,
            seed=42,
        )
        gen = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0, num_waypoints=100)
        orig_traj = gen.generate_trajectory(orig_track, num_waypoints=100)

        # Perturbed track
        curr_track = orig_track.randomize_gates(sigma_pos=1.0, sigma_rot=15.0, seed=142)
        gt_traj = gen.generate_trajectory(curr_track, num_waypoints=100)

        return orig_track, curr_track, orig_traj, gt_traj

    def test_pipeline_geometric_only_dynamic_feasibility(self, setup_tracks):
        """Geometric-only adaptation must be strictly dynamically feasible."""
        orig_track, curr_track, orig_traj, gt_traj = setup_tracks

        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, max_velocity=8.0, max_acceleration=15.0)

        output = pipeline.adapt(
            previous_trajectory=orig_traj,
            previous_track=orig_track,
            current_track=curr_track,
            mode="geometric_only",
            run_safety_check=True,
        )

        adapted = output.adapted_trajectory

        # Strict physical feasibility assertion
        assert adapted.max_velocity <= 8.0 + 1e-2, (
            f"Adapted max velocity {adapted.max_velocity:.2f} > 8.0 m/s"
        )
        assert adapted.max_acceleration <= 15.0 + 1e-2, (
            f"Adapted max acceleration {adapted.max_acceleration:.2f} > 15.0 m/s^2"
        )

        # Metrics check
        dyn_feas = TrajectoryMetrics.compute_dynamic_feasibility(adapted, max_velocity=8.0, max_acceleration=15.0)
        assert dyn_feas["is_dynamically_feasible"] is True, f"Dynamic feasibility failed: {dyn_feas}"

    def test_pipeline_hybrid_dynamic_feasibility(self, setup_tracks):
        """Hybrid adaptation must be strictly dynamically feasible."""
        orig_track, curr_track, orig_traj, gt_traj = setup_tracks

        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, max_velocity=8.0, max_acceleration=15.0)
        pipeline.build_models()

        output = pipeline.adapt(
            previous_trajectory=orig_traj,
            previous_track=orig_track,
            current_track=curr_track,
            mode="hybrid",
            run_safety_check=True,
        )

        adapted = output.adapted_trajectory

        # Strict physical feasibility assertion
        assert adapted.max_velocity <= 8.0 + 1e-2, (
            f"Adapted max velocity {adapted.max_velocity:.2f} > 8.0 m/s"
        )
        assert adapted.max_acceleration <= 15.0 + 1e-2, (
            f"Adapted max acceleration {adapted.max_acceleration:.2f} > 15.0 m/s^2"
        )

        dyn_feas = TrajectoryMetrics.compute_dynamic_feasibility(adapted, max_velocity=8.0, max_acceleration=15.0)
        assert dyn_feas["is_dynamically_feasible"] is True

    def test_time_scaling_factor_recorded(self, setup_tracks):
        """Pipeline must log the time scaling factor applied in intermediate results."""
        orig_track, curr_track, orig_traj, gt_traj = setup_tracks

        pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, max_velocity=8.0, max_acceleration=15.0)

        output = pipeline.adapt(
            previous_trajectory=orig_traj,
            previous_track=orig_track,
            current_track=curr_track,
            mode="geometric_only",
        )

        assert "time_scaling_factor" in output["intermediate"]
        assert output["intermediate"]["time_scaling_factor"] >= 1.0
