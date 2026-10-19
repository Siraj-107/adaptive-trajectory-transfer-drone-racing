"""
Phase 3 Model Forward-Pass, Gradient, and Pipeline Integration Tests.

Validates:
1. Individual forward pass for GatePoseNet, DisplacementNet, TrajectoryAdapterNet, TrajectoryRefinerNet.
2. Gradient computation, finite gradients, and single optimizer step for each model.
3. Kinematic consistency between predicted velocities and position derivatives.
4. Pipeline integration across all operating modes:
   - geometric_only
   - adapter_only
   - adapter_plus_refiner
   - full_pipeline
5. Strict dynamic constraint satisfaction (v <= 8.0 m/s, a <= 15.0 m/s²).
"""

import sys
import os
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.gate_pose_net import GatePoseNet
from models.displacement_net import DisplacementNet
from models.trajectory_adapter_net import TrajectoryAdapterNet
from models.trajectory_refiner_net import TrajectoryRefinerNet
from training.losses import PoseLoss, DisplacementLoss, TrajectoryAdaptationLoss, PhysicsInformedRefinementLoss
from core.adaptation_pipeline import AdaptationPipeline
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator


class TestGatePoseNet:
    """Phase 3B & 3C: GatePoseNet Forward & Gradient Tests."""

    @pytest.fixture
    def model(self):
        torch.manual_seed(42)
        return GatePoseNet(backbone="resnet18", pretrained=False, image_size=128, dropout=0.2)

    def test_forward_pass(self, model):
        """Input [B, 3, 128, 128] -> Output [B, 6] pose."""
        B = 4
        images = torch.rand(B, 3, 128, 128)
        model.eval()
        with torch.no_grad():
            output = model(images)

        assert "pose" in output
        assert "translation" in output
        assert "rotation" in output

        pose = output["pose"]
        assert pose.shape == (B, 6), f"Expected shape (B, 6), got {pose.shape}"
        assert output["translation"].shape == (B, 3)
        assert output["rotation"].shape == (B, 3)

        assert torch.all(torch.isfinite(pose)), "Pose tensor contains non-finite values"
        assert not torch.any(torch.isnan(pose)), "Pose contains NaN"
        assert not torch.any(torch.isinf(pose)), "Pose contains Inf"

    def test_backward_and_optimizer_step(self, model):
        """Verify gradient flow, finite gradients, and optimizer step."""
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = PoseLoss()

        B = 2
        images = torch.rand(B, 3, 128, 128)
        target_pose = torch.rand(B, 6)

        optimizer.zero_grad()
        output = model(images)
        loss_dict = loss_fn(output, target_pose)
        total_loss = loss_dict["total"]

        assert torch.isfinite(total_loss), "Loss is not finite"
        total_loss.backward()

        # Check parameter gradients
        grad_found = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert torch.all(torch.isfinite(param.grad)), f"Gradient for {name} contains non-finite values"
                grad_found = True

        assert grad_found, "No trainable parameters found"
        optimizer.step()


class TestDisplacementNet:
    """Phase 3B & 3C: DisplacementNet Forward & Gradient Tests."""

    @pytest.fixture
    def model(self):
        torch.manual_seed(42)
        return DisplacementNet(num_gates=5, hidden_dims=(256, 128, 64), dropout=0.1)

    def test_forward_pass(self, model):
        """Input prev [B, 5, 6], curr [B, 5, 6] -> Output [B, 5, 6]."""
        B = 4
        prev_gates = torch.rand(B, 5, 6)
        curr_gates = torch.rand(B, 5, 6)

        model.eval()
        with torch.no_grad():
            output = model(prev_gates, curr_gates)

        assert "displacement" in output
        disp = output["displacement"]
        assert disp.shape == (B, 5, 6), f"Expected shape (B, 5, 6), got {disp.shape}"
        assert torch.all(torch.isfinite(disp)), "Displacement contains non-finite values"
        assert not torch.any(torch.isnan(disp)), "Displacement contains NaN"
        assert not torch.any(torch.isinf(disp)), "Displacement contains Inf"

    def test_backward_and_optimizer_step(self, model):
        """Verify gradient flow and optimizer step."""
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = DisplacementLoss()

        B = 2
        prev_gates = torch.rand(B, 5, 6)
        curr_gates = torch.rand(B, 5, 6)
        target_disp = torch.rand(B, 5, 6)

        optimizer.zero_grad()
        output = model(prev_gates, curr_gates)
        loss_dict = loss_fn(output, target_disp)
        total_loss = loss_dict["total"]

        assert torch.isfinite(total_loss)
        total_loss.backward()

        grad_found = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert torch.all(torch.isfinite(param.grad)), f"Gradient for {name} contains non-finite values"
                grad_found = True

        assert grad_found
        optimizer.step()


class TestTrajectoryAdapterNet:
    """Phase 3B & 3C: TrajectoryAdapterNet Forward & Gradient Tests."""

    @pytest.fixture
    def model(self):
        torch.manual_seed(42)
        return TrajectoryAdapterNet(
            in_channels=6,
            encoder_channels=(64, 128, 256),
            decoder_channels=(256, 128, 64),
            displacement_dim=30,  # 5 gates * 6
            use_film=True,
            dropout=0.1,
        )

    def test_forward_pass(self, model):
        """Input trajectory [B, 6, 100], disp [B, 30] -> Output [B, 6, 100]."""
        B = 4
        traj = torch.rand(B, 6, 100)
        disp = torch.rand(B, 30)

        model.eval()
        with torch.no_grad():
            output = model(traj, disp)

        assert "adapted_trajectory" in output
        adapted = output["adapted_trajectory"]
        assert adapted.shape == (B, 6, 100), f"Expected shape (B, 6, 100), got {adapted.shape}"
        assert torch.all(torch.isfinite(adapted)), "Adapted trajectory contains non-finite values"
        assert not torch.any(torch.isnan(adapted)), "Adapted trajectory contains NaN"

    def test_backward_and_optimizer_step(self, model):
        """Verify gradient flow and optimizer step."""
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = TrajectoryAdaptationLoss()

        B = 2
        traj = torch.rand(B, 6, 100)
        disp = torch.rand(B, 30)
        target = torch.rand(B, 6, 100)

        optimizer.zero_grad()
        output = model(traj, disp)
        loss_dict = loss_fn(output, target)
        total_loss = loss_dict["total"]

        assert torch.isfinite(total_loss)
        total_loss.backward()

        grad_found = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert torch.all(torch.isfinite(param.grad)), f"Gradient for {name} contains non-finite values"
                grad_found = True

        assert grad_found
        optimizer.step()


class TestTrajectoryRefinerNet:
    """Phase 3B & 3C: TrajectoryRefinerNet Forward & Gradient Tests."""

    @pytest.fixture
    def model(self):
        torch.manual_seed(42)
        return TrajectoryRefinerNet(
            num_waypoints=100,
            state_dim=6,
            hidden_dims=(512, 256, 128),
            dropout=0.1,
            residual_mode=True,
            max_correction=0.5,
        )

    def test_forward_pass(self, model):
        """Input coarse [B, 100, 6] -> Output refined [B, 100, 6]."""
        B = 4
        traj = torch.rand(B, 100, 6)

        model.eval()
        with torch.no_grad():
            output = model(traj)

        assert "refined_trajectory" in output
        refined = output["refined_trajectory"]
        assert refined.shape == (B, 100, 6), f"Expected shape (B, 100, 6), got {refined.shape}"
        assert torch.all(torch.isfinite(refined)), "Refined trajectory contains non-finite values"
        assert not torch.any(torch.isnan(refined)), "Refined trajectory contains NaN"

    def test_backward_and_optimizer_step(self, model):
        """Verify gradient flow and optimizer step."""
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = PhysicsInformedRefinementLoss()

        B = 2
        traj = torch.rand(B, 100, 6)
        target = torch.rand(B, 100, 6)

        optimizer.zero_grad()
        output = model(traj)
        loss_dict = loss_fn(output, target)
        total_loss = loss_dict["total"]

        assert torch.isfinite(total_loss)
        total_loss.backward()

        grad_found = False
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert torch.all(torch.isfinite(param.grad)), f"Gradient for {name} contains non-finite values"
                grad_found = True

        assert grad_found
        optimizer.step()


class TestKinematicConsistencyAndPipelineIntegration:
    """Phase 3D, 3E, 3F, 3G: Kinematic Consistency & Full Pipeline Integration."""

    @pytest.fixture
    def tracks_and_reference(self):
        """Deterministic track pair and reference trajectory."""
        np.random.seed(42)
        prev_track = RaceTrack.generate_random_track(
            num_gates=5,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=2.5,
            seed=42,
        )
        curr_track = prev_track.perturb(
            position_sigma=1.0,
            rotation_sigma_deg=15.0,
            seed=42,
        )
        gen = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0, num_waypoints=100)
        ref_traj = gen.generate_trajectory(prev_track, num_waypoints=100)
        return prev_track, curr_track, ref_traj

    @pytest.fixture
    def pipeline(self):
        p = AdaptationPipeline(
            num_gates=5,
            num_waypoints=100,
            max_velocity=8.0,
            max_acceleration=15.0,
            device="cpu",
        )
        p.build_models()
        return p

    def test_kinematic_consistency_handling(self, pipeline, tracks_and_reference):
        """Verify that ML trajectory velocity output is checked and corrected if inconsistent."""
        prev_track, curr_track, ref_traj = tracks_and_reference

        # Raw output from untrained TrajectoryAdapterNet will have disconnected velocities
        output = pipeline.adapt(
            prev_trajectory=ref_traj,
            prev_track=prev_track,
            curr_track=curr_track,
            mode="adapter_only",
            run_safety_check=False,
        )
        adapted_traj = output["adapted_trajectory"]

        # Final adapted trajectory must be kinematically consistent
        consistency = adapted_traj.check_kinematic_consistency()
        assert consistency["mean_discrepancy"] < 1.0, (
            f"Mean kinematic discrepancy {consistency['mean_discrepancy']:.3f} m/s exceeds threshold"
        )
        assert adapted_traj.max_velocity <= 8.0 + 1e-3
        assert adapted_traj.max_acceleration <= 15.0 + 1e-3

    @pytest.mark.parametrize("mode", [
        "geometric_only",
        "adapter_only",
        "adapter_plus_refiner",
        "full_pipeline",
    ])
    def test_pipeline_modes_execution_and_physics(self, pipeline, tracks_and_reference, mode):
        """Validate execution, gate ordering, and dynamic feasibility across all 4 modes."""
        prev_track, curr_track, ref_traj = tracks_and_reference

        output = pipeline.adapt(
            prev_trajectory=ref_traj,
            prev_track=prev_track,
            curr_track=curr_track,
            mode=mode,
            run_safety_check=True,
        )

        traj = output["adapted_trajectory"]
        assert traj is not None
        assert traj.n_waypoints == 100
        assert traj.duration > 0
        assert not np.any(np.isnan(traj.positions))
        assert not np.any(np.isnan(traj.velocities))
        assert not np.any(np.isinf(traj.positions))
        assert not np.any(np.isinf(traj.velocities))

        # Strict dynamic limits enforcement
        assert traj.max_velocity <= 8.0 + 1e-3, (
            f"Mode {mode}: max_velocity {traj.max_velocity:.3f} > 8.0 m/s"
        )
        assert traj.max_acceleration <= 15.0 + 1e-3, (
            f"Mode {mode}: max_acceleration {traj.max_acceleration:.3f} > 15.0 m/s²"
        )

        # Safety report check
        report = output["safety_report"]
        assert report is not None
        assert hasattr(report, "gate_passages")
        assert hasattr(report, "gate_pass_rate")
        assert hasattr(report, "gate_collisions")
        assert hasattr(report, "is_safe")
