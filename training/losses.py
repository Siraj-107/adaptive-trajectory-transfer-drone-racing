"""
Custom loss functions for each model in the adaptation pipeline.

Each loss is designed for its specific model's task:
1. PoseLoss: Weighted MSE for gate pose estimation
2. DisplacementLoss: L1 + L2 for displacement vectors
3. TrajectoryAdaptationLoss: Chamfer + waypoint MSE + smoothness
4. PhysicsInformedRefinementLoss: MSE + physics constraints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class PoseLoss(nn.Module):
    """Loss for GatePoseNet: weighted combination of translation and rotation MSE.

    Translation and rotation have different scales, so separate weights
    allow balancing their contributions during training.
    """

    def __init__(
        self,
        translation_weight: float = 1.0,
        rotation_weight: float = 0.5,
    ):
        super().__init__()
        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight
        self.mse = nn.MSELoss()

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: Dict with 'translation' (B, 3) and 'rotation' (B, 3).
            target: Ground truth pose (B, 6) as [x, y, z, r, p, y].

        Returns:
            Dict with 'total', 'translation_loss', 'rotation_loss'.
        """
        target_trans = target[:, :3]
        target_rot = target[:, 3:6]

        trans_loss = self.mse(pred["translation"], target_trans)
        rot_loss = self.mse(pred["rotation"], target_rot)

        total = (
            self.translation_weight * trans_loss
            + self.rotation_weight * rot_loss
        )

        return {
            "total": total,
            "translation_loss": trans_loss,
            "rotation_loss": rot_loss,
        }


class DisplacementLoss(nn.Module):
    """Loss for DisplacementNet: L1 + L2 on displacement vectors.

    L1 encourages sparse corrections, L2 penalizes large errors.
    Separate terms for translation and rotation components.
    """

    def __init__(
        self,
        l1_weight: float = 0.5,
        l2_weight: float = 1.0,
        translation_weight: float = 1.0,
        rotation_weight: float = 0.5,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: Dict with 'displacement' (B, G, 6).
            target: Ground truth displacement (B, G, 6).

        Returns:
            Dict with 'total', 'l1', 'l2', 'translation_loss', 'rotation_loss'.
        """
        predicted = pred["displacement"]

        # Overall L1 + L2
        l1 = F.l1_loss(predicted, target)
        l2 = F.mse_loss(predicted, target)

        # Per-component
        trans_loss = F.mse_loss(predicted[:, :, :3], target[:, :, :3])
        rot_loss = F.mse_loss(predicted[:, :, 3:], target[:, :, 3:])

        total = (
            self.l1_weight * l1
            + self.l2_weight * l2
            + self.translation_weight * trans_loss
            + self.rotation_weight * rot_loss
        )

        return {
            "total": total,
            "l1": l1,
            "l2": l2,
            "translation_loss": trans_loss,
            "rotation_loss": rot_loss,
        }


class TrajectoryAdaptationLoss(nn.Module):
    """Loss for TrajectoryAdapterNet: multi-objective trajectory loss.

    Combines:
    - Waypoint MSE: point-wise reconstruction accuracy
    - Chamfer distance: overall shape similarity
    - Smoothness: penalize jerky trajectories
    - Gate passage: soft constraint for passing through gates
    """

    def __init__(
        self,
        waypoint_weight: float = 1.0,
        chamfer_weight: float = 0.5,
        smoothness_weight: float = 0.1,
        velocity_weight: float = 0.3,
    ):
        super().__init__()
        self.waypoint_weight = waypoint_weight
        self.chamfer_weight = chamfer_weight
        self.smoothness_weight = smoothness_weight
        self.velocity_weight = velocity_weight

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: Dict with 'adapted_trajectory' (B, 6, T) or (B, T, 6).
            target: Ground truth trajectory (B, 6, T) or (B, T, 6).

        Returns:
            Dict with 'total' and component losses.
        """
        predicted = pred["adapted_trajectory"]

        # Ensure (B, C, T) format
        if predicted.shape[-1] != target.shape[-1]:
            if predicted.dim() == 3 and predicted.shape[1] == 6:
                pass  # already (B, 6, T)
            else:
                predicted = predicted.permute(0, 2, 1)
                target = target.permute(0, 2, 1)

        # Position channels (first 3)
        pred_pos = predicted[:, :3, :]  # (B, 3, T)
        tgt_pos = target[:, :3, :]

        # Velocity channels (last 3)
        pred_vel = predicted[:, 3:6, :]
        tgt_vel = target[:, 3:6, :]

        # 1. Waypoint MSE (position)
        waypoint_loss = F.mse_loss(pred_pos, tgt_pos)

        # 2. Chamfer distance (approximate)
        chamfer_loss = self._chamfer_distance(
            pred_pos.permute(0, 2, 1),  # (B, T, 3)
            tgt_pos.permute(0, 2, 1),
        )

        # 3. Smoothness: penalize second-order differences (acceleration)
        smoothness_loss = self._smoothness_loss(pred_pos)

        # 4. Velocity reconstruction
        velocity_loss = F.mse_loss(pred_vel, tgt_vel)

        total = (
            self.waypoint_weight * waypoint_loss
            + self.chamfer_weight * chamfer_loss
            + self.smoothness_weight * smoothness_loss
            + self.velocity_weight * velocity_loss
        )

        return {
            "total": total,
            "waypoint_loss": waypoint_loss,
            "chamfer_loss": chamfer_loss,
            "smoothness_loss": smoothness_loss,
            "velocity_loss": velocity_loss,
        }

    @staticmethod
    def _chamfer_distance(
        pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute (approximate) Chamfer distance between point sets.

        Args:
            pred: (B, N, 3) predicted positions.
            target: (B, M, 3) target positions.

        Returns:
            Scalar Chamfer distance.
        """
        # Pairwise distances
        diff = pred.unsqueeze(2) - target.unsqueeze(1)  # (B, N, M, 3)
        dist = torch.sum(diff ** 2, dim=-1)  # (B, N, M)

        # Min distances in both directions
        min_pred_to_tgt = torch.mean(torch.min(dist, dim=2).values)
        min_tgt_to_pred = torch.mean(torch.min(dist, dim=1).values)

        return (min_pred_to_tgt + min_tgt_to_pred) / 2.0

    @staticmethod
    def _smoothness_loss(trajectory: torch.Tensor) -> torch.Tensor:
        """Smoothness loss: penalize large second derivatives.

        Args:
            trajectory: (B, 3, T) trajectory positions.

        Returns:
            Scalar smoothness loss.
        """
        # First differences (velocity proxy)
        d1 = trajectory[:, :, 1:] - trajectory[:, :, :-1]
        # Second differences (acceleration proxy)
        d2 = d1[:, :, 1:] - d1[:, :, :-1]
        return torch.mean(d2 ** 2)


class PhysicsInformedRefinementLoss(nn.Module):
    """Loss for TrajectoryRefinerNet: reconstruction + physics constraints.

    Combines standard reconstruction loss with physics-based penalties:
    - Position reconstruction accuracy
    - Velocity smoothness constraint
    - Acceleration limit enforcement
    - Jerk minimization (for smooth trajectories)
    - Correction magnitude regularization
    """

    def __init__(
        self,
        reconstruction_weight: float = 1.0,
        smoothness_weight: float = 0.05,
        velocity_weight: float = 0.1,
        acceleration_weight: float = 0.2,
        jerk_weight: float = 0.02,
        kinematic_weight: float = 0.1,
        correction_weight: float = 0.01,
        max_velocity: float = 8.0,
        max_acceleration: float = 15.0,
        dt: float = 0.05,
    ):
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
        self.smoothness_weight = smoothness_weight
        self.velocity_weight = velocity_weight
        self.acceleration_weight = acceleration_weight
        self.jerk_weight = jerk_weight
        self.kinematic_weight = kinematic_weight
        self.correction_weight = correction_weight
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.dt = max(dt, 1e-4)

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: torch.Tensor,
        dt: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: Dict with 'refined_trajectory' (B, T, 6),
                  'correction_magnitude' (scalar).
            target: Ground truth refined trajectory (B, T, 6).
            dt: Optional scalar or (B,) tensor of time steps per trajectory.

        Returns:
            Dict with 'total' and component losses.
        """
        refined = pred["refined_trajectory"]
        eff_dt = dt if dt is not None else self.dt
        if isinstance(eff_dt, torch.Tensor) and eff_dt.ndim == 1:
            eff_dt = eff_dt.view(-1, 1, 1)

        # Split positions and velocities
        pred_pos = refined[:, :, :3]   # (B, T, 3)
        pred_vel = refined[:, :, 3:6]  # (B, T, 3)
        tgt_pos = target[:, :, :3]
        tgt_vel = target[:, :, 3:6]

        # 1. Reconstruction loss
        pos_loss = F.mse_loss(pred_pos, tgt_pos)
        vel_loss = F.mse_loss(pred_vel, tgt_vel)
        reconstruction = pos_loss + 0.5 * vel_loss

        # 2. Velocity smoothness & bounds in SI units
        vel_diff = (pred_vel[:, 1:, :] - pred_vel[:, :-1, :]) / eff_dt
        smoothness = torch.mean(vel_diff ** 2)

        speed = torch.norm(pred_vel, dim=-1)
        vel_violation = F.relu(speed - self.max_velocity)
        vel_penalty = torch.mean(vel_violation ** 2)

        # 3. Acceleration in SI units (m/s^2)
        acceleration = vel_diff  # dv / dt
        acc_magnitude = torch.norm(acceleration, dim=-1)
        acc_violation = F.relu(acc_magnitude - self.max_acceleration)
        acc_penalty = torch.mean(acc_violation ** 2)

        # 4. Jerk in SI units (m/s^3)
        jerk = (acceleration[:, 1:, :] - acceleration[:, :-1, :]) / eff_dt
        jerk_penalty = torch.mean(jerk ** 2)

        # 5. Kinematic consistency: dp/dt should match v
        pos_velocity = (pred_pos[:, 1:, :] - pred_pos[:, :-1, :]) / eff_dt
        mid_pred_vel = 0.5 * (pred_vel[:, 1:, :] + pred_vel[:, :-1, :])
        kinematic_penalty = F.mse_loss(pos_velocity, mid_pred_vel)

        # 6. Correction magnitude regularization
        correction_penalty = pred.get(
            "correction_magnitude", torch.tensor(0.0, device=refined.device)
        )

        total = (
            self.reconstruction_weight * reconstruction
            + self.smoothness_weight * smoothness
            + self.velocity_weight * vel_penalty
            + self.acceleration_weight * acc_penalty
            + self.jerk_weight * jerk_penalty
            + self.kinematic_weight * kinematic_penalty
            + self.correction_weight * correction_penalty
        )

        return {
            "total": total,
            "reconstruction": reconstruction,
            "position_loss": pos_loss,
            "velocity_loss": vel_loss,
            "smoothness": smoothness,
            "velocity_penalty": vel_penalty,
            "acceleration_penalty": acc_penalty,
            "jerk_penalty": jerk_penalty,
            "kinematic_penalty": kinematic_penalty,
            "correction_penalty": correction_penalty,
        }
