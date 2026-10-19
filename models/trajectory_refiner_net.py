"""
TrajectoryRefinerNet — Model 4: Local Trajectory Optimization / Refinement.

Lightweight MLP that takes a coarsely adapted trajectory and refines it
for smoothness, dynamic feasibility, and gate passage. Predicts residual
corrections (not absolute positions) for stable training.

Trained with physics-informed losses (velocity smoothness, acceleration
limits, gate passage constraints) in addition to standard reconstruction loss.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class ResidualMLPBlock(nn.Module):
    """Residual MLP block for trajectory refinement."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.block(x) + x)


class TrajectoryRefinerNet(nn.Module):
    """Trajectory refinement network with residual prediction.

    Architecture:
        Flatten trajectory → Input projection → N × ResidualMLP blocks →
        Dual heads (position corrections + velocity corrections) → Reshape

    The network predicts small corrections to the coarse trajectory,
    ensuring the refined output is close to the input but smoother
    and more dynamically feasible.

    Input:  Coarse trajectory (B, T, 6) — [x, y, z, vx, vy, vz] per waypoint
    Output: Refined trajectory (B, T, 6) — corrected positions and velocities

    Key Design Decisions:
        - Residual mode: output = input + predicted_correction
        - Correction magnitude is regularized (tanh scaling)
        - Separate position and velocity heads allow different learning rates
    """

    def __init__(
        self,
        num_waypoints: int = 100,
        state_dim: int = 6,
        hidden_dims: tuple = (512, 256, 128),
        num_residual_blocks: int = 3,
        dropout: float = 0.1,
        residual_mode: bool = True,
        max_correction: float = 0.5,
    ):
        """
        Args:
            num_waypoints: Number of trajectory waypoints.
            state_dim: Dimension per waypoint (6 = [x,y,z,vx,vy,vz]).
            hidden_dims: Sizes for the projection layers.
            num_residual_blocks: Number of residual MLP blocks.
            dropout: Dropout rate.
            residual_mode: If True, predict corrections; else predict absolute.
            max_correction: Maximum correction magnitude (meters/m·s⁻¹).
        """
        super().__init__()

        self.num_waypoints = num_waypoints
        self.state_dim = state_dim
        self.residual_mode = residual_mode
        self.max_correction = max_correction

        input_dim = num_waypoints * state_dim

        # Input projection with progressive dimensionality reduction
        proj_layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            proj_layers.extend([
                nn.Linear(in_d, h_d),
                nn.LayerNorm(h_d),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_d = h_d
        self.input_projection = nn.Sequential(*proj_layers)

        # Residual refinement blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualMLPBlock(hidden_dims[-1], dropout)
              for _ in range(num_residual_blocks)]
        )

        # Expansion back to trajectory space
        self.expansion = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Dual output heads
        self.position_head = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], num_waypoints * 3),
        )

        self.velocity_head = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], num_waypoints * 3),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights — small init for residual heads."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Even smaller init for output heads (start near zero correction)
        for head in [self.position_head, self.velocity_head]:
            for m in head.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.01)

    def forward(
        self,
        trajectory: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            trajectory: Coarse adapted trajectory (B, T, 6) or (B, 6, T).

        Returns:
            Dict containing:
                - 'refined_trajectory': Refined output (B, T, 6)
                - 'position_correction': Position deltas (B, T, 3)
                - 'velocity_correction': Velocity deltas (B, T, 3)
                - 'correction_magnitude': L2 norm of corrections (scalar)
        """
        B = trajectory.shape[0]

        # Ensure (B, T, C) format
        if trajectory.shape[1] == self.state_dim:
            trajectory = trajectory.permute(0, 2, 1)  # (B, C, T) → (B, T, C)

        # Flatten trajectory
        x = trajectory.reshape(B, -1)

        # Process through network
        x = self.input_projection(x)
        x = self.residual_blocks(x)
        x = self.expansion(x)

        # Predict corrections
        pos_corr = self.position_head(x).reshape(B, self.num_waypoints, 3)
        vel_corr = self.velocity_head(x).reshape(B, self.num_waypoints, 3)

        # Scale corrections with tanh to limit magnitude
        if self.residual_mode:
            pos_corr = torch.tanh(pos_corr) * self.max_correction
            vel_corr = torch.tanh(vel_corr) * self.max_correction

        # Apply corrections
        correction = torch.cat([pos_corr, vel_corr], dim=2)  # (B, T, 6)

        if self.residual_mode:
            refined = trajectory + correction
        else:
            refined = correction

        # Compute correction magnitude for monitoring
        corr_mag = torch.mean(torch.norm(correction, dim=2))

        return {
            "refined_trajectory": refined,
            "position_correction": pos_corr,
            "velocity_correction": vel_corr,
            "correction_magnitude": corr_mag,
        }

    def predict(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Convenience method for inference.

        Returns:
            Refined trajectory (B, T, 6).
        """
        self.eval()
        with torch.no_grad():
            result = self.forward(trajectory)
        return result["refined_trajectory"]

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
