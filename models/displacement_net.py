"""
DisplacementNet — Model 2: Gate Displacement Estimation.

MLP with residual connections that takes previous and current gate poses
and estimates the per-gate displacement vectors (translation + rotation).
This model learns to identify and quantify how gates have moved between
race configurations.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class ResidualBlock(nn.Module):
    """Residual MLP block with optional dimension change.

    Uses a skip connection: output = ReLU(Linear(x) + project(x))
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_features, out_features),
            nn.BatchNorm1d(out_features),
        )

        # Skip connection: project if dimensions differ
        self.skip = (
            nn.Linear(in_features, out_features)
            if in_features != out_features
            else nn.Identity()
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.block(x) + self.skip(x))


class DisplacementNet(nn.Module):
    """Gate displacement estimation network.

    Architecture:
        [prev_gate_poses || curr_gate_poses] → ResidualMLP → per-gate Δ

    The network learns to map from concatenated previous and current gate
    pose arrays to displacement vectors, capturing both simple differences
    and more complex non-linear displacement patterns.

    Input:  Concatenated gate poses (B, num_gates * 6 * 2)
    Output: Per-gate displacement (B, num_gates * 6) as [Δx,Δy,Δz,Δr,Δp,Δy]
    """

    def __init__(
        self,
        num_gates: int = 5,
        pose_dim: int = 6,
        hidden_dims: tuple = (256, 128, 64),
        dropout: float = 0.1,
        use_residual: bool = True,
    ):
        super().__init__()

        self.num_gates = num_gates
        self.pose_dim = pose_dim
        self.input_dim = num_gates * pose_dim * 2  # prev + curr concatenated
        self.output_dim = num_gates * pose_dim      # displacement per gate

        # Build network
        layers = []
        in_dim = self.input_dim

        # Input projection
        layers.append(nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        ))

        # Hidden layers with optional residual connections
        for i in range(len(hidden_dims) - 1):
            if use_residual:
                layers.append(
                    ResidualBlock(hidden_dims[i], hidden_dims[i + 1], dropout)
                )
            else:
                layers.append(nn.Sequential(
                    nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                    nn.BatchNorm1d(hidden_dims[i + 1]),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ))

        self.feature_extractor = nn.Sequential(*layers)

        # Output head: separate translation and rotation predictions
        last_dim = hidden_dims[-1]

        self.translation_head = nn.Sequential(
            nn.Linear(last_dim, last_dim),
            nn.ReLU(inplace=True),
            nn.Linear(last_dim, num_gates * 3),  # Δx, Δy, Δz per gate
        )

        self.rotation_head = nn.Sequential(
            nn.Linear(last_dim, last_dim),
            nn.ReLU(inplace=True),
            nn.Linear(last_dim, num_gates * 3),  # Δr, Δp, Δy per gate
        )

        # Baseline: also compute simple difference for comparison
        self.use_diff_baseline = True

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        prev_gates: torch.Tensor,
        curr_gates: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            prev_gates: Previous gate poses (B, num_gates, 6) or (B, num_gates*6).
            curr_gates: Current gate poses (B, num_gates, 6) or (B, num_gates*6).

        Returns:
            Dict containing:
                - 'displacement': Full displacement (B, num_gates, 6)
                - 'translation_displacement': Position part (B, num_gates, 3)
                - 'rotation_displacement': Rotation part (B, num_gates, 3)
                - 'simple_diff': Baseline simple difference (B, num_gates, 6)
        """
        B = prev_gates.shape[0]

        # Flatten inputs
        prev_flat = prev_gates.reshape(B, -1)
        curr_flat = curr_gates.reshape(B, -1)

        # Concatenate
        combined = torch.cat([prev_flat, curr_flat], dim=1)

        # Feature extraction
        features = self.feature_extractor(combined)

        # Predict displacements
        delta_trans = self.translation_head(features).reshape(B, self.num_gates, 3)
        delta_rot = self.rotation_head(features).reshape(B, self.num_gates, 3)
        displacement = torch.cat([delta_trans, delta_rot], dim=2)

        # Simple difference baseline
        prev_reshaped = prev_flat.reshape(B, self.num_gates, self.pose_dim)
        curr_reshaped = curr_flat.reshape(B, self.num_gates, self.pose_dim)
        simple_diff = curr_reshaped - prev_reshaped

        return {
            "displacement": displacement,
            "translation_displacement": delta_trans,
            "rotation_displacement": delta_rot,
            "simple_diff": simple_diff,
        }

    def predict(
        self,
        prev_gates: torch.Tensor,
        curr_gates: torch.Tensor,
    ) -> torch.Tensor:
        """Convenience method for inference.

        Returns:
            Displacement tensor (B, num_gates, 6).
        """
        self.eval()
        with torch.no_grad():
            result = self.forward(prev_gates, curr_gates)
        return result["displacement"]

    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
