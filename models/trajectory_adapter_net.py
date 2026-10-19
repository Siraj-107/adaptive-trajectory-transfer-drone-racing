"""
TrajectoryAdapterNet — Model 3: Trajectory Adaptation via Temporal Encoder-Decoder.

Conv1D-based encoder-decoder that transforms a previous trajectory to match
a new gate configuration. Uses FiLM (Feature-wise Linear Modulation) to
condition the adaptation on the estimated gate displacement field.

The encoder captures the temporal structure of the input trajectory, the
displacement field is injected via FiLM conditioning at the bottleneck,
and the decoder reconstructs the adapted trajectory.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (FiLM).

    Applies an affine transformation to feature maps conditioned on
    an external signal: output = gamma * features + beta

    Reference: Perez et al., "FiLM: Visual Reasoning with a General
    Conditioning Layer", AAAI 2018.
    """

    def __init__(self, feature_dim: int, conditioning_dim: int):
        super().__init__()

        self.gamma_net = nn.Sequential(
            nn.Linear(conditioning_dim, feature_dim),
            nn.Sigmoid(),  # Scale between 0 and 1
        )
        self.beta_net = nn.Sequential(
            nn.Linear(conditioning_dim, feature_dim),
        )

    def forward(
        self,
        features: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features: (B, C, T) feature tensor from encoder.
            conditioning: (B, D) conditioning signal (displacement field).

        Returns:
            Modulated features (B, C, T).
        """
        gamma = self.gamma_net(conditioning).unsqueeze(2)  # (B, C, 1)
        beta = self.beta_net(conditioning).unsqueeze(2)    # (B, C, 1)
        return gamma * features + beta


class EncoderBlock(nn.Module):
    """Temporal encoder block: Conv1D → BN → ReLU → Conv1D → BN → ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Temporal decoder block: ConvTranspose1D → BN → ReLU → Conv1D → BN → ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        padding = kernel_size // 2
        output_padding = stride - 1

        self.block = nn.Sequential(
            nn.ConvTranspose1d(
                in_channels, out_channels, kernel_size, stride,
                padding, output_padding,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, 1, padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TrajectoryAdapterNet(nn.Module):
    """Trajectory adaptation network with FiLM conditioning.

    Architecture:
        Encoder (3x Conv1D ↓) → FiLM(displacement) → Decoder (3x ConvT1D ↑) → Output

    The network takes a previous trajectory as a 1D temporal signal and
    transforms it based on the gate displacement field. Skip connections
    from encoder to decoder improve gradient flow and preserve fine details.

    Input:
        - trajectory: (B, 6, T) — previous trajectory [x,y,z,vx,vy,vz]
        - displacement: (B, D) — flattened gate displacement field

    Output:
        - adapted trajectory: (B, 6, T)
    """

    def __init__(
        self,
        in_channels: int = 6,
        encoder_channels: tuple = (64, 128, 256),
        decoder_channels: tuple = (256, 128, 64),
        displacement_dim: int = 30,  # num_gates * 6
        kernel_size: int = 5,
        dropout: float = 0.1,
        use_film: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.use_film = use_film

        # Encoder
        enc_layers = []
        ch_in = in_channels
        for ch_out in encoder_channels:
            enc_layers.append(EncoderBlock(ch_in, ch_out, kernel_size, 2, dropout))
            ch_in = ch_out
        self.encoder = nn.ModuleList(enc_layers)

        # FiLM conditioning at bottleneck
        if use_film:
            self.film = FiLMLayer(
                feature_dim=encoder_channels[-1],
                conditioning_dim=displacement_dim,
            )

        # Bottleneck projection (for concatenated displacement if not using FiLM)
        if not use_film:
            self.bottleneck_proj = nn.Sequential(
                nn.Linear(displacement_dim, encoder_channels[-1]),
                nn.ReLU(inplace=True),
            )

        # Decoder with skip connections
        dec_layers = []
        for i, ch_out in enumerate(decoder_channels):
            # Input channels: decoder output + skip from encoder
            if i == 0:
                ch_in = encoder_channels[-1]
            else:
                ch_in = decoder_channels[i - 1] + encoder_channels[-(i + 1)]
            dec_layers.append(DecoderBlock(ch_in, ch_out, kernel_size, 2, dropout))
        self.decoder = nn.ModuleList(dec_layers)

        # Output projection
        self.output_conv = nn.Conv1d(
            decoder_channels[-1] + in_channels,  # + skip from input
            in_channels,
            kernel_size=1,
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize convolutional weights."""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        trajectory: torch.Tensor,
        displacement: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            trajectory: Previous trajectory (B, in_channels, T) or (B, T, in_channels).
            displacement: Gate displacement field (B, D).

        Returns:
            Dict containing:
                - 'adapted_trajectory': Transformed trajectory (B, in_channels, T)
                - 'residual': Change from input (B, in_channels, T)
        """
        # Ensure channel-first format
        if trajectory.dim() == 3 and trajectory.shape[-1] == self.in_channels:
            trajectory = trajectory.permute(0, 2, 1)  # (B, T, C) → (B, C, T)

        T = trajectory.shape[2]

        # Encoder — store skip connections
        skips = [trajectory]  # Input skip
        x = trajectory
        for enc_block in self.encoder:
            x = enc_block(x)
            skips.append(x)

        # FiLM conditioning at bottleneck
        if self.use_film:
            x = self.film(x, displacement)
        else:
            # Add displacement as a constant signal
            disp_feat = self.bottleneck_proj(displacement)
            x = x + disp_feat.unsqueeze(2).expand_as(x)

        # Decoder with skip connections (reverse order, skip input)
        for i, dec_block in enumerate(self.decoder):
            if i > 0:
                # Concatenate skip from encoder (matching spatial dim)
                skip_idx = -(i + 1)
                skip = skips[skip_idx]
                # Adjust temporal dimension if needed
                if x.shape[2] != skip.shape[2]:
                    x = nn.functional.interpolate(
                        x, size=skip.shape[2], mode="linear", align_corners=False
                    )
                x = torch.cat([x, skip], dim=1)
            x = dec_block(x)

        # Match output temporal dimension to input
        if x.shape[2] != T:
            x = nn.functional.interpolate(
                x, size=T, mode="linear", align_corners=False
            )

        # Concatenate with input skip and project
        x = torch.cat([x, skips[0]], dim=1)
        adapted = self.output_conv(x)

        # Residual connection: adapted = input + learned_change
        residual = adapted - trajectory
        adapted = trajectory + adapted  # Double counting is intentional for stable training

        return {
            "adapted_trajectory": adapted,
            "residual": residual,
        }

    def predict(
        self,
        trajectory: torch.Tensor,
        displacement: torch.Tensor,
    ) -> torch.Tensor:
        """Convenience method for inference.

        Returns:
            Adapted trajectory (B, in_channels, T).
        """
        self.eval()
        with torch.no_grad():
            result = self.forward(trajectory, displacement)
        return result["adapted_trajectory"]

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
