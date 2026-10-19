"""
GatePoseNet — Model 1: Gate Pose Estimation from Visual Observation.

CNN-based model that takes an RGB image captured from the drone's camera
and estimates the 6-DoF pose (position + orientation) of the visible gate.
Uses a pretrained ResNet-18 backbone with a custom pose regression head.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

try:
    import torchvision.models as models
    HAS_TORCHVISION = True
except ImportError:
    models = None
    HAS_TORCHVISION = False


class PoseRegressionHead(nn.Module):
    """Pose regression head: FC layers → 6-DoF output.

    Outputs [x, y, z, roll, pitch, yaw] with separate branches for
    translation and rotation to allow different loss weighting.
    """

    def __init__(
        self,
        in_features: int = 512,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Shared feature refinement
        self.shared = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Translation branch (x, y, z)
        self.translation_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
        )

        # Rotation branch (roll, pitch, yaw)
        self.rotation_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Feature vector (B, in_features).

        Returns:
            Dict with 'translation' (B, 3), 'rotation' (B, 3), 'pose' (B, 6).
        """
        shared_feat = self.shared(x)
        translation = self.translation_head(shared_feat)
        rotation = self.rotation_head(shared_feat)
        pose = torch.cat([translation, rotation], dim=1)

        return {
            "translation": translation,
            "rotation": rotation,
            "pose": pose,
        }


class GatePoseNet(nn.Module):
    """Gate pose estimation network.

    Architecture:
        ResNet-18 (pretrained) → Global Avg Pool → PoseRegressionHead → 6-DoF

    Input:  RGB image (B, 3, H, W), default H=W=128
    Output: Gate pose (B, 6) as [x, y, z, roll, pitch, yaw]
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        image_size: int = 128,
        dropout: float = 0.2,
        spatial_pool: int = 1,
    ):
        super().__init__()

        self.image_size = image_size
        # spatial_pool=1 is global average pooling (original behavior). Larger
        # values keep a (p x p) spatial grid so the head can see WHERE in the
        # image the gate is (global pooling discards lateral position).
        self.spatial_pool = int(spatial_pool)

        # Load backbone
        if HAS_TORCHVISION and backbone == "resnet18":
            base = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            backbone_out_features = 512
            self.backbone = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
        elif HAS_TORCHVISION and backbone == "resnet34":
            base = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT if pretrained else None
            )
            backbone_out_features = 512
            self.backbone = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
        else:
            # Built-in lightweight CNN backbone (fallback when torchvision is absent)
            backbone_out_features = 512
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
            )
        self.avgpool = nn.AdaptiveAvgPool2d((self.spatial_pool, self.spatial_pool))

        # Pose regression head
        self.pose_head = PoseRegressionHead(
            in_features=backbone_out_features * self.spatial_pool ** 2,
            dropout=dropout,
        )

        # Initialize head weights
        self._init_head_weights()

    def _init_head_weights(self):
        """Initialize pose head weights with Xavier uniform."""
        for module in self.pose_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        images: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            images: Input RGB images (B, 3, H, W), normalized to [0, 1].

        Returns:
            Dict containing:
                - 'pose': Full 6-DoF pose (B, 6)
                - 'translation': Position (B, 3)
                - 'rotation': Euler angles (B, 3)
        """
        # Feature extraction
        features = self.backbone(images)
        features = self.avgpool(features)
        features = features.flatten(1)  # (B, 512)

        # Pose regression
        return self.pose_head(features)

    def predict_pose(self, image: torch.Tensor) -> torch.Tensor:
        """Convenience method for single-image inference.

        Args:
            image: Single image (3, H, W) or batch (B, 3, H, W).

        Returns:
            Pose tensor (B, 6) or (6,).
        """
        single = image.dim() == 3
        if single:
            image = image.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            result = self.forward(image)

        pose = result["pose"]
        return pose.squeeze(0) if single else pose

    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self):
        """Freeze backbone parameters (for fine-tuning head only)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
