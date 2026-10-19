"""
PyTorch Dataset classes for each model in the pipeline.

Each dataset handles loading, preprocessing, and augmentation for its
specific model's training requirements.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import h5py
from pathlib import Path
from typing import Optional, Tuple, Dict
from scipy.spatial.transform import Rotation


def mirror_pose_x(pose: np.ndarray) -> np.ndarray:
    """Mirror a camera-frame gate pose [x,y,z,roll,pitch,yaw] left<->right.

    A horizontal image flip is a reflection M=diag(-1,1,1) of the camera frame.
    The gate frame is left/right symmetric, so the flipped image shows a gate
    with pose t' = M t, R' = M R M (euler 'xyz', matching Gate.euler_angles).
    """
    pose = np.asarray(pose, dtype=np.float64)
    M = np.diag([-1.0, 1.0, 1.0])
    R = Rotation.from_euler("xyz", pose[3:6]).as_matrix()
    out = np.empty(6, dtype=np.float64)
    out[:3] = M @ pose[:3]
    out[3:] = Rotation.from_matrix(M @ R @ M).as_euler("xyz")
    return out.astype(np.float32)


class GatePoseDataset(Dataset):
    """Dataset for GatePoseNet training.

    Pairs of (RGB image, 6-DoF gate pose) for supervised pose estimation.

    Data format (HDF5):
        images: (N, H, W, 3) uint8
        poses: (N, 6) float32 [x, y, z, roll, pitch, yaw]
    """

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        image_size: int = 128,
        augment: bool = True,
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.split = split
        self.image_size = image_size
        self.augment = augment and (split == "train")

        # Load data
        h5_path = self.data_path / f"gate_pose_{split}.h5"
        if h5_path.exists():
            with h5py.File(h5_path, "r") as f:
                self.images = np.array(f["images"])
                self.poses = np.array(f["poses"])
        else:
            # Generate placeholder data for testing
            n = 100 if split == "train" else 20
            self.images = np.random.randint(
                0, 255, (n, image_size, image_size, 3), dtype=np.uint8
            )
            self.poses = np.random.randn(n, 6).astype(np.float32)

        # Normalization stats (computed from training set or hardcoded)
        self.pose_mean = np.mean(self.poses, axis=0)
        self.pose_std = np.std(self.poses, axis=0) + 1e-8

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = self.images[idx].copy()
        pose = self.poses[idx].copy()

        # Augmentation
        if self.augment:
            image, pose = self._augment_image(image, pose)

        # To tensor: (H, W, C) → (C, H, W), normalize to [0, 1]
        image_tensor = (
            torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        )
        pose_tensor = torch.tensor(pose, dtype=torch.float32)

        return image_tensor, pose_tensor

    def _augment_image(self, image: np.ndarray, pose: np.ndarray):
        """Image augmentation (brightness, noise, label-consistent flip)."""
        # Random brightness
        factor = np.random.uniform(0.8, 1.2)
        image = np.clip(image * factor, 0, 255).astype(np.uint8)

        # Random Gaussian noise
        if np.random.random() < 0.3:
            noise = np.random.normal(0, 10, image.shape).astype(np.float32)
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(
                np.uint8
            )

        # Random horizontal flip (label is mirrored consistently with the image)
        if np.random.random() < 0.5:
            image = np.fliplr(image).copy()
            pose = mirror_pose_x(pose)

        return image, pose


class DisplacementDataset(Dataset):
    """Dataset for DisplacementNet training.

    Pairs of (previous gates, current gates, displacement) for
    learning gate displacement estimation.

    Data format (HDF5):
        prev_gates: (N, G, 6) float32 — previous gate poses
        curr_gates: (N, G, 6) float32 — current gate poses
        displacements: (N, G, 6) float32 — displacement vectors
    """

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        num_gates: int = 5,
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.num_gates = num_gates

        h5_path = self.data_path / f"displacement_{split}.h5"
        if h5_path.exists():
            with h5py.File(h5_path, "r") as f:
                self.prev_gates = np.array(f["prev_gates"])
                self.curr_gates = np.array(f["curr_gates"])
                self.displacements = np.array(f["displacements"])
        else:
            n = 500 if split == "train" else 100
            self.prev_gates = np.random.randn(n, num_gates, 6).astype(np.float32)
            self.curr_gates = (
                self.prev_gates + np.random.randn(n, num_gates, 6).astype(np.float32) * 0.5
            )
            self.displacements = (self.curr_gates - self.prev_gates).astype(np.float32)

    def __len__(self) -> int:
        return len(self.prev_gates)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prev = torch.tensor(self.prev_gates[idx], dtype=torch.float32)
        curr = torch.tensor(self.curr_gates[idx], dtype=torch.float32)
        disp = torch.tensor(self.displacements[idx], dtype=torch.float32)
        return prev, curr, disp


class TrajectoryAdaptationDataset(Dataset):
    """Dataset for TrajectoryAdapterNet training.

    Triplets of (previous trajectory, displacement field, target trajectory).

    Data format (HDF5):
        prev_trajectories: (N, T, 6) float32 — [x,y,z,vx,vy,vz]
        displacements: (N, G*6) float32 — flattened displacement field
        target_trajectories: (N, T, 6) float32 — adapted ground truth
    """

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        num_waypoints: int = 100,
        num_gates: int = 5,
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.num_waypoints = num_waypoints
        self.num_gates = num_gates

        h5_path = self.data_path / f"trajectory_adaptation_{split}.h5"
        if h5_path.exists():
            with h5py.File(h5_path, "r") as f:
                self.prev_trajectories = np.array(f["prev_trajectories"])
                self.displacements = np.array(f["displacements"])
                self.target_trajectories = np.array(f["target_trajectories"])
        else:
            n = 500 if split == "train" else 100
            self.prev_trajectories = np.random.randn(
                n, num_waypoints, 6
            ).astype(np.float32)
            self.displacements = np.random.randn(
                n, num_gates * 6
            ).astype(np.float32)
            self.target_trajectories = (
                self.prev_trajectories
                + np.random.randn(n, num_waypoints, 6).astype(np.float32) * 0.3
            )

    def __len__(self) -> int:
        return len(self.prev_trajectories)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prev_traj = torch.tensor(
            self.prev_trajectories[idx], dtype=torch.float32
        )
        disp = torch.tensor(self.displacements[idx], dtype=torch.float32)
        target_traj = torch.tensor(
            self.target_trajectories[idx], dtype=torch.float32
        )

        # Convert trajectory to channel-first for Conv1D: (T, 6) → (6, T)
        prev_traj = prev_traj.permute(1, 0)
        target_traj = target_traj.permute(1, 0)

        return prev_traj, disp, target_traj


class RefinementDataset(Dataset):
    """Dataset for TrajectoryRefinerNet training.

    Pairs of (coarse trajectory, refined trajectory).

    Data format (HDF5):
        coarse_trajectories: (N, T, 6) float32
        refined_trajectories: (N, T, 6) float32
    """

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        num_waypoints: int = 100,
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.num_waypoints = num_waypoints

        h5_path = self.data_path / f"refinement_{split}.h5"
        if h5_path.exists():
            with h5py.File(h5_path, "r") as f:
                self.coarse = np.array(f["coarse_trajectories"])
                self.refined = np.array(f["refined_trajectories"])
        else:
            n = 500 if split == "train" else 100
            self.refined = np.random.randn(n, num_waypoints, 6).astype(
                np.float32
            )
            # Coarse = refined + noise (simulate imperfect adaptation)
            self.coarse = (
                self.refined
                + np.random.randn(n, num_waypoints, 6).astype(np.float32) * 0.2
            )

    def __len__(self) -> int:
        return len(self.coarse)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        coarse = torch.tensor(self.coarse[idx], dtype=torch.float32)
        refined = torch.tensor(self.refined[idx], dtype=torch.float32)
        return coarse, refined
