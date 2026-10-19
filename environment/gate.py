"""
Gate representation for FPV drone racing.

Each gate has a 6-DoF pose (position + orientation) and physical dimensions.
Provides utilities for transforming gates and computing displacements between
gate configurations (previous vs. current race).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from scipy.spatial.transform import Rotation


@dataclass
class Gate:
    """A single racing gate with 6-DoF pose and physical dimensions.

    Attributes:
        position: 3D position [x, y, z] in world frame (meters).
        orientation: Orientation as quaternion [x, y, z, w] (scalar-last).
        width: Gate opening width (meters).
        height: Gate opening height (meters).
        thickness: Frame thickness (meters).
        gate_id: Optional unique identifier.
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0])
    )
    width: float = 1.5
    height: float = 1.5
    thickness: float = 0.1
    gate_id: Optional[int] = None

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.orientation = np.asarray(self.orientation, dtype=np.float64)
        # Normalize quaternion
        norm = np.linalg.norm(self.orientation)
        if norm > 1e-8:
            self.orientation = self.orientation / norm

    # ------------------------------------------------------------------ #
    #  Euler angle conversions
    # ------------------------------------------------------------------ #

    @property
    def euler_angles(self) -> np.ndarray:
        """Return orientation as Euler angles [roll, pitch, yaw] in radians."""
        rot = Rotation.from_quat(self.orientation)
        return rot.as_euler("xyz", degrees=False)

    @classmethod
    def from_euler(
        cls,
        position: np.ndarray,
        euler_rpy: np.ndarray,
        width: float = 1.5,
        height: float = 1.5,
        thickness: float = 0.1,
        gate_id: Optional[int] = None,
    ) -> Gate:
        """Create a Gate from position and Euler angles [roll, pitch, yaw]."""
        rot = Rotation.from_euler("xyz", euler_rpy, degrees=False)
        quat = rot.as_quat()  # [x, y, z, w]
        return cls(
            position=np.asarray(position),
            orientation=quat,
            width=width,
            height=height,
            thickness=thickness,
            gate_id=gate_id,
        )

    # ------------------------------------------------------------------ #
    #  Rotation matrix & normal
    # ------------------------------------------------------------------ #

    @property
    def rotation_matrix(self) -> np.ndarray:
        """3x3 rotation matrix from gate local frame to world frame."""
        return Rotation.from_quat(self.orientation).as_matrix()

    @property
    def normal(self) -> np.ndarray:
        """Gate normal vector (pointing along the gate's forward axis)."""
        # The gate plane normal is the local Z-axis transformed to world
        return self.rotation_matrix[:, 2]

    @property
    def normal_vector(self) -> np.ndarray:
        return self.normal

    @property
    def transform_matrix(self) -> np.ndarray:
        """4x4 homogeneous transformation matrix (gate → world)."""
        T = np.eye(4)
        T[:3, :3] = self.rotation_matrix
        T[:3, 3] = self.position
        return T

    # ------------------------------------------------------------------ #
    #  Serialization
    # ------------------------------------------------------------------ #

    def to_pose_array(self) -> np.ndarray:
        """Serialize to 6D array [x, y, z, roll, pitch, yaw]."""
        euler = self.euler_angles
        return np.concatenate([self.position, euler])

    @classmethod
    def from_pose_array(
        cls,
        arr: np.ndarray,
        width: float = 1.5,
        height: float = 1.5,
        gate_id: Optional[int] = None,
    ) -> Gate:
        """Deserialize from 6D array [x, y, z, roll, pitch, yaw]."""
        return cls.from_euler(
            position=arr[:3],
            euler_rpy=arr[3:6],
            width=width,
            height=height,
            gate_id=gate_id,
        )

    def to_array(self) -> np.ndarray:
        """Full state: [x, y, z, qx, qy, qz, qw]."""
        return np.concatenate([self.position, self.orientation])

    @classmethod
    def from_array(
        cls,
        arr: np.ndarray,
        width: float = 1.5,
        height: float = 1.5,
        gate_id: Optional[int] = None,
    ) -> Gate:
        """Deserialize from 7D array [x, y, z, qx, qy, qz, qw]."""
        return cls(
            position=arr[:3],
            orientation=arr[3:7],
            width=width,
            height=height,
            gate_id=gate_id,
        )

    # ------------------------------------------------------------------ #
    #  Displacement computation
    # ------------------------------------------------------------------ #

    def compute_displacement(self, other: Gate) -> np.ndarray:
        """Compute the displacement from *self* to *other* gate.

        Returns:
            6D displacement [Δx, Δy, Δz, Δroll, Δpitch, Δyaw].
        """
        delta_pos = other.position - self.position

        # Relative rotation: R_other * R_self^{-1}
        r_self = Rotation.from_quat(self.orientation)
        r_other = Rotation.from_quat(other.orientation)
        r_delta = r_other * r_self.inv()
        delta_euler = r_delta.as_euler("xyz", degrees=False)

        return np.concatenate([delta_pos, delta_euler])

    def apply_displacement(self, displacement: np.ndarray) -> Gate:
        """Return a new Gate with *displacement* applied to self.

        Args:
            displacement: 6D [Δx, Δy, Δz, Δroll, Δpitch, Δyaw].

        Returns:
            New Gate with updated pose.
        """
        new_pos = self.position + displacement[:3]

        r_self = Rotation.from_quat(self.orientation)
        r_delta = Rotation.from_euler("xyz", displacement[3:6], degrees=False)
        r_new = r_delta * r_self
        new_quat = r_new.as_quat()

        return Gate(
            position=new_pos,
            orientation=new_quat,
            width=self.width,
            height=self.height,
            thickness=self.thickness,
            gate_id=self.gate_id,
        )

    # ------------------------------------------------------------------ #
    #  Perturbation
    # ------------------------------------------------------------------ #

    def perturb(
        self,
        position_sigma: float = 0.5,
        rotation_sigma_deg: float = 15.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Gate:
        """Return a perturbed copy of this gate.

        Args:
            position_sigma: Std-dev for position perturbation (meters).
            rotation_sigma_deg: Std-dev for rotation perturbation (degrees).
            rng: Optional numpy random generator for reproducibility.
        """
        if rng is None:
            rng = np.random.default_rng()

        delta_pos = rng.normal(0, position_sigma, size=3)
        delta_euler = rng.normal(0, np.radians(rotation_sigma_deg), size=3)
        displacement = np.concatenate([delta_pos, delta_euler])

        return self.apply_displacement(displacement)

    # ------------------------------------------------------------------ #
    #  Gate corners (for collision checking & visualization)
    # ------------------------------------------------------------------ #

    def get_corners(self) -> np.ndarray:
        """Return the 4 corners of the gate opening in world frame.

        Returns:
            (4, 3) array of corner positions.
        """
        hw = self.width / 2.0
        hh = self.height / 2.0
        # Gate opening corners in local frame (XY plane, Z=0)
        local_corners = np.array([
            [-hw, -hh, 0.0],
            [hw, -hh, 0.0],
            [hw, hh, 0.0],
            [-hw, hh, 0.0],
        ])
        R = self.rotation_matrix
        world_corners = (R @ local_corners.T).T + self.position
        return world_corners

    def get_center_with_clearance(self, clearance: float = 0.3) -> dict:
        """Return center and effective pass-through dimensions.

        Args:
            clearance: Minimum clearance from gate edges (meters).

        Returns:
            Dict with center, effective_width, effective_height.
        """
        return {
            "center": self.position.copy(),
            "normal": self.normal.copy(),
            "effective_width": max(0.0, self.width - 2 * clearance),
            "effective_height": max(0.0, self.height - 2 * clearance),
        }

    # ------------------------------------------------------------------ #
    #  Utility
    # ------------------------------------------------------------------ #

    def copy(self) -> Gate:
        """Return a deep copy."""
        return Gate(
            position=self.position.copy(),
            orientation=self.orientation.copy(),
            width=self.width,
            height=self.height,
            thickness=self.thickness,
            gate_id=self.gate_id,
        )

    def __repr__(self) -> str:
        pos_str = ", ".join(f"{v:.2f}" for v in self.position)
        euler = np.degrees(self.euler_angles)
        euler_str = ", ".join(f"{v:.1f}°" for v in euler)
        return (
            f"Gate(id={self.gate_id}, pos=[{pos_str}], "
            f"euler=[{euler_str}], size={self.width}×{self.height})"
        )
