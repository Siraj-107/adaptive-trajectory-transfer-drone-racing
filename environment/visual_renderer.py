"""
Deterministic Pinhole Camera Renderer for FPV Drone Racing Gates.

Provides an exact, reproducible software camera model:
- Explicit pinhole camera intrinsics (fx, fy, cx, cy) based on horizontal FOV
- Explicit camera extrinsics (position, look-at target, camera up vector)
- Exact 3D gate geometry (4 frame rectangular slabs with width, height, thickness)
- Deterministic perspective projection and depth-sorted polygon rasterization via OpenCV
- Standard RGB 128x128 uint8 output and relative 6-DoF pose calculation
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import Tuple, List, Optional, Dict
from scipy.spatial.transform import Rotation

from environment.gate import Gate


class PinholeGateRenderer:
    """Deterministic pinhole camera renderer for synthetic gate visual observations.

    Camera Model:
        - Image size: W x H (default 128 x 128)
        - Field of view: fov_deg (default 90.0 degrees)
        - Focal length: fx = fy = (W / 2) / tan(fov / 2) = 64 / tan(45°) = 64.0 px
        - Principal point: cx = W / 2 = 64.0 px, cy = H / 2 = 64.0 px
        - Camera frame: X right, Y up, Z forward (standard vision/graphics pinhole convention)
          Projected screen: u = fx * (X / Z) + cx, v = cy - fy * (Y / Z)

    Gate Geometry:
        - Rectangular frame of dimensions (width, height, thickness)
        - 4 rectangular prism bars: Top, Bottom, Left, Right
        - Color: RGB [255, 76, 25] (FPV racing orange) with edge shading
    """

    def __init__(
        self,
        image_size: int = 128,
        fov_deg: float = 90.0,
        gate_color: Tuple[int, int, int] = (255, 76, 25),
        background_color: Tuple[int, int, int] = (30, 32, 36),
    ):
        self.image_size = int(image_size)
        self.fov_deg = float(fov_deg)
        self.gate_color = gate_color  # RGB
        self.background_color = background_color

        # Camera Intrinsics
        fov_rad = np.radians(self.fov_deg)
        self.fx = (self.image_size / 2.0) / np.tan(fov_rad / 2.0)
        self.fy = self.fx
        self.cx = self.image_size / 2.0
        self.cy = self.image_size / 2.0

        self.intrinsic_matrix = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def _get_gate_mesh(self, gate: Gate) -> List[Tuple[np.ndarray, Tuple[int, int, int]]]:
        """Compute the 3D planar facets of the gate frame in world coordinates.

        Returns a list of (facet_vertices_4x3, rgb_color) tuples for the 4 frame bars.
        """
        hw = gate.width / 2.0
        hh = gate.height / 2.0
        t = gate.thickness
        ht = t / 2.0

        bars = [
            # Bottom bar
            {"center": np.array([0.0, -hh, 0.0]), "half_extents": np.array([hw + t, ht, ht])},
            # Top bar
            {"center": np.array([0.0, hh, 0.0]), "half_extents": np.array([hw + t, ht, ht])},
            # Left bar
            {"center": np.array([-hw, 0.0, 0.0]), "half_extents": np.array([ht, hh, ht])},
            # Right bar
            {"center": np.array([hw, 0.0, 0.0]), "half_extents": np.array([ht, hh, ht])},
        ]

        R = gate.rotation_matrix
        p_gate = gate.position

        facets = []
        color_front = self.gate_color
        color_side = tuple(max(0, int(c * 0.75)) for c in self.gate_color)

        for bar in bars:
            c = bar["center"]
            e = bar["half_extents"]
            local_corners = np.array([
                c + np.array([-e[0], -e[1], -e[2]]),
                c + np.array([ e[0], -e[1], -e[2]]),
                c + np.array([ e[0],  e[1], -e[2]]),
                c + np.array([-e[0],  e[1], -e[2]]),
                c + np.array([-e[0], -e[1],  e[2]]),
                c + np.array([ e[0], -e[1],  e[2]]),
                c + np.array([ e[0],  e[1],  e[2]]),
                c + np.array([-e[0],  e[1],  e[2]]),
            ])
            world_corners = (R @ local_corners.T).T + p_gate

            box_faces = [
                ([4, 5, 6, 7], color_front),  # front face (+Z local)
                ([0, 3, 2, 1], color_side),   # back face (-Z local)
                ([0, 1, 5, 4], color_side),   # bottom
                ([2, 3, 7, 6], color_side),   # top
                ([0, 4, 7, 3], color_side),   # left
                ([1, 2, 6, 5], color_side),   # right
            ]
            for face_idx, col in box_faces:
                facets.append((world_corners[face_idx], col))

        return facets

    @staticmethod
    def camera_rotation(cam_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
        """World->camera rotation for a camera at cam_pos looking at target_pos.

        Rows are [right, cam_up, forward] (X right, Y up, Z forward). A point
        p_world maps to the camera frame as R_cam @ (p_world - cam_pos).
        """
        cam_pos = np.asarray(cam_pos, dtype=np.float64)
        target_pos = np.asarray(target_pos, dtype=np.float64)

        forward = target_pos - cam_pos
        dist = np.linalg.norm(forward)
        if dist < 1e-6:
            forward = np.array([0.0, 1.0, 0.0])
        else:
            forward = forward / dist

        up_world = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(forward, up_world)) > 0.99:
            up_world = np.array([0.0, 1.0, 0.0])

        right = np.cross(up_world, forward)
        right = right / max(np.linalg.norm(right), 1e-8)
        cam_up = np.cross(forward, right)
        cam_up = cam_up / max(np.linalg.norm(cam_up), 1e-8)

        return np.vstack([right, cam_up, forward])  # (3, 3)

    def render_view(
        self,
        gate: Gate,
        cam_pos: np.ndarray,
        target_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Render a synthetic camera observation of a gate.

        Args:
            gate: Gate object to render.
            cam_pos: (3,) Camera position in world coordinates.
            target_pos: (3,) Camera look-at target. Defaults to gate.position.

        Returns:
            rgb_image: (128, 128, 3) uint8 image.
            relative_pose: (6,) [dx, dy, dz, droll, dpitch, dyaw] in camera frame.
        """
        cam_pos = np.asarray(cam_pos, dtype=np.float64)
        target_pos = np.asarray(gate.position if target_pos is None else target_pos, dtype=np.float64)

        # R_cam transforms from world to camera frame: rows are [right, cam_up, forward]
        R_cam = self.camera_rotation(cam_pos, target_pos)  # (3, 3)

        # Background canvas
        img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        y_coords = np.linspace(0, 1, self.image_size)[:, None]
        bg_col = np.array(self.background_color, dtype=np.float64)
        floor_col = bg_col * 0.7
        grad = (1.0 - y_coords) * floor_col + y_coords * bg_col
        img[:] = np.clip(grad, 0, 255).astype(np.uint8)

        # Ground grid lines
        ground_z = 0.0
        for gx in np.linspace(-10, 10, 11):
            pt1 = np.array([gx, -10.0, ground_z])
            pt2 = np.array([gx, 10.0, ground_z])
            p1_c = R_cam @ (pt1 - cam_pos)
            p2_c = R_cam @ (pt2 - cam_pos)
            if p1_c[2] > 0.2 and p2_c[2] > 0.2:
                u1 = int(self.fx * p1_c[0] / p1_c[2] + self.cx)
                v1 = int(self.cy - self.fy * p1_c[1] / p1_c[2])
                u2 = int(self.fx * p2_c[0] / p2_c[2] + self.cx)
                v2 = int(self.cy - self.fy * p2_c[1] / p2_c[2])
                cv2.line(img, (u1, v1), (u2, v2), (45, 48, 55), 1)

        # Facets
        facets = self._get_gate_mesh(gate)

        facet_data = []
        for poly_3d, color in facets:
            cam_pts = (R_cam @ (poly_3d - cam_pos).T).T
            if np.all(cam_pts[:, 2] > 0.1):
                mean_depth = np.mean(cam_pts[:, 2])
                u = self.fx * cam_pts[:, 0] / cam_pts[:, 2] + self.cx
                v = self.cy - self.fy * cam_pts[:, 1] / cam_pts[:, 2]
                poly_2d = np.stack([u, v], axis=1).astype(np.int32)
                facet_data.append((mean_depth, poly_2d, color))

        facet_data.sort(key=lambda item: item[0], reverse=True)

        for _, poly_2d, color in facet_data:
            cv2.fillPoly(img, [poly_2d], color)
            edge_color = tuple(min(255, int(c * 1.2)) for c in color)
            cv2.polylines(img, [poly_2d], isClosed=True, color=edge_color, thickness=1)

        # Relative 6-DoF pose in camera frame
        rel_pos_cam = R_cam @ (gate.position - cam_pos)
        R_rel = R_cam @ gate.rotation_matrix
        rel_euler = Rotation.from_matrix(R_rel).as_euler("xyz", degrees=False)
        relative_pose = np.concatenate([rel_pos_cam, rel_euler]).astype(np.float32)

        return img, relative_pose

    def render_gate_views(
        self,
        gate: Gate,
        num_views: int = 10,
        distance_range: Tuple[float, float] = (2.0, 5.5),
        rng: Optional[np.random.Generator] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Render multiple viewpoints of a single gate."""
        if rng is None:
            rng = np.random.default_rng(42)

        results = []
        R_gate = gate.rotation_matrix

        for _ in range(num_views):
            dist = float(rng.uniform(*distance_range))
            theta = float(rng.uniform(-np.pi * 0.45, np.pi * 0.45))
            phi = float(rng.uniform(np.radians(10), np.radians(45)))

            local_pos = np.array([
                dist * np.sin(theta) * np.cos(phi),
                dist * np.sin(phi),
                dist * np.cos(theta) * np.cos(phi),
            ])

            cam_pos = gate.position + R_gate @ local_pos
            cam_pos[2] = max(0.5, cam_pos[2])

            img, pose = self.render_view(gate, cam_pos, target_pos=gate.position)
            results.append((img, pose))

        return results
