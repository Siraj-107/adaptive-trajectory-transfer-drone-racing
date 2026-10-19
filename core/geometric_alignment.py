"""
Geometric trajectory alignment — classical baseline.

Provides non-ML trajectory transformation methods:
1. Rigid-body (Procrustes) alignment
2. Segment-wise affine mapping between gate pairs
3. Per-gate local deformation

These serve as:
- Baselines for comparison against ML models
- Initialization for the ML adaptation pipeline
- Fallback when ML models are unavailable
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple
from scipy.spatial.transform import Rotation


class GeometricAligner:
    """Classical geometric trajectory alignment methods.

    Transforms a previous trajectory to match a new gate layout using
    geometric transformations computed from gate correspondences.
    """

    # ------------------------------------------------------------------ #
    #  Procrustes (rigid-body) alignment
    # ------------------------------------------------------------------ #

    @staticmethod
    def procrustes_alignment(
        prev_gate_positions: np.ndarray,
        curr_gate_positions: np.ndarray,
        trajectory_positions: np.ndarray,
    ) -> np.ndarray:
        """Align trajectory using Procrustes (rigid-body) transformation.

        Computes the optimal rotation R and translation t that minimizes:
            ||R @ prev_gates + t - curr_gates||²

        Then applies the same transform to the trajectory.

        Args:
            prev_gate_positions: (G, 3) previous gate positions.
            curr_gate_positions: (G, 3) current gate positions.
            trajectory_positions: (N, 3) trajectory to transform.

        Returns:
            (N, 3) transformed trajectory positions.
        """
        # Center the point clouds
        prev_center = np.mean(prev_gate_positions, axis=0)
        curr_center = np.mean(curr_gate_positions, axis=0)

        prev_centered = prev_gate_positions - prev_center
        curr_centered = curr_gate_positions - curr_center

        # Compute optimal rotation via SVD
        H = prev_centered.T @ curr_centered
        U, S, Vt = np.linalg.svd(H)

        # Handle reflection case
        d = np.linalg.det(Vt.T @ U.T)
        sign_matrix = np.diag([1, 1, np.sign(d)])

        R = Vt.T @ sign_matrix @ U.T
        t = curr_center - R @ prev_center

        # Apply to trajectory
        transformed = (R @ trajectory_positions.T).T + t
        return transformed

    # ------------------------------------------------------------------ #
    #  Segment-wise affine mapping
    # ------------------------------------------------------------------ #

    @staticmethod
    def segment_wise_alignment(
        prev_gate_positions: np.ndarray,
        curr_gate_positions: np.ndarray,
        trajectory_positions: np.ndarray,
        trajectory_timestamps: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Align trajectory segment-by-segment between gate pairs.

        Splits the trajectory into segments (one per consecutive gate pair)
        and applies a local affine transformation to each segment.

        Args:
            prev_gate_positions: (G, 3) previous gate positions.
            curr_gate_positions: (G, 3) current gate positions.
            trajectory_positions: (N, 3) trajectory to transform.
            trajectory_timestamps: (N,) timestamps for segment assignment.

        Returns:
            (N, 3) transformed trajectory positions.
        """
        G = len(prev_gate_positions)
        N = len(trajectory_positions)

        if G < 2:
            # Fall back to simple translation
            delta = curr_gate_positions[0] - prev_gate_positions[0]
            return trajectory_positions + delta

        # Assign each waypoint to the nearest gate segment
        segment_indices = GeometricAligner._assign_segments(
            trajectory_positions, prev_gate_positions
        )

        transformed = np.zeros_like(trajectory_positions)

        for seg_idx in range(G - 1):
            # Waypoints in this segment
            mask = segment_indices == seg_idx
            if not np.any(mask):
                continue

            seg_points = trajectory_positions[mask]

            # Local transformation from gate pair
            prev_start = prev_gate_positions[seg_idx]
            prev_end = prev_gate_positions[seg_idx + 1]
            curr_start = curr_gate_positions[seg_idx]
            curr_end = curr_gate_positions[seg_idx + 1]

            # Compute interpolation parameter for each point
            seg_vec = prev_end - prev_start
            seg_len = max(np.linalg.norm(seg_vec), 1e-8)

            # Project points onto segment
            t_params = np.dot(seg_points - prev_start, seg_vec) / (seg_len**2)
            t_params = np.clip(t_params, 0, 1)

            # Interpolated displacement
            delta_start = curr_start - prev_start
            delta_end = curr_end - prev_end

            for i, (pt, t) in enumerate(zip(seg_points, t_params)):
                delta = (1 - t) * delta_start + t * delta_end
                transformed[mask][i] = pt + delta

            # Fix the assignment (numpy fancy indexing)
            idx = np.where(mask)[0]
            for i, ii in enumerate(idx):
                t = t_params[i]
                delta = (1 - t) * delta_start + t * delta_end
                transformed[ii] = seg_points[i] + delta

        return transformed

    # ------------------------------------------------------------------ #
    #  Per-gate local deformation
    # ------------------------------------------------------------------ #

    @staticmethod
    def local_deformation(
        prev_gate_positions: np.ndarray,
        prev_gate_orientations: np.ndarray,
        curr_gate_positions: np.ndarray,
        curr_gate_orientations: np.ndarray,
        trajectory_positions: np.ndarray,
        influence_radius: float = 5.0,
    ) -> np.ndarray:
        """Apply smooth local deformations around each gate.

        Each gate's displacement creates a local deformation field with
        Gaussian falloff. The total deformation at each trajectory point
        is the weighted sum of all gate deformations.

        Args:
            prev_gate_positions: (G, 3) previous positions.
            prev_gate_orientations: (G, 4) previous quaternions.
            curr_gate_positions: (G, 3) current positions.
            curr_gate_orientations: (G, 4) current quaternions.
            trajectory_positions: (N, 3) trajectory points.
            influence_radius: Gaussian falloff radius (meters).

        Returns:
            (N, 3) deformed trajectory positions.
        """
        G = len(prev_gate_positions)
        N = len(trajectory_positions)

        deformed = trajectory_positions.copy()

        for gi in range(G):
            # Gate displacement
            delta_pos = curr_gate_positions[gi] - prev_gate_positions[gi]

            # Rotation displacement
            r_prev = Rotation.from_quat(prev_gate_orientations[gi])
            r_curr = Rotation.from_quat(curr_gate_orientations[gi])
            r_delta = r_curr * r_prev.inv()

            # Distance from each waypoint to this gate
            dists = np.linalg.norm(
                trajectory_positions - prev_gate_positions[gi], axis=1
            )

            # Gaussian influence weights
            sigma = influence_radius
            weights = np.exp(-0.5 * (dists / sigma) ** 2)
            weights = weights[:, np.newaxis]  # (N, 1)

            # Translation deformation
            deformed += weights * delta_pos

            # Rotation deformation (around gate center)
            relative_pos = trajectory_positions - prev_gate_positions[gi]
            rotated_pos = r_delta.apply(relative_pos) - relative_pos
            deformed += weights * rotated_pos

        return deformed

    # ------------------------------------------------------------------ #
    #  Full geometric pipeline
    # ------------------------------------------------------------------ #

    @staticmethod
    def align(
        prev_track,
        curr_track,
        trajectory,
        method: str = "local_deformation",
        **kwargs,
    ):
        """High-level alignment: transform trajectory from prev to curr track.

        Args:
            prev_track: Previous RaceTrack.
            curr_track: Current RaceTrack.
            trajectory: Trajectory to adapt.
            method: 'procrustes', 'segment_wise', or 'local_deformation'.

        Returns:
            New Trajectory with adapted positions.
        """
        from environment.trajectory import Trajectory

        prev_pos = prev_track.get_gate_positions()
        curr_pos = curr_track.get_gate_positions()

        if method == "procrustes":
            adapted_positions = GeometricAligner.procrustes_alignment(
                prev_pos, curr_pos, trajectory.positions
            )
        elif method == "segment_wise":
            adapted_positions = GeometricAligner.segment_wise_alignment(
                prev_pos, curr_pos, trajectory.positions,
                trajectory.timestamps,
            )
        elif method == "local_deformation":
            adapted_positions = GeometricAligner.local_deformation(
                prev_pos,
                prev_track.get_gate_orientations(),
                curr_pos,
                curr_track.get_gate_orientations(),
                trajectory.positions,
                influence_radius=kwargs.get("influence_radius", 5.0),
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        return Trajectory(
            positions=adapted_positions,
            timestamps=trajectory.timestamps.copy(),
        )

    # ------------------------------------------------------------------ #
    #  Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _assign_segments(
        points: np.ndarray, gates: np.ndarray
    ) -> np.ndarray:
        """Assign each point to the nearest gate segment.

        Args:
            points: (N, 3) trajectory points.
            gates: (G, 3) gate positions.

        Returns:
            (N,) integer segment indices (0 to G-2).
        """
        G = len(gates)
        N = len(points)
        segments = np.zeros(N, dtype=int)

        for i, pt in enumerate(points):
            # Find the closest pair of consecutive gates
            min_dist = float("inf")
            best_seg = 0

            for g in range(G - 1):
                # Distance to the line segment between gates g and g+1
                seg_start = gates[g]
                seg_end = gates[g + 1]
                seg_vec = seg_end - seg_start
                seg_len = max(np.linalg.norm(seg_vec), 1e-8)

                # Project point onto segment
                t = np.dot(pt - seg_start, seg_vec) / (seg_len**2)
                t = np.clip(t, 0, 1)

                closest = seg_start + t * seg_vec
                dist = np.linalg.norm(pt - closest)

                if dist < min_dist:
                    min_dist = dist
                    best_seg = g

            segments[i] = best_seg

        return segments
