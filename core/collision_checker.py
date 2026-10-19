"""
Collision and safety checking for adapted trajectories.

Provides:
1. Gate frame collision detection (sphere-to-OBB distance, with AABB pre-filter for segment check)
2. Gate passage verification (forward-direction, monotonic-order plane crossing)
3. Minimum clearance to gate frame bars
4. Arena boundary checking
5. Dynamic feasibility validation (velocity/acceleration limits)

Metric definitions (post-fix):
- gate_pass_rate: Fraction of gates passed in correct sequential order,
  where passage requires (a) the trajectory segment crossing the gate plane,
  (b) the crossing point lying within the gate aperture minus min_clearance,
  (c) forward traversal direction (ray · gate_normal > 0), and
  (d) monotonically increasing waypoint index relative to the previous gate.
- gate_collisions: Gate indices where the drone sphere (radius drone_radius)
  intersects any of the 4 gate frame bars. Uses:
  - Discrete test: true Euclidean distance from waypoint to bar surface < drone_radius.
  - Segment test: AABB pre-filter followed by true minimum segment-to-bar
    distance < drone_radius (eliminates false positives from angled approaches
    that pass through AABB corners without touching bar material).
- min_clearances: Per-gate minimum Euclidean distance from any trajectory
  waypoint to the nearest point on any of the 4 gate frame bar surfaces
  (inner edges), NOT distance to the gate center.
- boundary_violations: Waypoint indices outside the arena half-extents
  or below ground clearance (z < 0.1 m).
- is_safe: True iff zero gate collisions, zero boundary violations,
  100% gate pass rate, and zero velocity/acceleration violations.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from scipy.spatial.transform import Rotation


@dataclass
class SafetyReport:
    """Comprehensive safety analysis of a trajectory.

    Attributes:
        is_safe: Overall safety verdict.
        gate_collisions: List of gate indices where collisions occur.
        gate_passages: List of gate indices successfully passed through.
        gate_pass_rate: Fraction of gates passed.
        min_clearances: Per-gate minimum clearance distances.
        boundary_violations: Waypoint indices outside arena bounds.
        max_velocity: Maximum speed along trajectory.
        max_acceleration: Maximum acceleration along trajectory.
        velocity_violations: Waypoint indices exceeding velocity limit.
        acceleration_violations: Waypoint indices exceeding acceleration limit.
        details: Additional details string.
    """

    is_safe: bool
    gate_collisions: List[int]
    gate_passages: List[int]
    gate_pass_rate: float
    min_clearances: Dict[int, float]
    boundary_violations: List[int]
    max_velocity: float
    max_acceleration: float
    velocity_violations: List[int]
    acceleration_violations: List[int]
    details: str = ""


class CollisionChecker:
    """Safety and collision checking for drone trajectories.

    Validates trajectories against gate geometry, arena bounds,
    and dynamic constraints.
    """

    def __init__(
        self,
        drone_radius: float = 0.15,
        min_clearance: float = 0.2,
        max_velocity: float = 8.0,
        max_acceleration: float = 15.0,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
    ):
        """
        Args:
            drone_radius: Collision sphere radius of the drone (meters).
            min_clearance: Minimum required clearance from gate edges (meters).
            max_velocity: Maximum allowed speed (m/s).
            max_acceleration: Maximum allowed acceleration (m/s²).
            arena_size: Arena bounds [x_max, y_max, z_max].
        """
        self.drone_radius = drone_radius
        self.min_clearance = min_clearance
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.arena_size = np.asarray(arena_size)

    # ------------------------------------------------------------------ #
    #  Full safety check
    # ------------------------------------------------------------------ #

    def check_trajectory(
        self,
        trajectory,
        track,
    ) -> SafetyReport:
        """Perform comprehensive safety analysis.

        Args:
            trajectory: Trajectory object with positions, velocities, timestamps.
            track: RaceTrack with gates.

        Returns:
            SafetyReport with all safety metrics.
        """
        positions = trajectory.positions
        velocities = trajectory.velocities
        timestamps = trajectory.timestamps

        # 1. Gate collisions
        gate_collisions = self.check_gate_collisions(positions, track)

        # 2. Gate passages
        gate_passages = self.check_gate_passages(positions, track)
        gate_pass_rate = len(gate_passages) / max(track.num_gates, 1)

        # 3. Minimum clearances
        min_clearances = self.compute_min_clearances(positions, track)

        # 4. Arena boundary violations
        boundary_violations = self.check_boundaries(positions)

        # 5. Velocity violations
        speeds = np.linalg.norm(velocities, axis=1)
        max_speed = float(np.max(speeds))
        vel_violations = list(np.where(speeds > self.max_velocity)[0])

        # 6. Acceleration violations
        accelerations = np.gradient(velocities, timestamps, axis=0)
        acc_mags = np.linalg.norm(accelerations, axis=1)
        max_acc = float(np.max(acc_mags))
        acc_violations = list(np.where(acc_mags > self.max_acceleration)[0])

        # Overall safety verdict
        is_safe = (
            len(gate_collisions) == 0
            and len(boundary_violations) == 0
            and gate_pass_rate >= 1.0
            and len(vel_violations) == 0
            and len(acc_violations) == 0
        )

        details_parts = []
        if gate_collisions:
            details_parts.append(f"Collisions at gates: {gate_collisions}")
        if boundary_violations:
            details_parts.append(
                f"Boundary violations at {len(boundary_violations)} waypoints"
            )
        if vel_violations:
            details_parts.append(
                f"Velocity exceeded at {len(vel_violations)} waypoints "
                f"(max={max_speed:.2f} m/s)"
            )
        if acc_violations:
            details_parts.append(
                f"Acceleration exceeded at {len(acc_violations)} waypoints "
                f"(max={max_acc:.2f} m/s²)"
            )
        missing_gates = set(range(track.num_gates)) - set(gate_passages)
        if missing_gates:
            details_parts.append(f"Missed gates: {sorted(missing_gates)}")

        return SafetyReport(
            is_safe=is_safe,
            gate_collisions=gate_collisions,
            gate_passages=gate_passages,
            gate_pass_rate=gate_pass_rate,
            min_clearances=min_clearances,
            boundary_violations=boundary_violations,
            max_velocity=max_speed,
            max_acceleration=max_acc,
            velocity_violations=vel_violations,
            acceleration_violations=acc_violations,
            details=" | ".join(details_parts) if details_parts else "All checks passed",
        )

    # ------------------------------------------------------------------ #
    #  Gate collision detection
    # ------------------------------------------------------------------ #

    def check_gate_collisions(
        self,
        positions: np.ndarray,
        track,
    ) -> List[int]:
        """Check for collisions between trajectory and gate frames.

        Uses OBB (Oriented Bounding Box) intersection tests against
        the gate frame bars.

        Args:
            positions: (N, 3) trajectory positions.
            track: RaceTrack with gates.

        Returns:
            List of gate indices where collisions were detected.
        """
        colliding_gates = []

        for gi, gate in enumerate(track.gates):
            if self._check_gate_frame_collision(positions, gate):
                colliding_gates.append(gi)

        return colliding_gates

    def _get_gate_bars(self, gate):
        """Return the 4 frame bars as (center, half_extents) in gate local frame."""
        hw = gate.width / 2.0
        hh = gate.height / 2.0
        t = gate.thickness
        return [
            # (center, half_extents) in local frame
            (np.array([0, -hh, 0]), np.array([hw + t, t / 2, t / 2])),  # Bottom
            (np.array([0, hh, 0]), np.array([hw + t, t / 2, t / 2])),   # Top
            (np.array([-hw, 0, 0]), np.array([t / 2, hh, t / 2])),      # Left
            (np.array([hw, 0, 0]), np.array([t / 2, hh, t / 2])),       # Right
        ]

    def _check_gate_frame_collision(
        self,
        positions: np.ndarray,
        gate,
    ) -> bool:
        """Check if any position or trajectory segment collides with gate frame bars.

        The gate frame consists of 4 bars forming a rectangle. A collision
        occurs when the drone sphere overlaps any bar, tested via:

        1. Discrete waypoint occupancy: true sphere-to-box distance < drone_radius.
           Uses point-to-closest-surface distance (exact), not AABB expansion.
        2. Continuous segment check (anti-tunneling): AABB pre-filter followed
           by true segment-to-box minimum distance verification.

        This two-phase approach avoids false positives caused by the AABB
        pre-filter catching angled segments that pass through a corner of the
        expanded box without the drone sphere actually touching bar material.
        """
        R = gate.rotation_matrix

        # Transform positions to gate local frame
        local_positions = (R.T @ (positions - gate.position).T).T

        bars = self._get_gate_bars(gate)
        r = self.drone_radius

        for bar_center, bar_half_ext in bars:
            # --- Test 1: Discrete waypoint occupancy (true sphere-to-box distance) ---
            diff = local_positions - bar_center
            clamped = np.clip(diff, -bar_half_ext, bar_half_ext)
            dist_to_bar = np.linalg.norm(diff - clamped, axis=1)
            if np.any(dist_to_bar <= r):
                return True

            # --- Test 2: Continuous segment check (anti-tunneling) ---
            # Phase 2a: fast AABB pre-filter (conservative over-approximation).
            # If AABB misses, segment definitely misses; skip expensive check.
            expanded = bar_half_ext + r
            box_min = bar_center - expanded
            box_max = bar_center + expanded
            for i in range(len(local_positions) - 1):
                if not self._segment_intersects_aabb(
                    local_positions[i], local_positions[i + 1],
                    box_min, box_max,
                ):
                    continue  # Definitely misses — skip

                # Phase 2b: true segment-to-box minimum distance.
                # Verifies whether the drone sphere actually reaches the bar
                # surface. This eliminates false positives from AABB corners.
                if self._segment_to_box_min_dist(
                    local_positions[i], local_positions[i + 1],
                    bar_center, bar_half_ext,
                ) <= r:
                    return True

        return False

    @staticmethod
    def _segments_to_box_min_dist(
        P0: np.ndarray,
        P1: np.ndarray,
        box_center: np.ndarray,
        box_half_ext: np.ndarray,
    ) -> np.ndarray:
        """Vectorized _segment_to_box_min_dist over S segments (P0, P1: (S, 3)).

        Evaluates the identical candidate set (endpoints, 21 uniform samples and
        face-plane crossings) so results match the scalar routine; candidates
        that do not exist for a segment fall back to t=0 (an endpoint).
        """
        D = P1 - P0                                        # (S, 3)
        ts = [np.linspace(0.0, 1.0, 21)[None, :].repeat(len(P0), axis=0)]
        for axis in range(3):
            d = D[:, axis]
            safe = np.abs(d) > 1e-12
            d_safe = np.where(safe, d, 1.0)
            for face in (box_center[axis] - box_half_ext[axis],
                         box_center[axis] + box_half_ext[axis]):
                t = (face - P0[:, axis]) / d_safe
                valid = safe & (t > 0.0) & (t < 1.0)
                ts.append(np.where(valid, t, 0.0)[:, None])
        T = np.concatenate(ts, axis=1)                     # (S, C)
        pts = P0[:, None, :] + T[:, :, None] * D[:, None, :]
        diff = pts - box_center
        clamped = np.clip(diff, -box_half_ext, box_half_ext)
        dist = np.linalg.norm(diff - clamped, axis=2)      # (S, C)
        return dist.min(axis=1)

    @staticmethod
    def _segment_to_box_min_dist(
        p0: np.ndarray,
        p1: np.ndarray,
        box_center: np.ndarray,
        box_half_ext: np.ndarray,
    ) -> float:
        """Minimum distance from line segment p0→p1 to an axis-aligned box.

        Uses parametric evaluation over candidate t values: endpoints, face plane
        crossings, and a dense uniform sampling grid (21 points) to detect
        closest approach across interior quadratic minima.

        This is a robust O(1) approximation with bounded error (~1.4 mm on 0.5m segments).
        """
        d = p1 - p0
        # Sample segment at candidate t values: endpoints, and the t where
        # each axis of the point equals a box face. This covers all analytically
        # relevant parameter values for closest approach.
        t_candidates = [0.0, 1.0]
        # Include dense parametric samples for robust detection of interior quadratic minima
        t_candidates.extend(np.linspace(0.0, 1.0, 21).tolist())
        for axis in range(3):
            if abs(d[axis]) > 1e-12:
                for face_val in (box_center[axis] - box_half_ext[axis],
                                 box_center[axis] + box_half_ext[axis]):
                    t = (face_val - p0[axis]) / d[axis]
                    if 0.0 < t < 1.0:
                        t_candidates.append(t)

        min_dist = np.inf
        for t in t_candidates:
            pt = p0 + t * d
            diff = pt - box_center
            clamped = np.clip(diff, -box_half_ext, box_half_ext)
            dist = float(np.linalg.norm(diff - clamped))
            if dist < min_dist:
                min_dist = dist

        return min_dist

    @staticmethod
    def _segment_intersects_aabb(
        p0: np.ndarray,
        p1: np.ndarray,
        box_min: np.ndarray,
        box_max: np.ndarray,
    ) -> bool:
        """Test whether the line segment p0→p1 intersects an AABB.

        Uses the slab method (Kay-Kajiya). Returns True if the segment
        passes through the box even if neither endpoint is inside it.

        Used as a fast pre-filter before the more expensive
        _segment_to_box_min_dist check.
        """
        d = p1 - p0
        t_min = 0.0
        t_max = 1.0

        for i in range(3):
            if abs(d[i]) < 1e-12:
                # Segment is parallel to this slab
                if p0[i] < box_min[i] or p0[i] > box_max[i]:
                    return False
            else:
                inv_d = 1.0 / d[i]
                t1 = (box_min[i] - p0[i]) * inv_d
                t2 = (box_max[i] - p0[i]) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False

        return True

    # ------------------------------------------------------------------ #
    #  Gate passage verification
    # ------------------------------------------------------------------ #

    def check_gate_passages(
        self,
        positions: np.ndarray,
        track,
    ) -> List[int]:
        """Verify which gates the trajectory passes through.

        Uses ray-plane intersection: checks if consecutive waypoints
        cross the gate plane, and if the crossing point is within
        the gate opening.

        Enforces:
        - Forward traversal direction (ray · gate_normal > 0).
        - Monotonic temporal order: each gate must be crossed at a
          waypoint index strictly after the previous gate's crossing.

        Args:
            positions: (N, 3) trajectory positions.
            track: RaceTrack with gates.

        Returns:
            List of gate indices successfully passed through (in order).
        """
        passed_gates = []
        # Track the last waypoint index that registered a gate passage.
        # The next gate must be crossed at a strictly later waypoint.
        last_crossing_idx = -1

        for gi, gate in enumerate(track.gates):
            for i in range(last_crossing_idx + 1, len(positions) - 1):
                if self._crosses_gate(
                    positions[i], positions[i + 1], gate
                ):
                    passed_gates.append(gi)
                    last_crossing_idx = i
                    break

        return passed_gates

    def _crosses_gate(
        self,
        pos_a: np.ndarray,
        pos_b: np.ndarray,
        gate,
    ) -> bool:
        """Check if the segment from pos_a to pos_b crosses through a gate.

        Requires forward traversal: the ray direction must have a positive
        component along the gate normal (denom > 0, not abs(denom)).
        """
        normal = gate.normal
        center = gate.position

        # Ray-plane intersection
        ray = pos_b - pos_a
        denom = np.dot(normal, ray)

        # Require forward traversal: ray must point in the same
        # half-space as the gate normal (denom > 0).
        if denom < 1e-8:
            return False

        t = np.dot(normal, center - pos_a) / denom
        if t < -1e-6 or t > 1.0 + 1e-6:
            return False

        # Intersection point
        hit = pos_a + t * ray

        # Check if within gate opening (with clearance)
        R = gate.rotation_matrix
        local = R.T @ (hit - center)

        effective_hw = (gate.width / 2.0) - self.min_clearance
        effective_hh = (gate.height / 2.0) - self.min_clearance

        return abs(local[0]) <= effective_hw and abs(local[1]) <= effective_hh

    # ------------------------------------------------------------------ #
    #  Clearance computation
    # ------------------------------------------------------------------ #

    def compute_min_clearances(
        self,
        positions: np.ndarray,
        track,
    ) -> Dict[int, float]:
        """Compute minimum clearance distance from trajectory to each gate's frame bars.

        Clearance is the smallest Euclidean distance from any trajectory
        waypoint to the nearest surface of any of the 4 gate frame bars,
        measured in the gate's local coordinate frame. This is NOT the
        distance to the gate center.

        Args:
            positions: (N, 3) trajectory positions.
            track: RaceTrack with gates.

        Returns:
            Dict mapping gate index → minimum clearance to frame bars (meters).
        """
        clearances = {}

        for gi, gate in enumerate(track.gates):
            R = gate.rotation_matrix
            local_positions = (R.T @ (positions - gate.position).T).T

            bars = self._get_gate_bars(gate)
            min_dist = float('inf')

            for bar_center, bar_half_ext in bars:
                # Clamp each local position to the bar surface and
                # compute distance from the clamped point.
                # This gives the true Euclidean distance to the box.
                diff = local_positions - bar_center
                clamped = np.clip(diff, -bar_half_ext, bar_half_ext)
                dist_to_bar = np.linalg.norm(diff - clamped, axis=1)
                bar_min = float(np.min(dist_to_bar))

                # Also evaluate continuous segments between waypoints for consistency with collision detection
                if len(local_positions) > 1:
                    seg_dist = float(np.min(self._segments_to_box_min_dist(
                        local_positions[:-1], local_positions[1:],
                        bar_center, bar_half_ext,
                    )))
                    if seg_dist < bar_min:
                        bar_min = seg_dist

                if bar_min < min_dist:
                    min_dist = bar_min

            clearances[gi] = min_dist

        return clearances

    # ------------------------------------------------------------------ #
    #  Arena boundary checking
    # ------------------------------------------------------------------ #

    def check_boundaries(self, positions: np.ndarray) -> List[int]:
        """Check if any trajectory positions are outside arena bounds.

        Args:
            positions: (N, 3) trajectory positions.

        Returns:
            List of waypoint indices that violate arena boundaries.
        """
        half_arena = self.arena_size / 2.0
        violations = []

        for i, pos in enumerate(positions):
            if (
                abs(pos[0]) > half_arena[0]
                or abs(pos[1]) > half_arena[1]
                or pos[2] < 0.1  # Ground clearance
                or pos[2] > self.arena_size[2]
            ):
                violations.append(i)

        return violations

    # ------------------------------------------------------------------ #
    #  Quick validation
    # ------------------------------------------------------------------ #

    def is_feasible(self, trajectory, track) -> bool:
        """Quick feasibility check (no detailed report).

        Returns:
            True if trajectory is collision-free and passes all gates.
        """
        report = self.check_trajectory(trajectory, track)
        return report.is_safe
