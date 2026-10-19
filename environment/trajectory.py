"""
Trajectory representation and generation for FPV drone racing.

Provides:
- Trajectory: ordered sequence of waypoints with position, velocity, timestamp.
- MinSnapTrajectoryGenerator: generates smooth, dynamically-feasible trajectories
  through a sequence of gate centers using minimum-snap polynomial optimization.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from scipy.interpolate import CubicSpline, CubicHermiteSpline
import torch


@dataclass
class Waypoint:
    """A single waypoint along a trajectory.

    Attributes:
        position: 3D position [x, y, z] (meters).
        velocity: 3D velocity [vx, vy, vz] (m/s).
        timestamp: Time at this waypoint (seconds).
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    timestamp: float = 0.0

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)


class Trajectory:
    """An ordered sequence of waypoints representing a drone trajectory.

    Stores positions, velocities, and timestamps as parallel arrays for
    efficient batch operations and tensor conversion.
    """

    def __init__(
        self,
        positions: np.ndarray,
        velocities: Optional[np.ndarray] = None,
        timestamps: Optional[np.ndarray] = None,
    ):
        """
        Args:
            positions: (N, 3) array of waypoint positions.
            velocities: (N, 3) array of velocities. Computed via finite
                        differences if not provided.
            timestamps: (N,) array of timestamps. Defaults to uniform spacing.
        """
        self.positions = np.asarray(positions, dtype=np.float64)
        self.n_waypoints = len(self.positions)

        if timestamps is not None:
            self.timestamps = np.asarray(timestamps, dtype=np.float64)
        else:
            self.timestamps = np.linspace(0, 1, self.n_waypoints)

        if velocities is not None:
            self.velocities = np.asarray(velocities, dtype=np.float64)
        else:
            self.velocities = self._compute_velocities()

    # ------------------------------------------------------------------ #
    #  Velocity computation
    # ------------------------------------------------------------------ #

    def _compute_velocities(self) -> np.ndarray:
        """Compute velocities via central finite differences."""
        vels = np.zeros_like(self.positions)
        if self.n_waypoints < 2:
            return vels

        dt = np.diff(self.timestamps)
        dt = np.where(dt < 1e-10, 1e-10, dt)  # avoid division by zero

        # Forward difference for first point
        vels[0] = (self.positions[1] - self.positions[0]) / dt[0]
        # Backward difference for last point
        vels[-1] = (self.positions[-1] - self.positions[-2]) / dt[-1]
        # Central differences for interior points
        for i in range(1, self.n_waypoints - 1):
            vels[i] = (self.positions[i + 1] - self.positions[i - 1]) / (
                dt[i - 1] + dt[i]
            )
        return vels

    # ------------------------------------------------------------------ #
    #  Resampling
    # ------------------------------------------------------------------ #

    def resample(self, n_points: int) -> Trajectory:
        """Resample trajectory to a fixed number of evenly-spaced waypoints.

        Uses cubic spline interpolation to maintain smoothness and physical
        velocity/acceleration consistency.

        Args:
            n_points: Desired number of waypoints.

        Returns:
            New Trajectory with exactly n_points waypoints.
        """
        if self.n_waypoints < 2:
            # Cannot interpolate, just repeat
            return Trajectory(
                positions=np.tile(self.positions[0], (n_points, 1)),
                timestamps=np.linspace(
                    self.timestamps[0], self.timestamps[-1], n_points
                ),
            )

        total_time = max(float(self.timestamps[-1] - self.timestamps[0]), 1e-10)

        # Normalize timestamps to [0, 1] for numerically stable spline fitting
        t_norm = (self.timestamps - self.timestamps[0]) / total_time

        # Match initial and terminal velocities in normalized time units:
        # d(pos)/d(t_norm) = total_time * d(pos)/dt = total_time * vel
        v0_norm = self.velocities[0] * total_time
        vf_norm = self.velocities[-1] * total_time

        cs = CubicSpline(
            t_norm,
            self.positions,
            bc_type=((1, v0_norm), (1, vf_norm)),
        )

        new_t_norm = np.linspace(0, 1, n_points)
        new_positions = cs(new_t_norm)
        # Convert derivative w.r.t t_norm back to physical time (chain rule: divide by total_time)
        new_velocities = cs(new_t_norm, 1) / total_time

        new_timestamps = np.linspace(
            self.timestamps[0], self.timestamps[-1], n_points
        )

        return Trajectory(
            positions=new_positions,
            velocities=new_velocities,
            timestamps=new_timestamps,
        )

    # ------------------------------------------------------------------ #
    #  Trajectory metrics
    # ------------------------------------------------------------------ #

    def compute_curvature(self) -> np.ndarray:
        """Compute curvature at each waypoint.

        Returns:
            (N,) array of curvature values (1/meters).
        """
        if self.n_waypoints < 3:
            return np.zeros(self.n_waypoints)

        # First and second derivatives
        dp = np.gradient(self.positions, axis=0)
        ddp = np.gradient(dp, axis=0)

        # Curvature = |dp × ddp| / |dp|^3
        cross = np.cross(dp, ddp)
        cross_norm = np.linalg.norm(cross, axis=1)
        dp_norm = np.linalg.norm(dp, axis=1)

        curvature = np.where(dp_norm > 1e-10, cross_norm / (dp_norm**3), 0.0)
        return curvature

    def compute_accelerations(self) -> np.ndarray:
        """Compute acceleration at each waypoint.

        Returns:
            (N, 3) array of accelerations.
        """
        return np.gradient(self.velocities, self.timestamps, axis=0)

    def compute_jerk(self) -> np.ndarray:
        """Compute jerk (derivative of acceleration) at each waypoint.

        Returns:
            (N, 3) array of jerk values.
        """
        acc = self.compute_accelerations()
        return np.gradient(acc, self.timestamps, axis=0)

    @property
    def total_length(self) -> float:
        """Total arc length of the trajectory (meters)."""
        diffs = np.diff(self.positions, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    @property
    def max_velocity(self) -> float:
        """Maximum speed along the trajectory (m/s)."""
        speeds = np.linalg.norm(self.velocities, axis=1)
        return float(np.max(speeds))

    @property
    def max_acceleration(self) -> float:
        """Maximum acceleration magnitude (m/s²)."""
        acc = self.compute_accelerations()
        return float(np.max(np.linalg.norm(acc, axis=1)))

    @property
    def duration(self) -> float:
        """Total trajectory duration (seconds)."""
        return float(self.timestamps[-1] - self.timestamps[0])

    # ------------------------------------------------------------------ #
    #  Time scaling and dynamic feasibility enforcement
    # ------------------------------------------------------------------ #

    def apply_time_scaling(self, s: float) -> Trajectory:
        """Apply a uniform physical time scaling factor s > 0.

        Under a time dilation t' = s * t:
        - positions remain invariant: p'(t') = p(t)
        - velocities scale as: v'(t') = v(t) / s
        - accelerations scale as: a'(t') = a(t) / (s^2)
        - jerks scale as: j'(t') = j(t) / (s^3)
        - duration scales as: T' = s * T

        Args:
            s: Time dilation factor (s > 1 slows down, s < 1 speeds up).

        Returns:
            New Trajectory with scaled timestamps and velocities.
        """
        if not np.isfinite(s) or s <= 0:
            raise ValueError(f"Time scaling factor must be finite and positive, got {s}")

        t0 = self.timestamps[0]
        new_timestamps = t0 + s * (self.timestamps - t0)
        new_velocities = self.velocities / s

        return Trajectory(
            positions=self.positions.copy(),
            velocities=new_velocities,
            timestamps=new_timestamps,
        )

    def enforce_dynamic_limits(
        self,
        max_velocity: float = 8.0,
        max_acceleration: float = 15.0,
        safety_margin: float = 1.02,
    ) -> Tuple[Trajectory, float]:
        """Scale trajectory duration if necessary to strictly satisfy dynamic limits.

        Calculates the required minimum time scaling factor:
            s_v = max_v / max_velocity
            s_a = sqrt(max_a / max_acceleration)
            s = max(1.0, s_v, s_a) * safety_margin

        Guarantees that ||v(t)|| <= max_velocity and ||a(t)|| <= max_acceleration
        without modifying the geometric path in 3D space.

        Args:
            max_velocity: Maximum allowed velocity magnitude (m/s).
            max_acceleration: Maximum allowed acceleration magnitude (m/s²).
            safety_margin: Multiplier to account for discrete sampling error.

        Returns:
            (scaled_trajectory, scaling_factor_applied)
        """
        v_peak = self.max_velocity
        a_central = self.max_acceleration
        if len(self.positions) > 1:
            dt = np.diff(self.timestamps)
            dt = np.where(dt < 1e-10, 1e-10, dt)
            a_diff = float(np.max(np.linalg.norm(np.diff(self.velocities, axis=0) / dt[:, None], axis=1)))
            a_peak = max(a_central, a_diff)
        else:
            a_peak = a_central

        s_v = v_peak / max_velocity if max_velocity > 0 else 1.0
        s_a = np.sqrt(a_peak / max_acceleration) if max_acceleration > 0 else 1.0

        s_needed = max(1.0, float(s_v), float(s_a))
        if s_needed > 1.0:
            s = s_needed * safety_margin
            return self.apply_time_scaling(s), s
        return self.copy(), 1.0

    def recompute_velocities(self) -> Trajectory:
        """Recompute velocities from positions and timestamps using central differences.

        Guarantees that velocities are mathematically consistent with positions.
        """
        new_vels = self._compute_velocities()
        return Trajectory(
            positions=self.positions.copy(),
            velocities=new_vels,
            timestamps=self.timestamps.copy(),
        )

    def check_kinematic_consistency(self) -> Dict[str, float]:
        """Compute discrepancy between stored velocities and central differences of positions.

        Returns:
            Dict with 'mean_discrepancy' and 'max_discrepancy' in m/s.
        """
        diff_vel = self._compute_velocities()
        err = np.linalg.norm(self.velocities - diff_vel, axis=1)
        return {
            "mean_discrepancy": float(np.mean(err)),
            "max_discrepancy": float(np.max(err)),
        }

    # ------------------------------------------------------------------ #
    #  Tensor conversion
    # ------------------------------------------------------------------ #

    def to_tensor(self, include_velocity: bool = True) -> torch.Tensor:
        """Convert to PyTorch tensor.

        Args:
            include_velocity: If True, output is (N, 6) [pos, vel].
                              If False, output is (N, 3) [pos only].

        Returns:
            Float tensor of shape (N, 3) or (N, 6).
        """
        if include_velocity:
            data = np.concatenate(
                [self.positions, self.velocities], axis=1
            )
        else:
            data = self.positions
        return torch.tensor(data, dtype=torch.float32)

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        duration: float = 1.0,
        has_velocity: bool = True,
        reconstruct_velocity: bool = False,
    ) -> Trajectory:
        """Create Trajectory from a PyTorch tensor.

        Args:
            tensor: Shape (N, 6) [pos, vel] or (N, 3) [pos only].
            duration: Total trajectory duration in seconds.
            has_velocity: Whether tensor includes velocity columns.
            reconstruct_velocity: If True, discard tensor velocity and recompute
                                  from positions and physical timestamps for consistency.
        """
        data = tensor.detach().cpu().numpy()
        n = data.shape[0]
        timestamps = np.linspace(0, duration, n)

        if has_velocity and data.shape[1] >= 6 and not reconstruct_velocity:
            return cls(
                positions=data[:, :3],
                velocities=data[:, 3:6],
                timestamps=timestamps,
            )
        else:
            return cls(positions=data[:, :3], timestamps=timestamps)

    def to_state_matrix(self) -> np.ndarray:
        """Return (N, 6) matrix of [x, y, z, vx, vy, vz]."""
        return np.concatenate([self.positions, self.velocities], axis=1)

    # ------------------------------------------------------------------ #
    #  Waypoint access
    # ------------------------------------------------------------------ #

    def get_waypoint(self, idx: int) -> Waypoint:
        """Get a single waypoint by index."""
        return Waypoint(
            position=self.positions[idx].copy(),
            velocity=self.velocities[idx].copy(),
            timestamp=self.timestamps[idx],
        )

    def get_waypoints(self) -> List[Waypoint]:
        """Return all waypoints as a list."""
        return [self.get_waypoint(i) for i in range(self.n_waypoints)]

    # ------------------------------------------------------------------ #
    #  Utility
    # ------------------------------------------------------------------ #

    def copy(self) -> Trajectory:
        """Return a deep copy."""
        return Trajectory(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            timestamps=self.timestamps.copy(),
        )

    def __len__(self) -> int:
        return self.n_waypoints

    def __repr__(self) -> str:
        return (
            f"Trajectory(n={self.n_waypoints}, "
            f"length={self.total_length:.2f}m, "
            f"duration={self.duration:.2f}s, "
            f"max_v={self.max_velocity:.2f}m/s)"
        )


class MinSnapTrajectoryGenerator:
    """Generate minimum-snap trajectories through a sequence of waypoints.

    Uses polynomial trajectory optimization to produce smooth, dynamically
    feasible paths. Minimum snap minimizes the integral of the square of the
    snap (4th derivative), yielding smooth, efficient trajectories.

    For research simplicity, this uses cubic spline interpolation with
    velocity constraints as an approximation to full minimum-snap optimization.
    """

    def __init__(
        self,
        max_velocity: float = 8.0,
        max_acceleration: float = 15.0,
        num_waypoints: int = 100,
    ):
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.num_waypoints = num_waypoints

    def generate(
        self,
        gate_positions: np.ndarray,
        gate_normals: Optional[np.ndarray] = None,
    ) -> Trajectory:
        """Generate a minimum-snap trajectory through gate centers.

        Args:
            gate_positions: (G, 3) array of gate center positions to fly through.
            gate_normals: (G, 3) optional gate normal vectors. If provided,
                          the approach direction is aligned with the gate normal.

        Returns:
            Smooth Trajectory with self.num_waypoints waypoints.
        """
        n_gates = len(gate_positions)
        if n_gates < 2:
            raise ValueError("Need at least 2 gate positions for trajectory.")

        # Compute segment distances and allocate time proportionally
        dists = np.linalg.norm(np.diff(gate_positions, axis=0), axis=1)

        # Estimate segment durations accounting for both distance and required turn angles
        eff_dists = dists.copy()
        if gate_normals is not None:
            for i in range(n_gates - 1):
                chord_u = (gate_positions[i + 1] - gate_positions[i]) / max(dists[i], 1e-6)
                cos_exit = np.dot(gate_normals[i], chord_u)
                cos_entry = np.dot(gate_normals[i + 1], chord_u)
                turn_penalty = max(0.0, 0.7 - cos_exit) + max(0.0, 0.7 - cos_entry)
                eff_dists[i] = dists[i] * (1.0 + 1.5 * turn_penalty)

        total_dist = np.sum(eff_dists)

        # Estimate total time from average velocity (80% of max)
        avg_vel = self.max_velocity * 0.8
        total_time = total_dist / max(avg_vel, 1e-3)

        # Assign timestamps proportional to effective segment length
        cumulative = np.concatenate([[0], np.cumsum(eff_dists)])
        gate_times = cumulative / max(total_dist, 1e-3) * total_time

        # Compute approach velocities from gate normals
        if gate_normals is not None:
            # Velocity direction aligned with gate normal, magnitude scaled by adjacent chord length
            # to prevent excessive bulging / overshoot between gates
            gate_velocities = np.zeros_like(gate_positions)
            for i in range(n_gates):
                if i == 0:
                    local_dist = dists[0]
                elif i == n_gates - 1:
                    local_dist = dists[-1]
                else:
                    local_dist = min(dists[i - 1], dists[i])
                speed = np.clip(
                    local_dist * 0.6,
                    self.max_velocity * 0.2,
                    self.max_velocity * 0.55,
                )
                gate_velocities[i] = gate_normals[i] * speed
        else:
            # Default: velocity points toward next gate
            gate_velocities = np.zeros_like(gate_positions)
            for i in range(n_gates - 1):
                direction = gate_positions[i + 1] - gate_positions[i]
                direction = direction / max(np.linalg.norm(direction), 1e-8)
                speed = min(dists[i] / max(gate_times[i + 1] - gate_times[i], 1e-3),
                            self.max_velocity * 0.8)
                gate_velocities[i] = direction * speed
            gate_velocities[-1] = gate_velocities[-2] * 0.5

        # Cubic Hermite spline interpolation enforcing exact waypoint interpolation
        # AND exact gate velocity boundary conditions at ALL knots (not just endpoints)
        t_fine = np.linspace(0, total_time, self.num_waypoints)
        chs = CubicHermiteSpline(gate_times, gate_positions, gate_velocities)
        positions = chs(t_fine)
        velocities = chs(t_fine, 1)

        # Form initial kinematically consistent trajectory directly from spline
        raw_traj = Trajectory(
            positions=positions,
            velocities=velocities,
            timestamps=t_fine,
        )

        # Enforce dynamic feasibility (both max velocity and max acceleration)
        # via exact physical time scaling without distorting the geometric path
        feasible_traj, _ = raw_traj.enforce_dynamic_limits(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )

        return feasible_traj

    def generate_from_gates(self, gates) -> Trajectory:
        """Convenience: generate trajectory from a list of Gate objects.

        Args:
            gates: List of Gate objects.

        Returns:
            Smooth trajectory through gate centers.
        """
        positions = np.array([g.position for g in gates])
        normals = np.array([g.normal for g in gates])
        return self.generate(positions, normals)

    def generate_trajectory(self, track_or_gates, num_waypoints: Optional[int] = None) -> Trajectory:
        """Convenience: generate trajectory from a RaceTrack or list of Gate objects.

        Args:
            track_or_gates: RaceTrack instance or list of Gate objects.
            num_waypoints: Optional waypoints count to resample to.

        Returns:
            Smooth Trajectory through gate centers.
        """
        if hasattr(track_or_gates, "gates"):
            gates = track_or_gates.gates
        else:
            gates = track_or_gates

        positions = np.array([g.position for g in gates])
        normals = np.array([getattr(g, "normal_vector", getattr(g, "normal", np.zeros(3))) for g in gates])
        traj = self.generate(positions, normals)
        if num_waypoints is not None and traj.n_waypoints != num_waypoints:
            traj = traj.resample(num_waypoints)
            # Re-enforce dynamic limits after spline resampling to prevent velocity/acceleration overshoot
            traj, _ = traj.enforce_dynamic_limits(
                max_velocity=self.max_velocity,
                max_acceleration=self.max_acceleration,
            )
        return traj
