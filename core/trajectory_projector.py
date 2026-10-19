"""
Constrained Trajectory Projector for Drone Racing.

Projects adapted trajectories onto the safe, gate-compliant manifold using
Quadratic Programming (QP) collocation.

Enforces:
1. Forward traversal through each gate (ray · gate_normal > 0).
2. Monotonic chronological order of gate crossings.
3. Aperture clearance within the gate opening (avoiding frame collisions).
4. Arena boundary constraints.
5. Path fidelity: Minimizes squared deviation from the learned ML path while
   regularizing acceleration and jerk for smoothness.
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from scipy.linalg import cho_factor, cho_solve

from environment.trajectory import Trajectory
from environment.race_track import RaceTrack
from environment.gate import Gate


@dataclass
class ProjectionResult:
    """Result of trajectory projection."""

    trajectory: Trajectory
    success: bool
    latency_ms: float
    gate_indices: List[int] = field(default_factory=list)
    max_constraint_violation: float = 0.0
    details: str = ""


class TrajectoryProjector:
    """QP-based trajectory projector enforcing gate passage and safety constraints.

    Given a learned / adapted trajectory and a target race track, sets up and
    solves a convex quadratic collocation program using ADMM (operator splitting)
    with pre-factored Cholesky decomposition.
    """

    @classmethod
    def centered_for_perception(
        cls,
        drone_radius: float = 0.15,
        perception_margin: float = 0.35,
        enable_collision_avoidance: bool = True,
        obstacle_margin: float = 0.08,
        obstacle_safe_margin: float = 0.18,
        max_scp_iterations: int = 3,
        **overrides,
    ) -> "TrajectoryProjector":
        """Projector that keeps gate crossings near the ESTIMATED gate centre
        and enforces obstacle clearance against gate frame bars.

        The lateral half-aperture available to the path is
        ``gate_half - min_clearance`` with ``min_clearance = drone_radius +
        perception_margin``. For the default 1.5 m gate (0.75 m half-aperture,
        frame inner surface at 0.75 - 0.05 = 0.70 m) this gives +/-0.25 m, which
        leaves 0.70 - 0.25 - 0.15 = 0.30 m of tolerance for gate-pose estimation
        error before the drone sphere touches the frame. (The default projector,
        min_clearance=0.20, allows +/-0.55 m and leaves 0.0 m.)

        Entry/exit crossing waypoints sit 0.20 m either side of the gate plane and
        approach/departure waypoints 0.40 m, all inside the lateral aperture, so
        crossings cannot be diagonal through the frame.

        Additionally, Sequential Convex Programming (SCP) separates non-crossing
        and inter-gate waypoints and segments from the 4 physical frame bars.
        """
        cfg = dict(
            min_clearance=drone_radius + perception_margin,
            delta_crossing=0.20,
            delta_corridor=0.30,
            w_tracking=1.0,
            w_smoothness=8.0,
            w_jerk=1.0,
            w_center=1.5,
            approach_extension=1,
            max_iterations=120,
            tolerance=0.05,
            enable_collision_avoidance=enable_collision_avoidance,
            drone_radius=drone_radius,
            obstacle_margin=obstacle_margin,
            obstacle_safe_margin=obstacle_safe_margin,
            max_scp_iterations=max_scp_iterations,
        )
        cfg.update(overrides)
        return cls(**cfg)

    def __init__(
        self,
        min_clearance: float = 0.20,
        delta_crossing: float = 0.15,
        delta_corridor: float = 0.25,
        w_tracking: float = 1.0,
        w_smoothness: float = 4.0,
        w_jerk: float = 1.0,
        w_center: float = 0.0,
        max_iterations: int = 100,
        rho: float = 5.0,
        alpha: float = 1.6,
        tolerance: float = 0.05,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
        arena_margin: float = 0.5,
        approach_extension: int = 0,
        funnel_slope: float = 1.0,
        enable_collision_avoidance: bool = False,
        drone_radius: float = 0.15,
        obstacle_margin: float = 0.08,
        obstacle_safe_margin: float = 0.18,
        max_scp_iterations: int = 3,
    ):
        """
        Args:
            min_clearance: Required clearance inside the gate opening (m).
            delta_crossing: Normal distance before/after gate plane for entry/exit (m).
            delta_corridor: Normal distance upstream/downstream for approach/exit corridor (m).
            w_tracking: Weight penalizing deviation from the reference trajectory.
            w_smoothness: Weight on 2nd-order discrete differences (acceleration).
            w_jerk: Weight on 3rd-order discrete differences (jerk).
            w_center: Weight pulling waypoints toward the center axis of the gate aperture corridor.
            max_iterations: Maximum ADMM solver iterations.
            rho: ADMM penalty parameter.
            alpha: ADMM over-relaxation parameter.
            tolerance: Max allowed constraint violation for success verdict (m).
            arena_size: [x_max, y_max, z_max] arena bounds.
            arena_margin: Distance kept from arena boundaries (m).
            approach_extension: Extra waypoints before/after each gate window that are
                kept on the correct side of the gate plane inside a funnel (0 = off).
            funnel_slope: Lateral widening of the funnel per metre along the normal.
            enable_collision_avoidance: Whether to enable sequential convex obstacle clearance.
            drone_radius: Collision sphere radius of the drone (m).
            obstacle_margin: Margin above drone_radius to trigger obstacle constraint (m).
            obstacle_safe_margin: Target clearance margin above drone_radius (m).
            max_scp_iterations: Maximum SCP obstacle clearance passes.
        """
        self.min_clearance = min_clearance
        self.delta_crossing = delta_crossing
        self.delta_corridor = delta_corridor
        self.w_tracking = w_tracking
        self.w_smoothness = w_smoothness
        self.w_jerk = w_jerk
        self.w_center = float(w_center)
        self.max_iterations = max_iterations
        self.rho = rho
        self.alpha = alpha
        self.tolerance = tolerance
        self.arena_size = np.asarray(arena_size, dtype=np.float64)
        self.arena_margin = arena_margin
        self.approach_extension = int(approach_extension)
        self.funnel_slope = float(funnel_slope)
        self.enable_collision_avoidance = bool(enable_collision_avoidance)
        self.drone_radius = float(drone_radius)
        self.obstacle_margin = float(obstacle_margin)
        self.obstacle_safe_margin = float(obstacle_safe_margin)
        self.max_scp_iterations = int(max_scp_iterations)

    def project(
        self,
        trajectory: Trajectory,
        track: RaceTrack,
    ) -> ProjectionResult:
        """Project the trajectory to satisfy gate traversal and safety constraints.

        Args:
            trajectory: Input adapted trajectory.
            track: RaceTrack with target gates.

        Returns:
            ProjectionResult with projected trajectory and diagnostic metrics.
        """
        t_start = time.perf_counter()

        # Handle trivial / edge cases
        N = trajectory.n_waypoints
        M = track.num_gates

        if N < 4:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details=f"Trajectory has too few waypoints ({N} < 4)",
            )

        if M == 0:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=True,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details="Empty track with 0 gates; no projection needed.",
            )

        # Check gate physical feasibility
        min_spacing = 4
        if M * min_spacing >= N:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details=f"Too many gates ({M}) for trajectory length ({N}) with spacing {min_spacing}",
            )

        # Check for arena violations or divergent gates
        half_arena = self.arena_size / 2.0
        for gi, gate in enumerate(track.gates):
            pos = gate.position
            if (
                not np.all(np.isfinite(pos))
                or abs(pos[0]) > half_arena[0] + 5.0
                or abs(pos[1]) > half_arena[1] + 5.0
                or pos[2] < -1.0
                or pos[2] > self.arena_size[2] + 5.0
            ):
                return ProjectionResult(
                    trajectory=trajectory.copy(),
                    success=False,
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    details=f"Gate {gi} is outside arena boundaries: {pos}",
                )

        # Allocate collocation waypoint indices via Dynamic Programming
        collocation_indices = self._allocate_gate_indices(
            trajectory.positions, track, min_spacing=min_spacing
        )
        if collocation_indices is None or len(collocation_indices) != M:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details="Failed to find monotonic gate collocation waypoint indices",
            )

        # Build QP matrices and constraints
        P, q = self._build_objective(
            trajectory.positions, track=track, collocation_indices=collocation_indices
        )
        A, l, u = self._build_constraints(
            N, track, collocation_indices
        )

        # Solve QP via pre-factored ADMM
        try:
            x_sol, max_viol = self._solve_admm(P, q, A, l, u)
            positions_proj = x_sol.reshape((N, 3))
        except Exception as e:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                gate_indices=collocation_indices,
                details=f"QP solver error: {str(e)}",
            )

        # Sequential Convex Programming (SCP) for obstacle clearance
        if self.enable_collision_avoidance and self.max_scp_iterations > 0:
            all_A = [A]
            all_l = [l]
            all_u = [u]

            for scp_iter in range(self.max_scp_iterations):
                A_obs, l_obs, u_obs = self._extract_obstacle_constraints(
                    positions_proj, track, collocation_indices
                )
                if len(A_obs) == 0:
                    break

                all_A.append(np.array(A_obs, dtype=np.float64))
                all_l.append(np.array(l_obs, dtype=np.float64))
                all_u.append(np.array(u_obs, dtype=np.float64))

                A_curr = np.vstack(all_A)
                l_curr = np.concatenate(all_l)
                u_curr = np.concatenate(all_u)

                try:
                    x_sol, max_viol = self._solve_admm(P, q, A_curr, l_curr, u_curr)
                    positions_proj = x_sol.reshape((N, 3))
                except Exception as e:
                    break

        success = bool(max_viol <= self.tolerance)

        # Construct projected Trajectory
        projected_traj = Trajectory(
            positions=positions_proj,
            timestamps=trajectory.timestamps.copy(),
        )

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return ProjectionResult(
            trajectory=projected_traj,
            success=success,
            latency_ms=latency_ms,
            gate_indices=collocation_indices,
            max_constraint_violation=float(max_viol),
            details="Converged" if success else f"Max violation {max_viol:.4f}m exceeds tolerance {self.tolerance}m",
        )

    # ------------------------------------------------------------------ #
    #  Waypoint Index Allocation (Dynamic Programming)
    # ------------------------------------------------------------------ #

    def _allocate_gate_indices(
        self,
        positions: np.ndarray,
        track: RaceTrack,
        min_spacing: int = 4,
    ) -> Optional[List[int]]:
        """Find strictly increasing waypoint indices k_0 < k_1 < ... < k_{M-1}
        that align with track gates.
        """
        N = len(positions)
        M = track.num_gates

        # Compute cost: distance between waypoint and gate, penalizing backward traversal
        diffs = np.diff(positions, axis=0) if N > 1 else np.zeros((1, 3), dtype=np.float64)
        costs = np.zeros((N, M), dtype=np.float64)
        for j, gate in enumerate(track.gates):
            diff = positions - gate.position
            dist = np.linalg.norm(diff, axis=1)
            n_vec = gate.normal_vector
            n_norm = np.linalg.norm(n_vec)
            if n_norm > 1e-8 and N > 1:
                n_unit = n_vec / n_norm
                dots = np.sum(diffs * n_unit, axis=1)
                penalty = np.zeros(N, dtype=np.float64)
                penalty[:-1] = np.where(dots < 0.05, 1000.0, 0.0)
                penalty[-1] = 1000.0
                costs[:, j] = dist + penalty
            else:
                costs[:, j] = dist

        # DP table: dp[k, j] is the min cost for assigning gate j to index k
        dp = np.full((N, M), np.inf, dtype=np.float64)
        parent = np.full((N, M), -1, dtype=int)

        # First gate: can be placed at indices [1, N - (M - 1) * min_spacing - 2]
        max_first_k = max(2, N - (M - 1) * min_spacing - 2)
        for k in range(1, max_first_k):
            dp[k, 0] = costs[k, 0]

        for j in range(1, M):
            min_k = (j) * min_spacing + 1
            max_k = N - (M - 1 - j) * min_spacing - 2
            if min_k > max_k:
                continue

            for k in range(min_k, max_k + 1):
                prev_limit = k - min_spacing
                if prev_limit < 1:
                    continue
                prev_best_k = np.argmin(dp[:prev_limit + 1, j - 1])
                best_prev_val = dp[prev_best_k, j - 1]
                if np.isfinite(best_prev_val):
                    dp[k, j] = best_prev_val + costs[k, j]
                    parent[k, j] = prev_best_k

        last_valid_k = np.argmin(dp[:, M - 1])
        if not np.isfinite(dp[last_valid_k, M - 1]):
            return None

        chosen = [int(last_valid_k)]
        for j in range(M - 1, 0, -1):
            prev = parent[chosen[-1], j]
            if prev == -1:
                return None
            chosen.append(int(prev))
        chosen.reverse()

        return chosen

    # ------------------------------------------------------------------ #
    #  QP Matrix Formulation
    # ------------------------------------------------------------------ #

    def _build_objective(
        self,
        p_ref: np.ndarray,
        track: Optional[RaceTrack] = None,
        collocation_indices: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Construct quadratic objective 0.5 * x^T P x + q^T x.

        Penalizes:
        - Deviation from p_ref (w_tracking)
        - 2nd differences / acceleration (w_smoothness)
        - 3rd differences / jerk (w_jerk)
        - Deviation from gate aperture corridor center line (w_center)
        """
        N = len(p_ref)
        n_vars = N * 3

        # Base tracking matrix
        P = np.eye(n_vars, dtype=np.float64) * self.w_tracking

        # Acceleration regularizer (2nd difference)
        if N > 2 and self.w_smoothness > 0:
            D2 = np.zeros((N - 2, N), dtype=np.float64)
            for i in range(N - 2):
                D2[i, i] = 1.0
                D2[i, i + 1] = -2.0
                D2[i, i + 2] = 1.0
            D2_3d = np.kron(D2, np.eye(3, dtype=np.float64))
            P += self.w_smoothness * (D2_3d.T @ D2_3d)

        # Jerk regularizer (3rd difference)
        if N > 3 and self.w_jerk > 0:
            D3 = np.zeros((N - 3, N), dtype=np.float64)
            for i in range(N - 3):
                D3[i, i] = -1.0
                D3[i, i + 1] = 3.0
                D3[i, i + 2] = -3.0
                D3[i, i + 3] = 1.0
            D3_3d = np.kron(D3, np.eye(3, dtype=np.float64))
            P += self.w_jerk * (D3_3d.T @ D3_3d)

        # Linear tracking term
        q = -self.w_tracking * p_ref.flatten()

        # Aperture centering pull for corridor waypoints
        if track is not None and collocation_indices is not None and getattr(self, "w_center", 0.0) > 0:
            for gi, gate in enumerate(track.gates):
                k = collocation_indices[gi]
                k_entry = k
                k_exit = k + 1
                n_vec = gate.rotation_matrix[:, 2]
                center = gate.position

                for wp, sgn in ((k_entry, -self.delta_crossing), (k_exit, self.delta_crossing)):
                    if 0 <= wp < N:
                        target = center + sgn * n_vec
                        P[wp * 3 : (wp + 1) * 3, wp * 3 : (wp + 1) * 3] += self.w_center * np.eye(3)
                        q[wp * 3 : (wp + 1) * 3] -= self.w_center * target

        return P, q

    def _build_constraints(
        self,
        N: int,
        track: RaceTrack,
        collocation_indices: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct linear constraints l <= A x <= u for gate traversal and boundaries."""
        n_vars = N * 3
        A_rows = []
        l_rows = []
        u_rows = []

        half_arena = self.arena_size / 2.0
        all_gate_pos = np.array([g.position for g in track.gates])
        x_min = min(-half_arena[0] + self.arena_margin, float(np.min(all_gate_pos[:, 0])) - 0.5)
        x_max = max(half_arena[0] - self.arena_margin, float(np.max(all_gate_pos[:, 0])) + 0.5)
        y_min = min(-half_arena[1] + self.arena_margin, float(np.min(all_gate_pos[:, 1])) - 0.5)
        y_max = max(half_arena[1] - self.arena_margin, float(np.max(all_gate_pos[:, 1])) + 0.5)
        z_min = min(0.20, max(0.10, float(np.min(all_gate_pos[:, 2])) - 0.5))
        z_max = max(self.arena_size[2] - self.arena_margin, float(np.max(all_gate_pos[:, 2])) + 0.5)
        if np.max(all_gate_pos[:, 2]) <= self.arena_size[2] - self.arena_margin:
            z_max = self.arena_size[2] - self.arena_margin
        if np.min(all_gate_pos[:, 0]) >= -half_arena[0] + self.arena_margin:
            x_min = -half_arena[0] + self.arena_margin
        if np.max(all_gate_pos[:, 0]) <= half_arena[0] - self.arena_margin:
            x_max = half_arena[0] - self.arena_margin
        if np.min(all_gate_pos[:, 1]) >= -half_arena[1] + self.arena_margin:
            y_min = -half_arena[1] + self.arena_margin
        if np.max(all_gate_pos[:, 1]) <= half_arena[1] - self.arena_margin:
            y_max = half_arena[1] - self.arena_margin

        # 1. Gate crossing and approach/exit corridor collocation constraints
        M = track.num_gates
        for gi, gate in enumerate(track.gates):
            k = collocation_indices[gi]
            # Waypoint window around gate:
            # k - 1: approach corridor (upstream)
            # k: entry crossing
            # k + 1: exit crossing
            # k + 2: departure corridor (downstream)
            k_entry = k
            k_exit = k + 1
            k_app = k - 1
            k_dep = k + 2

            R = gate.rotation_matrix  # [u_vec, v_vec, n_vec]
            u_vec = R[:, 0]  # gate local X (horizontal width)
            v_vec = R[:, 1]  # gate local Y (vertical height)
            n_vec = R[:, 2]  # gate normal / forward direction
            center = gate.position

            # Aperture bounds with clearance
            eff_hw = max(0.05, (gate.width / 2.0) - self.min_clearance)
            eff_hh = max(0.05, (gate.height / 2.0) - self.min_clearance)

            # (a) Entry point: must be on the upstream side (n_vec^T (p - center) <= -delta_crossing)
            row = np.zeros(n_vars, dtype=np.float64)
            row[k_entry * 3 : (k_entry + 1) * 3] = n_vec
            A_rows.append(row)
            l_rows.append(-np.inf)
            u_rows.append(np.dot(n_vec, center) - self.delta_crossing)

            # (b) Exit point: must be on the downstream side (n_vec^T (p - center) >= +delta_crossing)
            row = np.zeros(n_vars, dtype=np.float64)
            row[k_exit * 3 : (k_exit + 1) * 3] = n_vec
            A_rows.append(row)
            l_rows.append(np.dot(n_vec, center) + self.delta_crossing)
            u_rows.append(np.inf)

            # (c) Approach point (k - 1): must be further upstream outside the frame slab
            prev_exit = collocation_indices[gi - 1] + 1 if gi > 0 else -1
            if k_app >= 0 and k_app > prev_exit:
                row = np.zeros(n_vars, dtype=np.float64)
                row[k_app * 3 : (k_app + 1) * 3] = n_vec
                A_rows.append(row)
                l_rows.append(-np.inf)
                u_rows.append(np.dot(n_vec, center) - self.delta_corridor)

            # (d) Departure point (k + 2): must be further downstream outside the frame slab
            next_app = collocation_indices[gi + 1] - 1 if gi < M - 1 else N
            if k_dep < N and k_dep < next_app:
                row = np.zeros(n_vars, dtype=np.float64)
                row[k_dep * 3 : (k_dep + 1) * 3] = n_vec
                A_rows.append(row)
                l_rows.append(np.dot(n_vec, center) + self.delta_corridor)
                u_rows.append(np.inf)

            # (e) Lateral aperture corridor bounds for entry, exit, approach, and departure waypoints
            for wp in (k_app, k_entry, k_exit, k_dep):
                if 0 <= wp < N:
                    row_u = np.zeros(n_vars, dtype=np.float64)
                    row_u[wp * 3 : (wp + 1) * 3] = u_vec
                    A_rows.append(row_u)
                    l_rows.append(np.dot(u_vec, center) - eff_hw)
                    u_rows.append(np.dot(u_vec, center) + eff_hw)

                    row_v = np.zeros(n_vars, dtype=np.float64)
                    row_v[wp * 3 : (wp + 1) * 3] = v_vec
                    A_rows.append(row_v)
                    l_rows.append(np.dot(v_vec, center) - eff_hh)
                    u_rows.append(np.dot(v_vec, center) + eff_hh)

            # (f) Departure extension to prevent premature turn through gate frame plane
            if self.approach_extension > 0:
                for e in range(1, self.approach_extension + 1):
                    wp_dep = k_dep + e
                    if wp_dep < next_app and wp_dep < N:
                        row = np.zeros(n_vars, dtype=np.float64)
                        row[wp_dep * 3 : (wp_dep + 1) * 3] = n_vec
                        A_rows.append(row)
                        l_rows.append(np.dot(n_vec, center) + self.delta_corridor)
                        u_rows.append(np.inf)

        # 2. Arena boundary constraints on all waypoints
        for i in range(N):
            # X bound
            row_x = np.zeros(n_vars, dtype=np.float64)
            row_x[i * 3] = 1.0
            A_rows.append(row_x)
            l_rows.append(x_min)
            u_rows.append(x_max)

            # Y bound
            row_y = np.zeros(n_vars, dtype=np.float64)
            row_y[i * 3 + 1] = 1.0
            A_rows.append(row_y)
            l_rows.append(y_min)
            u_rows.append(y_max)

            # Z bound
            row_z = np.zeros(n_vars, dtype=np.float64)
            row_z[i * 3 + 2] = 1.0
            A_rows.append(row_z)
            l_rows.append(z_min)
            u_rows.append(z_max)

        A = np.array(A_rows, dtype=np.float64)
        l = np.array(l_rows, dtype=np.float64)
        u = np.array(u_rows, dtype=np.float64)

        return A, l, u

    def _extract_obstacle_constraints(
        self,
        positions: np.ndarray,
        track: RaceTrack,
        collocation_indices: List[int],
    ) -> Tuple[List[np.ndarray], List[float], List[float]]:
        """Identify waypoints and segments penetrating or near-missing gate frame bars
        and construct separating hyperplane linear constraints.
        """
        N = len(positions)
        n_vars = N * 3
        A_obs = []
        l_obs = []
        u_obs = []

        threshold = self.drone_radius + self.obstacle_margin
        target_dist = self.drone_radius + self.obstacle_safe_margin

        for gi, gate in enumerate(track.gates):
            k_gate = collocation_indices[gi]
            R = gate.rotation_matrix
            c = gate.position
            local_pos = (R.T @ (positions - c).T).T

            # 4 bars in local frame: bottom, top, left, right
            hw = gate.width / 2.0
            hh = gate.height / 2.0
            t = gate.thickness
            bars = [
                (np.array([0.0, -hh, 0.0]), np.array([hw + t, t / 2.0, t / 2.0])),  # Bottom
                (np.array([0.0, hh, 0.0]), np.array([hw + t, t / 2.0, t / 2.0])),   # Top
                (np.array([-hw, 0.0, 0.0]), np.array([t / 2.0, hh, t / 2.0])),      # Left
                (np.array([hw, 0.0, 0.0]), np.array([t / 2.0, hh, t / 2.0])),       # Right
            ]

            # 1. Waypoint obstacle checks
            for i, p_loc in enumerate(local_pos):
                # Gate's own designated aperture crossing waypoints are already bounded by aperture box
                if i == k_gate or i == k_gate + 1:
                    continue
                if np.linalg.norm(p_loc) > 3.0:
                    continue

                for b_c, b_h in bars:
                    diff = p_loc - b_c
                    clamped = np.clip(diff, -b_h, b_h)
                    delta = diff - clamped
                    dist = float(np.linalg.norm(delta))

                    if dist < threshold:
                        if dist > 1e-6:
                            normal_loc = delta / dist
                        else:
                            pen = b_h - np.abs(diff)
                            min_ax = int(np.argmin(pen))
                            normal_loc = np.zeros(3, dtype=np.float64)
                            normal_loc[min_ax] = 1.0 if diff[min_ax] >= 0 else -1.0
                            clamped = diff.copy()
                            clamped[min_ax] = b_h[min_ax] if diff[min_ax] >= 0 else -b_h[min_ax]

                        normal_world = R @ normal_loc
                        p_bar_world = c + R @ (b_c + clamped)

                        row = np.zeros(n_vars, dtype=np.float64)
                        row[i * 3 : (i + 1) * 3] = normal_world
                        b_val = float(np.dot(normal_world, p_bar_world) + target_dist)
                        A_obs.append(row)
                        l_obs.append(b_val)
                        u_obs.append(np.inf)

            # 2. Segment obstacle checks
            for i in range(N - 1):
                # Don't check the gate's own aperture crossing segment against its own bars
                if i == k_gate:
                    continue
                p0_loc = local_pos[i]
                p1_loc = local_pos[i + 1]
                if np.linalg.norm(p0_loc) > 3.0 and np.linalg.norm(p1_loc) > 3.0:
                    continue

                for b_c, b_h in bars:
                    d_seg = p1_loc - p0_loc
                    t_candidates = [0.0, 1.0]
                    t_candidates.extend(np.linspace(0.0, 1.0, 21).tolist())
                    for axis in range(3):
                        if abs(d_seg[axis]) > 1e-12:
                            for face_val in (b_c[axis] - b_h[axis], b_c[axis] + b_h[axis]):
                                tc = (face_val - p0_loc[axis]) / d_seg[axis]
                                if 0.0 < tc < 1.0:
                                    t_candidates.append(tc)

                    best_t = 0.5
                    min_d = np.inf
                    best_diff = None
                    best_clamped = None
                    for tc in t_candidates:
                        pt = p0_loc + tc * d_seg
                        diff = pt - b_c
                        clamped = np.clip(diff, -b_h, b_h)
                        cur_d = float(np.linalg.norm(diff - clamped))
                        if cur_d < min_d:
                            min_d = cur_d
                            best_t = tc
                            best_diff = diff
                            best_clamped = clamped

                    if min_d < threshold:
                        if min_d > 1e-6:
                            normal_loc = (best_diff - best_clamped) / min_d
                        else:
                            pen = b_h - np.abs(best_diff)
                            min_ax = int(np.argmin(pen))
                            normal_loc = np.zeros(3, dtype=np.float64)
                            normal_loc[min_ax] = 1.0 if best_diff[min_ax] >= 0 else -1.0
                            best_clamped = best_diff.copy()
                            best_clamped[min_ax] = b_h[min_ax] if best_diff[min_ax] >= 0 else -b_h[min_ax]

                        normal_world = R @ normal_loc
                        p_bar_world = c + R @ (b_c + best_clamped)

                        row = np.zeros(n_vars, dtype=np.float64)
                        row[i * 3 : (i + 1) * 3] = (1.0 - best_t) * normal_world
                        row[(i + 1) * 3 : (i + 2) * 3] = best_t * normal_world
                        b_val = float(np.dot(normal_world, p_bar_world) + target_dist)
                        A_obs.append(row)
                        l_obs.append(b_val)
                        u_obs.append(np.inf)

        return A_obs, l_obs, u_obs

    # ------------------------------------------------------------------ #
    #  ADMM QP Solver
    # ------------------------------------------------------------------ #

    def _solve_admm(
        self,
        P: np.ndarray,
        q: np.ndarray,
        A: np.ndarray,
        l: np.ndarray,
        u: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Solve min 0.5 x^T P x + q^T x s.t. l <= A x <= u via ADMM."""
        n_vars = P.shape[0]
        n_cons = A.shape[0]

        # KKT system matrix: P + rho * A^T A
        rho = self.rho
        KKT = P + rho * (A.T @ A)
        c_and_lower = cho_factor(KKT)

        # Initial variables
        x = np.zeros(n_vars, dtype=np.float64)
        z = np.zeros(n_cons, dtype=np.float64)
        y = np.zeros(n_cons, dtype=np.float64)

        alpha = self.alpha

        for it in range(self.max_iterations):
            # 1. Update x
            rhs = -q + rho * A.T @ (z - y / rho)
            x = cho_solve(c_and_lower, rhs)

            # 2. Over-relaxed Ax
            Ax = A @ x
            Ax_hat = alpha * Ax + (1.0 - alpha) * z

            # 3. Update z via projection onto [l, u]
            z = np.clip(Ax_hat + y / rho, l, u)

            # 4. Update dual multipliers y
            y += rho * (Ax_hat - z)

            # Check convergence every 10 iterations
            if (it + 1) % 10 == 0:
                viol = np.maximum(0.0, l - Ax) + np.maximum(0.0, Ax - u)
                max_viol = float(np.max(viol))
                if max_viol < 0.005:
                    break

        final_Ax = A @ x
        viol = np.maximum(0.0, l - final_Ax) + np.maximum(0.0, final_Ax - u)
        max_violation = float(np.max(viol))

        return x, max_violation
