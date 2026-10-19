"""
Race track management for FPV drone racing.

A RaceTrack is an ordered sequence of Gate objects defining a race course.
Supports layout randomization (for data generation), displacement computation
between track configurations, and serialization.
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from scipy.spatial.transform import Rotation
from .gate import Gate


class RaceTrack:
    """An ordered collection of gates defining a drone racing course.

    Attributes:
        gates: Ordered list of Gate objects.
        arena_size: 3D arena bounds [x_max, y_max, z_max].
    """

    def __init__(
        self,
        gates: Optional[List[Gate]] = None,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
    ):
        self.gates = gates or []
        self.arena_size = np.asarray(arena_size, dtype=np.float64)

    @property
    def num_gates(self) -> int:
        return len(self.gates)

    # ------------------------------------------------------------------ #
    #  Track generation
    # ------------------------------------------------------------------ #

    @classmethod
    def generate_random(
        cls,
        num_gates: int = 5,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
        gate_width: float = 1.5,
        gate_height: float = 1.5,
        min_gate_distance: float = 3.0,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None,
    ) -> RaceTrack:
        """Generate a random race track with well-separated gates.

        Gates are placed with random positions within the arena and random
        orientations. A minimum distance constraint ensures gates are not
        too close together.

        Args:
            num_gates: Number of gates to place.
            arena_size: Arena dimensions [x, y, z].
            gate_width: Gate opening width.
            gate_height: Gate opening height.
            min_gate_distance: Minimum Euclidean distance between consecutive gates.
            rng: Random number generator for reproducibility.
            seed: Optional random seed if rng is not provided.

        Returns:
            A new RaceTrack with randomly placed gates.
        """
        if rng is None:
            rng = np.random.default_rng(seed)

        arena = np.asarray(arena_size)
        gates = []
        max_attempts = 1000

        for i in range(num_gates):
            for attempt in range(max_attempts):
                # Random position with margin from arena edges
                margin = max(gate_width, gate_height)
                pos = np.array([
                    rng.uniform(-arena[0] / 2 + margin, arena[0] / 2 - margin),
                    rng.uniform(-arena[1] / 2 + margin, arena[1] / 2 - margin),
                    rng.uniform(1.0, arena[2] - margin),  # At least 1m above ground
                ])

                # Check minimum distance to all existing gates
                if gates:
                    dists = [
                        np.linalg.norm(pos - g.position) for g in gates
                    ]
                    if min(dists) < min_gate_distance:
                        continue

                # Random orientation (moderate pitch/roll, full yaw range)
                euler = np.array([
                    rng.uniform(-0.3, 0.3),       # roll: ±17°
                    rng.uniform(-0.3, 0.3),       # pitch: ±17°
                    rng.uniform(-np.pi, np.pi),   # yaw: full range
                ])

                gate = Gate.from_euler(
                    position=pos,
                    euler_rpy=euler,
                    width=gate_width,
                    height=gate_height,
                    gate_id=i,
                )
                gates.append(gate)
                break
            else:
                raise RuntimeError(
                    f"Failed to place gate {i} after {max_attempts} attempts. "
                    f"Try increasing arena_size or decreasing min_gate_distance."
                )

        return cls(gates=gates, arena_size=arena_size)

    generate_random_track = generate_random

    @classmethod
    def generate_constrained_with_stats(
        cls,
        num_gates: int = 5,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
        gate_width: float = 1.5,
        gate_height: float = 1.5,
        min_gate_distance: float = 3.0,
        max_turn_angle_deg: float = 100.0,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None,
    ) -> Tuple[RaceTrack, int]:
        """Generate a physically flyable race track with transition and orientation constraints.

        Ensures:
        1. Sequentially ordered gate progression without sharp acute reversals.
        2. Gate normals aligned along the forward flight corridor (not locked to +Z).
        3. Arena boundary clearance and minimum gate separation.

        Returns:
            Tuple of (RaceTrack, total_rejected_attempts).
        """
        if rng is None:
            rng = np.random.default_rng(seed)

        arena = np.asarray(arena_size, dtype=np.float64)
        margin = max(gate_width, gate_height) * 1.5
        max_attempts = 1000
        min_cos = np.cos(np.radians(max_turn_angle_deg))

        for outer_attempt in range(50):
            positions = []
            chords = []
            rejections = 0
            success = True

            for i in range(num_gates):
                placed = False
                for attempt in range(max_attempts):
                    if i == 0:
                        pos = np.array([
                            rng.uniform(-arena[0] / 2 + margin, arena[0] / 2 - margin),
                            rng.uniform(-arena[1] / 2 + margin, arena[1] / 2 - margin),
                            rng.uniform(1.5, arena[2] - margin),
                        ])
                    else:
                        r_dist = rng.uniform(min_gate_distance, 8.0)
                        theta = rng.uniform(-np.pi, np.pi)
                        phi = rng.uniform(-0.4, 0.4)
                        dx = r_dist * np.cos(theta) * np.cos(phi)
                        dy = r_dist * np.sin(theta) * np.cos(phi)
                        dz = r_dist * np.sin(phi)
                        pos = positions[-1] + np.array([dx, dy, dz])

                    # Arena bounds check
                    if (
                        pos[0] < -arena[0] / 2 + margin
                        or pos[0] > arena[0] / 2 - margin
                        or pos[1] < -arena[1] / 2 + margin
                        or pos[1] > arena[1] / 2 - margin
                        or pos[2] < 1.0
                        or pos[2] > arena[2] - margin
                    ):
                        rejections += 1
                        continue

                    # Separation check
                    if positions:
                        dists = [np.linalg.norm(pos - p) for p in positions]
                        if min(dists) < min_gate_distance:
                            rejections += 1
                            continue

                        chord = pos - positions[-1]
                        dist_chord = np.linalg.norm(chord)
                        chord_u = chord / dist_chord

                        # Turn angle check
                        if len(chords) >= 1:
                            cos_t = np.dot(chords[-1], chord_u)
                            if cos_t < min_cos:
                                rejections += 1
                                continue

                    positions.append(pos)
                    if i > 0:
                        chords.append(chord_u)
                    placed = True
                    break

                if not placed:
                    success = False
                    break

            if success:
                break
        else:
            raise RuntimeError(
                f"Failed to place {num_gates} constrained gates in arena after 50 outer attempts."
            )

        # Orient gates along the flow with moderate 3D jitter
        gates = []
        for i in range(num_gates):
            pos = positions[i]
            if i == 0:
                target_norm = chords[0].copy()
            elif i == num_gates - 1:
                target_norm = chords[-1].copy()
            else:
                bisector = chords[i - 1] + chords[i]
                b_norm = np.linalg.norm(bisector)
                target_norm = bisector / b_norm if b_norm > 1e-6 else chords[i].copy()

            # Add modest 3D angular jitter (+-15 deg in yaw and pitch)
            jitter_rot = Rotation.from_euler(
                "xyz",
                [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(-0.25, 0.25)],
                degrees=False,
            )
            n_jitter = jitter_rot.apply(target_norm)
            n_jitter = n_jitter / np.linalg.norm(n_jitter)

            v_up = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(n_jitter, v_up)) > 0.95:
                v_up = np.array([0.0, 1.0, 0.0])

            u = np.cross(v_up, n_jitter)
            u = u / np.linalg.norm(u)
            v = np.cross(n_jitter, u)
            v = v / np.linalg.norm(v)

            R = np.column_stack([u, v, n_jitter])
            quat = Rotation.from_matrix(R).as_quat()

            gate = Gate(
                position=pos,
                orientation=quat,
                width=gate_width,
                height=gate_height,
                gate_id=i,
            )
            gates.append(gate)

        return cls(gates=gates, arena_size=arena_size), rejections

    @classmethod
    def generate_constrained(
        cls,
        num_gates: int = 5,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
        gate_width: float = 1.5,
        gate_height: float = 1.5,
        min_gate_distance: float = 3.0,
        max_turn_angle_deg: float = 100.0,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None,
    ) -> RaceTrack:
        """Convenience method returning only the constrained RaceTrack."""
        track, _ = cls.generate_constrained_with_stats(
            num_gates=num_gates,
            arena_size=arena_size,
            gate_width=gate_width,
            gate_height=gate_height,
            min_gate_distance=min_gate_distance,
            max_turn_angle_deg=max_turn_angle_deg,
            rng=rng,
            seed=seed,
        )
        return track

    def is_feasible_track(self, max_turn_angle_deg: float = 90.0) -> Tuple[bool, Dict[str, Any]]:
        """Screen track geometry for inter-gate transition flyability.

        Checks whether consecutive gate transitions require reverse entries/exits
        (chord angle with gate normal > max_turn_angle_deg).

        Args:
            max_turn_angle_deg: Maximum allowed angle (degrees) between gate normal
                                and inter-gate displacement chord.

        Returns:
            (is_feasible, diagnostics_dict)
        """
        min_cos = np.cos(np.radians(max_turn_angle_deg))
        max_angle_found = 0.0
        infeasible_transitions = []

        for i in range(len(self.gates) - 1):
            g0 = self.gates[i]
            g1 = self.gates[i + 1]
            chord = g1.position - g0.position
            dist = np.linalg.norm(chord)
            if dist < 1e-6:
                infeasible_transitions.append((i, "zero_distance"))
                continue
            chord_unit = chord / dist
            cos_exit = float(np.dot(g0.normal, chord_unit))
            cos_entry = float(np.dot(g1.normal, chord_unit))
            ang_exit = float(np.degrees(np.arccos(np.clip(cos_exit, -1.0, 1.0))))
            ang_entry = float(np.degrees(np.arccos(np.clip(cos_entry, -1.0, 1.0))))
            max_angle_found = max(max_angle_found, ang_exit, ang_entry)

            if cos_exit < min_cos or cos_entry < min_cos:
                infeasible_transitions.append((i, f"exit={ang_exit:.1f}deg, entry={ang_entry:.1f}deg"))

        is_feasible = len(infeasible_transitions) == 0
        return is_feasible, {
            "is_feasible": is_feasible,
            "max_turn_angle_deg": max_angle_found,
            "infeasible_transitions": infeasible_transitions,
        }

    # ------------------------------------------------------------------ #
    #  Gate perturbation (for data generation)
    # ------------------------------------------------------------------ #

    def perturb(
        self,
        position_sigma: float = 0.5,
        rotation_sigma_deg: float = 15.0,
        rng: Optional[np.random.Generator] = None,
        sigma_pos: Optional[float] = None,
        sigma_rot: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> RaceTrack:
        """Create a perturbed copy of this track.

        Each gate is independently perturbed by Gaussian noise in both
        position and orientation.

        Args:
            position_sigma: Std-dev for position perturbation (meters).
            rotation_sigma_deg: Std-dev for rotation perturbation (degrees).
            rng: Random number generator.

        Returns:
            New RaceTrack with perturbed gate poses.
        """
        if rng is None:
            rng = np.random.default_rng(seed)

        pos_s = sigma_pos if sigma_pos is not None else position_sigma
        rot_s = sigma_rot if sigma_rot is not None else rotation_sigma_deg

        perturbed_gates = [
            gate.perturb(pos_s, rot_s, rng)
            for gate in self.gates
        ]
        return RaceTrack(gates=perturbed_gates, arena_size=self.arena_size)

    randomize_gates = perturb

    # ------------------------------------------------------------------ #
    #  Displacement computation
    # ------------------------------------------------------------------ #

    def compute_displacements(self, other: RaceTrack) -> np.ndarray:
        """Compute per-gate displacements from self to other track.

        Args:
            other: Target track configuration.

        Returns:
            (G, 6) array of displacements [Δx, Δy, Δz, Δr, Δp, Δy]
            for each gate pair.

        Raises:
            ValueError: If track gate counts don't match.
        """
        if self.num_gates != other.num_gates:
            raise ValueError(
                f"Gate count mismatch: {self.num_gates} vs {other.num_gates}"
            )

        displacements = np.array([
            self.gates[i].compute_displacement(other.gates[i])
            for i in range(self.num_gates)
        ])
        return displacements

    # ------------------------------------------------------------------ #
    #  Serialization
    # ------------------------------------------------------------------ #

    def to_pose_array(self) -> np.ndarray:
        """Serialize all gate poses to (G, 6) array.

        Each row: [x, y, z, roll, pitch, yaw].
        """
        return np.array([g.to_pose_array() for g in self.gates])

    @classmethod
    def from_pose_array(
        cls,
        arr: np.ndarray,
        gate_width: float = 1.5,
        gate_height: float = 1.5,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
    ) -> RaceTrack:
        """Deserialize from (G, 6) pose array."""
        gates = [
            Gate.from_pose_array(arr[i], gate_width, gate_height, gate_id=i)
            for i in range(len(arr))
        ]
        return cls(gates=gates, arena_size=arena_size)

    def to_flat_array(self) -> np.ndarray:
        """Flatten all gate poses to 1D array (G*6,)."""
        return self.to_pose_array().flatten()

    @classmethod
    def from_flat_array(
        cls,
        arr: np.ndarray,
        num_gates: int,
        gate_width: float = 1.5,
        gate_height: float = 1.5,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
    ) -> RaceTrack:
        """Deserialize from flattened 1D array."""
        pose_arr = arr.reshape(num_gates, 6)
        return cls.from_pose_array(pose_arr, gate_width, gate_height, arena_size)

    # ------------------------------------------------------------------ #
    #  Convenience accessors
    # ------------------------------------------------------------------ #

    def get_gate_positions(self) -> np.ndarray:
        """Return (G, 3) array of gate center positions."""
        return np.array([g.position for g in self.gates])

    def get_gate_normals(self) -> np.ndarray:
        """Return (G, 3) array of gate normal vectors."""
        return np.array([g.normal for g in self.gates])

    def get_gate_orientations(self) -> np.ndarray:
        """Return (G, 4) array of gate quaternions."""
        return np.array([g.orientation for g in self.gates])

    # ------------------------------------------------------------------ #
    #  Utility
    # ------------------------------------------------------------------ #

    def copy(self) -> RaceTrack:
        """Return a deep copy."""
        return RaceTrack(
            gates=[g.copy() for g in self.gates],
            arena_size=self.arena_size.copy(),
        )

    def __len__(self) -> int:
        return self.num_gates

    def __getitem__(self, idx: int) -> Gate:
        return self.gates[idx]

    def __repr__(self) -> str:
        return (
            f"RaceTrack(gates={self.num_gates}, "
            f"arena={self.arena_size.tolist()})"
        )
