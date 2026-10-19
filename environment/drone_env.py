"""
PyBullet-based drone racing environment.

Provides a simulation wrapper for:
- Drone spawning and physics stepping
- Gate placement with configurable 6-DoF poses
- Camera rendering for gate detection training data
- Trajectory execution with collision detection
"""

from __future__ import annotations

import numpy as np
try:
    import pybullet as p
    import pybullet_data
    HAS_PYBULLET = True
except ImportError:
    p = None
    pybullet_data = None
    HAS_PYBULLET = False

from typing import Optional, List, Tuple, Dict
from pathlib import Path

from .gate import Gate
from .race_track import RaceTrack
from .trajectory import Trajectory


class DroneRacingEnv:
    """PyBullet simulation environment for FPV drone racing.

    Manages the physics simulation, drone, gates, and camera rendering.
    Designed for data generation (trajectory-gate pairs) and evaluation
    (trajectory replay with collision detection).
    """

    # Default drone dimensions (simplified as a sphere)
    DRONE_RADIUS = 0.15  # meters
    DRONE_MASS = 0.5     # kg

    def __init__(
        self,
        gui: bool = False,
        sim_freq: int = 240,
        ctrl_freq: int = 48,
        arena_size: Tuple[float, float, float] = (20.0, 20.0, 10.0),
        gravity: float = -9.81,
    ):
        """
        Args:
            gui: If True, launch PyBullet GUI for visualization.
            sim_freq: Physics simulation frequency (Hz).
            ctrl_freq: Control loop frequency (Hz).
            arena_size: Arena dimensions [x, y, z].
            gravity: Gravitational acceleration (m/s²).
        """
        if not HAS_PYBULLET:
            raise ImportError(
                "PyBullet is not installed or unavailable in this environment. "
                "Install PyBullet or run without PyBullet rendering/physics."
            )
        self.gui = gui
        self.sim_freq = sim_freq
        self.ctrl_freq = ctrl_freq
        self.arena_size = np.asarray(arena_size)
        self.gravity = gravity

        # PyBullet state
        self.physics_client = None
        self.drone_id = None
        self.gate_body_ids: List[int] = []
        self.ground_id = None

        # Track reference
        self.track: Optional[RaceTrack] = None

    # ------------------------------------------------------------------ #
    #  Environment lifecycle
    # ------------------------------------------------------------------ #

    def connect(self):
        """Initialize the PyBullet physics server."""
        if self.physics_client is not None:
            self.disconnect()

        mode = p.GUI if self.gui else p.DIRECT
        self.physics_client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, self.gravity, physicsClientId=self.physics_client)
        p.setTimeStep(1.0 / self.sim_freq, physicsClientId=self.physics_client)

        # Load ground plane
        self.ground_id = p.loadURDF(
            "plane.urdf", physicsClientId=self.physics_client
        )

    def disconnect(self):
        """Disconnect from the physics server."""
        if hasattr(self, "physics_client") and self.physics_client is not None:
            if p is not None:
                p.disconnect(self.physics_client)
            self.physics_client = None
            self.drone_id = None
            self.gate_body_ids = []

    def reset(self, track: Optional[RaceTrack] = None):
        """Reset the environment with an optional new track layout.

        Args:
            track: New race track. If None, previous track is reused.
        """
        # Remove existing gates
        for gid in self.gate_body_ids:
            p.removeBody(gid, physicsClientId=self.physics_client)
        self.gate_body_ids = []

        # Remove drone
        if self.drone_id is not None:
            p.removeBody(self.drone_id, physicsClientId=self.physics_client)
            self.drone_id = None

        # Set up track
        if track is not None:
            self.track = track
        if self.track is not None:
            self._spawn_gates(self.track)

        # Spawn drone at origin
        self._spawn_drone()

    # ------------------------------------------------------------------ #
    #  Spawning
    # ------------------------------------------------------------------ #

    def _spawn_drone(
        self,
        position: np.ndarray = np.array([0.0, 0.0, 1.0]),
    ):
        """Spawn a simplified drone (sphere) at the given position."""
        col_shape = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=self.DRONE_RADIUS,
            physicsClientId=self.physics_client,
        )
        vis_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.DRONE_RADIUS,
            rgbaColor=[0.2, 0.6, 1.0, 1.0],
            physicsClientId=self.physics_client,
        )
        self.drone_id = p.createMultiBody(
            baseMass=self.DRONE_MASS,
            baseCollisionShapeIndex=col_shape,
            baseVisualShapeIndex=vis_shape,
            basePosition=position.tolist(),
            physicsClientId=self.physics_client,
        )

    def _spawn_gates(self, track: RaceTrack):
        """Spawn visual gate objects for each gate in the track.

        Gates are represented as thin rectangular frames using 4 box segments.
        """
        for gate in track.gates:
            gate_id = self._create_gate_body(gate)
            self.gate_body_ids.append(gate_id)

    def _create_gate_body(self, gate: Gate) -> int:
        """Create a single gate as a visual+collision body in PyBullet.

        The gate is made of 4 thin boxes forming a rectangular frame.
        """
        from scipy.spatial.transform import Rotation as R

        hw = gate.width / 2.0
        hh = gate.height / 2.0
        t = gate.thickness

        # Define the 4 sides of the gate frame in local coordinates
        # Each side: (half_extents, local_position)
        sides = [
            # Bottom bar
            ([hw + t, t / 2, t / 2], [0, -hh, 0]),
            # Top bar
            ([hw + t, t / 2, t / 2], [0, hh, 0]),
            # Left bar
            ([t / 2, hh, t / 2], [-hw, 0, 0]),
            # Right bar
            ([t / 2, hh, t / 2], [hw, 0, 0]),
        ]

        col_shapes = []
        vis_shapes = []
        positions = []
        orientations = []

        gate_color = [1.0, 0.3, 0.1, 0.9]  # Orange-red

        for half_ext, local_pos in sides:
            col = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=half_ext,
                physicsClientId=self.physics_client,
            )
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_ext,
                rgbaColor=gate_color,
                physicsClientId=self.physics_client,
            )
            col_shapes.append(col)
            vis_shapes.append(vis)
            positions.append(local_pos)
            orientations.append([0, 0, 0, 1])

        # Create compound body with all 4 sides as fixed child links
        # The base body has no shape (index -1) at gate.position, leaving the aperture unobstructed.
        gate_body = p.createMultiBody(
            baseMass=0,  # Static body
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=-1,
            basePosition=gate.position.tolist(),
            baseOrientation=gate.orientation.tolist(),
            linkMasses=[0] * len(sides),
            linkCollisionShapeIndices=col_shapes,
            linkVisualShapeIndices=vis_shapes,
            linkPositions=positions,
            linkOrientations=orientations,
            linkInertialFramePositions=[[0, 0, 0]] * len(sides),
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * len(sides),
            linkParentIndices=[0] * len(sides),
            linkJointTypes=[p.JOINT_FIXED] * len(sides),
            linkJointAxis=[[0, 0, 0]] * len(sides),
            physicsClientId=self.physics_client,
        )

        return gate_body

    # ------------------------------------------------------------------ #
    #  Camera rendering
    # ------------------------------------------------------------------ #

    def render_camera(
        self,
        position: np.ndarray,
        target: np.ndarray,
        image_size: int = 128,
        fov: float = 90.0,
    ) -> np.ndarray:
        """Render an RGB image from a camera at the given position.

        Args:
            position: Camera position [x, y, z].
            target: Look-at target [x, y, z].
            image_size: Square image resolution.
            fov: Field of view in degrees.

        Returns:
            (H, W, 3) uint8 RGB image.
        """
        up = [0, 0, 1]
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=position.tolist(),
            cameraTargetPosition=target.tolist(),
            cameraUpVector=up,
            physicsClientId=self.physics_client,
        )
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=fov,
            aspect=1.0,
            nearVal=0.05,
            farVal=100.0,
            physicsClientId=self.physics_client,
        )

        _, _, rgba, _, _ = p.getCameraImage(
            width=image_size,
            height=image_size,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.physics_client,
        )

        rgb = np.array(rgba, dtype=np.uint8).reshape(
            image_size, image_size, 4
        )[:, :, :3]
        return rgb

    def render_gate_views(
        self,
        gate: Gate,
        num_views: int = 10,
        distance_range: Tuple[float, float] = (2.0, 6.0),
        image_size: int = 128,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Render multiple camera views of a gate from random viewpoints.

        Used for generating training data for the GatePoseNet.

        Args:
            gate: Target gate to photograph.
            num_views: Number of viewpoints to sample.
            distance_range: Min/max distance from gate center.
            image_size: Image resolution.
            rng: Random number generator.

        Returns:
            List of (image, relative_pose) tuples where relative_pose is
            the gate's 6-DoF pose relative to the camera.
        """
        if rng is None:
            rng = np.random.default_rng()

        results = []
        for _ in range(num_views):
            # Random camera position on a hemisphere around the gate
            dist = rng.uniform(*distance_range)
            theta = rng.uniform(0, 2 * np.pi)
            phi = rng.uniform(np.pi / 6, np.pi / 2)  # Avoid extreme angles

            # Camera position in gate-local frame
            local_pos = np.array([
                dist * np.sin(phi) * np.cos(theta),
                dist * np.sin(phi) * np.sin(theta),
                dist * np.cos(phi),
            ])

            # Transform to world frame
            R = gate.rotation_matrix
            cam_pos = R @ local_pos + gate.position

            # Render
            image = self.render_camera(
                position=cam_pos,
                target=gate.position,
                image_size=image_size,
            )

            # Relative pose: gate position/orientation in camera frame
            rel_pos = gate.position - cam_pos
            rel_euler = gate.euler_angles
            relative_pose = np.concatenate([rel_pos, rel_euler])

            results.append((image, relative_pose))

        return results

    # ------------------------------------------------------------------ #
    #  Trajectory execution & collision detection
    # ------------------------------------------------------------------ #

    def execute_trajectory(
        self,
        trajectory: Trajectory,
        check_collisions: bool = True,
    ) -> Dict:
        """Execute a trajectory and check for collisions.

        Teleports the drone along waypoints (kinematic replay) and checks
        for collisions at each position.

        Args:
            trajectory: Trajectory to execute.
            check_collisions: Whether to perform collision checking.

        Returns:
            Dict with:
                - 'collisions': list of collision events
                - 'gate_passages': list of gate indices successfully passed
                - 'min_clearances': per-gate minimum clearance distances
        """
        collisions = []
        gate_passages = set()
        min_clearances = {i: float("inf") for i in range(len(self.gate_body_ids))}

        prev_pos = None

        for i, wp in enumerate(trajectory.get_waypoints()):
            # Teleport drone to waypoint
            p.resetBasePositionAndOrientation(
                self.drone_id,
                wp.position.tolist(),
                [0, 0, 0, 1],
                physicsClientId=self.physics_client,
            )

            if check_collisions:
                # Check collisions with gates
                p.performCollisionDetection(
                    physicsClientId=self.physics_client
                )

                for gi, gate_body_id in enumerate(self.gate_body_ids):
                    contacts = p.getContactPoints(
                        self.drone_id,
                        gate_body_id,
                        physicsClientId=self.physics_client,
                    )
                    if contacts:
                        collisions.append({
                            "waypoint_idx": i,
                            "gate_idx": gi,
                            "position": wp.position.copy(),
                        })

                    # Compute clearance to gate center
                    gate = self.track.gates[gi]
                    clearance = np.linalg.norm(wp.position - gate.position)
                    min_clearances[gi] = min(min_clearances[gi], clearance)

            # Check gate passage (crossing the gate plane)
            if prev_pos is not None and self.track is not None:
                for gi, gate in enumerate(self.track.gates):
                    if gi not in gate_passages:
                        if self._check_gate_crossing(
                            prev_pos, wp.position, gate
                        ):
                            gate_passages.add(gi)

            prev_pos = wp.position.copy()

        return {
            "collisions": collisions,
            "gate_passages": sorted(gate_passages),
            "min_clearances": min_clearances,
            "num_collisions": len(collisions),
            "gate_pass_rate": len(gate_passages) / max(len(self.gate_body_ids), 1),
        }

    def _check_gate_crossing(
        self,
        pos_prev: np.ndarray,
        pos_curr: np.ndarray,
        gate: Gate,
        clearance: float = 0.3,
    ) -> bool:
        """Check if the drone crossed through a gate between two positions.

        Uses ray-plane intersection with the gate plane, then checks if
        the intersection point is within the gate opening.

        Args:
            pos_prev: Previous drone position.
            pos_curr: Current drone position.
            gate: Target gate.
            clearance: Required clearance from gate edges.

        Returns:
            True if the drone passed through the gate.
        """
        normal = gate.normal
        gate_center = gate.position

        # Ray direction
        ray = pos_curr - pos_prev
        denom = np.dot(normal, ray)

        if abs(denom) < 1e-8:
            return False  # Ray parallel to gate plane

        t = np.dot(normal, gate_center - pos_prev) / denom

        if t < 0 or t > 1:
            return False  # Intersection not between the two positions

        # Intersection point
        intersection = pos_prev + t * ray

        # Transform to gate local frame
        R = gate.rotation_matrix
        local_point = R.T @ (intersection - gate_center)

        # Check if within gate opening (with clearance)
        effective_hw = (gate.width / 2.0) - clearance
        effective_hh = (gate.height / 2.0) - clearance

        return (
            abs(local_point[0]) <= effective_hw
            and abs(local_point[1]) <= effective_hh
        )

    # ------------------------------------------------------------------ #
    #  Context manager
    # ------------------------------------------------------------------ #

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False

    def __del__(self):
        self.disconnect()
