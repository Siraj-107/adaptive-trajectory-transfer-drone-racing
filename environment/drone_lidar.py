"""
Virtual 3D LiDAR sensor for drone racing simulation.

Simulates a configurable multi-beam / scanning LiDAR sensor mounted on the drone:
- Configurable horizontal and vertical Field of View (FOV) and angular resolutions.
- Configurable minimum and maximum ranges, scan rate, and sensor mounting offset (extrinsics).
- Ray casting against PyBullet physics bodies using `p.rayTestBatch`, with exclusion of the
  drone body itself (`parentObjectUniqueId` / filtering).
- High-performance vectorised geometric fallback ray-tracer for gate frame collision bodies
  when PyBullet C-libraries are not present or in standalone track simulation.
- Returns structured `LidarScan` containers with range measurements, hit masks, 3D point clouds
  in both sensor and world coordinate frames, surface normals, and hit body metadata.
- Configurable measurement noise (additive zero-mean Gaussian) and missed return rate (dropout),
  disabled (0.0) by default for deterministic repeatability.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union, Dict, Any

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import pybullet as p
    HAS_PYBULLET = True
except ImportError:
    p = None
    HAS_PYBULLET = False

from environment.gate import Gate
from environment.race_track import RaceTrack


@dataclass
class LidarConfig:
    """Configuration parameters for the virtual drone LiDAR sensor.

    Attributes:
        fov_h_deg: Horizontal Field of View in degrees.
        fov_v_deg: Vertical Field of View in degrees.
        resolution_h_deg: Horizontal angular resolution between rays in degrees.
        resolution_v_deg: Vertical angular resolution between channels in degrees.
        min_range_m: Minimum valid detection range in meters.
        max_range_m: Maximum sensing range in meters.
        scan_rate_hz: Sensor scan update frequency in Hertz.
        offset_position: 3D position [x, y, z] of sensor relative to drone center (meters).
        offset_orientation: Quaternion [x, y, z, w] or Euler angles [roll, pitch, yaw] of
            sensor relative to drone body frame.
        noise_sigma_m: Standard deviation of additive Gaussian range noise (0.0 = disabled).
        dropout_prob: Probability of random missed returns on valid hits (0.0 = disabled).
        scan_pattern: 'grid_3d' for spherical grid, 'planar_2d' for 1D azimuth slice.
        num_threads: Number of worker threads for PyBullet rayTestBatch (0 = Bullet default).
    """

    fov_h_deg: float = 90.0
    fov_v_deg: float = 30.0
    resolution_h_deg: float = 2.0
    resolution_v_deg: float = 2.0
    min_range_m: float = 0.2
    max_range_m: float = 20.0
    scan_rate_hz: float = 20.0
    offset_position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    offset_orientation: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    )
    noise_sigma_m: float = 0.0
    dropout_prob: float = 0.0
    scan_pattern: str = "grid_3d"
    num_threads: int = 0

    def __post_init__(self):
        self.fov_h_deg = float(self.fov_h_deg)
        self.fov_v_deg = float(self.fov_v_deg)
        self.resolution_h_deg = float(self.resolution_h_deg)
        self.resolution_v_deg = float(self.resolution_v_deg)
        self.min_range_m = float(self.min_range_m)
        self.max_range_m = float(self.max_range_m)
        self.scan_rate_hz = float(self.scan_rate_hz)
        self.noise_sigma_m = float(self.noise_sigma_m)
        self.dropout_prob = float(self.dropout_prob)
        self.offset_position = np.asarray(self.offset_position, dtype=np.float64)

        if self.min_range_m < 0.0:
            raise ValueError(f"min_range_m must be non-negative, got {self.min_range_m}")
        if self.max_range_m <= self.min_range_m:
            raise ValueError(
                f"max_range_m ({self.max_range_m}) must be greater than min_range_m ({self.min_range_m})"
            )
        if self.fov_h_deg <= 0.0 or self.fov_h_deg > 360.0:
            raise ValueError(f"fov_h_deg must be in (0, 360], got {self.fov_h_deg}")
        if self.fov_v_deg < 0.0 or self.fov_v_deg > 180.0:
            raise ValueError(f"fov_v_deg must be in [0, 180], got {self.fov_v_deg}")
        if self.resolution_h_deg <= 0.0:
            raise ValueError(f"resolution_h_deg must be positive, got {self.resolution_h_deg}")
        if self.resolution_v_deg <= 0.0 and self.scan_pattern != "planar_2d":
            raise ValueError(f"resolution_v_deg must be positive, got {self.resolution_v_deg}")
        if self.scan_rate_hz <= 0.0:
            raise ValueError(f"scan_rate_hz must be positive, got {self.scan_rate_hz}")
        if not (0.0 <= self.dropout_prob <= 1.0):
            raise ValueError(f"dropout_prob must be in [0.0, 1.0], got {self.dropout_prob}")
        if self.noise_sigma_m < 0.0:
            raise ValueError(f"noise_sigma_m must be non-negative, got {self.noise_sigma_m}")

        # Normalize or convert orientation
        ori = np.asarray(self.offset_orientation, dtype=np.float64)
        if ori.shape == (3,):
            rot = Rotation.from_euler("xyz", ori, degrees=False)
            self.offset_orientation = rot.as_quat()
        elif ori.shape == (4,):
            n = np.linalg.norm(ori)
            if n < 1e-8:
                self.offset_orientation = np.array([0.0, 0.0, 0.0, 1.0])
            else:
                self.offset_orientation = ori / n
        else:
            raise ValueError(f"offset_orientation must be shape (3,) or (4,), got {ori.shape}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LidarConfig:
        """Create a LidarConfig from a dictionary, ignoring unknown keys."""
        valid_keys = {
            "fov_h_deg",
            "fov_v_deg",
            "resolution_h_deg",
            "resolution_v_deg",
            "min_range_m",
            "max_range_m",
            "scan_rate_hz",
            "offset_position",
            "offset_orientation",
            "noise_sigma_m",
            "dropout_prob",
            "scan_pattern",
            "num_threads",
        }
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class LidarScan:
    r"""Container holding the measurements and metadata of a single LiDAR sweep.

    All arrays are aligned by ray index $i \in [0, N-1]$.
    """

    ranges: np.ndarray  # (N,) float64: range in meters (np.inf if no hit or dropout)
    hit_mask: np.ndarray  # (N,) bool: True if ray hit an obstacle within [min_range, max_range]
    point_cloud_sensor: np.ndarray  # (N, 3) float64: 3D hit point in sensor local frame (nan if no hit)
    point_cloud_world: np.ndarray  # (N, 3) float64: 3D hit point in world coordinate frame (nan if no hit)
    hit_normals: np.ndarray  # (N, 3) float64: Surface normal at hit point in world frame (nan if no hit)
    hit_body_ids: np.ndarray  # (N,) int32: PyBullet body ID or obstacle ID (-1 if no hit)
    hit_link_ids: np.ndarray  # (N,) int32: Link index of multi-body (-1 if no hit or base)
    ray_directions_sensor: np.ndarray  # (N, 3) float64: Unit ray directions in sensor local frame
    ray_directions_world: np.ndarray  # (N, 3) float64: Unit ray directions in world frame
    sensor_position_world: np.ndarray  # (3,) float64: Sensor origin position in world coordinates
    sensor_orientation_world: np.ndarray  # (4,) float64: Sensor orientation quaternion [x, y, z, w]
    drone_position_world: np.ndarray  # (3,) float64: Drone center in world coordinates
    drone_orientation_world: np.ndarray  # (4,) float64: Drone orientation quaternion [x, y, z, w]
    num_rays: int  # Total number of emitted rays N
    num_hits: int  # Number of valid obstacle returns
    timestamp: float = 0.0  # Simulation timestamp of scan
    latency_ms: float = 0.0  # Execution time of raycast in milliseconds

    @property
    def valid_points_sensor(self) -> np.ndarray:
        """Return only the valid (M, 3) 3D points in sensor coordinates."""
        return self.point_cloud_sensor[self.hit_mask]

    @property
    def valid_points_world(self) -> np.ndarray:
        """Return only the valid (M, 3) 3D points in world coordinates."""
        return self.point_cloud_world[self.hit_mask]


class DroneLidar:
    """Virtual 3D LiDAR sensor mounted on an FPV racing drone.

    Provides multi-beam ray casting against PyBullet physics simulation objects
    or analytical geometric gate-frame collision geometry.
    """

    def __init__(
        self,
        config: Optional[LidarConfig] = None,
        seed: Optional[int] = None,
    ):
        self.config = config or LidarConfig()
        self.rng = np.random.default_rng(seed)

        # Precompute sensor-frame ray directions
        self.ray_directions_sensor = self._generate_ray_directions()
        self.num_rays = len(self.ray_directions_sensor)

        # Extrinsic sensor-to-drone rotation matrix
        self.R_offset = Rotation.from_quat(self.config.offset_orientation).as_matrix()

    # ------------------------------------------------------------------ #
    #  Ray Direction Generation (Sensor Frame)
    # ------------------------------------------------------------------ #

    def _generate_ray_directions(self) -> np.ndarray:
        """Generate unit ray vectors in sensor frame: +X forward, +Y left, +Z up."""
        cfg = self.config

        if cfg.fov_h_deg >= 360.0:
            num_h = max(1, int(np.round(360.0 / cfg.resolution_h_deg)))
            azimuths = np.linspace(-np.pi, np.pi, num_h, endpoint=False)
        else:
            num_h = max(1, int(np.round(cfg.fov_h_deg / cfg.resolution_h_deg)))
            if num_h % 2 == 0:
                num_h += 1
            if num_h == 1:
                azimuths = np.array([0.0], dtype=np.float64)
            else:
                half_h = np.radians(cfg.fov_h_deg / 2.0)
                azimuths = np.linspace(-half_h, half_h, num_h)

        if cfg.scan_pattern == "planar_2d" or cfg.fov_v_deg <= 1e-4:
            elevations = np.array([0.0], dtype=np.float64)
        else:
            num_v = max(1, int(np.round(cfg.fov_v_deg / cfg.resolution_v_deg)))
            if num_v % 2 == 0:
                num_v += 1
            if num_v == 1:
                elevations = np.array([0.0], dtype=np.float64)
            else:
                half_v = np.radians(cfg.fov_v_deg / 2.0)
                elevations = np.linspace(-half_v, half_v, num_v)

        az_grid, el_grid = np.meshgrid(azimuths, elevations)

        az_flat = az_grid.ravel()
        el_flat = el_grid.ravel()

        rays = np.zeros((len(az_flat), 3), dtype=np.float64)
        # Spherical coordinates: +X forward, +Y left, +Z up
        # elevation el: angle above horizontal plane
        # azimuth az: angle counter-clockwise around Z (positive Y)
        cos_el = np.cos(el_flat)
        rays[:, 0] = cos_el * np.cos(az_flat)
        rays[:, 1] = cos_el * np.sin(az_flat)
        rays[:, 2] = np.sin(el_flat)

        # Normalize
        norms = np.linalg.norm(rays, axis=1, keepdims=True)
        return rays / np.maximum(norms, 1e-9)

    # ------------------------------------------------------------------ #
    #  Coordinate Transformation Helpers
    # ------------------------------------------------------------------ #

    def compute_sensor_pose(
        self,
        drone_position: np.ndarray,
        drone_orientation: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the world position, quaternion, and rotation matrix of the sensor.

        Args:
            drone_position: (3,) drone center position in world.
            drone_orientation: (4,) quaternion [x, y, z, w] or (3,) Euler angles.

        Returns:
            (sensor_pos_world, sensor_quat_world, sensor_R_world)
        """
        p_drone = np.asarray(drone_position, dtype=np.float64)
        q_drone = np.asarray(drone_orientation, dtype=np.float64)
        if q_drone.shape == (3,):
            R_drone = Rotation.from_euler("xyz", q_drone, degrees=False).as_matrix()
            q_drone = Rotation.from_matrix(R_drone).as_quat()
        else:
            R_drone = Rotation.from_quat(q_drone).as_matrix()

        # Sensor origin in world: p_drone + R_drone @ p_offset
        p_sensor = p_drone + R_drone @ self.config.offset_position
        R_sensor = R_drone @ self.R_offset
        q_sensor = Rotation.from_matrix(R_sensor).as_quat()

        return p_sensor, q_sensor, R_sensor

    # ------------------------------------------------------------------ #
    #  Measurement Noise & Missed Return Simulation
    # ------------------------------------------------------------------ #

    def _apply_noise_and_dropout(
        self,
        ranges: np.ndarray,
        hit_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply zero-mean Gaussian range noise and random missed returns."""
        noisy_ranges = ranges.copy()
        noisy_mask = hit_mask.copy()

        # Add Gaussian noise to valid hits if configured
        if self.config.noise_sigma_m > 0.0 and np.any(hit_mask):
            hits = np.where(hit_mask)[0]
            noise = self.rng.normal(0.0, self.config.noise_sigma_m, size=len(hits))
            noisy_ranges[hits] = np.clip(
                noisy_ranges[hits] + noise,
                self.config.min_range_m,
                self.config.max_range_m,
            )

        # Apply dropout to valid hits if configured
        if self.config.dropout_prob > 0.0 and np.any(noisy_mask):
            hits = np.where(noisy_mask)[0]
            dropout_mask = self.rng.random(size=len(hits)) < self.config.dropout_prob
            dropped = hits[dropout_mask]
            noisy_ranges[dropped] = np.inf
            noisy_mask[dropped] = False

        return noisy_ranges, noisy_mask

    # ------------------------------------------------------------------ #
    #  PyBullet Scanning Engine
    # ------------------------------------------------------------------ #

    def scan_pybullet(
        self,
        physics_client_id: int,
        drone_position: np.ndarray,
        drone_orientation: np.ndarray,
        drone_body_id: Optional[int] = None,
        timestamp: float = 0.0,
    ) -> LidarScan:
        """Perform a LiDAR scan sweep in a PyBullet physics simulation.

        Uses `pybullet.rayTestBatch` for vectorized physics ray tracing.
        Excludes the drone body itself using `parentObjectUniqueId` and body ID filtering.

        Args:
            physics_client_id: PyBullet client ID returned by `p.connect()`.
            drone_position: (3,) position of drone in world frame.
            drone_orientation: (4,) quaternion [x,y,z,w] or (3,) Euler angles.
            drone_body_id: Optional PyBullet body ID of the drone to ignore self-hits.
            timestamp: Simulation time of the scan.

        Returns:
            LidarScan dataclass containing range measurements, point clouds, and hit metadata.
        """
        if not HAS_PYBULLET or p is None:
            raise RuntimeError(
                "PyBullet is not installed or available. Use scan_geometric() for standalone simulation."
            )

        t_start = time.perf_counter()

        p_sensor, q_sensor, R_sensor = self.compute_sensor_pose(
            drone_position, drone_orientation
        )

        # Transform rays to world frame
        ray_dirs_world = (R_sensor @ self.ray_directions_sensor.T).T  # (N, 3)

        # Ray start and end positions
        ray_from = p_sensor + self.config.min_range_m * ray_dirs_world
        ray_to = p_sensor + self.config.max_range_m * ray_dirs_world

        # Call PyBullet rayTestBatch
        batch_args: Dict[str, Any] = {
            "rayFromPositions": ray_from.tolist(),
            "rayToPositions": ray_to.tolist(),
            "physicsClientId": int(physics_client_id),
        }
        if drone_body_id is not None and drone_body_id >= 0:
            batch_args["parentObjectUniqueId"] = int(drone_body_id)
        if self.config.num_threads > 0:
            batch_args["numThreads"] = int(self.config.num_threads)

        results = p.rayTestBatch(**batch_args)

        # Process results
        N = self.num_rays
        ranges = np.full(N, np.inf, dtype=np.float64)
        hit_mask = np.zeros(N, dtype=bool)
        hit_normals = np.full((N, 3), np.nan, dtype=np.float64)
        hit_body_ids = np.full(N, -1, dtype=np.int32)
        hit_link_ids = np.full(N, -1, dtype=np.int32)
        pc_world = np.full((N, 3), np.nan, dtype=np.float64)
        pc_sensor = np.full((N, 3), np.nan, dtype=np.float64)

        span = self.config.max_range_m - self.config.min_range_m

        for i, res in enumerate(results):
            body_id, link_idx, hit_frac, hit_pos, hit_norm = res

            # Exclude self-hits if drone_body_id is set
            if drone_body_id is not None and body_id == drone_body_id:
                continue

            if body_id >= 0 and 0.0 <= hit_frac < 1.0:
                dist = self.config.min_range_m + hit_frac * span
                if self.config.min_range_m <= dist <= self.config.max_range_m:
                    ranges[i] = dist
                    hit_mask[i] = True
                    hit_body_ids[i] = body_id
                    hit_link_ids[i] = link_idx
                    hit_normals[i] = hit_norm
                    pc_world[i] = hit_pos
                    # Transform hit point to sensor-local frame: R_sensor^T @ (p_world - p_sensor)
                    pc_sensor[i] = R_sensor.T @ (np.array(hit_pos) - p_sensor)

        # Apply optional noise and dropout
        ranges, hit_mask = self._apply_noise_and_dropout(ranges, hit_mask)

        # Synchronize point clouds with noise/dropout
        for i in range(N):
            if not hit_mask[i]:
                ranges[i] = np.inf
                pc_world[i] = np.nan
                pc_sensor[i] = np.nan
                hit_normals[i] = np.nan
                hit_body_ids[i] = -1
                hit_link_ids[i] = -1
            elif self.config.noise_sigma_m > 0.0:
                # Update point position to match noisy range along ray direction
                pc_sensor[i] = self.ray_directions_sensor[i] * ranges[i]
                pc_world[i] = p_sensor + ray_dirs_world[i] * ranges[i]

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        q_drone = np.asarray(drone_orientation, dtype=np.float64)
        if q_drone.shape == (3,):
            q_drone = Rotation.from_euler("xyz", q_drone).as_quat()

        return LidarScan(
            ranges=ranges,
            hit_mask=hit_mask,
            point_cloud_sensor=pc_sensor,
            point_cloud_world=pc_world,
            hit_normals=hit_normals,
            hit_body_ids=hit_body_ids,
            hit_link_ids=hit_link_ids,
            ray_directions_sensor=self.ray_directions_sensor,
            ray_directions_world=ray_dirs_world,
            sensor_position_world=p_sensor,
            sensor_orientation_world=q_sensor,
            drone_position_world=np.asarray(drone_position, dtype=np.float64),
            drone_orientation_world=q_drone,
            num_rays=N,
            num_hits=int(np.sum(hit_mask)),
            timestamp=float(timestamp),
            latency_ms=t_elapsed_ms,
        )

    # ------------------------------------------------------------------ #
    #  Geometric Scanning Engine (Analytical Gate-Frame Ray Casting)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _intersect_ray_oriented_box(
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        box_center: np.ndarray,
        box_half_extents: np.ndarray,
        box_rotation_matrix: np.ndarray,
    ) -> Tuple[float, Optional[np.ndarray]]:
        """Vectorized ray intersection with an oriented bounding box (OBB) using slab method.

        Returns:
            (t_hit, normal_world): Distance from ray_origin along ray_dir, and surface normal in world.
            If no intersection, returns (float('inf'), None).
        """
        # Transform ray into box-local coordinate frame
        # p_box = R.T @ (p_world - center)
        R_inv = box_rotation_matrix.T
        o_local = R_inv @ (ray_origin - box_center)
        d_local = R_inv @ ray_dir

        t_min = -np.inf
        t_max = np.inf
        hit_axis = -1
        hit_sign = 1.0

        for axis in range(3):
            d_val = d_local[axis]
            o_val = o_local[axis]
            h_val = box_half_extents[axis]

            if abs(d_val) < 1e-12:
                # Ray is parallel to slab
                if abs(o_val) > h_val:
                    return np.inf, None
            else:
                t1 = (-h_val - o_val) / d_val
                t2 = (h_val - o_val) / d_val
                sign = -1.0 if d_val > 0 else 1.0
                if t1 > t2:
                    t1, t2 = t2, t1
                    sign = -sign

                if t1 > t_min:
                    t_min = t1
                    hit_axis = axis
                    hit_sign = sign
                if t2 < t_max:
                    t_max = t2

                if t_min > t_max or t_max < 0.0:
                    return np.inf, None

        if t_min >= 0.0:
            local_normal = np.zeros(3)
            local_normal[hit_axis] = hit_sign
            world_normal = box_rotation_matrix @ local_normal
            return float(t_min), world_normal
        elif t_max >= 0.0:
            # Ray originated inside the box
            local_normal = np.zeros(3)
            local_normal[hit_axis] = -hit_sign
            world_normal = box_rotation_matrix @ local_normal
            return 0.0, world_normal

        return np.inf, None

    def scan_boxes(
        self,
        boxes: List[Dict[str, Any]],
        drone_position: np.ndarray,
        drone_orientation: np.ndarray,
        timestamp: float = 0.0,
    ) -> LidarScan:
        """Perform a ray cast against an arbitrary list of oriented bounding boxes.

        Args:
            boxes: List of dicts, each with:
                - 'center': (3,) box center in world coordinates
                - 'half_extents': (3,) box half-dimensions [hx, hy, hz]
                - 'R': (3, 3) rotation matrix from box to world (optional, defaults to identity)
                - 'gate_idx' or 'body_id': int identifier (optional, defaults to list index)
                - 'link_idx': int link index (optional, defaults to -1)
            drone_position: (3,) drone center position in world.
            drone_orientation: (4,) quaternion [x,y,z,w] or (3,) Euler angles.
            timestamp: Simulation time of the scan.

        Returns:
            LidarScan with full point cloud, ranges, and hit normals.
        """
        t_start = time.perf_counter()

        p_sensor, q_sensor, R_sensor = self.compute_sensor_pose(
            drone_position, drone_orientation
        )
        ray_dirs_world = (R_sensor @ self.ray_directions_sensor.T).T  # (N, 3)

        # Standardize box records
        std_boxes = []
        for i, b in enumerate(boxes):
            center = np.asarray(b["center"], dtype=np.float64)
            half_ext = np.asarray(b["half_extents"], dtype=np.float64)
            R_box = np.asarray(b.get("R", np.eye(3)), dtype=np.float64)
            b_id = int(b.get("gate_idx", b.get("body_id", i)))
            l_id = int(b.get("link_idx", -1))
            std_boxes.append({
                "body_id": b_id,
                "link_idx": l_id,
                "center": center,
                "half_extents": half_ext,
                "R": R_box,
            })

        N = self.num_rays
        ranges = np.full(N, np.inf, dtype=np.float64)
        hit_mask = np.zeros(N, dtype=bool)
        hit_normals = np.full((N, 3), np.nan, dtype=np.float64)
        hit_body_ids = np.full(N, -1, dtype=np.int32)
        hit_link_ids = np.full(N, -1, dtype=np.int32)
        pc_world = np.full((N, 3), np.nan, dtype=np.float64)
        pc_sensor = np.full((N, 3), np.nan, dtype=np.float64)

        r_min = self.config.min_range_m
        r_max = self.config.max_range_m

        for i in range(N):
            r_dir = ray_dirs_world[i]
            best_t = r_max
            best_normal = None
            best_body_idx = -1
            best_link_idx = -1

            for box in std_boxes:
                t_hit, norm = self._intersect_ray_oriented_box(
                    p_sensor, r_dir, box["center"], box["half_extents"], box["R"]
                )
                if r_min <= t_hit < best_t:
                    best_t = t_hit
                    best_normal = norm
                    best_body_idx = box["body_id"]
                    best_link_idx = box["link_idx"]

            if best_body_idx >= 0 and best_t < r_max:
                ranges[i] = best_t
                hit_mask[i] = True
                hit_normals[i] = best_normal
                hit_body_ids[i] = best_body_idx
                hit_link_ids[i] = best_link_idx
                p_hit_w = p_sensor + best_t * r_dir
                pc_world[i] = p_hit_w
                pc_sensor[i] = R_sensor.T @ (p_hit_w - p_sensor)

        # Apply noise and dropout if configured
        ranges, hit_mask = self._apply_noise_and_dropout(ranges, hit_mask)

        for i in range(N):
            if not hit_mask[i]:
                ranges[i] = np.inf
                pc_world[i] = np.nan
                pc_sensor[i] = np.nan
                hit_normals[i] = np.nan
                hit_body_ids[i] = -1
                hit_link_ids[i] = -1
            elif self.config.noise_sigma_m > 0.0:
                pc_sensor[i] = self.ray_directions_sensor[i] * ranges[i]
                pc_world[i] = p_sensor + ray_dirs_world[i] * ranges[i]

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        q_drone = np.asarray(drone_orientation, dtype=np.float64)
        if q_drone.shape == (3,):
            q_drone = Rotation.from_euler("xyz", q_drone).as_quat()

        return LidarScan(
            ranges=ranges,
            hit_mask=hit_mask,
            point_cloud_sensor=pc_sensor,
            point_cloud_world=pc_world,
            hit_normals=hit_normals,
            hit_body_ids=hit_body_ids,
            hit_link_ids=hit_link_ids,
            ray_directions_sensor=self.ray_directions_sensor,
            ray_directions_world=ray_dirs_world,
            sensor_position_world=p_sensor,
            sensor_orientation_world=q_sensor,
            drone_position_world=np.asarray(drone_position, dtype=np.float64),
            drone_orientation_world=q_drone,
            num_rays=N,
            num_hits=int(np.sum(hit_mask)),
            timestamp=float(timestamp),
            latency_ms=t_elapsed_ms,
        )

    scan_obstacles = scan_boxes

    def scan_track(
        self,
        track: Union[RaceTrack, List[Gate]],
        drone_position: np.ndarray,
        drone_orientation: np.ndarray,
        timestamp: float = 0.0,
    ) -> LidarScan:
        """Perform a ray cast against physical track gate frame collision geometry.

        Accurately tests the 4 rectangular frame bars of each gate using the identical
        collision geometry specified in `DroneRacingEnv._create_gate_body`.
        Does NOT access ground truth perturbed gate poses as sensor returns;
        detects purely physical surfaces intersected by the optical LiDAR rays.

        Args:
            track: RaceTrack or list of Gate objects playing the role of the physical world.
            drone_position: (3,) drone center position in world.
            drone_orientation: (4,) quaternion [x,y,z,w] or (3,) Euler angles.
            timestamp: Simulation time of the scan.

        Returns:
            LidarScan with full point cloud, ranges, and hit normals.
        """
        gates = track.gates if isinstance(track, RaceTrack) else track

        # Deconstruct gates into the 4 collision frame boxes per gate
        # (matching PyBullet MultiBody link collision shapes in DroneRacingEnv)
        gate_boxes = []
        for gi, gate in enumerate(gates):
            hw = gate.width / 2.0
            hh = gate.height / 2.0
            t = gate.thickness
            R_g = gate.rotation_matrix

            # 4 frame sides: (half_extents, local_offset, link_index)
            # Local coordinate system: X right, Y up, Z normal
            frame_bars = [
                # Bottom bar
                (np.array([hw + t, t / 2.0, t / 2.0]), np.array([0.0, -hh, 0.0]), 0),
                # Top bar
                (np.array([hw + t, t / 2.0, t / 2.0]), np.array([0.0, hh, 0.0]), 1),
                # Left bar
                (np.array([t / 2.0, hh, t / 2.0]), np.array([-hw, 0.0, 0.0]), 2),
                # Right bar
                (np.array([t / 2.0, hh, t / 2.0]), np.array([hw, 0.0, 0.0]), 3),
            ]

            for h_ext, loc_pos, link_idx in frame_bars:
                box_center_w = gate.position + R_g @ loc_pos
                gate_boxes.append({
                    "gate_idx": gi,
                    "link_idx": link_idx,
                    "center": box_center_w,
                    "half_extents": h_ext,
                    "R": R_g,
                })

        return self.scan_boxes(
            boxes=gate_boxes,
            drone_position=drone_position,
            drone_orientation=drone_orientation,
            timestamp=timestamp,
        )

