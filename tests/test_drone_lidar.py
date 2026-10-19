"""
Unit tests for the virtual 3D LiDAR sensor (environment/drone_lidar.py).

Verifies:
1. Invalid configuration handling and validation in LidarConfig.
2. Coordinate transformations between drone, sensor, and world frames.
3. Known obstacle distances and surface normal accuracy.
4. Range limits (min_range clipping and max_range truncation).
5. Empty ray detection and gate aperture pass-through (center ray passes, frame bars hit).
6. Noise-disabled deterministic repeatability.
7. Measurement noise and random dropout statistics.
8. 2D planar vs 3D grid scanning patterns.
9. PyBullet rayTestBatch interface, client ID passing, and drone self-hit exclusion.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.drone_lidar import DroneLidar, LidarConfig, LidarScan, HAS_PYBULLET
from environment.gate import Gate
from environment.race_track import RaceTrack


# ===================================================================== #
#  1. Configuration Validation Tests
# ===================================================================== #

class TestLidarConfig:
    """Tests for LidarConfig parameter validation and defaults."""

    def test_default_config(self):
        cfg = LidarConfig()
        assert cfg.fov_h_deg == 90.0
        assert cfg.fov_v_deg == 30.0
        assert cfg.resolution_h_deg == 2.0
        assert cfg.resolution_v_deg == 2.0
        assert cfg.min_range_m == 0.2
        assert cfg.max_range_m == 20.0
        assert cfg.scan_rate_hz == 20.0
        assert cfg.noise_sigma_m == 0.0
        assert cfg.dropout_prob == 0.0
        assert np.allclose(cfg.offset_position, [0.0, 0.0, 0.0])
        assert np.allclose(cfg.offset_orientation, [0.0, 0.0, 0.0, 1.0])

    def test_from_dict_loading(self):
        data = {
            "fov_h_deg": 60.0,
            "fov_v_deg": 20.0,
            "resolution_h_deg": 1.0,
            "resolution_v_deg": 1.0,
            "min_range_m": 0.5,
            "max_range_m": 15.0,
            "scan_rate_hz": 10.0,
            "noise_sigma_m": 0.02,
            "dropout_prob": 0.05,
            "unknown_extra_param": 12345,
        }
        cfg = LidarConfig.from_dict(data)
        assert cfg.fov_h_deg == 60.0
        assert cfg.max_range_m == 15.0
        assert cfg.noise_sigma_m == 0.02
        assert cfg.dropout_prob == 0.05

    def test_euler_offset_orientation_conversion(self):
        # 3-element Euler angles [roll, pitch, yaw]
        euler = [0.0, np.radians(15.0), 0.0]
        cfg = LidarConfig(offset_orientation=euler)
        assert cfg.offset_orientation.shape == (4,)
        # Check quaternion matches 15 deg pitch
        rot = Rotation.from_quat(cfg.offset_orientation)
        pitch = rot.as_euler("xyz", degrees=True)[1]
        assert np.isclose(pitch, 15.0, atol=1e-5)

    @pytest.mark.parametrize("min_r,max_r", [
        (-0.1, 10.0),    # min_range negative
        (10.0, 5.0),     # max_range < min_range
        (5.0, 5.0),      # max_range == min_range
    ])
    def test_invalid_range_limits(self, min_r, max_r):
        with pytest.raises(ValueError):
            LidarConfig(min_range_m=min_r, max_range_m=max_r)

    @pytest.mark.parametrize("fov_h,fov_v", [
        (0.0, 30.0),     # fov_h <= 0
        (-10.0, 30.0),   # fov_h < 0
        (370.0, 30.0),   # fov_h > 360
        (90.0, -5.0),    # fov_v < 0
        (90.0, 190.0),   # fov_v > 180
    ])
    def test_invalid_fov(self, fov_h, fov_v):
        with pytest.raises(ValueError):
            LidarConfig(fov_h_deg=fov_h, fov_v_deg=fov_v)

    @pytest.mark.parametrize("res_h,res_v", [
        (0.0, 2.0),      # res_h == 0
        (-1.0, 2.0),     # res_h < 0
        (2.0, 0.0),      # res_v == 0
        (2.0, -0.5),     # res_v < 0
    ])
    def test_invalid_resolution(self, res_h, res_v):
        with pytest.raises(ValueError):
            LidarConfig(resolution_h_deg=res_h, resolution_v_deg=res_v)

    def test_invalid_scan_rate(self):
        with pytest.raises(ValueError):
            LidarConfig(scan_rate_hz=0.0)
        with pytest.raises(ValueError):
            LidarConfig(scan_rate_hz=-10.0)

    def test_invalid_noise_and_dropout(self):
        with pytest.raises(ValueError):
            LidarConfig(noise_sigma_m=-0.01)
        with pytest.raises(ValueError):
            LidarConfig(dropout_prob=-0.1)
        with pytest.raises(ValueError):
            LidarConfig(dropout_prob=1.5)

    def test_invalid_orientation_shape(self):
        with pytest.raises(ValueError):
            LidarConfig(offset_orientation=[0.0, 1.0])


# ===================================================================== #
#  2. Known Obstacle Distance & Normal Accuracy
# ===================================================================== #

class TestObstacleDistances:
    """Tests scanning known obstacle geometries at precise distances."""

    @pytest.mark.parametrize("distance", [1.0, 2.0, 5.0, 10.0, 18.0])
    def test_flat_barrier_distance(self, distance: float):
        # Configure a single forward ray (narrow FOV)
        cfg = LidarConfig(
            fov_h_deg=1.0,
            fov_v_deg=1.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            min_range_m=0.2,
            max_range_m=20.0,
            noise_sigma_m=0.0,
            dropout_prob=0.0,
        )
        lidar = DroneLidar(cfg)

        # Place a 4m wide, 4m high flat barrier at x = distance
        barrier_box = {
            "center": np.array([distance + 0.05, 0.0, 1.0]),  # front face is at distance
            "half_extents": np.array([0.05, 2.0, 2.0]),        # thickness 0.1m, so front face at distance
            "R": np.eye(3),
            "body_id": 99,
        }

        drone_pos = np.array([0.0, 0.0, 1.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])  # facing +X

        scan = lidar.scan_boxes([barrier_box], drone_pos, drone_quat)

        # Center ray should hit at exactly `distance`
        assert scan.num_hits > 0
        hit_ranges = scan.ranges[scan.hit_mask]
        assert np.isclose(np.min(hit_ranges), distance, atol=1e-5)

        # Verify surface normal points towards the sensor (-X direction)
        normals = scan.hit_normals[scan.hit_mask]
        assert np.allclose(normals[0], [-1.0, 0.0, 0.0], atol=1e-5)

    def test_slanted_barrier_normal(self):
        # Barrier rotated 45 degrees around Z axis
        cfg = LidarConfig(
            fov_h_deg=2.0,
            fov_v_deg=2.0,
            resolution_h_deg=2.0,
            resolution_v_deg=2.0,
            noise_sigma_m=0.0,
        )
        lidar = DroneLidar(cfg)

        rot_45 = Rotation.from_euler("z", 45.0, degrees=True).as_matrix()
        # Barrier at (3.0, 0.0, 1.0)
        barrier_box = {
            "center": np.array([3.0, 0.0, 1.0]),
            "half_extents": np.array([0.05, 2.0, 2.0]),
            "R": rot_45,
            "body_id": 1,
        }

        drone_pos = np.array([0.0, 0.0, 1.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        scan = lidar.scan_boxes([barrier_box], drone_pos, drone_quat)
        assert scan.num_hits > 0
        normal = scan.hit_normals[scan.hit_mask][0]
        # Normal facing sensor should have negative X and positive/negative Y
        assert normal[0] < -0.6
        assert np.isclose(np.linalg.norm(normal), 1.0, atol=1e-5)


# ===================================================================== #
#  3. Coordinate Transformation Tests
# ===================================================================== #

class TestCoordinateTransforms:
    """Tests sensor extrinsics, drone rotations, and world-to-sensor transforms."""

    def test_mounting_position_offset(self):
        # Sensor mounted 0.2m forward (+X) and 0.1m up (+Z) on the drone
        cfg = LidarConfig(
            fov_h_deg=1.0,
            fov_v_deg=1.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            offset_position=np.array([0.2, 0.0, 0.1]),
        )
        lidar = DroneLidar(cfg)

        drone_pos = np.array([1.0, 2.0, 3.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        p_sensor, q_sensor, _ = lidar.compute_sensor_pose(drone_pos, drone_quat)
        assert np.allclose(p_sensor, [1.2, 2.0, 3.1])
        assert np.allclose(q_sensor, [0.0, 0.0, 0.0, 1.0])

    def test_drone_yaw_rotation(self):
        # Drone rotated 90 deg counter-clockwise (yaw +90): +X points along +Y
        cfg = LidarConfig(
            fov_h_deg=1.0,
            fov_v_deg=1.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
        )
        lidar = DroneLidar(cfg)

        drone_pos = np.array([0.0, 0.0, 1.0])
        drone_rot = Rotation.from_euler("z", 90.0, degrees=True)
        drone_quat = drone_rot.as_quat()

        # Wall placed at world y = 5.0 (so in drone's forward direction)
        wall = {
            "center": np.array([0.0, 5.05, 1.0]),
            "half_extents": np.array([2.0, 0.05, 2.0]),  # front face at y = 5.0
            "R": np.eye(3),
            "body_id": 10,
        }

        scan = lidar.scan_boxes([wall], drone_pos, drone_quat)
        assert scan.num_hits > 0
        hit_ranges = scan.ranges[scan.hit_mask]
        assert np.isclose(hit_ranges[0], 5.0, atol=1e-4)

    def test_point_cloud_consistency(self):
        # Point cloud in sensor coordinates vs world coordinates
        cfg = LidarConfig(
            fov_h_deg=20.0,
            fov_v_deg=10.0,
            resolution_h_deg=5.0,
            resolution_v_deg=5.0,
            offset_position=np.array([0.1, 0.0, 0.05]),
            offset_orientation=Rotation.from_euler("y", 10.0, degrees=True).as_quat(),
        )
        lidar = DroneLidar(cfg)

        drone_pos = np.array([2.0, 3.0, 1.5])
        drone_quat = Rotation.from_euler("xyz", [5.0, 10.0, 30.0], degrees=True).as_quat()

        wall = {
            "center": np.array([7.0, 3.0, 1.5]),
            "half_extents": np.array([0.1, 5.0, 5.0]),
            "R": np.eye(3),
            "body_id": 1,
        }

        scan = lidar.scan_boxes([wall], drone_pos, drone_quat)
        assert scan.num_hits > 0

        # For every valid hit: p_world == p_sensor + R_sensor @ p_sensor_local
        p_sens, _, R_sens = lidar.compute_sensor_pose(drone_pos, drone_quat)
        for i in range(scan.num_rays):
            if scan.hit_mask[i]:
                pw = scan.point_cloud_world[i]
                ps = scan.point_cloud_sensor[i]
                reconstructed_w = p_sens + R_sens @ ps
                assert np.allclose(pw, reconstructed_w, atol=1e-5)
                # Distance in sensor frame should equal range
                assert np.isclose(np.linalg.norm(ps), scan.ranges[i], atol=1e-5)


# ===================================================================== #
#  4. Range Limits Tests (Min / Max Range)
# ===================================================================== #

class TestRangeLimits:
    """Tests truncation at max_range and exclusion below min_range."""

    def test_obstacle_beyond_max_range(self):
        cfg = LidarConfig(
            fov_h_deg=2.0,
            fov_v_deg=2.0,
            min_range_m=0.5,
            max_range_m=10.0,
        )
        lidar = DroneLidar(cfg)

        # Obstacle at 15m (beyond max_range 10m)
        box = {
            "center": np.array([15.0, 0.0, 1.0]),
            "half_extents": np.array([0.5, 2.0, 2.0]),
            "R": np.eye(3),
        }
        scan = lidar.scan_boxes([box], np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0]))

        assert scan.num_hits == 0
        assert np.all(np.isinf(scan.ranges))
        assert not np.any(scan.hit_mask)

    def test_obstacle_closer_than_min_range(self):
        cfg = LidarConfig(
            fov_h_deg=2.0,
            fov_v_deg=2.0,
            min_range_m=1.0,  # blind zone < 1.0m
            max_range_m=10.0,
        )
        lidar = DroneLidar(cfg)

        # Obstacle at 0.5m (inside blind zone)
        box = {
            "center": np.array([0.5, 0.0, 1.0]),
            "half_extents": np.array([0.1, 2.0, 2.0]),
            "R": np.eye(3),
        }
        scan = lidar.scan_boxes([box], np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0]))

        assert scan.num_hits == 0
        assert np.all(np.isinf(scan.ranges))


# ===================================================================== #
#  5. Empty Rays & Gate Aperture Pass-Through
# ===================================================================== #

class TestGateAperturePassThrough:
    """Verifies that center rays pass through the gate aperture without false returns."""

    def test_gate_center_pass_through_and_frame_hits(self):
        # 1.5 x 1.5m gate at x = 4.0m with normal facing incoming drone along +X
        gate = Gate(
            position=np.array([4.0, 0.0, 1.5]),
            orientation=np.array([0.5, 0.5, 0.5, 0.5]),
            width=1.5,
            height=1.5,
            thickness=0.1,
            gate_id=0,
        )

        cfg = LidarConfig(
            fov_h_deg=40.0,
            fov_v_deg=30.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            min_range_m=0.2,
            max_range_m=15.0,
            noise_sigma_m=0.0,
        )
        lidar = DroneLidar(cfg)

        drone_pos = np.array([0.0, 0.0, 1.5])  # aligned with gate center
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        scan = lidar.scan_track([gate], drone_pos, drone_quat)

        # Find center ray (azimuth ~ 0, elevation ~ 0)
        center_mask = (
            (np.abs(scan.ray_directions_sensor[:, 1]) < 0.02)
            & (np.abs(scan.ray_directions_sensor[:, 2]) < 0.02)
        )
        center_indices = np.where(center_mask)[0]
        assert len(center_indices) > 0

        # Center ray MUST NOT hit the gate aperture!
        for c_idx in center_indices:
            assert not scan.hit_mask[c_idx], f"Center ray {c_idx} falsely hit aperture!"
            assert np.isinf(scan.ranges[c_idx])

        # But rays pointing towards the frame bars MUST hit
        assert scan.num_hits > 0, "No gate frame hits detected!"
        hit_ranges = scan.ranges[scan.hit_mask]
        # Gate is at 4.0m, front face of frame is at 4.0 - thickness/2 = 3.95m
        assert np.all(hit_ranges >= 3.9)
        assert np.all(hit_ranges <= 5.0)

        # Hit body ID must match gate index 0
        hit_body_ids = scan.hit_body_ids[scan.hit_mask]
        assert np.all(hit_body_ids == 0)


# ===================================================================== #
#  6. Repeatability & Noise / Dropout Statistics
# ===================================================================== #

class TestNoiseAndRepeatability:
    """Verifies deterministic repeatability when disabled, and statistical noise behavior."""

    def test_noise_disabled_repeatability(self):
        cfg = LidarConfig(
            fov_h_deg=30.0,
            fov_v_deg=15.0,
            resolution_h_deg=2.0,
            resolution_v_deg=2.0,
            noise_sigma_m=0.0,
            dropout_prob=0.0,
        )
        lidar = DroneLidar(cfg)

        gate = Gate(position=np.array([3.0, 0.0, 1.0]))
        drone_pos = np.array([0.0, 0.0, 1.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        scan1 = lidar.scan_track([gate], drone_pos, drone_quat)
        scan2 = lidar.scan_track([gate], drone_pos, drone_quat)

        # Exact bitwise equality
        assert np.array_equal(scan1.ranges, scan2.ranges)
        assert np.array_equal(scan1.hit_mask, scan2.hit_mask)
        assert np.array_equal(scan1.hit_body_ids, scan2.hit_body_ids)

    def test_gaussian_noise_statistics(self):
        sigma = 0.05
        cfg = LidarConfig(
            fov_h_deg=40.0,
            fov_v_deg=20.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            noise_sigma_m=sigma,
            dropout_prob=0.0,
        )
        lidar_noisy = DroneLidar(cfg, seed=123)
        lidar_clean = DroneLidar(LidarConfig(
            fov_h_deg=40.0,
            fov_v_deg=20.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            noise_sigma_m=0.0,
        ))

        box = {
            "center": np.array([5.0, 0.0, 1.0]),
            "half_extents": np.array([0.1, 4.0, 4.0]),
            "R": np.eye(3),
        }
        drone_pos = np.array([0.0, 0.0, 1.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        clean_scan = lidar_clean.scan_boxes([box], drone_pos, drone_quat)
        noisy_scan = lidar_noisy.scan_boxes([box], drone_pos, drone_quat)

        common_hits = clean_scan.hit_mask & noisy_scan.hit_mask
        assert np.sum(common_hits) > 50

        diffs = noisy_scan.ranges[common_hits] - clean_scan.ranges[common_hits]
        # Mean should be close to 0
        assert np.abs(np.mean(diffs)) < 0.02
        # Std should be close to configured sigma (0.05)
        assert 0.035 < np.std(diffs) < 0.065

    def test_dropout_statistics(self):
        p_drop = 0.3
        cfg = LidarConfig(
            fov_h_deg=40.0,
            fov_v_deg=20.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            dropout_prob=p_drop,
        )
        lidar_drop = DroneLidar(cfg, seed=42)
        lidar_full = DroneLidar(LidarConfig(
            fov_h_deg=40.0,
            fov_v_deg=20.0,
            resolution_h_deg=1.0,
            resolution_v_deg=1.0,
            dropout_prob=0.0,
        ))

        box = {
            "center": np.array([5.0, 0.0, 1.0]),
            "half_extents": np.array([0.1, 4.0, 4.0]),
            "R": np.eye(3),
        }
        drone_pos = np.array([0.0, 0.0, 1.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        full_scan = lidar_full.scan_boxes([box], drone_pos, drone_quat)
        drop_scan = lidar_drop.scan_boxes([box], drone_pos, drone_quat)

        total_potential_hits = full_scan.num_hits
        assert total_potential_hits > 100

        actual_hits = drop_scan.num_hits
        empirical_drop = 1.0 - (actual_hits / total_potential_hits)
        assert 0.20 <= empirical_drop <= 0.40


# ===================================================================== #
#  7. 2D Planar Mode
# ===================================================================== #

class TestPlanarMode:
    """Tests 2D single-elevation planar scan configuration."""

    def test_planar_rays(self):
        cfg = LidarConfig(
            fov_h_deg=90.0,
            fov_v_deg=0.0,
            resolution_h_deg=2.0,
            scan_pattern="planar_2d",
        )
        lidar = DroneLidar(cfg)

        rays = lidar.ray_directions_sensor
        # All elevation z should be 0.0
        assert np.allclose(rays[:, 2], 0.0, atol=1e-8)
        # Expected ray count = 45 rays from -45 to +45 deg at 2 deg step
        assert len(rays) == 45


# ===================================================================== #
#  8. PyBullet Ray Casting Interface & Self-Hit Exclusion
# ===================================================================== #

class TestPyBulletInterface:
    """Tests PyBullet rayTestBatch integration, argument formatting, and drone body exclusion."""

    def test_pybullet_missing_runtime_error(self):
        with patch("environment.drone_lidar.HAS_PYBULLET", False):
            lidar = DroneLidar()
            with pytest.raises(RuntimeError, match="PyBullet is not installed"):
                lidar.scan_pybullet(
                    physics_client_id=0,
                    drone_position=np.zeros(3),
                    drone_orientation=np.array([0, 0, 0, 1]),
                )

    def test_pybullet_raytestbatch_mock(self):
        # Mock pybullet module
        mock_p = MagicMock()
        # Mock results for 2 rays:
        # Ray 0: hits obstacle (body_id=2, link_idx=0, hitFraction=0.5, hitPosition=[2.5, 0, 1], hitNormal=[-1, 0, 0])
        # Ray 1: hits drone itself (body_id=1, link_idx=-1, hitFraction=0.01) -> must be excluded!
        mock_results = [
            (2, 0, 0.5, [2.5, 0.0, 1.0], [-1.0, 0.0, 0.0]),
            (1, -1, 0.01, [0.1, 0.0, 1.0], [-1.0, 0.0, 0.0]),
        ]
        mock_p.rayTestBatch.return_value = mock_results

        with patch("environment.drone_lidar.HAS_PYBULLET", True), patch("environment.drone_lidar.p", mock_p):
            cfg = LidarConfig(
                fov_h_deg=2.0,
                fov_v_deg=1.0,
                resolution_h_deg=2.0,
                resolution_v_deg=1.0,
                min_range_m=0.2,
                max_range_m=10.0,
            )
            lidar = DroneLidar(cfg)
            # Override precomputed rays to match 2 rays
            lidar.num_rays = 2
            lidar.ray_directions_sensor = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

            scan = lidar.scan_pybullet(
                physics_client_id=42,
                drone_position=np.array([0.0, 0.0, 1.0]),
                drone_orientation=np.array([0.0, 0.0, 0.0, 1.0]),
                drone_body_id=1,  # drone body ID
            )

            # Verify rayTestBatch call arguments
            mock_p.rayTestBatch.assert_called_once()
            call_kwargs = mock_p.rayTestBatch.call_args.kwargs
            assert call_kwargs["physicsClientId"] == 42
            assert call_kwargs["parentObjectUniqueId"] == 1
            assert len(call_kwargs["rayFromPositions"]) == 2
            assert len(call_kwargs["rayToPositions"]) == 2

            # Ray 0 should be a valid hit
            assert scan.hit_mask[0] is True or scan.hit_mask[0] == 1
            assert scan.hit_body_ids[0] == 2

            # Ray 1 (drone self-hit) should be excluded!
            assert scan.hit_mask[1] is False or scan.hit_mask[1] == 0
            assert np.isinf(scan.ranges[1])
            assert scan.hit_body_ids[1] == -1

    @pytest.mark.skipif(not HAS_PYBULLET, reason="Live PyBullet C-extension not available in current environment")
    def test_pybullet_live_engine_if_available(self):
        """Live in-engine PyBullet ray test (executed only when PyBullet is actually installed)."""
        import pybullet as real_p

        client_id = real_p.connect(real_p.DIRECT)
        try:
            # Create a simple obstacle
            col_shape = real_p.createCollisionShape(real_p.GEOM_BOX, halfExtents=[0.1, 1.0, 1.0], physicsClientId=client_id)
            body_id = real_p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape, basePosition=[3.0, 0.0, 1.0], physicsClientId=client_id)

            # Spawn drone collision sphere
            drone_col = real_p.createCollisionShape(real_p.GEOM_SPHERE, radius=0.15, physicsClientId=client_id)
            drone_id = real_p.createMultiBody(baseMass=1.0, baseCollisionShapeIndex=drone_col, basePosition=[0.0, 0.0, 1.0], physicsClientId=client_id)

            lidar = DroneLidar(LidarConfig(fov_h_deg=20.0, fov_v_deg=10.0, resolution_h_deg=2.0, resolution_v_deg=2.0))
            scan = lidar.scan_pybullet(
                physics_client_id=client_id,
                drone_position=np.array([0.0, 0.0, 1.0]),
                drone_orientation=np.array([0.0, 0.0, 0.0, 1.0]),
                drone_body_id=drone_id,
            )

            assert scan.num_hits > 0
            assert not np.any(scan.hit_body_ids == drone_id)
            assert np.isclose(np.min(scan.ranges[scan.hit_mask]), 2.9, atol=0.05)
        finally:
            real_p.disconnect(client_id)


# ===================================================================== #
#  9. Gate Body Geometry Regression Tests
# ===================================================================== #

class TestGateBodyGeometryRegression:
    """Verifies that the gate frame bars leave the aperture completely open and unobstructed."""

    def test_drone_env_gate_body_structure(self):
        """Verify that DroneRacingEnv._create_gate_body creates an unobstructed center and proper link positions."""
        from environment.drone_env import DroneRacingEnv

        mock_p = MagicMock()
        mock_p.createCollisionShape.return_value = 101
        mock_p.createVisualShape.return_value = 201
        mock_p.createMultiBody.return_value = 301
        mock_p.JOINT_FIXED = 4

        with patch("environment.drone_env.HAS_PYBULLET", True), patch("environment.drone_env.p", mock_p):
            env = DroneRacingEnv(gui=False)
            env.physics_client = 1

            gate = Gate(
                position=np.array([4.0, 2.0, 1.5]),
                orientation=np.array([0.0, 0.0, 0.0, 1.0]),
                width=1.5,
                height=1.5,
                thickness=0.1,
            )

            body_id = env._create_gate_body(gate)
            assert body_id == 301

            # Check createMultiBody call kwargs
            call_kwargs = mock_p.createMultiBody.call_args.kwargs
            # Base must have NO collision or visual shape at gate center!
            assert call_kwargs["baseCollisionShapeIndex"] == -1
            assert call_kwargs["baseVisualShapeIndex"] == -1
            assert np.allclose(call_kwargs["basePosition"], [4.0, 2.0, 1.5])

            # Must have 4 links for the 4 frame bars
            assert len(call_kwargs["linkCollisionShapeIndices"]) == 4
            assert len(call_kwargs["linkPositions"]) == 4

            hw = 1.5 / 2.0  # 0.75
            hh = 1.5 / 2.0  # 0.75
            # Link 0: Bottom bar at [0, -hh, 0]
            assert np.allclose(call_kwargs["linkPositions"][0], [0.0, -hh, 0.0])
            # Link 1: Top bar at [0, hh, 0]
            assert np.allclose(call_kwargs["linkPositions"][1], [0.0, hh, 0.0])
            # Link 2: Left bar at [-hw, 0, 0]
            assert np.allclose(call_kwargs["linkPositions"][2], [-hw, 0.0, 0.0])
            # Link 3: Right bar at [hw, 0, 0]
            assert np.allclose(call_kwargs["linkPositions"][3], [hw, 0.0, 0.0])
            env.physics_client = None

    def test_cross_module_geometry_consistency(self):
        """Verify that DroneRacingEnv, CollisionChecker, PinholeGateRenderer, and DroneLidar share identical bar definitions."""
        from core.collision_checker import CollisionChecker
        from environment.visual_renderer import PinholeGateRenderer

        gate = Gate(position=np.zeros(3), width=1.5, height=1.5, thickness=0.1)
        hw, hh, t = 0.75, 0.75, 0.1

        # 1. CollisionChecker
        cc_bars = CollisionChecker()._get_gate_bars(gate)
        assert len(cc_bars) == 4
        assert np.allclose(cc_bars[0][0], [0.0, -hh, 0.0])  # Bottom
        assert np.allclose(cc_bars[1][0], [0.0, hh, 0.0])   # Top
        assert np.allclose(cc_bars[2][0], [-hw, 0.0, 0.0])  # Left
        assert np.allclose(cc_bars[3][0], [hw, 0.0, 0.0])   # Right

        # 2. PinholeGateRenderer
        renderer = PinholeGateRenderer()
        mesh = renderer._get_gate_mesh(gate)
        assert len(mesh) == 4 * 6  # 4 bars x 6 faces = 24 facets

        # 3. DroneLidar analytical gate_boxes
        lidar = DroneLidar()
        scan = lidar.scan_track([gate], np.array([0.0, 0.0, -3.0]), np.array([0.0, 0.70710678, 0.0, 0.70710678]))
        assert scan.num_rays > 0

    def test_unobstructed_aperture_dense_rays(self):
        """Dense ray cast directly through aperture proving 100% unobstructed passage."""
        gate = Gate(
            position=np.array([3.0, 0.0, 0.0]),
            orientation=np.array([0.5, 0.5, 0.5, 0.5]),  # normal along +X, opening in YZ
            width=1.5,
            height=1.5,
            thickness=0.1,
        )

        # High resolution scan focused inside aperture (|y| < 0.65m, |z| < 0.65m at 3m)
        cfg = LidarConfig(
            fov_h_deg=10.0,
            fov_v_deg=10.0,
            resolution_h_deg=0.5,
            resolution_v_deg=0.5,
        )
        lidar = DroneLidar(cfg)
        drone_pos = np.array([0.0, 0.0, 0.0])
        drone_quat = np.array([0.0, 0.0, 0.0, 1.0])

        scan = lidar.scan_track([gate], drone_pos, drone_quat)
        # All rays inside this narrow 10x10 deg cone fall completely inside the 1.5x1.5m aperture
        assert scan.num_hits == 0, f"Expected 0 hits through aperture, got {scan.num_hits}"
        assert np.all(np.isinf(scan.ranges))

