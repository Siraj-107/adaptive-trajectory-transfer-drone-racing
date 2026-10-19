"""
Regression tests for bounded gaze search and gate visibility under perturbations.

Covers:
1. Fast-path termination on nominal capture (1 capture, 0 search overhead) for visible gates.
2. Acquisition of displaced gates outside nominal FOV via bounded angular scan.
3. Centered gaze refinement: image-space visual centroid accurately centers the gate.
4. Camera-pose-to-world roundtrip consistency when optical axis is searched/refined.
5. Bounded termination on failed detections (empty/missing/occluded gate) without infinite loops.
6. Backwards compatibility for existing observe_track calls.
7. Observe track with search captures all gates and counts captures.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.visual_perception import VisualGatePerceiver
from environment.drone_camera import DroneCamera, Viewpoint, DroneObservation
from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator


@pytest.fixture
def base_track_and_traj():
    prev = RaceTrack.generate_random_track(
        num_gates=5, arena_size=(20.0, 20.0, 10.0), min_gate_distance=2.5, seed=500000
    )
    traj = MinSnapTrajectoryGenerator(num_waypoints=100).generate_trajectory(prev, num_waypoints=100)
    return prev, traj


class TestGateVisibilitySearch:

    def test_visible_gate_fast_path_single_capture(self, base_track_and_traj):
        """When the gate is in nominal FOV, terminates in exactly 1 capture with 0 search overhead."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        vp = cam.select_viewpoints(traj, prev)[1]

        # In unperturbed track, the gate is directly in front
        obs, num_caps = cam.capture_with_search(prev, vp, prev_traj=traj, prev_track=prev)

        assert num_caps == 1, f"Expected fast-path 1 capture, got {num_caps}"
        assert obs.image is not None
        vis, uv = DroneCamera.is_gate_visible(obs.image)
        assert vis is True, "Gate should be visible in nominal view"
        assert np.allclose(obs.cam_forward, vp.cam_forward), "Optical axis should be unchanged on fast path"

    def test_displaced_gate_outside_fov_acquired_via_search(self, base_track_and_traj):
        """When a gate is shifted outside the nominal FOV cone, gaze search acquires it."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        vp = cam.select_viewpoints(traj, prev)[2]
        g0 = prev.gates[2]

        R_cam = cam.renderer.camera_rotation(vp.cam_pos, vp.cam_pos + vp.cam_forward)
        shift = R_cam.T @ np.array([4.0, 0.0, 0.0])
        displaced_gate = Gate(
            position=g0.position + shift,
            orientation=g0.orientation,
            width=g0.width,
            height=g0.height,
            thickness=g0.thickness,
            gate_id=g0.gate_id,
        )
        world_track = RaceTrack(gates=[displaced_gate] * 5, arena_size=prev.arena_size)

        # Confirm nominal capture misses
        nom_obs = cam.capture(world_track, vp)
        nom_vis, _ = DroneCamera.is_gate_visible(nom_obs.image)
        assert nom_vis is False, "Nominal view must miss the displaced gate"

        # Run capture with search
        search_obs, num_caps = cam.capture_with_search(
            world_track, vp, prev_traj=traj, prev_track=prev, max_gaze_angle_deg=45.0
        )

        assert num_caps > 1, "Search should execute additional captures"
        assert num_caps <= 26, "Search must be bounded"
        vis, uv = DroneCamera.is_gate_visible(search_obs.image)
        assert vis is True, "Gate must be successfully acquired by gaze search"
        assert not np.allclose(search_obs.cam_forward, vp.cam_forward)

    def test_centered_refinement_centers_visual_centroid(self, base_track_and_traj):
        """When search acquires a gate off-axis, centered refinement pulls it near the image center."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        vp = cam.select_viewpoints(traj, prev)[2]
        g0 = prev.gates[2]

        R_cam = cam.renderer.camera_rotation(vp.cam_pos, vp.cam_pos + vp.cam_forward)
        shift = R_cam.T @ np.array([3.8, 1.2, 0.0])
        displaced_gate = Gate(
            position=g0.position + shift,
            orientation=g0.orientation,
            width=g0.width,
            height=g0.height,
            thickness=g0.thickness,
            gate_id=g0.gate_id,
        )
        world_track = RaceTrack(gates=[displaced_gate] * 5, arena_size=prev.arena_size)

        nom_obs = cam.capture(world_track, vp)
        nom_vis, _ = DroneCamera.is_gate_visible(nom_obs.image)
        assert nom_vis is False, "Gate must miss nominal FOV"

        search_obs, caps = cam.capture_with_search(world_track, vp, prev_traj=traj, prev_track=prev)
        assert caps > 1
        vis, uv = DroneCamera.is_gate_visible(search_obs.image)
        assert vis is True
        u_c, v_c = uv
        # In a 128x128 image with center at (64, 64), centered refinement should keep it within central region
        dist_from_center = np.sqrt((u_c - 64.0) ** 2 + (v_c - 64.0) ** 2)
        assert dist_from_center < 35.0, f"Gate centroid should be near center, got distance {dist_from_center:.1f}px"

    def test_camera_pose_to_world_accurate_with_search(self, base_track_and_traj):
        """When an observation is captured from a searched gaze angle, camera_pose_to_world roundtrips accurately."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        vp = cam.select_viewpoints(traj, prev)[3]
        g0 = prev.gates[3]

        R_cam = cam.renderer.camera_rotation(vp.cam_pos, vp.cam_pos + vp.cam_forward)
        shift = R_cam.T @ np.array([3.5, 0.0, 0.0])
        displaced_gate = Gate(
            position=g0.position + shift,
            orientation=g0.orientation,
            width=g0.width,
            height=g0.height,
            thickness=g0.thickness,
            gate_id=g0.gate_id,
        )
        world_track = RaceTrack(gates=[displaced_gate] * 5, arena_size=prev.arena_size)

        obs, _ = cam.capture_with_search(world_track, vp, prev_traj=traj, prev_track=prev)
        assert DroneCamera.is_gate_visible(obs.image)[0] is True

        # Use renderer ground-truth camera relative pose to verify frame math
        _, rel_cam = cam.renderer.render_view(displaced_gate, obs.cam_pos, obs.cam_target)
        world_pose = VisualGatePerceiver.camera_pose_to_world(rel_cam.astype(np.float64), obs)
        pos_err = np.linalg.norm(world_pose[:3] - displaced_gate.position)
        assert pos_err < 1e-4, f"World coordinate transform error {pos_err} should be negligible"

    def test_failed_detection_scan_termination(self, base_track_and_traj):
        """When gate is completely absent/out of bounds, search terminates strictly within budget."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        vp = cam.select_viewpoints(traj, prev)[0]

        # Gate is placed 100 meters away (not visible), valid quaternion [0, 0, 0, 1]
        far_gate = Gate.from_euler(
            position=np.array([100.0, 100.0, 100.0]),
            euler_rpy=np.array([0.0, 0.0, 0.0]),
            width=1.0,
            height=1.0,
            thickness=0.1,
            gate_id=0,
        )
        empty_track = RaceTrack(gates=[far_gate] * 5, arena_size=prev.arena_size)

        obs, caps = cam.capture_with_search(
            empty_track, vp, prev_traj=traj, prev_track=prev, max_gaze_angle_deg=45.0
        )

        assert caps <= 26, f"Expected bounded termination <= 26, got {caps}"
        vis, _ = DroneCamera.is_gate_visible(obs.image)
        assert vis is False, "Gate should not be visible"
        # Should gracefully return an observation preserving the viewpoint
        assert obs.gate_index == vp.gate_index
        assert np.allclose(obs.cam_pos, vp.cam_pos)

    def test_observe_track_backwards_compatibility(self, base_track_and_traj):
        """observe_track(enable_search=False) preserves existing nominal behavior."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        obs_default = cam.observe_track(prev, traj, prev)
        obs_explicit = cam.observe_track(prev, traj, prev, enable_search=False)
        assert len(obs_default) == 5
        assert len(obs_explicit) == 5
        for a, b in zip(obs_default, obs_explicit):
            assert np.allclose(a.cam_forward, b.cam_forward)
            assert np.array_equal(a.image, b.image)

    def test_observe_track_with_search_returns_all_gates(self, base_track_and_traj):
        """observe_track_with_search captures all gates and returns total capture count."""
        prev, traj = base_track_and_traj
        cam = DroneCamera()
        obs_list, total_caps = cam.observe_track_with_search(prev, traj, prev)
        assert len(obs_list) == 5
        assert total_caps == 5  # For unperturbed track, all gates are visible in 1 capture
