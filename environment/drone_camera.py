"""
Drone-mounted forward-looking camera.

The camera is rigidly attached to the drone: its position is a drone position
on the previous flight path and its optical axis is set by the drone's gaze
controller, which aims at the gate's EXPECTED location (the previous-race pose,
knowledge the drone already has). The actual gate has been perturbed, so it
appears off-center / rotated in the image -- exactly the signal the perception
network must read. The camera is never aimed at the true current gate.

Information boundary (ground-truth control):
    * Viewpoint selection uses ONLY the previous trajectory and the previous
      track (information the drone already has from the previous race).
    * The world track passed to `capture()` / `observe_track()` plays the role
      of the physical world being imaged. It is consumed solely by the
      renderer to produce pixels. No gate pose is attached to the returned
      observations.

Limitation (documented, not hidden): the existing renderer draws a single gate
per image, so each observation contains only the gate being observed, with the
data association (which gate is next) given by the race order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from environment.race_track import RaceTrack
from environment.trajectory import Trajectory
from environment.visual_renderer import PinholeGateRenderer


@dataclass
class Viewpoint:
    """Drone pose at which a gate observation is captured."""

    gate_index: int
    waypoint_index: int
    cam_pos: np.ndarray       # (3,) drone position (onboard state estimate)
    cam_forward: np.ndarray   # (3,) unit optical axis = drone heading


@dataclass
class DroneObservation:
    """A single onboard camera observation. Carries NO gate pose label."""

    gate_index: int
    image: Optional[np.ndarray]   # (H, W, 3) uint8, or None on sensor failure
    cam_pos: np.ndarray           # (3,) drone position at capture
    cam_forward: np.ndarray       # (3,) unit optical axis at capture
    waypoint_index: int = -1

    @property
    def cam_target(self) -> np.ndarray:
        return self.cam_pos + self.cam_forward

    @property
    def R_cam(self) -> np.ndarray:
        """World->camera rotation (same convention as the renderer)."""
        return PinholeGateRenderer.camera_rotation(self.cam_pos, self.cam_target)


class DroneCamera:
    """Forward camera mounted on the drone, reusing PinholeGateRenderer."""

    def __init__(
        self,
        renderer: Optional[PinholeGateRenderer] = None,
        standoff_m: float = 3.0,
    ):
        self.renderer = renderer or PinholeGateRenderer(image_size=128, fov_deg=90.0)
        self.standoff_m = float(standoff_m)

    # ------------------------------------------------------------------ #
    #  Viewpoint selection (previous-race information only)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _heading(traj: Trajectory, idx: int) -> np.ndarray:
        """Unit direction of travel at waypoint idx."""
        v = traj.velocities[idx]
        n = np.linalg.norm(v)
        if n < 1e-6:
            j0, j1 = max(idx - 1, 0), min(idx + 1, traj.n_waypoints - 1)
            v = traj.positions[j1] - traj.positions[j0]
            n = np.linalg.norm(v)
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0])
        return v / n

    def make_viewpoint(
        self,
        gate_index: int,
        waypoint_index: int,
        cam_pos: np.ndarray,
        prev_gate_position: np.ndarray,
    ) -> Viewpoint:
        """Viewpoint at cam_pos with gaze aimed at the previous-race gate position."""
        cam_pos = np.asarray(cam_pos, dtype=np.float64)
        d = np.asarray(prev_gate_position, dtype=np.float64) - cam_pos
        n = np.linalg.norm(d)
        fwd = d / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        return Viewpoint(
            gate_index=gate_index,
            waypoint_index=waypoint_index,
            cam_pos=cam_pos.copy(),
            cam_forward=fwd,
        )

    def select_viewpoints(
        self,
        prev_traj: Trajectory,
        prev_track: RaceTrack,
        standoff_m: Optional[float] = None,
    ) -> List[Viewpoint]:
        """Choose, per gate, the drone pose `standoff_m` (arc length) before the
        previous trajectory's nominal crossing of that gate, gaze aimed at the
        previous-race gate position.

        Gate 0 is the trajectory's start point, so there is no approach path to
        observe it from; it is imaged from a staging pose `standoff_m` back
        along its approach axis (-normal of the PREVIOUS gate).

        Uses only prev_traj and prev_track.
        """
        standoff = self.standoff_m if standoff_m is None else float(standoff_m)
        pos = prev_traj.positions
        n = prev_traj.n_waypoints
        seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])

        viewpoints: List[Viewpoint] = []
        prev_cross = -1
        for gi, gate in enumerate(prev_track.gates):
            lo = min(prev_cross + 1, n - 1)
            d = np.linalg.norm(pos[lo:] - gate.position, axis=1)
            cross = lo + int(np.argmin(d))

            if gi == 0 or cross <= 0:
                cam_pos = gate.position - standoff * gate.normal
                j = 0
            else:
                # Walk back along the trajectory by `standoff` metres of arc
                # length, but never before the previous gate's crossing.
                lower = min(max(prev_cross + 1, 0), cross - 1)
                j = int(np.searchsorted(arc, arc[cross] - standoff, side="right")) - 1
                j = int(np.clip(j, lower, cross - 1))
                cam_pos = pos[j]

            viewpoints.append(self.make_viewpoint(gi, j, cam_pos, gate.position))
            prev_cross = cross
        return viewpoints

    # ------------------------------------------------------------------ #
    #  Image capture & Bounded Gaze Search
    # ------------------------------------------------------------------ #

    @staticmethod
    def is_gate_visible(
        image: Optional[np.ndarray],
        min_gate_pixels: int = 25,
    ) -> Tuple[bool, Optional[Tuple[float, float]]]:
        """Fast check on whether a rendered image contains visible gate pixels.

        Returns:
            (visible, centroid_uv): True if gate-like pixels >= min_gate_pixels,
            along with the (u_mean, v_mean) visual centroid in image coordinates.
        """
        if image is None:
            return False, None
        img = np.asarray(image)
        if img.shape != (128, 128, 3) or img.dtype != np.uint8:
            return False, None
        r, g, b = (
            img[..., 0].astype(np.int16),
            img[..., 1].astype(np.int16),
            img[..., 2].astype(np.int16),
        )
        gate_like = (r > 120) & ((r - g) > 60) & ((r - b) > 90)
        num_px = int(gate_like.sum())
        if num_px < int(min_gate_pixels):
            return False, None
        coords = np.argwhere(gate_like)  # row (v), col (u)
        v_mean = float(coords[:, 0].mean())
        u_mean = float(coords[:, 1].mean())
        return True, (u_mean, v_mean)

    def capture(self, world_track: RaceTrack, viewpoint: Viewpoint) -> DroneObservation:
        """Render the gate `viewpoint.gate_index` of the physical world from the
        drone's viewpoint. The ground-truth relative pose returned by the
        renderer is discarded on purpose."""
        gate = world_track.gates[viewpoint.gate_index]
        image, _ = self.renderer.render_view(
            gate,
            viewpoint.cam_pos,
            target_pos=viewpoint.cam_pos + viewpoint.cam_forward,
        )
        return DroneObservation(
            gate_index=viewpoint.gate_index,
            image=image,
            cam_pos=viewpoint.cam_pos.copy(),
            cam_forward=viewpoint.cam_forward.copy(),
            waypoint_index=viewpoint.waypoint_index,
        )

    def capture_with_search(
        self,
        world_track: RaceTrack,
        viewpoint: Viewpoint,
        prev_traj: Optional[Trajectory] = None,
        prev_track: Optional[RaceTrack] = None,
        max_gaze_angle_deg: float = 45.0,
    ) -> Tuple[DroneObservation, int]:
        """Capture a gate observation, performing a bounded active gaze-search if the
        gate is not visible in the nominal view.

        Fast path:
            If the nominal viewpoint (aimed at the prior-race gate position)
            already contains the gate, terminates immediately (1 capture, 0 overhead).

        Bounded gaze search:
            If the gate is displaced outside nominal FOV, sweeps candidate gaze
            angles [18°, 32°, 45°] around the nominal optical axis in cardinal
            and diagonal directions.
            Upon detection, refines the camera optical axis towards the visual
            centroid in image coordinates, centering the gate in FOV for optimal
            network inference accuracy.

        Information boundary:
            Uses ONLY camera images, onboard camera position, and prior-race layout.
            NEVER accesses the perturbed world_track's true gate poses.
        """
        # 1. Fast path: nominal capture
        obs0 = self.capture(world_track, viewpoint)
        vis0, _ = self.is_gate_visible(obs0.image)
        if vis0:
            return obs0, 1

        # 2. Bounded gaze search around nominal optical axis
        f0 = viewpoint.cam_forward / np.linalg.norm(viewpoint.cam_forward)
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(f0, up))) > 0.95:
            up = np.array([0.0, 1.0, 0.0])
        r0 = np.cross(f0, up)
        r0 /= np.linalg.norm(r0)
        u0 = np.cross(r0, f0)
        u0 /= np.linalg.norm(u0)

        thetas = [th for th in [18.0, 32.0, 45.0] if th <= float(max_gaze_angle_deg)]
        phis = [0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0]

        fx = fy = (self.renderer.image_size / 2.0) / np.tan(np.radians(self.renderer.fov_deg / 2.0))
        cx = cy = self.renderer.image_size / 2.0

        caps = 1
        for th in thetas:
            tan_th = np.tan(np.radians(th))
            for phi_deg in phis:
                phi = np.radians(phi_deg)
                f_cand = f0 + tan_th * (np.cos(phi) * r0 + np.sin(phi) * u0)
                f_cand /= np.linalg.norm(f_cand)
                cand_vp = Viewpoint(viewpoint.gate_index, viewpoint.waypoint_index, viewpoint.cam_pos, f_cand)
                cand_obs = self.capture(world_track, cand_vp)
                caps += 1
                vis, uv = self.is_gate_visible(cand_obs.image)
                if vis:
                    # Centered gaze refinement towards visual centroid
                    u_c, v_c = uv
                    v_cam = np.array([(u_c - cx) / fx, (cy - v_c) / fy, 1.0])
                    v_cam /= np.linalg.norm(v_cam)
                    f_ref = cand_obs.R_cam.T @ v_cam
                    f_ref /= np.linalg.norm(f_ref)

                    ref_vp = Viewpoint(viewpoint.gate_index, viewpoint.waypoint_index, viewpoint.cam_pos, f_ref)
                    ref_obs = self.capture(world_track, ref_vp)
                    caps += 1
                    vis_ref, _ = self.is_gate_visible(ref_obs.image)
                    if vis_ref:
                        return ref_obs, caps
                    return cand_obs, caps

        # 3. If approach path exists and gate is still not found, check slightly further back
        if viewpoint.waypoint_index > 0 and prev_traj is not None and prev_track is not None:
            pos = prev_traj.positions
            j = max(0, viewpoint.waypoint_index - 5)
            cam_pos_back = pos[j]
            prev_gate_pos = prev_track.gates[viewpoint.gate_index].position
            d_back = prev_gate_pos - cam_pos_back
            f_back = d_back / np.linalg.norm(d_back)
            vp_back = Viewpoint(viewpoint.gate_index, j, cam_pos_back, f_back)
            obs_back = self.capture(world_track, vp_back)
            caps += 1
            vis_b, uv_b = self.is_gate_visible(obs_back.image)
            if vis_b:
                u_c, v_c = uv_b
                v_cam = np.array([(u_c - cx) / fx, (cy - v_c) / fy, 1.0])
                v_cam /= np.linalg.norm(v_cam)
                f_ref = obs_back.R_cam.T @ v_cam
                f_ref /= np.linalg.norm(f_ref)
                ref_vp = Viewpoint(viewpoint.gate_index, j, cam_pos_back, f_ref)
                ref_obs = self.capture(world_track, ref_vp)
                caps += 1
                vis_ref, _ = self.is_gate_visible(ref_obs.image)
                if vis_ref:
                    return ref_obs, caps
                return obs_back, caps

        return obs0, caps

    def observe_track(
        self,
        world_track: RaceTrack,
        prev_traj: Trajectory,
        prev_track: RaceTrack,
        standoff_m: Optional[float] = None,
        enable_search: bool = False,
    ) -> List[DroneObservation]:
        """Capture one observation per gate while flying the previous trajectory."""
        vps = self.select_viewpoints(prev_traj, prev_track, standoff_m)
        if not enable_search:
            return [self.capture(world_track, vp) for vp in vps]
        obs_list = []
        for gi, vp in enumerate(vps):
            obs, _ = self.capture_with_search(
                world_track, vp, prev_traj=prev_traj, prev_track=prev_track
            )
            obs_list.append(obs)
        return obs_list

    def observe_track_with_search(
        self,
        world_track: RaceTrack,
        prev_traj: Trajectory,
        prev_track: RaceTrack,
        standoff_m: Optional[float] = None,
        max_gaze_angle_deg: float = 45.0,
    ) -> Tuple[List[DroneObservation], int]:
        """Capture observations with bounded search, returning observations and total capture count."""
        vps = self.select_viewpoints(prev_traj, prev_track, standoff_m)
        obs_list = []
        total_captures = 0
        for gi, vp in enumerate(vps):
            obs, caps = self.capture_with_search(
                world_track,
                vp,
                prev_traj=prev_traj,
                prev_track=prev_track,
                max_gaze_angle_deg=max_gaze_angle_deg,
            )
            obs_list.append(obs)
            total_captures += caps
        return obs_list, total_captures
