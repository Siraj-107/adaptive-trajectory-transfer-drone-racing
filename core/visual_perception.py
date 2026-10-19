"""
Visual gate perception: camera images -> GatePoseNet -> world-frame gate poses.

GatePoseNet regresses the gate pose in the CAMERA frame
    [x, y, z, roll, pitch, yaw] = [R_cam (p_gate - p_cam), euler_xyz(R_cam R_gate)]
(see PinholeGateRenderer.render_view). Converting to the world frame requires
the camera pose, which comes from the drone's onboard state (position and
heading at capture time) -- not from the gate.

Failure handling (no silent ground-truth substitution): if an image is
missing/malformed/blank or the network output is invalid, that gate falls back
to its PREVIOUS-race pose (prior knowledge the drone legitimately has) and the
event is recorded in `PerceptionResult`. The current ground-truth gate pose is
never read by this module.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from environment.drone_camera import DroneObservation
from environment.gate import Gate
from environment.race_track import RaceTrack


# ---------------------------------------------------------------------- #
#  Symmetry helpers
#
#  A square gate frame (width == height) has the same aperture for a rotation
#  of k*90 deg about its own normal (local Z), so its image determines the
#  rotation only approximately modulo this 4-fold spin. The modelled bars are
#  not perfectly spin-symmetric (the horizontal bars overhang by one frame
#  thickness), so the branch is weakly observable (~2 px at 3 m); the spin
#  branch is therefore resolved with the previous-race pose, and rotation
#  errors are reported both raw and modulo the spin.
# ---------------------------------------------------------------------- #

_C4_SPINS = [Rotation.from_euler("z", k * np.pi / 2).as_matrix() for k in range(4)]
_D4_SYMMETRIES = _C4_SPINS + [
    Rotation.from_euler("z", k * np.pi / 2).as_matrix() @ Rotation.from_euler("x", np.pi).as_matrix()
    for k in range(4)
]
_SPINS = _D4_SYMMETRIES


def rotation_geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle (deg) between two rotation matrices."""
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def spin_canonical(R: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Among the 8 symmetries in D4, return the rotation closest (geodesic) to R_ref.

    A square planar gate aperture possesses D4 dihedral symmetry (order 8):
      4 in-plane rotations Rz(k*90 deg) for k in {0,1,2,3}, and
      4 out-of-plane flips Rz(k*90 deg) @ Rx(180 deg) which reverse the normal vector (Z -> -Z).

    Resolving against R_ref (prior race gate orientation) simultaneously resolves
    both the 4-fold spin ambiguity and the 180 deg Necker normal ambiguity inherent
    in monocular perspective projection.
    """
    best = min(_D4_SYMMETRIES, key=lambda S: rotation_geodesic_deg(R @ S, R_ref))
    return R @ best


def symmetric_rotation_error_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    """Rotation error modulo the gate's D4 symmetry (deg)."""
    return min(rotation_geodesic_deg(R_est @ S, R_true) for S in _D4_SYMMETRIES)


def normal_error_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    """Angle (deg) between estimated and true gate normals (local Z axes)."""
    a, b = R_est[:, 2], R_true[:, 2]
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


@dataclass
class PerceptionResult:
    estimated_track: RaceTrack
    estimated_poses: np.ndarray      # (G, 6) world [x,y,z,roll,pitch,yaw]
    camera_frame_poses: np.ndarray   # (G, 6) raw network output (nan if none)
    accepted: np.ndarray             # (G,) bool: visual estimate used
    fallback: np.ndarray             # (G,) bool: previous-race pose used
    reasons: List[str] = field(default_factory=list)  # per gate, "" if accepted
    latency_ms: float = 0.0

    @property
    def fallback_rate(self) -> float:
        return float(np.mean(self.fallback)) if len(self.fallback) else 0.0


class VisualGatePerceiver:
    """Runs GatePoseNet on drone observations and builds an estimated track."""

    def __init__(
        self,
        gate_pose_net: torch.nn.Module,
        device: Optional[torch.device] = None,
        image_size: int = 128,
        min_gate_pixels: int = 25,
        min_range_m: float = 0.5,
        max_range_m: float = 12.0,
        max_displacement_m: float = 6.0,
        max_rotation_deg: float = 90.0,
        enable_plausibility_filter: bool = True,
    ):
        if gate_pose_net is None:
            raise ValueError("GatePoseNet is required for visual perception.")
        self.net = gate_pose_net
        self.device = device or next(gate_pose_net.parameters()).device
        self.image_size = int(image_size)
        self.min_gate_pixels = int(min_gate_pixels)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.max_displacement_m = float(max_displacement_m)
        self.max_rotation_deg = float(max_rotation_deg)
        self.enable_plausibility_filter = bool(enable_plausibility_filter)

    # ------------------------------------------------------------------ #
    #  Validation (image-only / output-only; never uses ground truth)
    # ------------------------------------------------------------------ #

    def _check_image(self, image) -> str:
        """Return '' if usable, otherwise the failure reason."""
        if image is None:
            return "no_image"
        img = np.asarray(image)
        if img.shape != (self.image_size, self.image_size, 3):
            return "bad_shape"
        if img.dtype != np.uint8:
            return "bad_dtype"
        r, g, b = (img[..., 0].astype(np.int16), img[..., 1].astype(np.int16),
                   img[..., 2].astype(np.int16))
        gate_like = (r > 120) & ((r - g) > 60) & ((r - b) > 90)
        if int(gate_like.sum()) < self.min_gate_pixels:
            return "gate_not_visible"
        return ""

    def _check_prediction(self, pose: np.ndarray) -> str:
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            return "non_finite_prediction"
        t = pose[:3]
        rng = float(np.linalg.norm(t))
        if t[2] <= 0.1:
            return "gate_behind_camera"
        if rng < self.min_range_m or rng > self.max_range_m:
            return "range_out_of_bounds"
        return ""

    def _check_plausibility(
        self,
        world_pose: np.ndarray,
        prior_gate: Gate,
        arena_size: Optional[Sequence[float]] = None,
    ) -> str:
        """Return '' if physically plausible, otherwise the rejection reason.

        Uses only the prior-race gate pose and arena bounds (legitimately known prior information).
        Rejects extreme visual perception outliers caused by severe viewpoint foreshortening
        or false detections.
        """
        if not self.enable_plausibility_filter:
            return ""

        pos = world_pose[:3]
        prior_pos = prior_gate.position
        shift = float(np.linalg.norm(pos - prior_pos))
        if shift > self.max_displacement_m:
            return f"plausibility_displacement: {shift:.2f}m > {self.max_displacement_m}m"

        R_est = Rotation.from_euler("xyz", world_pose[3:6]).as_matrix()
        rot_err = rotation_geodesic_deg(R_est, prior_gate.rotation_matrix)
        if rot_err > self.max_rotation_deg:
            return f"plausibility_orientation: {rot_err:.1f}deg > {self.max_rotation_deg}deg"

        if arena_size is not None and len(arena_size) >= 3:
            ax, ay, az = float(arena_size[0]), float(arena_size[1]), float(arena_size[2])
            margin = 2.5
            if (
                abs(pos[0]) > ax / 2.0 + margin
                or abs(pos[1]) > ay / 2.0 + margin
                or pos[2] < 0.1
                or pos[2] > az + margin
            ):
                return "plausibility_outside_arena"

        return ""

    # ------------------------------------------------------------------ #
    #  Frame conversion
    # ------------------------------------------------------------------ #

    @staticmethod
    def camera_pose_to_world(
        pose_cam: np.ndarray,
        obs: DroneObservation,
        prior_R: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Camera-frame [t, euler_xyz] -> world-frame [pos, euler_xyz].

        If prior_R (previous-race gate rotation, world frame) is given, the
        4-fold spin ambiguity of the square gate is resolved by choosing the
        branch closest to the prior.
        """
        R_cam = obs.R_cam                                    # world -> camera
        pos_w = obs.cam_pos + R_cam.T @ pose_cam[:3]
        R_rel = Rotation.from_euler("xyz", pose_cam[3:6]).as_matrix()
        R_gate_w = R_cam.T @ R_rel                           # R_rel = R_cam R_gate
        if prior_R is not None:
            R_gate_w = spin_canonical(R_gate_w, prior_R)
        euler_w = Rotation.from_matrix(R_gate_w).as_euler("xyz")
        return np.concatenate([pos_w, euler_w])

    # ------------------------------------------------------------------ #
    #  Inference
    # ------------------------------------------------------------------ #

    def predict_camera_frame(self, images: np.ndarray) -> np.ndarray:
        """(N,H,W,3) uint8 -> (N,6) camera-frame predictions."""
        x = torch.from_numpy(np.ascontiguousarray(images)).float().permute(0, 3, 1, 2) / 255.0
        self.net.eval()
        with torch.no_grad():
            out = self.net(x.to(self.device))
        return out["pose"].detach().cpu().numpy()

    def perceive(
        self,
        observations: Sequence[Optional[DroneObservation]],
        prior_track: RaceTrack,
    ) -> PerceptionResult:
        """Estimate the current track from drone observations.

        Args:
            observations: one entry per gate (index == gate index); None allowed.
            prior_track: PREVIOUS race layout (fallback pose + gate dimensions).
        """
        t0 = time.perf_counter()
        G = prior_track.num_gates
        by_gate = {o.gate_index: o for o in observations if o is not None}

        est_poses = prior_track.to_pose_array().copy()
        cam_poses = np.full((G, 6), np.nan)
        accepted = np.zeros(G, dtype=bool)
        fallback = np.zeros(G, dtype=bool)
        reasons = [""] * G

        # Gather usable images, run one batched forward pass.
        usable = []
        for gi in range(G):
            obs = by_gate.get(gi)
            if obs is None:
                reasons[gi] = "no_observation"
                continue
            why = self._check_image(obs.image)
            if why:
                reasons[gi] = why
                continue
            usable.append(gi)

        if usable:
            batch = np.stack([np.asarray(by_gate[gi].image) for gi in usable])
            preds = self.predict_camera_frame(batch)
            for gi, pose_cam in zip(usable, preds):
                cam_poses[gi] = pose_cam
                why = self._check_prediction(pose_cam)
                if why:
                    reasons[gi] = why
                    continue
                prior_g = prior_track.gates[gi]
                square = abs(prior_g.width - prior_g.height) < 1e-6
                world_pose = self.camera_pose_to_world(
                    pose_cam, by_gate[gi],
                    prior_R=prior_g.rotation_matrix if square else None,
                )
                plausibility_err = self._check_plausibility(
                    world_pose, prior_g, prior_track.arena_size
                )
                if plausibility_err:
                    reasons[gi] = plausibility_err
                    continue

                est_poses[gi] = world_pose
                accepted[gi] = True

        fallback = ~accepted

        gates = []
        for gi, pg in enumerate(prior_track.gates):
            g = Gate.from_euler(
                position=est_poses[gi][:3],
                euler_rpy=est_poses[gi][3:6],
                width=pg.width,
                height=pg.height,
                thickness=pg.thickness,
                gate_id=pg.gate_id,
            )
            gates.append(g)
        est_track = RaceTrack(gates=gates, arena_size=prior_track.arena_size)

        return PerceptionResult(
            estimated_track=est_track,
            estimated_poses=est_poses,
            camera_frame_poses=cam_poses,
            accepted=accepted,
            fallback=fallback,
            reasons=reasons,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
