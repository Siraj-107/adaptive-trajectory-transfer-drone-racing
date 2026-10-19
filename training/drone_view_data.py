"""
Drone-view GatePoseNet training data.

The original gate_pose_*.h5 images are all taken looking straight at the gate
centre from the gate's +normal side (camera-frame x == y == 0 in every label),
which does not match what a drone-mounted camera sees. This module renders
samples through the SAME DroneCamera policy used online (viewpoint on the
previous flight path, gaze aimed at the previous-race gate location, gate
perturbed in the world), with viewpoint jitter for coverage.

Labels are the camera-frame pose [x, y, z, roll, pitch, yaw] returned by the
renderer. Because a square gate frame is invariant to 90-degree spins about its
normal, the rotation label is canonicalised to the spin branch closest to the
camera axes (a function of the image), removing an unlearnable ambiguity.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from environment.drone_camera import DroneCamera
from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator
from core.visual_perception import spin_canonical

PERTURBATION_LEVELS = [(0.5, 5.0), (1.0, 15.0), (2.0, 30.0)]  # (pos m, rot deg)


def canonical_camera_label(pose_cam: np.ndarray) -> np.ndarray:
    """Resolve the 4-fold spin ambiguity: pick the spin closest to identity."""
    R = Rotation.from_euler("xyz", pose_cam[3:6]).as_matrix()
    Rc = spin_canonical(R, np.eye(3))
    out = pose_cam.astype(np.float64).copy()
    out[3:] = Rotation.from_matrix(Rc).as_euler("xyz")
    return out.astype(np.float32)


def generate_drone_view_samples(
    track_seeds: Sequence[int],
    num_gates: int = 5,
    pos_jitter_m: float = 0.25,
    gaze_noise_m: float = 0.05,
    standoff_range=(2.0, 4.5),
    data_seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Render drone-view gate observations for the given track seeds."""
    rng = np.random.default_rng(data_seed)
    cam = DroneCamera()
    gen = MinSnapTrajectoryGenerator(num_waypoints=100)

    images, poses, track_ids, gate_ids = [], [], [], []
    for seed in track_seeds:
        prev = RaceTrack.generate_random_track(
            num_gates=num_gates, arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=2.5, seed=int(seed),
        )
        sp, sr = PERTURBATION_LEVELS[int(rng.integers(len(PERTURBATION_LEVELS)))]
        cur = prev.randomize_gates(sigma_pos=sp, sigma_rot=sr, seed=int(seed) + 1)
        traj = gen.generate_trajectory(prev, num_waypoints=100)

        standoff = float(rng.uniform(*standoff_range))
        for vp in cam.select_viewpoints(traj, prev, standoff_m=standoff):
            pg = prev.gates[vp.gate_index]
            cam_pos = vp.cam_pos + rng.normal(0.0, pos_jitter_m, 3)
            aim = pg.position + rng.normal(0.0, gaze_noise_m, 3)
            vp2 = cam.make_viewpoint(vp.gate_index, vp.waypoint_index, cam_pos, aim)

            g = cur.gates[vp.gate_index]
            img, rel = cam.renderer.render_view(g, vp2.cam_pos, vp2.cam_pos + vp2.cam_forward)
            images.append(img)
            poses.append(canonical_camera_label(rel))
            track_ids.append(int(seed))
            gate_ids.append(vp.gate_index)

    return {
        "images": np.stack(images).astype(np.uint8),
        "poses": np.stack(poses).astype(np.float32),
        "track_ids": np.array(track_ids, dtype=np.int32),
        "gate_indices": np.array(gate_ids, dtype=np.int32),
    }
