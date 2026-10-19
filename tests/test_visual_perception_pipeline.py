"""
Integration tests: drone camera image -> GatePoseNet -> predicted gate poses -> adaptation.

Two kinds of perception are used:
  * a real (untrained, randomly initialised) GatePoseNet: verifies plumbing and
    that image content changes the output;
  * an image-keyed oracle stub: returns the renderer's own camera-frame label
    for the exact image bytes it is given. This isolates the geometry/pipeline
    (frames, fallback, planning-on-estimate) from network accuracy. It cannot
    see the true track, only the pixels it is handed.
Network ACCURACY is measured separately by scripts/evaluate_visual_pipeline.py.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from core.visual_perception import (
    VisualGatePerceiver, rotation_geodesic_deg, spin_canonical, symmetric_rotation_error_deg,
)
from environment.drone_camera import DroneCamera, DroneObservation
from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator
from environment.visual_renderer import PinholeGateRenderer
from evaluation.metrics import TrajectoryMetrics
from models.gate_pose_net import GatePoseNet
from training.datasets import mirror_pose_x


# ------------------------------------------------------------------ helpers
def _case(seed=500000, pos_sigma=0.5, rot_sigma=5.0):
    prev = RaceTrack.generate_random_track(
        num_gates=5, arena_size=(20.0, 20.0, 10.0), min_gate_distance=2.5, seed=seed)
    cur = prev.randomize_gates(sigma_pos=pos_sigma, sigma_rot=rot_sigma, seed=seed + 1)
    traj = MinSnapTrajectoryGenerator(num_waypoints=100).generate_trajectory(prev, num_waypoints=100)
    return prev, cur, traj


class OracleStubNet(nn.Module):
    """Maps image bytes -> the renderer's camera-frame label for that image."""

    def __init__(self, table, camera_bias=None):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.table = table
        self.bias = np.zeros(6) if camera_bias is None else np.asarray(camera_bias, dtype=np.float64)

    def forward(self, x):
        imgs = (x.detach().cpu().permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        poses = []
        for im in imgs:
            poses.append(self.table.get(im.tobytes(), np.full(6, np.nan)) + self.bias)
        return {"pose": torch.tensor(np.stack(poses), dtype=torch.float32)}


def _oracle_for(cam, cur, observations):
    table = {}
    for o in observations:
        g = cur.gates[o.gate_index]
        img, rel = cam.renderer.render_view(g, o.cam_pos, o.cam_target)
        table[img.tobytes()] = rel.astype(np.float64)
    return table


def _mask(img):
    r, g, b = [img[..., i].astype(int) for i in range(3)]
    return (r > 120) & ((r - g) > 60) & ((r - b) > 90)


@pytest.fixture(scope="module")
def cam():
    return DroneCamera()


# ------------------------------------------------------------------ camera
class TestDroneCamera:
    def test_viewpoints_depend_only_on_previous_race(self, cam):
        prev, cur, traj = _case()
        other = prev.randomize_gates(sigma_pos=2.0, sigma_rot=30.0, seed=999)
        o1 = cam.observe_track(cur, traj, prev)
        o2 = cam.observe_track(other, traj, prev)
        for a, b in zip(o1, o2):
            assert np.allclose(a.cam_pos, b.cam_pos) and np.allclose(a.cam_forward, b.cam_forward)
            assert not np.array_equal(a.image, b.image), "image must reflect the world layout"

    def test_gaze_aims_at_previous_gate_not_true_gate(self, cam):
        prev, cur, traj = _case(pos_sigma=2.0, rot_sigma=30.0)
        for o in cam.observe_track(cur, traj, prev):
            to_prev = prev.gates[o.gate_index].position - o.cam_pos
            to_prev /= np.linalg.norm(to_prev)
            assert np.dot(o.cam_forward, to_prev) > 0.9999
            to_true = cur.gates[o.gate_index].position - o.cam_pos
            to_true /= np.linalg.norm(to_true)
            assert np.dot(o.cam_forward, to_true) < 0.99999  # not aimed at the perturbed gate

    def test_images_contain_gate_and_encode_displacement(self, cam):
        prev, _, traj = _case()
        vp = cam.select_viewpoints(traj, prev)[2]
        g0 = prev.gates[2]
        centroids = []
        for dx in (-0.8, 0.0, 0.8):
            moved = Gate(position=g0.position + dx * cam.renderer.camera_rotation(
                vp.cam_pos, vp.cam_pos + vp.cam_forward)[0], orientation=g0.orientation,
                width=g0.width, height=g0.height, thickness=g0.thickness)
            track = RaceTrack(gates=[moved] * 5, arena_size=prev.arena_size)
            img = cam.capture(track, vp).image
            m = _mask(img)
            assert m.sum() > 50, "gate must be visible from the drone viewpoint"
            centroids.append(np.argwhere(m)[:, 1].mean())     # mean u (image column)
        assert centroids[0] < centroids[1] < centroids[2], "gate shift must move it across the image"


# ------------------------------------------------------------------ frames / conventions
class TestCoordinateConventions:
    def test_camera_pose_to_world_roundtrip(self, cam):
        prev, cur, traj = _case(pos_sigma=1.0, rot_sigma=15.0)
        for o in cam.observe_track(cur, traj, prev):
            g = cur.gates[o.gate_index]
            _, rel = cam.renderer.render_view(g, o.cam_pos, o.cam_target)
            w = VisualGatePerceiver.camera_pose_to_world(rel.astype(np.float64), o)
            assert np.linalg.norm(w[:3] - g.position) < 1e-4
            Re = Rotation.from_euler("xyz", w[3:]).as_matrix()
            assert rotation_geodesic_deg(Re, g.rotation_matrix) < 1e-2

    def test_spin_branch_resolved_with_previous_pose(self, cam):
        prev, cur, traj = _case(pos_sigma=1.0, rot_sigma=15.0)
        o = cam.observe_track(cur, traj, prev)[1]
        g, pg = cur.gates[1], prev.gates[1]
        _, rel = cam.renderer.render_view(g, o.cam_pos, o.cam_target)
        # Simulate a network answering with a 90-degree-spun (equivalent) rotation.
        R_rel = Rotation.from_euler("xyz", rel[3:]).as_matrix() @ Rotation.from_euler("z", np.pi / 2).as_matrix()
        spun = np.concatenate([rel[:3], Rotation.from_matrix(R_rel).as_euler("xyz")]).astype(np.float64)
        w = VisualGatePerceiver.camera_pose_to_world(spun, o, prior_R=pg.rotation_matrix)
        Re = Rotation.from_euler("xyz", w[3:]).as_matrix()
        assert rotation_geodesic_deg(Re, g.rotation_matrix) < 1e-2

    def test_horizontal_flip_label_matches_rendered_mirror(self):
        r = PinholeGateRenderer()
        pose = np.array([0.4, 0.2, 3.0, 0.2, -0.3, 0.4])
        g = Gate.from_euler(pose[:3], pose[3:])
        gm_pose = mirror_pose_x(pose)
        gm = Gate.from_euler(gm_pose[:3], gm_pose[3:])
        o, tgt = np.zeros(3), np.array([0.0, 0.0, 1.0])
        img = r.render_view(g, o, tgt)[0]
        img_m = r.render_view(gm, o, tgt)[0]
        a, b = _mask(np.fliplr(img)), _mask(img_m)
        assert (a & b).sum() / max((a | b).sum(), 1) > 0.9, "mirrored label must describe the flipped image"
        # and the un-mirrored label would NOT (this was the old augmentation bug)
        c = _mask(r.render_view(g, o, tgt)[0])
        assert (a & c).sum() / max((a | c).sum(), 1) < 0.9

    def test_spin_symmetry_assumption_holds_for_image(self):
        r = PinholeGateRenderer()
        g = Gate.from_euler(np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, 0.0]))
        gs = Gate.from_euler(np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, np.pi / 2]))
        a = _mask(r.render_view(g, np.zeros(3), np.array([0, 0, 1.0]))[0])
        b = _mask(r.render_view(gs, np.zeros(3), np.array([0, 0, 1.0]))[0])
        assert (a & b).sum() / (a | b).sum() > 0.85    # near-symmetric (bar overhang differs slightly)


# ------------------------------------------------------------------ perception + failures
class TestPerceptionAndFailures:
    def test_oracle_perception_recovers_true_track(self, cam):
        prev, cur, traj = _case(pos_sigma=1.0, rot_sigma=15.0)
        obs = cam.observe_track(cur, traj, prev)
        per = VisualGatePerceiver(OracleStubNet(_oracle_for(cam, cur, obs)))
        res = per.perceive(obs, prev)
        assert res.accepted.all() and not res.fallback.any()
        for gi, g in enumerate(cur.gates):
            assert np.linalg.norm(res.estimated_poses[gi][:3] - g.position) < 1e-3
            Re = Rotation.from_euler("xyz", res.estimated_poses[gi][3:]).as_matrix()
            assert symmetric_rotation_error_deg(Re, g.rotation_matrix) < 0.1

    @pytest.mark.parametrize("failure", ["none_image", "bad_shape", "blank", "missing_obs"])
    def test_image_failure_falls_back_to_previous_pose(self, cam, failure):
        prev, cur, traj = _case()
        obs = cam.observe_track(cur, traj, prev)
        net = OracleStubNet(_oracle_for(cam, cur, obs))
        o = obs[2]
        if failure == "none_image":
            obs[2] = DroneObservation(2, None, o.cam_pos, o.cam_forward)
        elif failure == "bad_shape":
            obs[2] = DroneObservation(2, o.image[:64], o.cam_pos, o.cam_forward)
        elif failure == "blank":
            obs[2] = DroneObservation(2, np.full_like(o.image, 30), o.cam_pos, o.cam_forward)
        else:
            obs[2] = None
        res = VisualGatePerceiver(net).perceive(obs, prev)
        assert res.fallback[2] and not res.accepted[2] and res.reasons[2]
        assert np.allclose(res.estimated_poses[2], prev.gates[2].to_pose_array())
        assert res.accepted[[0, 1, 3, 4]].all()

    @pytest.mark.parametrize("bad", ["nan", "behind", "too_far"])
    def test_invalid_prediction_falls_back(self, cam, bad):
        prev, cur, traj = _case()
        obs = cam.observe_track(cur, traj, prev)

        class Bad(nn.Module):
            def __init__(self):
                super().__init__(); self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, x):
                p = torch.zeros(x.shape[0], 6)
                p[:, 2] = {"nan": float("nan"), "behind": -2.0, "too_far": 80.0}[bad]
                return {"pose": p}

        res = VisualGatePerceiver(Bad()).perceive(obs, prev)
        assert res.fallback.all() and all(res.reasons)
        assert np.allclose(res.estimated_poses, prev.to_pose_array())

    def test_real_network_output_depends_on_image(self, cam):
        prev, cur, traj = _case()
        other = prev.randomize_gates(sigma_pos=2.0, sigma_rot=30.0, seed=7)
        torch.manual_seed(0)
        net = GatePoseNet(pretrained=False).eval()
        per = VisualGatePerceiver(net, min_range_m=0.0, max_range_m=1e9)
        a = per.predict_camera_frame(np.stack([o.image for o in cam.observe_track(cur, traj, prev)]))
        b = per.predict_camera_frame(np.stack([o.image for o in cam.observe_track(other, traj, prev)]))
        assert np.all(np.isfinite(a)) and not np.allclose(a, b)


# ------------------------------------------------------------------ pipeline integration
class TestPipelineIntegration:
    def _pipe(self):
        p = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
        p.build_models()
        return p

    def test_adapt_rejects_images_instead_of_ignoring_them(self, cam):
        prev, cur, traj = _case()
        with pytest.raises(ValueError, match="adapt_visual"):
            self._pipe().adapt(previous_trajectory=traj, previous_track=prev, current_track=cur,
                               mode="geometric_only", gate_images=np.zeros((5, 128, 128, 3), np.uint8))

    def test_visual_path_refuses_ground_truth_modes_and_missing_net(self, cam):
        prev, cur, traj = _case()
        obs = cam.observe_track(cur, traj, prev)
        p = self._pipe()
        with pytest.raises(ValueError):
            p.adapt_visual(traj, prev, obs, mode="gt_displacement")
        p.gate_pose_net = None
        with pytest.raises(RuntimeError, match="ground-truth"):
            p.adapt_visual(traj, prev, obs, mode="geometric_only")

    def test_visual_path_never_touches_true_track(self, cam):
        prev, cur, traj = _case()
        obs = cam.observe_track(cur, traj, prev)
        del cur                                   # nothing but pixels survives
        p = self._pipe()
        p.gate_pose_net = OracleStubNet({})       # unknown images -> NaN -> fallback
        out = p.adapt_visual(traj, prev, obs, mode="geometric_only")
        assert out["ground_truth_used"] is False
        assert out["safety_report_basis"] == "estimated_track"
        assert out["perception"].fallback.all()

    @pytest.mark.parametrize("mode", ["geometric_only", "hybrid"])
    def test_oracle_perception_matches_ground_truth_pipeline(self, cam, mode):
        prev, cur, traj = _case(pos_sigma=1.0, rot_sigma=15.0)
        obs = cam.observe_track(cur, traj, prev)
        p = self._pipe()
        p.gate_pose_net = OracleStubNet(_oracle_for(cam, cur, obs))
        vis = p.adapt_visual(traj, prev, obs, mode=mode)
        gt = p.adapt(previous_trajectory=traj, previous_track=prev, current_track=cur, mode=mode)
        diff = np.abs(vis.adapted_trajectory.positions - gt.adapted_trajectory.positions).max()
        assert diff < 0.05, f"oracle perception should reproduce the GT pipeline (max diff {diff:.4f} m)"

    def test_perception_output_changes_adapted_trajectory(self, cam):
        prev, cur, traj = _case(pos_sigma=1.0, rot_sigma=15.0)
        obs = cam.observe_track(cur, traj, prev)
        table = _oracle_for(cam, cur, obs)
        p = self._pipe()
        p.gate_pose_net = OracleStubNet(table)
        good = p.adapt_visual(traj, prev, obs, mode="geometric_only")
        p.gate_pose_net = OracleStubNet(table, camera_bias=[1.0, 0, 0, 0, 0, 0])   # 1 m lateral error
        biased = p.adapt_visual(traj, prev, obs, mode="geometric_only")
        assert not np.allclose(good["planning_track"].gates[2].position, biased["planning_track"].gates[2].position)
        d = np.abs(good.adapted_trajectory.positions - biased.adapted_trajectory.positions).max()
        assert d > 0.1, "perceived gate poses must influence the adapted trajectory"

    def test_end_to_end_gate_passage_collision_and_dynamics(self, cam):
        """image -> perception -> adaptation, scored on the TRUE track."""
        checker = CollisionChecker()
        prev, cur, traj = _case(pos_sigma=0.5, rot_sigma=5.0)
        obs = cam.observe_track(cur, traj, prev)
        p = self._pipe()
        p.gate_pose_net = OracleStubNet(_oracle_for(cam, cur, obs))
        out = p.adapt_visual(traj, prev, obs, mode="geometric_only")
        adapted = out.adapted_trajectory
        assert np.all(np.isfinite(adapted.positions))
        res = TrajectoryMetrics.evaluate_single(adapted, None, cur, checker)
        assert res.max_velocity <= 8.0 + 1e-2 and res.max_acceleration <= 15.0 + 1e-2
        assert res.is_dynamically_feasible
        # Same scoring on the ground-truth-pose pipeline for the same case:
        gt = p.adapt(previous_trajectory=traj, previous_track=prev, current_track=cur, mode="geometric_only")
        ref = TrajectoryMetrics.evaluate_single(gt.adapted_trajectory, None, cur, checker)
        assert res.gate_pass_rate == ref.gate_pass_rate
        assert res.has_collision == ref.has_collision


# ------------------------------------------------------------------ model backward compatibility
class TestGatePoseNetCompatibility:
    def test_default_head_matches_original_checkpoint(self):
        ck = PROJECT_ROOT / "checkpoints" / "gate_pose_net.pt"
        if not ck.exists():
            pytest.skip("original checkpoint not present")
        net = GatePoseNet(pretrained=False)               # spatial_pool defaults to 1
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))   # strict

    def test_spatial_pool_changes_head_input(self):
        net = GatePoseNet(pretrained=False, spatial_pool=4).eval()
        assert net.pose_head.shared[0].in_features == 512 * 16
        out = net(torch.rand(2, 3, 128, 128))
        assert out["pose"].shape == (2, 6)

    def test_adapt_visual_with_centered_corridor_and_lead_in(self):
        pipe = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
        cam = DroneCamera()
        prev, cur, traj = _case(pos_sigma=0.5, rot_sigma=5.0)
        obs = cam.observe_track(cur, traj, prev)
        pipe.gate_pose_net = OracleStubNet(_oracle_for(cam, cur, obs))

        orig_proj = pipe.projector
        out = pipe.adapt_visual(
            traj, prev, obs, mode="geometric_only",
            use_lead_in=True, use_centered_corridor=True
        )
        assert pipe.projector is orig_proj  # verifies projector restoration
        adapted = out.adapted_trajectory
        assert np.all(np.isfinite(adapted.positions))
        assert np.all(np.isfinite(adapted.velocities))
        checker = CollisionChecker()
        res = TrajectoryMetrics.evaluate_single(adapted, None, cur, checker)
        assert res.max_velocity <= 8.0 + 1e-2 and res.max_acceleration <= 15.0 + 1e-2
        assert res.is_dynamically_feasible


# ------------------------------------------------------------------ D4 symmetry & plausibility tests
class TestD4DihedralCanonicalization:
    def test_d4_group_has_eight_proper_rotations(self):
        from core.visual_perception import _D4_SYMMETRIES
        assert len(_D4_SYMMETRIES) == 8
        for S in _D4_SYMMETRIES:
            assert np.allclose(S.T @ S, np.eye(3), atol=1e-5)
            assert np.isclose(np.linalg.det(S), 1.0, atol=1e-5)

    def test_spin_canonical_resolves_necker_normal_flip(self):
        # A gate rotation facing forward
        R_ref = Rotation.from_euler("xyz", [0.1, -0.2, 0.5]).as_matrix()
        # Necker inverted branch: normal vector flipped by Rx(pi)
        R_inverted = R_ref @ Rotation.from_euler("x", np.pi).as_matrix()

        # Inverted normal must have dot product close to -1
        assert np.dot(R_inverted[:, 2], R_ref[:, 2]) < -0.99

        # Resolving with D4 canonicalization must flip it back to forward alignment
        R_resolved = spin_canonical(R_inverted, R_ref)
        assert np.dot(R_resolved[:, 2], R_ref[:, 2]) > 0.99
        assert rotation_geodesic_deg(R_resolved, R_ref) < 1e-4

    def test_spin_canonical_resolves_all_d4_branches(self):
        from core.visual_perception import _D4_SYMMETRIES
        R_ref = Rotation.from_euler("xyz", [0.2, 0.3, -0.4]).as_matrix()
        for S in _D4_SYMMETRIES:
            R_sym = R_ref @ S
            R_canon = spin_canonical(R_sym, R_ref)
            assert rotation_geodesic_deg(R_canon, R_ref) < 1e-4
            assert symmetric_rotation_error_deg(R_sym, R_ref) < 1e-4


class TestPlausibilityFilter:
    def test_unit_plausibility_checks(self):
        prior_gate = Gate.from_euler([0.0, 0.0, 2.0], [0.0, 0.0, 0.0])
        net = OracleStubNet({})
        # Test calibrated defaults (max_displacement_m=6.0, max_rotation_deg=90.0, margin=2.5)
        per = VisualGatePerceiver(net)

        # 1. Valid pose within tolerances passes
        valid_pose = np.array([0.5, 0.5, 2.2, 0.1, 0.1, 0.1])
        assert per._check_plausibility(valid_pose, prior_gate, (20.0, 20.0, 10.0)) == ""

        # 2. Genuine large track perturbation (e.g. 5.0m displacement, 80 deg rotation) passes
        large_valid_pose = np.array([5.0, 0.0, 2.0, 0.0, np.radians(80.0), 0.0])
        assert per._check_plausibility(large_valid_pose, prior_gate, (20.0, 20.0, 10.0)) == ""

        # 3. Extreme displacement outlier (>6.0m) triggers rejection
        far_pose = np.array([7.5, 0.0, 2.0, 0.0, 0.0, 0.0])
        err = per._check_plausibility(far_pose, prior_gate, (20.0, 20.0, 10.0))
        assert "plausibility_displacement" in err

        # 4. Extreme orientation outlier (>90 deg) triggers rejection
        tilted_pose = np.array([0.0, 0.0, 2.0, 0.0, np.radians(95.0), 0.0])
        err = per._check_plausibility(tilted_pose, prior_gate, (20.0, 20.0, 10.0))
        assert "plausibility_orientation" in err

        # 5. Outside arena (>12.5m) triggers rejection
        out_arena = np.array([13.5, 0.0, 2.0, 0.0, 0.0, 0.0])
        err = per._check_plausibility(out_arena, prior_gate, (20.0, 20.0, 10.0))
        assert "plausibility_outside_arena" in err or "plausibility_displacement" in err

    def test_displacement_outlier_falls_back_to_prior(self, cam):
        prev, cur, traj = _case()
        obs = cam.observe_track(cur, traj, prev)

        class OutlierDisplacementNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, x):
                # Within sensor range (norm=5m < 12m), but shifts world position >4.5m
                p = torch.zeros(x.shape[0], 6)
                p[:, 0] = 4.0
                p[:, 2] = 3.0
                return {"pose": p}

        per = VisualGatePerceiver(OutlierDisplacementNet(), max_displacement_m=2.0)
        res = per.perceive(obs, prev)
        assert res.fallback.all()
        for reason in res.reasons:
            assert "plausibility_displacement" in reason

    def test_orientation_outlier_falls_back_to_prior(self, cam):
        prev, cur, traj = _case()
        obs = cam.observe_track(cur, traj, prev)

        # Build net returning an oracle translation but rotated by 90 deg pitch
        table = _oracle_for(cam, cur, obs)
        class OutlierRotationNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, x):
                imgs = (x.detach().cpu().permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
                poses = []
                for im in imgs:
                    pose = table.get(im.tobytes(), np.zeros(6)).copy()
                    pose[4] += np.pi / 2.0  # add 90 deg pitch
                    poses.append(pose)
                return {"pose": torch.tensor(np.stack(poses), dtype=torch.float32)}

        per = VisualGatePerceiver(OutlierRotationNet(), max_rotation_deg=75.0)
        res = per.perceive(obs, prev)
        # Gates 0, 2, 3, 4 have geodesic error >80 deg modulo D4, so they must be rejected
        for gi in [0, 2, 3, 4]:
            assert res.fallback[gi]
            assert "plausibility_orientation" in res.reasons[gi]



