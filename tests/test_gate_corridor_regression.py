"""
Regression tests for the Gate 0 lead-in, the perception-aware (centered) corridor,
dynamic limits after trajectory modification, ground-truth isolation and the
vectorized clearance computation.

Perception error is injected with a stub perceiver whose estimated track is the
true track shifted/tilted by a KNOWN error. The pipeline only ever receives the
estimated track (never the true one); the true track is used here solely to
evaluate collisions, exactly as in the benchmark.
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from core.trajectory_projector import TrajectoryProjector
from core.visual_perception import PerceptionResult
from environment.drone_camera import DroneCamera
from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import MinSnapTrajectoryGenerator
from evaluation.metrics import TrajectoryMetrics

SEEDS = [700000, 700001, 700002, 700003, 700004, 700005]


def _case(seed, pos_sigma=0.5, rot_sigma=5.0):
    prev = RaceTrack.generate_random_track(
        num_gates=5, arena_size=(20.0, 20.0, 10.0), min_gate_distance=2.5, seed=seed)
    cur = prev.randomize_gates(sigma_pos=pos_sigma, sigma_rot=rot_sigma, seed=seed + 1)
    traj = MinSnapTrajectoryGenerator(num_waypoints=100).generate_trajectory(prev, num_waypoints=100)
    return prev, cur, traj


def _estimate(true_track, seed, pos_err=0.25, tilt_deg=3.0):
    """True track + known pose error (what a perception module would output)."""
    rng = np.random.default_rng(seed)
    gates = []
    for g in true_track.gates:
        d = rng.normal(size=3)
        d *= pos_err / np.linalg.norm(d)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = Rotation.from_quat(g.orientation) * Rotation.from_rotvec(np.radians(tilt_deg) * axis)
        gates.append(Gate(position=g.position + d, orientation=R.as_quat(),
                          width=g.width, height=g.height, thickness=g.thickness,
                          gate_id=g.gate_id))
    return RaceTrack(gates=gates, arena_size=true_track.arena_size)


class StubPerceiver:
    """Returns a fixed estimated track; has no access to the true track."""

    def __init__(self, est_track):
        self.est = est_track

    def perceive(self, observations, prior_track):
        G = self.est.num_gates
        return PerceptionResult(
            estimated_track=self.est,
            estimated_poses=self.est.to_pose_array(),
            camera_frame_poses=np.full((G, 6), np.nan),
            accepted=np.ones(G, dtype=bool),
            fallback=np.zeros(G, dtype=bool),
            reasons=[""] * G,
        )


def _run(seed, centered=True, lead_in=True, pos_err=0.25, tilt=3.0, mode="geometric_only"):
    prev, cur, traj = _case(seed)
    est = _estimate(cur, seed, pos_err, tilt)
    pipe = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
    out = pipe.adapt_visual(traj, prev, [], mode=mode, perceiver=StubPerceiver(est),
                            use_lead_in=lead_in, use_centered_corridor=centered)
    return pipe, prev, cur, est, out


# ----------------------------------------------------------------- configuration
class TestCenteredProjectorConfig:
    def test_aperture_accounts_for_drone_radius_and_perception_margin(self):
        p = TrajectoryProjector.centered_for_perception()
        gate = Gate()  # 1.5 x 1.5 m opening, 0.1 m frame
        inner = gate.width / 2 - gate.thickness / 2          # frame inner surface: 0.70 m
        r = CollisionChecker().drone_radius
        eff_hw = gate.width / 2 - p.min_clearance
        assert eff_hw == pytest.approx(0.25)
        # tolerance left for gate-pose estimation error once the drone radius is accounted for
        assert inner - eff_hw - r == pytest.approx(0.30)
        # the default projector leaves none (the verified Gate 1-4 failure mechanism)
        d = TrajectoryProjector()
        assert inner - (gate.width / 2 - d.min_clearance) - r == pytest.approx(0.0, abs=1e-9)

    def test_default_pipeline_projector_is_unchanged(self):
        pipe = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
        assert pipe.projector.min_clearance == 0.20
        assert pipe.projector.delta_crossing == 0.15
        assert pipe.projector.delta_corridor == 0.25
        assert pipe.projector.w_smoothness == 4.0


# ----------------------------------------------------------------- Gate 0 lead-in
class TestGate0LeadIn:
    @pytest.mark.parametrize("seed", SEEDS)
    def test_starts_upstream_crosses_forward_and_continues(self, seed):
        _, _, _, est, out = _run(seed)
        traj = out.adapted_trajectory
        g0 = est.gates[0]
        n0 = g0.normal_vector / np.linalg.norm(g0.normal_vector)
        # starts upstream of the estimated Gate 0 plane, on its approach axis
        up = float(np.dot(n0, traj.positions[0] - g0.position))
        assert up <= -1.0 + 1e-6
        lateral = (traj.positions[0] - g0.position) - np.dot(n0, traj.positions[0] - g0.position) * n0
        assert np.linalg.norm(lateral) < 1e-6
        # passes through the estimated Gate 0 opening, forward, early in the trajectory
        chk = CollisionChecker(min_clearance=0.5)  # aperture +/-0.25 m
        cross = [i for i in range(len(traj.positions) - 1)
                 if chk._crosses_gate(traj.positions[i], traj.positions[i + 1], g0)]
        assert cross and cross[0] < 40
        # continuity: no position jump at the join with the downstream trajectory
        steps = np.linalg.norm(np.diff(traj.positions, axis=0), axis=1)
        dts = np.diff(traj.timestamps)
        assert np.all(dts > 0)
        assert np.max(steps / dts) <= 8.0 * 1.05

    def test_lead_in_start_is_kept_inside_arena(self):
        prev, cur, traj = _case(SEEDS[0])
        pipe = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
        n = Gate(orientation=Rotation.from_euler("y", 90, degrees=True).as_quat()).normal_vector
        h = np.array([n[0], n[1], 0.0])
        assert np.linalg.norm(h) > 0.5
        h /= np.linalg.norm(h)
        gate = Gate(position=np.array([0.0, 0.0, 5.0]) - 8.0 * h,
                    orientation=Rotation.from_euler("y", 90, degrees=True).as_quat())
        # nominal 2.5 m standoff would start 10.5 m from the origin (outside +/-9.5 m)
        out = pipe._apply_gate0_lead_in(traj, gate)
        p0 = out.positions[0]
        assert abs(p0[0]) <= 9.5 + 1e-9 and abs(p0[1]) <= 9.5 + 1e-9

    @pytest.mark.parametrize("seed", [700003, 700009])
    def test_lead_in_does_not_delete_downstream_gate_crossings(self, seed):
        """Verified defect: joining 0.8 m downstream of Gate 0 (along its normal) landed
        beyond Gate 1's approach window for these seeds and removed Gate 1+ crossings."""
        _, _, _, est, out = _run(seed)
        chk = CollisionChecker(min_clearance=0.49)
        assert chk.check_gate_passages(out.adapted_trajectory.positions, est) == list(range(5))


# ----------------------------------------------------------------- Gates 1-4
class TestCenteredCorridor:
    @pytest.mark.parametrize("seed", SEEDS)
    def test_crossings_forward_and_near_estimated_centre(self, seed):
        pipe, _, _, est, out = _run(seed)
        chk = CollisionChecker(min_clearance=0.49)   # +/-0.26 m: 0.25 m aperture + solver tolerance
        passed = chk.check_gate_passages(out.adapted_trajectory.positions, est)
        assert passed == list(range(5)), "every gate crossed in order, forward, within +/-0.25 m"

    @pytest.mark.parametrize("seed", SEEDS)
    def test_no_frame_collision_with_bounded_perception_error(self, seed):
        _, _, cur, est, out = _run(seed, pos_err=0.25, tilt=3.0)
        rep = CollisionChecker().check_trajectory(out.adapted_trajectory, cur)
        assert rep.gate_collisions == []
        assert rep.gate_passages == list(range(5))
        # drone sphere stays clear of every frame bar
        assert min(rep.min_clearances.values()) > CollisionChecker().drone_radius

    def test_centered_corridor_beats_default_projector_clearance(self):
        better = 0
        for seed in SEEDS:
            _, _, cur, _, out_c = _run(seed, centered=True)
            _, _, _, _, out_d = _run(seed, centered=False)
            chk = CollisionChecker()
            c = min(chk.check_trajectory(out_c.adapted_trajectory, cur).min_clearances.values())
            d = min(chk.check_trajectory(out_d.adapted_trajectory, cur).min_clearances.values())
            better += int(c >= d - 1e-9)
        assert better >= len(SEEDS) - 1

    def test_projector_not_mutated_and_default_unchanged(self):
        pipe, _, _, _, _ = _run(SEEDS[0])
        assert pipe.projector.min_clearance == 0.20


# ----------------------------------------------------------------- dynamic limits
class TestDynamicLimitsAfterModification:
    @pytest.mark.parametrize("seed", SEEDS)
    @pytest.mark.parametrize("centered,lead_in", [(False, True), (True, True), (True, False)])
    def test_limits_hold_after_lead_in_and_projection(self, seed, centered, lead_in):
        _, _, _, _, out = _run(seed, centered=centered, lead_in=lead_in)
        f = TrajectoryMetrics.compute_dynamic_feasibility(out.adapted_trajectory, 8.0, 15.0)
        assert f["max_velocity"] <= 8.0 + 1e-6
        assert f["max_acceleration"] <= 15.0 + 1e-6
        assert f["is_dynamically_feasible"]
        assert np.all(np.isfinite(out.adapted_trajectory.positions))


# ----------------------------------------------------------------- ground-truth isolation
class TestGroundTruthIsolation:
    def test_signature_has_no_current_track_argument(self):
        params = set(inspect.signature(AdaptationPipeline.adapt_visual).parameters)
        assert "current_track" not in params and "true_track" not in params
        assert "perturbed_track" not in params

    def test_every_planning_stage_receives_only_the_estimated_track(self, monkeypatch):
        prev, cur, traj = _case(SEEDS[0])
        est = _estimate(cur, SEEDS[0])
        pipe = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
        seen = {"project": [], "check": [], "align": [], "disp": []}

        real_centered = TrajectoryProjector.centered_for_perception()
        pipe._centered_projector = real_centered
        orig_proj = real_centered.project
        monkeypatch.setattr(real_centered, "project",
                            lambda t, track, *a, **k: (seen["project"].append(track), orig_proj(t, track, *a, **k))[1])
        orig_chk = pipe.collision_checker.check_trajectory
        monkeypatch.setattr(pipe.collision_checker, "check_trajectory",
                            lambda t, track, *a, **k: (seen["check"].append(track), orig_chk(t, track, *a, **k))[1])
        orig_align = pipe.geometric_aligner.align
        monkeypatch.setattr(pipe.geometric_aligner, "align",
                            lambda p, c, t, *a, **k: (seen["align"].append(c), orig_align(p, c, t, *a, **k))[1])
        orig_disp = pipe._compute_gt_displacement
        monkeypatch.setattr(pipe, "_compute_gt_displacement",
                            lambda p, c: (seen["disp"].append(c), orig_disp(p, c))[1])

        out = pipe.adapt_visual(traj, prev, [], mode="geometric_only", perceiver=StubPerceiver(est),
                                use_lead_in=True, use_centered_corridor=True)
        assert out["ground_truth_used"] is False
        assert out["planning_track"] is est
        for key in ("project", "check", "align", "disp"):
            assert seen[key], f"{key} stage was not exercised"
            assert all(t is est for t in seen[key]), f"{key} stage received a non-estimated track"
        assert all(t is not cur for v in seen.values() for t in v)
        # safety report computed exactly once, on the final trajectory
        assert len(seen["check"]) == 1

    def test_missing_network_refuses_to_use_ground_truth(self):
        prev, cur, traj = _case(SEEDS[0])
        pipe = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
        obs = DroneCamera().observe_track(cur, traj, prev)
        with pytest.raises(RuntimeError):
            pipe.adapt_visual(traj, prev, obs, mode="geometric_only")


# ----------------------------------------------------------------- vectorized clearance
class TestVectorizedClearanceEquivalence:
    def test_matches_scalar_segment_to_box_distance(self):
        rng = np.random.default_rng(0)
        chk = CollisionChecker()
        for _ in range(20):
            center = rng.normal(size=3)
            half = rng.uniform(0.03, 0.9, size=3)
            P = rng.normal(scale=1.5, size=(40, 3))
            vec = chk._segments_to_box_min_dist(P[:-1], P[1:], center, half)
            ref = np.array([chk._segment_to_box_min_dist(P[i], P[i + 1], center, half)
                            for i in range(len(P) - 1)])
            assert np.allclose(vec, ref, atol=1e-9)
