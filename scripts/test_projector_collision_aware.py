import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import BenchmarkSuite
from core.adaptation_pipeline import AdaptationPipeline
from core.visual_perception import VisualGatePerceiver
from core.trajectory_projector import TrajectoryProjector, ProjectionResult
from core.collision_checker import CollisionChecker
from environment.drone_camera import DroneCamera
from environment.trajectory import Trajectory

class CollisionAwareTrajectoryProjector(TrajectoryProjector):
    """
    Collision-Aware Trajectory Projector.
    Integrates exact gate frame bar obstacle constraints and departure corridor
    protection via Sequential Convex Programming (SCP) over linear QP subproblems.
    """
    def __init__(
        self,
        drone_radius: float = 0.15,
        obstacle_margin: float = 0.08,
        obstacle_safe_margin: float = 0.18,
        max_scp_iterations: int = 3,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.drone_radius = drone_radius
        self.obstacle_margin = obstacle_margin
        self.obstacle_safe_margin = obstacle_safe_margin
        self.max_scp_iterations = max_scp_iterations

    def _extract_obstacle_constraints(
        self,
        positions: np.ndarray,
        track,
        collocation_indices: list,
    ):
        """
        Identify waypoints and segments that penetrate or near-miss gate frame bars
        and construct separating hyperplane constraints.
        """
        N = len(positions)
        n_vars = N * 3
        A_obs = []
        l_obs = []
        u_obs = []

        threshold = self.drone_radius + self.obstacle_margin
        target_dist = self.drone_radius + self.obstacle_safe_margin

        # Set of crossing segments: for each gate gi, segment k -> k+1 is the aperture crossing
        crossing_segments = set()
        crossing_wps = set()
        for gi, k in enumerate(collocation_indices):
            crossing_wps.add(k)
            crossing_wps.add(k + 1)
            crossing_segments.add(k)

        for gi, gate in enumerate(track.gates):
            k_gate = collocation_indices[gi]
            R = gate.rotation_matrix
            c = gate.position
            local_pos = (R.T @ (positions - c).T).T

            # 4 bars in local frame
            hw = gate.width / 2.0
            hh = gate.height / 2.0
            t = gate.thickness
            bars = [
                (np.array([0, -hh, 0]), np.array([hw + t, t / 2, t / 2])),  # Bottom
                (np.array([0, hh, 0]), np.array([hw + t, t / 2, t / 2])),   # Top
                (np.array([-hw, 0, 0]), np.array([t / 2, hh, t / 2])),      # Left
                (np.array([hw, 0, 0]), np.array([t / 2, hh, t / 2])),       # Right
            ]

            # 1. Waypoint obstacle checks
            for i, p_loc in enumerate(local_pos):
                # Gate's own crossing waypoints are already bounded by aperture constraints
                if i == k_gate or i == k_gate + 1:
                    continue
                if np.linalg.norm(p_loc) > 3.0:
                    continue

                for b_c, b_h in bars:
                    diff = p_loc - b_c
                    clamped = np.clip(diff, -b_h, b_h)
                    delta = diff - clamped
                    dist = np.linalg.norm(delta)
                    if dist < threshold and dist > 1e-6:
                        normal_loc = delta / dist
                        normal_world = R @ normal_loc
                        p_bar_world = c + R @ (b_c + clamped)

                        row = np.zeros(n_vars, dtype=np.float64)
                        row[i * 3 : (i + 1) * 3] = normal_world
                        b_val = float(np.dot(normal_world, p_bar_world) + target_dist)
                        A_obs.append(row)
                        l_obs.append(b_val)
                        u_obs.append(np.inf)

            # 2. Segment obstacle checks
            for i in range(N - 1):
                # Don't check the gate's own aperture crossing segment against its own bars
                if i == k_gate:
                    continue
                p0_loc = local_pos[i]
                p1_loc = local_pos[i + 1]
                if np.linalg.norm(p0_loc) > 3.0 and np.linalg.norm(p1_loc) > 3.0:
                    continue

                for b_c, b_h in bars:
                    d_seg = p1_loc - p0_loc
                    t_candidates = np.linspace(0.0, 1.0, 21)
                    best_t = 0.5
                    min_d = np.inf
                    best_delta = None
                    best_clamped = None
                    for tc in t_candidates:
                        pt = p0_loc + tc * d_seg
                        diff = pt - b_c
                        clamped = np.clip(diff, -b_h, b_h)
                        cur_d = np.linalg.norm(diff - clamped)
                        if cur_d < min_d:
                            min_d = cur_d
                            best_t = tc
                            best_delta = diff - clamped
                            best_clamped = clamped

                    if min_d < threshold and min_d > 1e-6:
                        normal_loc = best_delta / min_d
                        normal_world = R @ normal_loc
                        p_bar_world = c + R @ (b_c + best_clamped)

                        row = np.zeros(n_vars, dtype=np.float64)
                        row[i * 3 : (i + 1) * 3] = (1.0 - best_t) * normal_world
                        row[(i + 1) * 3 : (i + 2) * 3] = best_t * normal_world
                        b_val = float(np.dot(normal_world, p_bar_world) + target_dist)
                        A_obs.append(row)
                        l_obs.append(b_val)
                        u_obs.append(np.inf)

        return A_obs, l_obs, u_obs

    def project(
        self,
        trajectory: Trajectory,
        track,
    ) -> ProjectionResult:
        t_start = time.perf_counter()
        N = trajectory.n_waypoints
        M = track.num_gates

        if N < 4:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details=f"Trajectory has too few waypoints ({N} < 4)",
            )

        if M == 0:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=True,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details="Empty track with 0 gates; no projection needed.",
            )

        min_spacing = 4
        if M * min_spacing >= N:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details=f"Too many gates ({M}) for trajectory length ({N}) with spacing {min_spacing}",
            )

        half_arena = self.arena_size / 2.0
        for gi, gate in enumerate(track.gates):
            pos = gate.position
            if (
                not np.all(np.isfinite(pos))
                or abs(pos[0]) > half_arena[0] + 5.0
                or abs(pos[1]) > half_arena[1] + 5.0
                or pos[2] < -1.0
                or pos[2] > self.arena_size[2] + 5.0
            ):
                return ProjectionResult(
                    trajectory=trajectory.copy(),
                    success=False,
                    latency_ms=(time.perf_counter() - t_start) * 1000.0,
                    details=f"Gate {gi} is outside arena boundaries: {pos}",
                )

        collocation_indices = self._allocate_gate_indices(
            trajectory.positions, track, min_spacing=min_spacing
        )
        if collocation_indices is None or len(collocation_indices) != M:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                details="Failed to find monotonic gate collocation waypoint indices",
            )

        P, q = self._build_objective(
            trajectory.positions, track=track, collocation_indices=collocation_indices
        )
        A, l, u = self._build_constraints(
            N, track, collocation_indices
        )

        try:
            x_sol, max_viol = self._solve_admm(P, q, A, l, u)
            pos = x_sol.reshape((N, 3))
        except Exception as e:
            return ProjectionResult(
                trajectory=trajectory.copy(),
                success=False,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
                gate_indices=collocation_indices,
                details=f"QP solver error: {str(e)}",
            )

        # Sequential Convex Programming (SCP) for obstacle clearance
        all_A = [A]
        all_l = [l]
        all_u = [u]

        for scp_iter in range(self.max_scp_iterations):
            A_obs, l_obs, u_obs = self._extract_obstacle_constraints(
                pos, track, collocation_indices
            )
            if len(A_obs) == 0:
                break

            all_A.append(np.array(A_obs, dtype=np.float64))
            all_l.append(np.array(l_obs, dtype=np.float64))
            all_u.append(np.array(u_obs, dtype=np.float64))

            A_curr = np.vstack(all_A)
            l_curr = np.concatenate(all_l)
            u_curr = np.concatenate(all_u)

            try:
                x_sol, max_viol = self._solve_admm(P, q, A_curr, l_curr, u_curr)
                pos = x_sol.reshape((N, 3))
            except Exception as e:
                break

        success = bool(max_viol <= self.tolerance)
        projected_traj = Trajectory(
            positions=pos,
            timestamps=trajectory.timestamps.copy(),
        )
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return ProjectionResult(
            trajectory=projected_traj,
            success=success,
            latency_ms=latency_ms,
            gate_indices=collocation_indices,
            max_constraint_violation=float(max_viol),
            details="Converged" if success else f"Max violation {max_viol:.4f}m exceeds tolerance {self.tolerance}m",
        )

def run_benchmark():
    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device='cpu')
    pipeline.load_checkpoints(str(ROOT / 'checkpoints'))
    pipeline.load_visual_perception(str(ROOT / 'checkpoints' / 'gate_pose_net_dronecam.pt'))
    camera = DroneCamera()
    suite = BenchmarkSuite(pipeline, output_dir=str(ROOT / 'results' / '_diag'))
    checker = suite.checker
    calib_perceiver = VisualGatePerceiver(pipeline.gate_pose_net, device='cpu')

    LEVELS = {'small': (0.5, 5.0), 'medium': (1.0, 15.0), 'large': (2.0, 30.0)}

    # Configure collision-aware projector
    ca_proj = CollisionAwareTrajectoryProjector.centered_for_perception(
        drone_radius=0.15,
        perception_margin=0.35,
        obstacle_margin=0.08,
        obstacle_safe_margin=0.18,
        max_scp_iterations=3,
    )

    for lvl_name, (ps, rs) in LEVELS.items():
        base_results = []
        ca_results = []
        ca_srch_results = []

        for k in range(20):
            seed = 500000 + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type='combined', seed=seed
            )
            obs_nom = camera.observe_track(pert, orig_traj, orig)

            # 1. Baseline Calibrated Nominal (unchanged projector)
            pipeline._centered_projector = TrajectoryProjector.centered_for_perception(
                drone_radius=0.15, perception_margin=0.35
            )
            t0 = time.perf_counter()
            out_base = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode='hybrid', perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            base_ms = (time.perf_counter() - t0) * 1000.0
            rep_base = checker.check_trajectory(out_base.adapted_trajectory, pert)
            base_results.append({
                'seed': seed,
                'lap': rep_base.gate_pass_rate >= 1.0 and len(rep_base.gate_collisions) == 0,
                'col': len(rep_base.gate_collisions) > 0,
                'colls': rep_base.gate_collisions,
                'pass_rate': rep_base.gate_pass_rate,
                'dynfeas': len(rep_base.velocity_violations) == 0 and len(rep_base.acceleration_violations) == 0,
                'time_ms': base_ms,
            })

            # 2. Candidate: Collision-Aware Trajectory Projector (Nominal)
            pipeline._centered_projector = ca_proj
            t1 = time.perf_counter()
            out_ca = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode='hybrid', perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            ca_ms = (time.perf_counter() - t1) * 1000.0
            rep_ca = checker.check_trajectory(out_ca.adapted_trajectory, pert)
            ca_results.append({
                'seed': seed,
                'lap': rep_ca.gate_pass_rate >= 1.0 and len(rep_ca.gate_collisions) == 0,
                'col': len(rep_ca.gate_collisions) > 0,
                'colls': rep_ca.gate_collisions,
                'pass_rate': rep_ca.gate_pass_rate,
                'dynfeas': len(rep_ca.velocity_violations) == 0 and len(rep_ca.acceleration_violations) == 0,
                'time_ms': ca_ms,
            })

            # 3. Candidate: Collision-Aware Trajectory Projector (Active Search)
            obs_srch, _ = camera.observe_track_with_search(pert, orig_traj, orig)
            t2 = time.perf_counter()
            out_srch = pipeline.adapt_visual(
                orig_traj, orig, obs_srch, mode='hybrid', perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            srch_ms = (time.perf_counter() - t2) * 1000.0
            rep_srch = checker.check_trajectory(out_srch.adapted_trajectory, pert)
            ca_srch_results.append({
                'seed': seed,
                'lap': rep_srch.gate_pass_rate >= 1.0 and len(rep_srch.gate_collisions) == 0,
                'col': len(rep_srch.gate_collisions) > 0,
                'colls': rep_srch.gate_collisions,
                'pass_rate': rep_srch.gate_pass_rate,
                'dynfeas': len(rep_srch.velocity_violations) == 0 and len(rep_srch.acceleration_violations) == 0,
                'time_ms': srch_ms,
            })

        print(f"\n=================== {lvl_name.upper()} RESULTS ===================")
        print(f"Baseline Nominal:    LapSuccess={np.mean([r['lap'] for r in base_results])*100:.1f}% ({sum(r['lap'] for r in base_results)}/20), "
              f"CollRate={np.mean([r['col'] for r in base_results])*100:.1f}% ({sum(r['col'] for r in base_results)}/20), "
              f"GatePass={np.mean([r['pass_rate'] for r in base_results])*100:.1f}%, DynFeas={np.mean([r['dynfeas'] for r in base_results])*100:.1f}%, "
              f"Latency={np.mean([r['time_ms'] for r in base_results]):.1f}ms")
        print(f"Collision-Aware Nom: LapSuccess={np.mean([r['lap'] for r in ca_results])*100:.1f}% ({sum(r['lap'] for r in ca_results)}/20), "
              f"CollRate={np.mean([r['col'] for r in ca_results])*100:.1f}% ({sum(r['col'] for r in ca_results)}/20), "
              f"GatePass={np.mean([r['pass_rate'] for r in ca_results])*100:.1f}%, DynFeas={np.mean([r['dynfeas'] for r in ca_results])*100:.1f}%, "
              f"Latency={np.mean([r['time_ms'] for r in ca_results]):.1f}ms")
        print(f"Collision-Aware Srch:LapSuccess={np.mean([r['lap'] for r in ca_srch_results])*100:.1f}% ({sum(r['lap'] for r in ca_srch_results)}/20), "
              f"CollRate={np.mean([r['col'] for r in ca_srch_results])*100:.1f}% ({sum(r['col'] for r in ca_srch_results)}/20), "
              f"GatePass={np.mean([r['pass_rate'] for r in ca_srch_results])*100:.1f}%, DynFeas={np.mean([r['dynfeas'] for r in ca_srch_results])*100:.1f}%, "
              f"Latency={np.mean([r['time_ms'] for r in ca_srch_results]):.1f}ms")

if __name__ == '__main__':
    run_benchmark()

