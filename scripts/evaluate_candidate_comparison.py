import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import BenchmarkSuite
from core.adaptation_pipeline import AdaptationPipeline
from core.visual_perception import VisualGatePerceiver
from core.trajectory_projector import TrajectoryProjector
from core.collision_checker import CollisionChecker
from environment.drone_camera import DroneCamera
from environment.trajectory import Trajectory

def run_evaluation():
    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device='cpu')
    pipeline.load_checkpoints(str(ROOT / 'checkpoints'))
    pipeline.load_visual_perception(str(ROOT / 'checkpoints' / 'gate_pose_net_dronecam.pt'))
    camera = DroneCamera()
    suite = BenchmarkSuite(pipeline, output_dir=str(ROOT / 'results' / '_diag'))
    checker = suite.checker
    calib_perceiver = VisualGatePerceiver(pipeline.gate_pose_net, device='cpu')

    from scripts.test_scp_prototype import find_obstacle_constraints

    LEVELS = {'small': (0.5, 5.0), 'medium': (1.0, 15.0), 'large': (2.0, 30.0)}

    for lvl_name, (ps, rs) in LEVELS.items():
        base_laps = []
        base_colls = []
        base_passes = []
        base_feas = []
        
        cand_laps = []
        cand_colls = []
        cand_passes = []
        cand_feas = []
        cand_times = []
        
        for k in range(20):
            seed = 500000 + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type='combined', seed=seed
            )
            obs_nom = camera.observe_track(pert, orig_traj, orig)
            
            # 1. Baseline Calibrated Nominal
            t0 = time.perf_counter()
            out_base = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode='hybrid', perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            rep_base = checker.check_trajectory(out_base.adapted_trajectory, pert)
            base_laps.append(rep_base.gate_pass_rate >= 1.0 and len(rep_base.gate_collisions) == 0)
            base_colls.append(len(rep_base.gate_collisions) > 0)
            base_passes.append(rep_base.gate_pass_rate)
            base_feas.append(len(rep_base.velocity_violations) == 0 and len(rep_base.acceleration_violations) == 0)
            
            # 2. Candidate: Collision-Aware Trajectory Optimization
            t1 = time.perf_counter()
            est_track = out_base['planning_track']
            proj = pipeline._centered_projector
            raw_traj = out_base['intermediate']['pre_refinement_trajectory']
            
            N = raw_traj.n_waypoints
            M = est_track.num_gates
            colloc = proj._allocate_gate_indices(raw_traj.positions, est_track, min_spacing=4)
            P, q = proj._build_objective(raw_traj.positions, est_track, colloc)
            A, l, u = proj._build_constraints(N, est_track, colloc)
            
            # Initial solve
            x_sol, max_viol = proj._solve_admm(P, q, A, l, u)
            pos = x_sol.reshape((N, 3))
            
            # SCP refinement (up to 3 passes)
            for scp_iter in range(3):
                A_obs, l_obs, u_obs = find_obstacle_constraints(pos, est_track, drone_radius=0.15, margin=0.10, safe_margin=0.20)
                if len(A_obs) == 0:
                    break
                A_all = np.vstack([A] + [np.array(A_obs)])
                l_all = np.concatenate([l, np.array(l_obs)])
                u_all = np.concatenate([u, np.array(u_obs)])
                x_sol, max_viol = proj._solve_admm(P, q, A_all, l_all, u_all)
                pos = x_sol.reshape((N, 3))
                
            scp_traj = Trajectory(positions=pos, timestamps=raw_traj.timestamps.copy())
            
            # Lead-in
            if out_base.get('lead_in_applied'):
                window = pipeline._lead_in_join_window(scp_traj, est_track, {'projection_gate_indices': colloc, 'projection_success': True})
                scp_traj = pipeline._apply_gate0_lead_in(scp_traj, est_track.gates[0], join_window=window)
                
            # Dynamic limits
            final_traj, _ = scp_traj.enforce_dynamic_limits(
                max_velocity=pipeline.max_velocity,
                max_acceleration=pipeline.max_acceleration,
            )
            cand_ms = (time.perf_counter() - t1) * 1000.0
            
            rep_cand = checker.check_trajectory(final_traj, pert)
            cand_laps.append(rep_cand.gate_pass_rate >= 1.0 and len(rep_cand.gate_collisions) == 0)
            cand_colls.append(len(rep_cand.gate_collisions) > 0)
            cand_passes.append(rep_cand.gate_pass_rate)
            cand_feas.append(len(rep_cand.velocity_violations) == 0 and len(rep_cand.acceleration_violations) == 0)
            cand_times.append(cand_ms)
            
            if len(rep_base.gate_collisions) > 0 or len(rep_cand.gate_collisions) > 0:
                print(f"  Seed {seed}: Base colls={rep_base.gate_collisions} -> Cand colls={rep_cand.gate_collisions}")

        print(f"\n=================== {lvl_name.upper()} RESULTS ===================")
        print(f"Baseline: LapSuccess={np.mean(base_laps)*100:.1f}% ({sum(base_laps)}/20), "
              f"CollisionRate={np.mean(base_colls)*100:.1f}% ({sum(base_colls)}/20), "
              f"GatePass={np.mean(base_passes)*100:.1f}%, DynFeas={np.mean(base_feas)*100:.1f}%")
        print(f"Candidate: LapSuccess={np.mean(cand_laps)*100:.1f}% ({sum(cand_laps)}/20), "
              f"CollisionRate={np.mean(cand_colls)*100:.1f}% ({sum(cand_colls)}/20), "
              f"GatePass={np.mean(cand_passes)*100:.1f}%, DynFeas={np.mean(cand_feas)*100:.1f}%, "
              f"Latency={np.mean(cand_times):.1f}ms")

if __name__ == '__main__':
    run_evaluation()
