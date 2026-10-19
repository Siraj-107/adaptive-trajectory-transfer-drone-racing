import sys
import json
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

def record_reproductions():
    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device='cpu')
    pipeline.load_checkpoints(str(ROOT / 'checkpoints'))
    pipeline.load_visual_perception(str(ROOT / 'checkpoints' / 'gate_pose_net_dronecam.pt'))
    camera = DroneCamera()
    suite = BenchmarkSuite(pipeline, output_dir=str(ROOT / 'results' / '_diag'))
    checker = suite.checker
    calib_perceiver = VisualGatePerceiver(pipeline.gate_pose_net, device='cpu')

    cases = [
        {"seed": 500007, "regime": "small", "pos_sigma": 0.5, "rot_sigma": 5.0, "target_gate": 3, "target_bar": "bottom", "coll_waypoints": [79, 80]},
        {"seed": 500009, "regime": "small", "pos_sigma": 0.5, "rot_sigma": 5.0, "target_gate": 0, "target_bar": "right", "coll_waypoints": [11, 12]},
        {"seed": 500002, "regime": "medium", "pos_sigma": 1.0, "rot_sigma": 15.0, "target_gate": 1, "target_bar": "top", "coll_waypoints": [26, 27]},
    ]

    saved_data = {}

    for c in cases:
        seed = c["seed"]
        orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
            num_gates=5, pos_sigma=c["pos_sigma"], rot_sigma=c["rot_sigma"], perturbation_type='combined', seed=seed
        )
        obs_nom = camera.observe_track(pert, orig_traj, orig)

        # Baseline (Un-augmented Projector)
        base_proj = TrajectoryProjector.centered_for_perception(
            drone_radius=0.15, perception_margin=0.35, enable_collision_avoidance=False
        )
        pipeline._centered_projector = base_proj
        out_base = pipeline.adapt_visual(
            orig_traj, orig, obs_nom, mode='hybrid', perceiver=calib_perceiver,
            use_lead_in=True, use_centered_corridor=True,
        )
        traj_base = out_base.adapted_trajectory
        rep_base = checker.check_trajectory(traj_base, pert)

        # Candidate (Collision-Aware Projector)
        ca_proj = TrajectoryProjector.centered_for_perception(
            drone_radius=0.15, perception_margin=0.35, enable_collision_avoidance=True
        )
        pipeline._centered_projector = ca_proj
        out_ca = pipeline.adapt_visual(
            orig_traj, orig, obs_nom, mode='hybrid', perceiver=calib_perceiver,
            use_lead_in=True, use_centered_corridor=True,
        )
        traj_ca = out_ca.adapted_trajectory
        rep_ca = checker.check_trajectory(traj_ca, pert)

        target_g = pert.gates[c["target_gate"]]
        R_g = target_g.rotation_matrix
        c_g = target_g.position

        loc_base = (R_g.T @ (traj_base.positions - c_g).T).T
        loc_ca = (R_g.T @ (traj_ca.positions - c_g).T).T

        saved_data[str(seed)] = {
            "metadata": c,
            "gate_true_pos": target_g.position.tolist(),
            "gate_true_euler": target_g.euler_angles.tolist(),
            "gate_est_pos": out_base["perception"].estimated_poses[c["target_gate"]][:3].tolist(),
            "gate_est_euler": out_base["perception"].estimated_poses[c["target_gate"]][3:].tolist(),
            "baseline": {
                "collisions": rep_base.gate_collisions,
                "passages": rep_base.gate_passages,
                "is_safe": rep_base.is_safe,
                "gate_pass_rate": rep_base.gate_pass_rate,
                "min_clearance_target_gate": float(rep_base.min_clearances.get(c["target_gate"], 0.0)),
                "sample_waypoints_local": {
                    str(wp): loc_base[wp].tolist() for wp in c["coll_waypoints"]
                },
                "trajectory_positions": traj_base.positions.tolist(),
            },
            "candidate": {
                "collisions": rep_ca.gate_collisions,
                "passages": rep_ca.gate_passages,
                "is_safe": rep_ca.is_safe,
                "gate_pass_rate": rep_ca.gate_pass_rate,
                "min_clearance_target_gate": float(rep_ca.min_clearances.get(c["target_gate"], 0.0)),
                "sample_waypoints_local": {
                    str(wp): loc_ca[wp].tolist() for wp in c["coll_waypoints"]
                },
                "trajectory_positions": traj_ca.positions.tolist(),
            }
        }

    out_file = ROOT / "results" / "collision_aware_failures_reproduction.json"
    out_file.write_text(json.dumps(saved_data, indent=2))
    print(f"[OK] Saved reproduction data to {out_file}")

if __name__ == '__main__':
    record_reproductions()
