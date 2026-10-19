import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import BenchmarkSuite
from core.adaptation_pipeline import AdaptationPipeline
from core.visual_perception import VisualGatePerceiver
from environment.drone_camera import DroneCamera

def run_diag():
    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device='cpu')
    pipeline.load_checkpoints(str(ROOT / 'checkpoints'))
    pipeline.load_visual_perception(str(ROOT / 'checkpoints' / 'gate_pose_net_dronecam.pt'))
    camera = DroneCamera()
    suite = BenchmarkSuite(pipeline, output_dir=str(ROOT / 'results' / '_diag'))
    checker = suite.checker
    calib_perceiver = VisualGatePerceiver(pipeline.gate_pose_net, device='cpu')

    cases = [
        (500007, 'small', 3),
        (500009, 'small', 0),
        (500002, 'medium', 1),
    ]

    for seed, lvl_name, target_gi in cases:
        ps, rs = (0.5, 5.0) if lvl_name == 'small' else (1.0, 15.0)
        orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
            num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type='combined', seed=seed
        )
        obs_nom = camera.observe_track(pert, orig_traj, orig)
        out_nom = pipeline.adapt_visual(
            orig_traj, orig, obs_nom, mode='hybrid', perceiver=calib_perceiver,
            use_lead_in=True, use_centered_corridor=True,
        )
        traj = out_nom.adapted_trajectory
        pos = traj.positions
        gate = pert.gates[target_gi]
        R = gate.rotation_matrix
        local_pos = (R.T @ (pos - gate.position).T).T
        bars = checker._get_gate_bars(gate)
        bar_names = ['Bottom', 'Top', 'Left', 'Right']
        r = checker.drone_radius
        
        print(f"\n=======================================================")
        print(f"=== SEED {seed} ({lvl_name.upper()}) GATE {target_gi} ===")
        print(f"=======================================================")
        print(f"Lead in applied: {out_nom.get('lead_in_applied', False)}")
        print(f"Collocation indices: {out_nom['intermediate'].get('projection_gate_indices')}")
        print(f"Target gate true pose: pos={gate.position.round(3)}, euler={gate.euler_angles.round(3)}")
        p_est = out_nom['perception'].estimated_poses[target_gi]
        print(f"Target gate est pose:  pos={p_est[:3].round(3)}, euler={p_est[3:].round(3)}")
        print(f"Estimation error: pos_err={np.linalg.norm(gate.position - p_est[:3]):.3f} m")

        # Check discrete collisions
        for i, p_loc in enumerate(local_pos):
            for bi, (b_c, b_h) in enumerate(bars):
                diff = p_loc - b_c
                clamped = np.clip(diff, -b_h, b_h)
                dist = np.linalg.norm(diff - clamped)
                if dist <= r:
                    print(f"  [Discrete Col] WP {i}: local={p_loc.round(3)}, bar={bar_names[bi]}, dist={dist:.4f} <= {r}")
                elif dist <= r + 0.15 and abs(p_loc[2]) < 0.8:
                    print(f"  [Near Miss] WP {i}: local={p_loc.round(3)}, bar={bar_names[bi]}, dist={dist:.4f}")
                    
        # Check segment collisions
        for i in range(len(pos) - 1):
            for bi, (b_c, b_h) in enumerate(bars):
                dist = checker._segment_to_box_min_dist(local_pos[i], local_pos[i+1], b_c, b_h)
                if dist <= r:
                    print(f"  [Segment Col] Seg {i}->{i+1}: bar={bar_names[bi]}, min_dist={dist:.4f} <= {r}")
                    print(f"    WP {i}: local={local_pos[i].round(3)}")
                    print(f"    WP {i+1}: local={local_pos[i+1].round(3)}")

        # Also let's check what the trajectory looked like BEFORE lead-in (i.e. straight from projector)
        pre_lead_traj = out_nom['intermediate'].get('projected_trajectory')
        if pre_lead_traj is not None:
            pre_pos = pre_lead_traj.positions
            pre_local = (R.T @ (pre_pos - gate.position).T).T
            print("\n  -- Checking Projected Trajectory (BEFORE lead-in): --")
            for i in range(len(pre_pos) - 1):
                for bi, (b_c, b_h) in enumerate(bars):
                    dist = checker._segment_to_box_min_dist(pre_local[i], pre_local[i+1], b_c, b_h)
                    if dist <= r:
                        print(f"    [Pre-Lead Seg Col] Seg {i}->{i+1}: bar={bar_names[bi]}, min_dist={dist:.4f} <= {r}")

if __name__ == '__main__':
    run_diag()
