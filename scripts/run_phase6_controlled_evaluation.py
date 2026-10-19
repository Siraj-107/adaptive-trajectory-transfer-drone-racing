"""
Phase 6: Controlled Evaluation Script for Collision-Aware Trajectory Optimization.

Compares on identical 20 seeds (500000 - 500019) across Small, Medium, Large:
1. Oracle MinSnap (ground-truth reference)
2. Calibrated Nominal (Baseline without collision awareness)
3. Collision-Aware Nominal (Candidate with SCP collision clearance)
4. Active Search Baseline (Baseline Active Search without collision awareness)
5. Collision-Aware Active Search (Candidate with SCP collision clearance + Active Search)

Saves detailed JSON and summary CSV to results/
"""

import sys
import time
import json
import csv
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import BenchmarkSuite, TrajectoryMetrics
from core.adaptation_pipeline import AdaptationPipeline
from core.visual_perception import VisualGatePerceiver
from core.trajectory_projector import TrajectoryProjector
from environment.drone_camera import DroneCamera

LEVELS = {
    "small": (0.5, 5.0),
    "medium": (1.0, 15.0),
    "large": (2.0, 30.0),
}

def run_evaluation(num_tracks: int = 20, seed_start: int = 500000):
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
    pipeline.load_checkpoints(str(ROOT / "checkpoints"))
    pipeline.load_visual_perception(str(ROOT / "checkpoints" / "gate_pose_net_dronecam.pt"))
    camera = DroneCamera()
    suite = BenchmarkSuite(pipeline, output_dir=str(out_dir / "_bench_phase6"))
    checker = suite.checker
    calib_perceiver = VisualGatePerceiver(pipeline.gate_pose_net, device="cpu")

    # Projectors
    baseline_projector = TrajectoryProjector.centered_for_perception(
        drone_radius=0.15,
        perception_margin=0.35,
        enable_collision_avoidance=False,
    )
    collision_aware_projector = TrajectoryProjector.centered_for_perception(
        drone_radius=0.15,
        perception_margin=0.35,
        enable_collision_avoidance=True,
        obstacle_margin=0.08,
        obstacle_safe_margin=0.18,
        max_scp_iterations=3,
    )

    methods = [
        "oracle_minsnap",
        "calibrated_nominal",
        "collision_aware_nominal",
        "active_search_baseline",
        "collision_aware_active_search",
    ]

    all_results: Dict[str, Any] = {
        "metadata": {
            "num_tracks": num_tracks,
            "seed_start": seed_start,
            "levels": LEVELS,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "levels": {},
    }

    summary_rows = []

    for level_name, (ps, rs) in LEVELS.items():
        print(f"\n=======================================================")
        print(f"=== Level: {level_name.upper()} (pos_sigma={ps}m, rot_sigma={rs}deg) ===")
        print(f"=======================================================")

        raw_level_data = {m: [] for m in methods}

        for k in range(num_tracks):
            seed = seed_start + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type="combined", seed=seed
            )
            obs_nom = camera.observe_track(pert, orig_traj, orig)
            obs_srch, _ = camera.observe_track_with_search(pert, orig_traj, orig)

            # 1. Oracle MinSnap (Ground-Truth reference)
            t0 = time.perf_counter()
            res_oracle = suite.evaluate_case(orig, pert, orig_traj, gt_traj, method="minsnap_replan")
            t_oracle = (time.perf_counter() - t0) * 1000.0
            raw_level_data["oracle_minsnap"].append({
                "seed": seed,
                "res": res_oracle,
                "infeasible": False,
                "time_ms": t_oracle,
            })

            # 2. Calibrated Nominal (Baseline Projector)
            t1 = time.perf_counter()
            pipeline._centered_projector = baseline_projector
            out_base = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode="hybrid", perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            t_base = (time.perf_counter() - t1) * 1000.0
            res_base = TrajectoryMetrics.evaluate_single(
                out_base.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=t_base
            )
            infeas_base = not out_base["intermediate"].get("projection_success", True)
            raw_level_data["calibrated_nominal"].append({
                "seed": seed,
                "res": res_base,
                "infeasible": infeas_base,
                "time_ms": t_base,
            })

            # 3. Collision-Aware Nominal (Candidate Projector)
            t2 = time.perf_counter()
            pipeline._centered_projector = collision_aware_projector
            out_ca = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode="hybrid", perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            t_ca = (time.perf_counter() - t2) * 1000.0
            res_ca = TrajectoryMetrics.evaluate_single(
                out_ca.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=t_ca
            )
            infeas_ca = not out_ca["intermediate"].get("projection_success", True)
            raw_level_data["collision_aware_nominal"].append({
                "seed": seed,
                "res": res_ca,
                "infeasible": infeas_ca,
                "time_ms": t_ca,
            })

            # 4. Active Search Baseline (Baseline Projector)
            t3 = time.perf_counter()
            pipeline._centered_projector = baseline_projector
            out_srch_base = pipeline.adapt_visual(
                orig_traj, orig, obs_srch, mode="hybrid", perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            t_srch_base = (time.perf_counter() - t3) * 1000.0
            res_srch_base = TrajectoryMetrics.evaluate_single(
                out_srch_base.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=t_srch_base
            )
            infeas_srch_base = not out_srch_base["intermediate"].get("projection_success", True)
            raw_level_data["active_search_baseline"].append({
                "seed": seed,
                "res": res_srch_base,
                "infeasible": infeas_srch_base,
                "time_ms": t_srch_base,
            })

            # 5. Collision-Aware Active Search (Candidate Projector)
            t4 = time.perf_counter()
            pipeline._centered_projector = collision_aware_projector
            out_srch_ca = pipeline.adapt_visual(
                orig_traj, orig, obs_srch, mode="hybrid", perceiver=calib_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            t_srch_ca = (time.perf_counter() - t4) * 1000.0
            res_srch_ca = TrajectoryMetrics.evaluate_single(
                out_srch_ca.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=t_srch_ca
            )
            infeas_srch_ca = not out_srch_ca["intermediate"].get("projection_success", True)
            raw_level_data["collision_aware_active_search"].append({
                "seed": seed,
                "res": res_srch_ca,
                "infeasible": infeas_srch_ca,
                "time_ms": t_srch_ca,
            })

        level_summary = {}
        for m in methods:
            items = raw_level_data[m]
            n = len(items)
            lap_count = sum(1 for it in items if it["res"].complete_lap_success)
            col_count = sum(1 for it in items if it["res"].has_collision)
            feas_count = sum(1 for it in items if it["res"].is_dynamically_feasible)
            infeas_count = sum(1 for it in items if it["infeasible"])
            mean_gpr = float(np.mean([it["res"].gate_pass_rate for it in items]))
            mean_time = float(np.mean([it["time_ms"] for it in items]))
            max_v = float(np.max([it["res"].max_velocity for it in items]))
            max_a = float(np.max([it["res"].max_acceleration for it in items]))

            agg = {
                "n": n,
                "lap_success_count": lap_count,
                "lap_success_rate": lap_count / n,
                "collision_count": col_count,
                "collision_rate": col_count / n,
                "gate_pass_rate": mean_gpr,
                "dynamic_feasibility_count": feas_count,
                "dynamic_feasibility_rate": feas_count / n,
                "solver_infeasibility_count": infeas_count,
                "mean_latency_ms": mean_time,
                "max_velocity": max_v,
                "max_acceleration": max_a,
            }
            level_summary[m] = agg

            summary_rows.append({
                "level": level_name,
                "method": m,
                "lap_success_count": f"{lap_count}/{n}",
                "lap_success_pct": f"{lap_count/n*100:.1f}%",
                "collision_count": f"{col_count}/{n}",
                "collision_pct": f"{col_count/n*100:.1f}%",
                "gate_pass_rate_pct": f"{mean_gpr*100:.1f}%",
                "dynamic_feasibility_pct": f"{feas_count/n*100:.1f}%",
                "solver_infeasibility_count": infeas_count,
                "latency_ms": f"{mean_time:.1f}",
            })

            print(f"[{m.upper()}] Lap: {lap_count}/{n} ({lap_count/n*100:.1f}%), "
                  f"Col: {col_count}/{n} ({col_count/n*100:.1f}%), "
                  f"GatePass: {mean_gpr*100:.1f}%, DynFeas: {feas_count/n*100:.1f}%, "
                  f"Infeas: {infeas_count}, Latency: {mean_time:.1f}ms")

        all_results["levels"][level_name] = level_summary

    # Save outputs
    json_path = out_dir / "collision_aware_evaluation_results.json"
    json_path.write_text(json.dumps(all_results, indent=2))
    print(f"\n[OK] Saved results JSON to {json_path}")

    csv_path = out_dir / "collision_aware_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[OK] Saved summary CSV to {csv_path}")

if __name__ == '__main__':
    run_evaluation()
