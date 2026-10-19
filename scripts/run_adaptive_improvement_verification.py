"""
Independent Verification and Evaluation Script for Adaptive Trajectory Improvement.

Compares:
1. Oracle MinSnap (ground-truth perturbed track)
2. Baseline Nominal (Legacy C4 perceiver, no plausibility filter, nominal camera)
3. Calibrated Nominal (D4 dihedral symmetry, calibrated plausibility filter, nominal camera)
4. Calibrated Active Search (D4 dihedral symmetry, calibrated plausibility filter, active multi-view search)

Saves all artifacts to results/visual_perception/experiment_adaptive_verification/
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from evaluation.benchmark import BenchmarkSuite, TrajectoryMetrics
from core.adaptation_pipeline import AdaptationPipeline
from core.visual_perception import (
    VisualGatePerceiver,
    rotation_geodesic_deg,
    normal_error_deg,
    _C4_SPINS,
)
from environment.drone_camera import DroneCamera
from core.trajectory_projector import TrajectoryProjector

LEVELS = {
    "small": (0.5, 5.0),
    "medium": (1.0, 15.0),
    "large": (2.0, 30.0),
}


class LegacyC4Perceiver(VisualGatePerceiver):
    """Legacy perceiver from Phase 5 using C4 spins and no plausibility filter."""

    def __init__(self, gate_pose_net, device=None):
        super().__init__(
            gate_pose_net,
            device=device,
            enable_plausibility_filter=False,
        )

    def camera_pose_to_world(self, pose_cam, obs, prior_R=None):
        R_cam = obs.R_cam
        pos_w = obs.cam_pos + R_cam.T @ pose_cam[:3]
        R_rel = Rotation.from_euler("xyz", pose_cam[3:6]).as_matrix()
        R_gate_w = R_cam.T @ R_rel
        if prior_R is not None:
            # Only evaluate C4 spins (cannot resolve Necker 180 deg normal flips)
            best = min(_C4_SPINS, key=lambda S: rotation_geodesic_deg(R_gate_w @ S, prior_R))
            R_gate_w = R_gate_w @ best
        euler_w = Rotation.from_matrix(R_gate_w).as_euler("xyz")
        return np.concatenate([pos_w, euler_w])


def run_verification_experiments(num_tracks: int = 20, seed_start: int = 500000):
    out_dir = ROOT / "results" / "visual_perception" / "experiment_adaptive_verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
    pipeline.load_checkpoints(str(ROOT / "checkpoints"))
    pipeline.load_visual_perception(str(ROOT / "checkpoints" / "gate_pose_net_dronecam.pt"))
    camera = DroneCamera()
    suite = BenchmarkSuite(pipeline, output_dir=str(out_dir / "_bench"))
    checker = suite.checker

    legacy_perceiver = LegacyC4Perceiver(pipeline.gate_pose_net, device="cpu")
    # Calibrated perceiver uses default parameters (max_displacement=6.0m, max_rotation=90deg, margin=2.5m)
    calibrated_perceiver = VisualGatePerceiver(pipeline.gate_pose_net, device="cpu")

    results: Dict[str, Any] = {
        "metadata": {
            "num_tracks": num_tracks,
            "seed_start": seed_start,
            "levels": LEVELS,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "levels": {},
    }

    for level_name, (ps, rs) in LEVELS.items():
        print(f"\n================ Running level: {level_name.upper()} (pos_sigma={ps}m, rot_sigma={rs}deg) ================")
        level_results = {
            "oracle_minsnap": [],
            "baseline_nominal": [],
            "calibrated_nominal": [],
            "calibrated_active_search": [],
        }
        perception_stats = {
            "baseline": {"normal_err": [], "geodesic_err": [], "fallback_rate": [], "necker_flips": 0},
            "calibrated": {"normal_err": [], "geodesic_err": [], "fallback_rate": [], "plausibility_rejections": 0},
            "search": {"normal_err": [], "geodesic_err": [], "fallback_rate": [], "search_invocations": 0, "search_captures": []},
        }

        for k in range(num_tracks):
            seed = seed_start + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type="combined", seed=seed
            )

            # 1. Oracle MinSnap (Ground-Truth Track)
            t0 = time.perf_counter()
            res_oracle = suite.evaluate_case(orig, pert, orig_traj, gt_traj, method="minsnap_replan")
            level_results["oracle_minsnap"].append(res_oracle)

            # 2. Baseline Nominal (Legacy C4 Perceiver, Nominal Viewpoints)
            obs_nom = camera.observe_track(pert, orig_traj, orig)
            t1 = time.perf_counter()
            out_base = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode="hybrid", perceiver=legacy_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            base_ms = (time.perf_counter() - t1) * 1000.0
            res_base = TrajectoryMetrics.evaluate_single(
                out_base.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=base_ms
            )
            level_results["baseline_nominal"].append(res_base)

            # Record baseline perception stats
            p_base = out_base["perception"]
            perception_stats["baseline"]["fallback_rate"].append(p_base.fallback_rate)
            for gi, g in enumerate(pert.gates):
                Re = Rotation.from_euler("xyz", p_base.estimated_poses[gi][3:]).as_matrix()
                norm_err = normal_error_deg(Re, g.rotation_matrix)
                geo_err = rotation_geodesic_deg(Re, g.rotation_matrix)
                perception_stats["baseline"]["normal_err"].append(norm_err)
                perception_stats["baseline"]["geodesic_err"].append(geo_err)
                if np.dot(Re[:, 2], g.rotation_matrix[:, 2]) < 0:
                    perception_stats["baseline"]["necker_flips"] += 1

            # 3. Calibrated Nominal (D4 Canonicalization + Calibrated Plausibility Filter, Nominal Viewpoints)
            t2 = time.perf_counter()
            out_calib = pipeline.adapt_visual(
                orig_traj, orig, obs_nom, mode="hybrid", perceiver=calibrated_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            calib_ms = (time.perf_counter() - t2) * 1000.0
            res_calib = TrajectoryMetrics.evaluate_single(
                out_calib.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=calib_ms
            )
            level_results["calibrated_nominal"].append(res_calib)

            p_calib = out_calib["perception"]
            perception_stats["calibrated"]["fallback_rate"].append(p_calib.fallback_rate)
            for gi, g in enumerate(pert.gates):
                Re = Rotation.from_euler("xyz", p_calib.estimated_poses[gi][3:]).as_matrix()
                perception_stats["calibrated"]["normal_err"].append(normal_error_deg(Re, g.rotation_matrix))
                perception_stats["calibrated"]["geodesic_err"].append(rotation_geodesic_deg(Re, g.rotation_matrix))
                if "plausibility" in p_calib.reasons[gi]:
                    perception_stats["calibrated"]["plausibility_rejections"] += 1

            # 4. Calibrated Active Search (D4 + Calibrated Plausibility Filter + Active Multi-View Search)
            t3 = time.perf_counter()
            obs_srch, total_captures = camera.observe_track_with_search(pert, orig_traj, orig)
            out_srch = pipeline.adapt_visual(
                orig_traj, orig, obs_srch, mode="hybrid", perceiver=calibrated_perceiver,
                use_lead_in=True, use_centered_corridor=True,
            )
            srch_ms = (time.perf_counter() - t3) * 1000.0
            res_srch = TrajectoryMetrics.evaluate_single(
                out_srch.adapted_trajectory, gt_traj, pert, checker, inference_time_ms=srch_ms
            )
            level_results["calibrated_active_search"].append(res_srch)

            p_srch = out_srch["perception"]
            perception_stats["search"]["fallback_rate"].append(p_srch.fallback_rate)
            perception_stats["search"]["search_invocations"] += 1 if total_captures > 5 else 0
            perception_stats["search"]["search_captures"].append(total_captures)
            for gi, g in enumerate(pert.gates):
                Re = Rotation.from_euler("xyz", p_srch.estimated_poses[gi][3:]).as_matrix()
                perception_stats["search"]["normal_err"].append(normal_error_deg(Re, g.rotation_matrix))
                perception_stats["search"]["geodesic_err"].append(rotation_geodesic_deg(Re, g.rotation_matrix))

        # Aggregate task metrics
        agg = {}
        for method_name, method_res in level_results.items():
            agg[method_name] = {
                "n": len(method_res),
                "gate_pass_rate": float(np.mean([r.gate_pass_rate for r in method_res])),
                "complete_lap_success": float(np.mean([r.complete_lap_success for r in method_res])),
                "collision_rate": float(np.mean([r.has_collision for r in method_res])),
                "safety_rate": float(np.mean([r.is_safe for r in method_res])),
                "dynamic_feasibility_rate": float(np.mean([r.is_dynamically_feasible for r in method_res])),
                "max_velocity": float(np.max([r.max_velocity for r in method_res])),
                "max_acceleration": float(np.max([r.max_acceleration for r in method_res])),
                "mean_time_ms": float(np.mean([r.inference_time_ms for r in method_res])),
            }

        perc_summary = {
            "baseline": {
                "mean_normal_err_deg": float(np.mean(perception_stats["baseline"]["normal_err"])),
                "mean_geodesic_err_deg": float(np.mean(perception_stats["baseline"]["geodesic_err"])),
                "mean_fallback_rate": float(np.mean(perception_stats["baseline"]["fallback_rate"])),
                "total_necker_normal_inversions": perception_stats["baseline"]["necker_flips"],
            },
            "calibrated": {
                "mean_normal_err_deg": float(np.mean(perception_stats["calibrated"]["normal_err"])),
                "mean_geodesic_err_deg": float(np.mean(perception_stats["calibrated"]["geodesic_err"])),
                "mean_fallback_rate": float(np.mean(perception_stats["calibrated"]["fallback_rate"])),
                "total_plausibility_rejections": perception_stats["calibrated"]["plausibility_rejections"],
            },
            "search": {
                "mean_normal_err_deg": float(np.mean(perception_stats["search"]["normal_err"])),
                "mean_geodesic_err_deg": float(np.mean(perception_stats["search"]["geodesic_err"])),
                "mean_fallback_rate": float(np.mean(perception_stats["search"]["fallback_rate"])),
                "mean_camera_captures": float(np.mean(perception_stats["search"]["search_captures"])),
                "search_invocations": perception_stats["search"]["search_invocations"],
            },
        }

        results["levels"][level_name] = {
            "task_metrics": agg,
            "perception_metrics": perc_summary,
        }

        print(f"\n--- Summary Table for {level_name.upper()} ---")
        print(f"{'Method':<26} | {'Lap Succ':>9} | {'Gate Pass':>9} | {'Collision':>9} | {'Safe':>6} | {'Dyn OK':>6} | {'Time (ms)':>9}")
        print("-" * 89)
        for m, s in agg.items():
            print(f"{m:<26} | {s['complete_lap_success']:>9.1%} | {s['gate_pass_rate']:>9.1%} | {s['collision_rate']:>9.1%} | {s['safety_rate']:>6.1%} | {s['dynamic_feasibility_rate']:>6.1%} | {s['mean_time_ms']:>9.1f}")
        print(f"Perception: Baseline normal err = {perc_summary['baseline']['mean_normal_err_deg']:.1f} deg ({perc_summary['baseline']['total_necker_normal_inversions']} Necker flips)")
        print(f"            Calibrated normal err = {perc_summary['calibrated']['mean_normal_err_deg']:.1f} deg ({perc_summary['calibrated']['total_plausibility_rejections']} plausibility rejections)")
        print(f"            Search fallback rate = {perc_summary['search']['mean_fallback_rate']:.1%} (captures: {perc_summary['search']['mean_camera_captures']:.1f})")

    # Save JSON results
    json_path = out_dir / "evaluation_results.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults successfully written to: {json_path}")

    # Generate CSV summary
    csv_path = out_dir / "comparison_summary.csv"
    with open(csv_path, "w") as f:
        f.write("level,method,complete_lap_success,gate_pass_rate,collision_rate,safety_rate,dyn_feasibility,mean_time_ms\n")
        for lvl, data in results["levels"].items():
            for m, s in data["task_metrics"].items():
                f.write(f"{lvl},{m},{s['complete_lap_success']:.4f},{s['gate_pass_rate']:.4f},{s['collision_rate']:.4f},{s['safety_rate']:.4f},{s['dynamic_feasibility_rate']:.4f},{s['mean_time_ms']:.2f}\n")
    print(f"Summary CSV written to: {csv_path}")

    return results


if __name__ == "__main__":
    run_verification_experiments()
