"""
Evaluate the dedicated Gate 0 lead-in trajectory experiment.

Runs on seeds 500000–500019 across small, medium, and large perturbation levels.
Compares:
- minsnap_replan (Oracle Upper Bound)
- visual_full_ml (Baseline, without lead-in)
- visual_full_ml (Lead-In, with dedicated Gate 0 lead-in)
- visual_hybrid (Baseline, without lead-in)
- visual_hybrid (Lead-In, with dedicated Gate 0 lead-in)

Saves all outputs to results/visual_perception/experiment_leadin/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from environment.drone_camera import DroneCamera
from evaluation.benchmark import BenchmarkSuite
from evaluation.metrics import TrajectoryMetrics

LEVELS = {"small": (0.5, 5.0), "medium": (1.0, 15.0), "large": (2.0, 30.0)}


def agg_task(results):
    n = len(results)
    return {
        "n": n,
        "gate_pass_rate": float(np.mean([r.gate_pass_rate for r in results])),
        "complete_lap_success": float(np.mean([r.complete_lap_success for r in results])),
        "collision_rate": float(np.mean([r.has_collision for r in results])),
        "safety_rate": float(np.mean([r.is_safe for r in results])),
        "dynamic_feasibility_rate": float(np.mean([r.is_dynamically_feasible for r in results])),
        "max_velocity": float(np.max([r.max_velocity for r in results])),
        "max_acceleration": float(np.max([r.max_acceleration for r in results])),
        "inference_time_ms_mean": float(np.mean([r.inference_time_ms for r in results])),
    }


def diagnose_track_run(traj, pert_track, checker, est_poses):
    rep = checker.check_trajectory(traj, pert_track)
    total_colls = len(rep.gate_collisions)
    total_passes = len(rep.gate_passages)

    first_fail_type = None
    first_fail_gate = None

    for gi, g in enumerate(pert_track.gates):
        has_coll = (gi in rep.gate_collisions)
        has_pass = (gi in rep.gate_passages)
        if has_coll or not has_pass:
            first_fail_gate = gi
            first_fail_type = "collision" if has_coll else "missed_passage"
            break

    return {
        "complete_lap_success": bool(rep.gate_pass_rate >= 1.0 and total_colls == 0),
        "first_failure": first_fail_type,
        "first_fail_gate": first_fail_gate,
        "total_collisions": total_colls,
        "colliding_gates": rep.gate_collisions,
        "total_passages": total_passes,
        "passed_gates": rep.gate_passages,
        "gate0_clearance_m": float(rep.min_clearances.get(0, 0.0)),
        "gate0_collision": bool(0 in rep.gate_collisions),
        "gate0_passed": bool(0 in rep.gate_passages),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-tracks", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=500000)
    ap.add_argument("--levels", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--out-dir", default="results/visual_perception/experiment_leadin")
    args = ap.parse_args()

    out_path = ROOT / args.out_dir
    out_path.mkdir(parents=True, exist_ok=True)

    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
    pipeline.load_checkpoints(str(ROOT / "checkpoints"))
    pipeline.load_visual_perception(str(ROOT / "checkpoints/gate_pose_net_dronecam.pt"))
    suite = BenchmarkSuite(pipeline, output_dir=str(out_path / "_bench"))
    camera = DroneCamera()
    checker = suite.checker

    methods = [
        "minsnap_replan (Oracle)",
        "visual_full_ml (Baseline)",
        "visual_full_ml (Lead-In)",
        "visual_hybrid (Baseline)",
        "visual_hybrid (Lead-In)",
    ]

    report = {"config": vars(args), "levels": {}}
    diagnosis_report = {level: {m: [] for m in methods} for level in args.levels}

    for level in args.levels:
        ps, rs = LEVELS[level]
        print(f"\n=======================================================")
        print(f"RUNNING LEVEL: {level.upper()} (pos_sigma={ps}m, rot_sigma={rs}deg)")
        print(f"=======================================================")

        results = {m: [] for m in methods}

        for k in range(args.num_tracks):
            seed = args.seed_start + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type="combined", seed=seed
            )

            # 1. Oracle MinSnap
            t0 = time.perf_counter()
            res_oracle = suite.evaluate_case(orig, pert, orig_traj, gt_traj, method="minsnap_replan")
            results["minsnap_replan (Oracle)"].append(res_oracle)
            diagnosis_report[level]["minsnap_replan (Oracle)"].append(
                diagnose_track_run(gt_traj, pert, checker, None)
            )

            # Camera observations
            obs = camera.observe_track(pert, orig_traj, orig)

            # 2. visual_full_ml (Baseline)
            t1 = time.perf_counter()
            out_fml_base = pipeline.adapt_visual(orig_traj, orig, obs, mode="full_ml", use_lead_in=False)
            ms_fml_base = (time.perf_counter() - t1) * 1000.0
            r_fml_base = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_fml_base.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_fml_base
            )
            results["visual_full_ml (Baseline)"].append(r_fml_base)
            diagnosis_report[level]["visual_full_ml (Baseline)"].append(
                diagnose_track_run(out_fml_base.adapted_trajectory, pert, checker, out_fml_base["perception"].estimated_poses)
            )

            # 3. visual_full_ml (Lead-In)
            t2 = time.perf_counter()
            out_fml_lead = pipeline.adapt_visual(orig_traj, orig, obs, mode="full_ml", use_lead_in=True)
            ms_fml_lead = (time.perf_counter() - t2) * 1000.0
            r_fml_lead = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_fml_lead.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_fml_lead
            )
            results["visual_full_ml (Lead-In)"].append(r_fml_lead)
            diagnosis_report[level]["visual_full_ml (Lead-In)"].append(
                diagnose_track_run(out_fml_lead.adapted_trajectory, pert, checker, out_fml_lead["perception"].estimated_poses)
            )

            # 4. visual_hybrid (Baseline)
            t3 = time.perf_counter()
            out_hyb_base = pipeline.adapt_visual(orig_traj, orig, obs, mode="hybrid", use_lead_in=False)
            ms_hyb_base = (time.perf_counter() - t3) * 1000.0
            r_hyb_base = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_hyb_base.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_hyb_base
            )
            results["visual_hybrid (Baseline)"].append(r_hyb_base)
            diagnosis_report[level]["visual_hybrid (Baseline)"].append(
                diagnose_track_run(out_hyb_base.adapted_trajectory, pert, checker, out_hyb_base["perception"].estimated_poses)
            )

            # 5. visual_hybrid (Lead-In)
            t4 = time.perf_counter()
            out_hyb_lead = pipeline.adapt_visual(orig_traj, orig, obs, mode="hybrid", use_lead_in=True)
            ms_hyb_lead = (time.perf_counter() - t4) * 1000.0
            r_hyb_lead = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_hyb_lead.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_hyb_lead
            )
            results["visual_hybrid (Lead-In)"].append(r_hyb_lead)
            diagnosis_report[level]["visual_hybrid (Lead-In)"].append(
                diagnose_track_run(out_hyb_lead.adapted_trajectory, pert, checker, out_hyb_lead["perception"].estimated_poses)
            )

        report["levels"][level] = {m: agg_task(results[m]) for m in methods}

        # Print summary for this level
        print(f"\nResults for {level.upper()}:")
        print(f"{'Method':<28}{'PassRate':>10}{'LapSucc':>10}{'CollRate':>10}{'v_max':>8}{'a_max':>8}{'Latency':>9}")
        for m in methods:
            t = report["levels"][level][m]
            print(f"{m:<28}{t['gate_pass_rate']:>10.1%}{t['complete_lap_success']:>10.1%}{t['collision_rate']:>10.1%}"
                  f"{t['max_velocity']:>8.2f}{t['max_acceleration']:>8.2f}{t['inference_time_ms_mean']:>8.1f}ms")

    # Save reports
    eval_file = out_path / "evaluation.json"
    eval_file.write_text(json.dumps(report, indent=2))

    diag_file = out_path / "failure_diagnosis.json"
    diag_file.write_text(json.dumps(diagnosis_report, indent=2))

    print(f"\n[DONE] Saved evaluation to {eval_file}")
    print(f"[DONE] Saved failure diagnosis to {diag_file}")


if __name__ == "__main__":
    main()
