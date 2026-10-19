"""
Phase 6 Evaluation: Gate Visibility Under Track Perturbations.

Compares Phase 5 nominal camera observation against Phase 6 bounded gaze search
across small, medium, and large perturbation levels (seeds 500000–500019).

Evaluates:
1. minsnap_replan (Oracle Upper Bound)
2. visual_hybrid (Phase 5 Nominal)
3. visual_hybrid (Phase 6 Gaze Search)
4. visual_full_ml (Phase 5 Nominal)
5. visual_full_ml (Phase 6 Gaze Search)

Saves all artifacts to results/visual_perception/experiment_phase6/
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


def agg_task(results, extra_metrics=None):
    n = len(results)
    d = {
        "n": n,
        "gate_pass_rate": float(np.mean([r.gate_pass_rate for r in results])),
        "complete_lap_success": float(np.mean([r.complete_lap_success for r in results])),
        "collision_rate": float(np.mean([r.has_collision for r in results])),
        "safety_rate": float(np.mean([r.is_safe for r in results])),
        "dynamic_feasibility_rate": float(np.mean([r.is_dynamically_feasible for r in results])),
        "max_velocity": float(np.max([r.max_velocity for r in results])),
        "max_acceleration": float(np.max([r.max_acceleration for r in results])),
        "inference_time_ms_mean": float(np.mean([r.inference_time_ms for r in results])),
        "inference_time_ms_median": float(np.median([r.inference_time_ms for r in results])),
    }
    if extra_metrics:
        d.update(extra_metrics)
    return d


def diagnose_track_run(traj, pert_track, checker, perception=None, total_caps=None):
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

    per_gate_collisions = {gi: bool(gi in rep.gate_collisions) for gi in range(5)}
    per_gate_passed = {gi: bool(gi in rep.gate_passages) for gi in range(5)}
    per_gate_clearances = {gi: float(rep.min_clearances.get(gi, 0.0)) for gi in range(5)}

    diag = {
        "complete_lap_success": bool(rep.gate_pass_rate >= 1.0 and total_colls == 0),
        "first_failure": first_fail_type,
        "first_fail_gate": first_fail_gate,
        "total_collisions": total_colls,
        "colliding_gates": rep.gate_collisions,
        "total_passages": total_passes,
        "passed_gates": rep.gate_passages,
        "per_gate_collisions": per_gate_collisions,
        "per_gate_passed": per_gate_passed,
        "per_gate_clearances": per_gate_clearances,
    }
    if perception is not None:
        diag["per_gate_accepted"] = {gi: bool(perception.accepted[gi]) for gi in range(5)}
        diag["per_gate_fallback"] = {gi: bool(perception.fallback[gi]) for gi in range(5)}
        diag["per_gate_reasons"] = {gi: str(perception.reasons[gi]) for gi in range(5)}
        diag["fallback_rate"] = float(perception.fallback_rate)
    if total_caps is not None:
        diag["total_captures"] = int(total_caps)
    return diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-tracks", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=500000)
    ap.add_argument("--levels", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--out-dir", default="results/visual_perception/experiment_phase6")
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
        "visual_hybrid (Phase 5 Nominal)",
        "visual_hybrid (Phase 6 Search)",
        "visual_full_ml (Phase 5 Nominal)",
        "visual_full_ml (Phase 6 Search)",
    ]

    report = {"config": vars(args), "levels": {}}
    diagnosis_report = {level: {m: [] for m in methods} for level in args.levels}
    paired_report = {level: {} for level in args.levels}

    for level in args.levels:
        ps, rs = LEVELS[level]
        print(f"\n=======================================================")
        print(f"EVALUATING LEVEL: {level.upper()} (pos_sigma={ps}m, rot_sigma={rs}deg)")
        print(f"=======================================================")

        results = {m: [] for m in methods}
        extra_metrics = {m: {} for m in methods}

        vis_counts_nom = []
        vis_counts_search = []
        caps_counts_search = []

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
                diagnose_track_run(gt_traj, pert, checker)
            )

            # Observations: Nominal vs Search
            t_nom = time.perf_counter()
            obs_nom = camera.observe_track(pert, orig_traj, orig, enable_search=False)
            time_obs_nom = (time.perf_counter() - t_nom) * 1000.0

            t_srch = time.perf_counter()
            obs_srch, total_caps = camera.observe_track_with_search(pert, orig_traj, orig)
            time_obs_srch = (time.perf_counter() - t_srch) * 1000.0

            vis_nom = sum(1 for o in obs_nom if DroneCamera.is_gate_visible(o.image)[0])
            vis_srch = sum(1 for o in obs_srch if DroneCamera.is_gate_visible(o.image)[0])
            vis_counts_nom.append(vis_nom)
            vis_counts_search.append(vis_srch)
            caps_counts_search.append(total_caps)

            # 2. visual_hybrid (Phase 5 Nominal)
            t1 = time.perf_counter()
            out_hn = pipeline.adapt_visual(orig_traj, orig, obs_nom, mode="hybrid", use_lead_in=True, use_centered_corridor=True)
            ms_hn = (time.perf_counter() - t1) * 1000.0 + time_obs_nom
            r_hn = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_hn.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_hn
            )
            results["visual_hybrid (Phase 5 Nominal)"].append(r_hn)
            diagnosis_report[level]["visual_hybrid (Phase 5 Nominal)"].append(
                diagnose_track_run(out_hn.adapted_trajectory, pert, checker, perception=out_hn.get("perception"), total_caps=5)
            )

            # 3. visual_hybrid (Phase 6 Search)
            t2 = time.perf_counter()
            out_hs = pipeline.adapt_visual(orig_traj, orig, obs_srch, mode="hybrid", use_lead_in=True, use_centered_corridor=True)
            ms_hs = (time.perf_counter() - t2) * 1000.0 + time_obs_srch
            r_hs = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_hs.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_hs
            )
            results["visual_hybrid (Phase 6 Search)"].append(r_hs)
            diagnosis_report[level]["visual_hybrid (Phase 6 Search)"].append(
                diagnose_track_run(out_hs.adapted_trajectory, pert, checker, perception=out_hs.get("perception"), total_caps=total_caps)
            )

            # 4. visual_full_ml (Phase 5 Nominal)
            t3 = time.perf_counter()
            out_fn = pipeline.adapt_visual(orig_traj, orig, obs_nom, mode="full_ml", use_lead_in=True, use_centered_corridor=True)
            ms_fn = (time.perf_counter() - t3) * 1000.0 + time_obs_nom
            r_fn = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_fn.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_fn
            )
            results["visual_full_ml (Phase 5 Nominal)"].append(r_fn)
            diagnosis_report[level]["visual_full_ml (Phase 5 Nominal)"].append(
                diagnose_track_run(out_fn.adapted_trajectory, pert, checker, perception=out_fn.get("perception"), total_caps=5)
            )

            # 5. visual_full_ml (Phase 6 Search)
            t4 = time.perf_counter()
            out_fs = pipeline.adapt_visual(orig_traj, orig, obs_srch, mode="full_ml", use_lead_in=True, use_centered_corridor=True)
            ms_fs = (time.perf_counter() - t4) * 1000.0 + time_obs_srch
            r_fs = TrajectoryMetrics.evaluate_single(
                adapted_traj=out_fs.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=ms_fs
            )
            results["visual_full_ml (Phase 6 Search)"].append(r_fs)
            diagnosis_report[level]["visual_full_ml (Phase 6 Search)"].append(
                diagnose_track_run(out_fs.adapted_trajectory, pert, checker, perception=out_fs.get("perception"), total_caps=total_caps)
            )

        # Aggregated visibility metrics
        total_gates = args.num_tracks * 5
        vis_rate_nom = float(np.sum(vis_counts_nom)) / total_gates
        vis_rate_srch = float(np.sum(vis_counts_search)) / total_gates
        mean_caps_srch = float(np.mean(caps_counts_search))

        extra_metrics["visual_hybrid (Phase 5 Nominal)"]["visibility_rate"] = vis_rate_nom
        extra_metrics["visual_hybrid (Phase 5 Nominal)"]["mean_captures_per_track"] = 5.0
        extra_metrics["visual_hybrid (Phase 6 Search)"]["visibility_rate"] = vis_rate_srch
        extra_metrics["visual_hybrid (Phase 6 Search)"]["mean_captures_per_track"] = mean_caps_srch

        extra_metrics["visual_full_ml (Phase 5 Nominal)"]["visibility_rate"] = vis_rate_nom
        extra_metrics["visual_full_ml (Phase 5 Nominal)"]["mean_captures_per_track"] = 5.0
        extra_metrics["visual_full_ml (Phase 6 Search)"]["visibility_rate"] = vis_rate_srch
        extra_metrics["visual_full_ml (Phase 6 Search)"]["mean_captures_per_track"] = mean_caps_srch

        report["levels"][level] = {
            m: agg_task(results[m], extra_metrics.get(m, {})) for m in methods
        }

        # Paired track comparison
        succ_hn = np.array([r.complete_lap_success for r in results["visual_hybrid (Phase 5 Nominal)"]], dtype=int)
        succ_hs = np.array([r.complete_lap_success for r in results["visual_hybrid (Phase 6 Search)"]], dtype=int)
        pass_hn = np.array([r.gate_pass_rate for r in results["visual_hybrid (Phase 5 Nominal)"]])
        pass_hs = np.array([r.gate_pass_rate for r in results["visual_hybrid (Phase 6 Search)"]])
        coll_hn = np.array([r.has_collision for r in results["visual_hybrid (Phase 5 Nominal)"]], dtype=int)
        coll_hs = np.array([r.has_collision for r in results["visual_hybrid (Phase 6 Search)"]], dtype=int)

        paired_report[level]["hybrid_search_vs_nominal"] = {
            "lap_success_nominal": float(np.mean(succ_hn)),
            "lap_success_search": float(np.mean(succ_hs)),
            "lap_success_gain": float(np.mean(succ_hs) - np.mean(succ_hn)),
            "pass_rate_nominal": float(np.mean(pass_hn)),
            "pass_rate_search": float(np.mean(pass_hs)),
            "pass_rate_gain": float(np.mean(pass_hs) - np.mean(pass_hn)),
            "collision_rate_nominal": float(np.mean(coll_hn)),
            "collision_rate_search": float(np.mean(coll_hs)),
            "visibility_nominal": vis_rate_nom,
            "visibility_search": vis_rate_srch,
            "visibility_gain": vis_rate_srch - vis_rate_nom,
        }

        print(f"Level {level.upper()} Summary:")
        print(f"  Visibility: Nominal = {vis_rate_nom*100:.1f}%, Search = {vis_rate_srch*100:.1f}%")
        print(f"  Hybrid Complete-Lap: Nominal = {np.mean(succ_hn)*100:.1f}%, Search = {np.mean(succ_hs)*100:.1f}%")
        print(f"  Hybrid Pass Rate:    Nominal = {np.mean(pass_hn)*100:.1f}%, Search = {np.mean(pass_hs)*100:.1f}%")
        print(f"  Hybrid Collisions:   Nominal = {np.mean(coll_hn)*100:.1f}%, Search = {np.mean(coll_hs)*100:.1f}%")
        print(f"  Mean captures per track: {mean_caps_srch:.1f} (nominal=5.0)")

    # Save reports
    with open(out_path / "evaluation.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(out_path / "failure_diagnosis.json", "w") as f:
        json.dump(diagnosis_report, f, indent=2)

    with open(out_path / "paired_comparisons.json", "w") as f:
        json.dump(paired_report, f, indent=2)

    print(f"\n[OK] Phase 6 evaluation complete! Saved all results to {out_path}")


if __name__ == "__main__":
    main()
