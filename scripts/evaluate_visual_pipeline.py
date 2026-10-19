#!/usr/bin/env python3
"""
Fair evaluation of camera-based adaptation on identical held-out perturbed tracks.

Per case (same orig track / perturbed track / previous trajectory for every method):
  GROUND-TRUTH-POSE methods (upper-bound references; read the true current track):
      replay, geometric_only, gt_displacement, hybrid, full_ml, minsnap_replan
  VISUAL methods (plan ONLY from drone-camera images, prior = previous race):
      visual_geometric_only, visual_hybrid, visual_full_ml, visual_no_refiner
  CONTROL:
      control_no_images  (perception pipeline with every image missing -> all
                          gates fall back to the previous pose; shows what the
                          images add)

All trajectories are scored against the TRUE perturbed track with the same
CollisionChecker / TrajectoryMetrics. Perception accuracy, task metrics and
latency are reported separately.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.adaptation_pipeline import AdaptationPipeline
from core.visual_perception import (
    VisualGatePerceiver, rotation_geodesic_deg, symmetric_rotation_error_deg, normal_error_deg,
)
from environment.drone_camera import DroneCamera
from evaluation.benchmark import BenchmarkSuite
from evaluation.metrics import TrajectoryMetrics

LEVELS = {"small": (0.5, 5.0), "medium": (1.0, 15.0), "large": (2.0, 30.0)}
GT_METHODS = ["replay", "geometric_only", "gt_displacement", "hybrid", "full_ml", "minsnap_replan"]
VISUAL_METHODS = ["visual_geometric_only", "visual_hybrid", "visual_full_ml", "visual_no_refiner"]
CONTROL = "control_no_images"


def perception_errors(est_poses, true_track, prior_track, accepted):
    rows = []
    for gi, g in enumerate(true_track.gates):
        Re = Rotation.from_euler("xyz", est_poses[gi][3:]).as_matrix()
        rows.append({
            "accepted": bool(accepted[gi]),
            "pos_err": float(np.linalg.norm(est_poses[gi][:3] - g.position)),
            "prior_pos_err": float(np.linalg.norm(prior_track.gates[gi].position - g.position)),
            "normal_err_deg": normal_error_deg(Re, g.rotation_matrix),
            "sym_rot_err_deg": symmetric_rotation_error_deg(Re, g.rotation_matrix),
            "raw_rot_err_deg": rotation_geodesic_deg(Re, g.rotation_matrix),
            "prior_normal_err_deg": normal_error_deg(prior_track.gates[gi].rotation_matrix, g.rotation_matrix),
        })
    return rows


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
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-tracks", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=500000)
    ap.add_argument("--levels", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--visual-ckpt", default="checkpoints/gate_pose_net_dronecam.pt")
    ap.add_argument("--out", default="results/visual_perception/evaluation.json")
    args = ap.parse_args()

    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
    pipeline.load_checkpoints(str(ROOT / "checkpoints"))
    suite = BenchmarkSuite(pipeline, output_dir=str(ROOT / "results/visual_perception/_bench"))
    pipeline.load_visual_perception(str(ROOT / args.visual_ckpt))   # after GT-pipeline models
    camera = DroneCamera()
    checker = suite.checker

    report = {"config": vars(args), "levels": {}}
    for level in args.levels:
        ps, rs = LEVELS[level]
        task = {m: [] for m in GT_METHODS + VISUAL_METHODS + [CONTROL]}
        lat = {m: [] for m in VISUAL_METHODS + [CONTROL]}
        cam_ms, per_ms = [], []
        perc_rows, fallback_counts = [], []
        for k in range(args.num_tracks):
            seed = args.seed_start + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type="combined", seed=seed)

            # --- ground-truth-pose references ---
            for m in GT_METHODS:
                task[m].append(suite.evaluate_case(orig, pert, orig_traj, gt_traj, method=m))

            # --- drone camera -> perception -> adaptation ---
            t0 = time.perf_counter()
            obs = camera.observe_track(pert, orig_traj, orig)         # pert only feeds the renderer
            cam_ms.append((time.perf_counter() - t0) * 1000.0)

            for m in VISUAL_METHODS:
                t1 = time.perf_counter()
                out = pipeline.adapt_visual(orig_traj, orig, obs, mode=m.replace("visual_", ""))
                total_ms = (time.perf_counter() - t1) * 1000.0
                assert out["ground_truth_used"] is False
                task[m].append(TrajectoryMetrics.evaluate_single(
                    adapted_traj=out.adapted_trajectory, gt_traj=gt_traj, track=pert,
                    checker=checker, inference_time_ms=total_ms))
                lat[m].append(total_ms)
                if m == "visual_full_ml":
                    perc = out["perception"]
                    per_ms.append(perc.latency_ms)
                    perc_rows += perception_errors(perc.estimated_poses, pert, orig, perc.accepted)
                    fallback_counts.append(perc.fallback_rate)

            # --- control: images withheld ---
            blank = [type(o)(gate_index=o.gate_index, image=None, cam_pos=o.cam_pos,
                             cam_forward=o.cam_forward) for o in obs]
            t1 = time.perf_counter()
            out = pipeline.adapt_visual(orig_traj, orig, blank, mode="full_ml")
            total_ms = (time.perf_counter() - t1) * 1000.0
            task[CONTROL].append(TrajectoryMetrics.evaluate_single(
                adapted_traj=out.adapted_trajectory, gt_traj=gt_traj, track=pert,
                checker=checker, inference_time_ms=total_ms))
            lat[CONTROL].append(total_ms)

        acc = [r for r in perc_rows if r["accepted"]]
        report["levels"][level] = {
            "perception": {
                "gates": len(perc_rows),
                "accepted_rate": float(np.mean([r["accepted"] for r in perc_rows])),
                "fallback_rate": float(np.mean(fallback_counts)),
                "pos_err_mean_m": float(np.mean([r["pos_err"] for r in perc_rows])),
                "pos_err_median_m": float(np.median([r["pos_err"] for r in perc_rows])),
                "prior_only_pos_err_mean_m": float(np.mean([r["prior_pos_err"] for r in perc_rows])),
                "normal_err_mean_deg": float(np.mean([r["normal_err_deg"] for r in perc_rows])),
                "prior_only_normal_err_mean_deg": float(np.mean([r["prior_normal_err_deg"] for r in perc_rows])),
                "sym_rot_err_mean_deg": float(np.mean([r["sym_rot_err_deg"] for r in perc_rows])),
                "raw_rot_err_mean_deg": float(np.mean([r["raw_rot_err_deg"] for r in perc_rows])),
                "pos_err_mean_m_accepted_only": float(np.mean([r["pos_err"] for r in acc])) if acc else None,
            },
            "task": {m: agg_task(v) for m, v in task.items()},
            "latency_ms": {
                "camera_render_per_track": float(np.mean(cam_ms)),
                "perception_per_track": float(np.mean(per_ms)),
                **{f"{m}_total_adapt": float(np.mean(v)) for m, v in lat.items()},
                **{f"{m}_gt_pose": float(np.mean([r.inference_time_ms for r in task[m]]))
                   for m in GT_METHODS},
            },
        }
        print(f"[{level}] done ({args.num_tracks} tracks)")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    for level, d in report["levels"].items():
        p = d["perception"]
        print(f"\n=== {level} (pos sigma {LEVELS[level][0]} m, rot sigma {LEVELS[level][1]} deg) ===")
        print(f"Perception: accepted {p['accepted_rate']:.0%} | pos err {p['pos_err_mean_m']:.2f} m "
              f"(prior-only {p['prior_only_pos_err_mean_m']:.2f} m) | normal err {p['normal_err_mean_deg']:.1f} deg "
              f"(prior-only {p['prior_only_normal_err_mean_deg']:.1f}) | sym-rot {p['sym_rot_err_mean_deg']:.1f} deg")
        print(f"{'method':<24}{'gate_pass':>10}{'lap_succ':>10}{'collision':>11}{'safe':>7}{'dyn_ok':>8}{'vmax':>7}{'amax':>7}")
        for m, t in d["task"].items():
            print(f"{m:<24}{t['gate_pass_rate']:>10.1%}{t['complete_lap_success']:>10.1%}"
                  f"{t['collision_rate']:>11.1%}{t['safety_rate']:>7.0%}{t['dynamic_feasibility_rate']:>8.0%}"
                  f"{t['max_velocity']:>7.2f}{t['max_acceleration']:>7.2f}")
        L = d["latency_ms"]
        print(f"Latency ms: camera {L['camera_render_per_track']:.0f} | perception {L['perception_per_track']:.0f} "
              f"| visual_full_ml total adapt {L['visual_full_ml_total_adapt']:.0f}")


if __name__ == "__main__":
    main()
