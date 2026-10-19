#!/usr/bin/env python3
"""
Diagnostic script for Phase 2 failure analysis:
Diagnose why visual methods and ground-truth baselines have low complete-lap success.
Records for every track and method:
1. First failure type (missed passage, collision, dynamic limit)
2. Gate index where failure occurred
3. Estimated vs true gate pose error (translation & rotation)
4. Trajectory crossing point relative to gate center in gate frame
5. Collision distance to bar
"""

import sys
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from environment.drone_camera import DroneCamera
from environment.trajectory import MinSnapTrajectoryGenerator
from evaluation.benchmark import BenchmarkSuite
from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from scipy.spatial.transform import Rotation


def diagnose_failures(num_tracks=20, seed_start=500000, levels=["small", "medium", "large"]):
    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100, device="cpu")
    pipeline.load_checkpoints(str(ROOT / "checkpoints"))
    suite = BenchmarkSuite(pipeline, output_dir=str(ROOT / "results/visual_perception/_bench_diag"))
    pipeline.load_visual_perception(str(ROOT / "checkpoints/gate_pose_net_dronecam.pt"))
    camera = DroneCamera()
    checker = suite.checker

    LEVEL_PARAMS = {"small": (0.5, 5.0), "medium": (1.0, 15.0), "large": (2.0, 30.0)}
    METHODS_TO_DIAGNOSE = ["geometric_only", "minsnap_replan", "visual_geometric_only", "visual_full_ml", "visual_hybrid"]

    full_diag = {}

    for level in levels:
        ps, rs = LEVEL_PARAMS[level]
        level_diag = {m: [] for m in METHODS_TO_DIAGNOSE}

        for k in range(num_tracks):
            seed = seed_start + k
            orig, pert, orig_traj, gt_traj = suite.generate_eval_case(
                num_gates=5, pos_sigma=ps, rot_sigma=rs, perturbation_type="combined", seed=seed
            )

            # Generate visual observations
            obs = camera.observe_track(pert, orig_traj, orig)

            for m in METHODS_TO_DIAGNOSE:
                if m.startswith("visual_"):
                    mode = m.replace("visual_", "")
                    out = pipeline.adapt_visual(orig_traj, orig, obs, mode=mode)
                    adapted_traj = out.adapted_trajectory
                    perception = out["perception"]
                    est_poses = perception.estimated_poses
                elif m == "minsnap_replan":
                    gen = MinSnapTrajectoryGenerator(
                        max_velocity=pipeline.max_velocity,
                        max_acceleration=pipeline.max_acceleration,
                        num_waypoints=pipeline.num_waypoints,
                    )
                    raw_replan = gen.generate_trajectory(pert, num_waypoints=pipeline.num_waypoints)
                    if pipeline.projector is not None:
                        proj_res = pipeline.projector.project(raw_replan, pert)
                        if proj_res.success:
                            raw_replan = proj_res.trajectory
                    adapted_traj, _ = raw_replan.enforce_dynamic_limits(
                        max_velocity=pipeline.max_velocity,
                        max_acceleration=pipeline.max_acceleration,
                    )
                    est_poses = pert.to_pose_array()  # oracle
                elif m == "geometric_only":
                    out = pipeline.adapt(
                        previous_trajectory=orig_traj,
                        previous_track=orig,
                        current_track=pert,
                        mode="geometric_only"
                    )
                    adapted_traj = out.adapted_trajectory
                    est_poses = pert.to_pose_array()  # oracle

                # Check detailed safety report
                report = checker.check_trajectory(adapted_traj, pert)
                passages = checker.check_gate_passages(adapted_traj.positions, pert)
                collisions = checker.check_gate_collisions(adapted_traj.positions, pert)

                # Determine first failure
                first_failure = None
                first_fail_gate = None
                first_fail_details = {}

                # Check each gate in chronological race order
                for gi, gate in enumerate(pert.gates):
                    has_col = gi in collisions
                    has_pass = gi in passages

                    # Compute gate crossing point in gate local frame if crossed
                    R = gate.rotation_matrix
                    local_crossing = None
                    crossing_denom = None
                    for i in range(len(adapted_traj.positions) - 1):
                        p0 = adapted_traj.positions[i]
                        p1 = adapted_traj.positions[i + 1]
                        ray = p1 - p0
                        denom = np.dot(gate.normal, ray)
                        if abs(denom) > 1e-8:
                            t = np.dot(gate.normal, gate.position - p0) / denom
                            if -1e-6 <= t <= 1.0 + 1e-6:
                                hit = p0 + t * ray
                                local_hit = R.T @ (hit - gate.position)
                                local_crossing = local_hit.tolist()
                                crossing_denom = float(denom)
                                break

                    # Gate pose estimation error
                    est_p = est_poses[gi][:3]
                    est_R = Rotation.from_euler("xyz", est_poses[gi][3:]).as_matrix()
                    pos_err = float(np.linalg.norm(est_p - gate.position))
                    rot_err = float(np.degrees(np.arccos(np.clip((np.trace(est_R.T @ R) - 1) / 2, -1, 1))))

                    # Minimum clearance to this gate
                    clearance = report.min_clearances.get(gi, None)

                    gate_info = {
                        "gate_idx": gi,
                        "has_collision": has_col,
                        "has_passage": has_pass,
                        "clearance_m": float(clearance) if clearance is not None else None,
                        "pos_err_m": pos_err,
                        "rot_err_deg": rot_err,
                        "local_crossing": local_crossing,
                        "crossing_forward": bool(crossing_denom > 0) if crossing_denom is not None else None
                    }

                    if (has_col or not has_pass) and first_failure is None:
                        first_failure = "collision" if has_col else "missed_passage"
                        first_fail_gate = gi
                        first_fail_details = gate_info

                level_diag[m].append({
                    "track_idx": k,
                    "seed": seed,
                    "complete_lap_success": bool(len(collisions) == 0 and len(passages) == pert.num_gates),
                    "first_failure": first_failure,
                    "first_fail_gate": first_fail_gate,
                    "first_fail_details": first_fail_details,
                    "total_collisions": len(collisions),
                    "colliding_gates": collisions,
                    "total_passages": len(passages),
                    "passed_gates": passages
                })

        full_diag[level] = level_diag

    out_path = ROOT / "results/visual_perception/failure_diagnosis.json"
    out_path.write_text(json.dumps(full_diag, indent=2))
    print(f"Saved diagnosis to {out_path}")

    # Print summary of failure causes
    print("\n" + "=" * 80)
    print("FAILURE CAUSE SUMMARY")
    print("=" * 80)
    for level, methods in full_diag.items():
        print(f"\n--- LEVEL: {level} ---")
        for m, tracks in methods.items():
            succ = sum(1 for t in tracks if t["complete_lap_success"])
            fails = [t for t in tracks if not t["complete_lap_success"]]
            fail_gates = [t["first_fail_gate"] for t in fails if t["first_fail_gate"] is not None]
            fail_types = [t["first_failure"] for t in fails]
            gate_counts = {g: fail_gates.count(g) for g in set(fail_gates)}

            # Average pose error at failure gate
            pos_errs = [t["first_fail_details"].get("pos_err_m", 0) for t in fails if "pos_err_m" in t["first_fail_details"]]
            mean_pos_err = np.mean(pos_errs) if pos_errs else 0.0

            # Local crossing offsets at failure gate
            crossings = [t["first_fail_details"].get("local_crossing") for t in fails if t["first_fail_details"].get("local_crossing")]
            if crossings:
                mean_dx = np.mean([abs(c[0]) for c in crossings])
                mean_dy = np.mean([abs(c[1]) for c in crossings])
            else:
                mean_dx, mean_dy = 0.0, 0.0

            print(f"Method: {m:<22} | Lap Success: {succ}/{len(tracks)} ({succ/len(tracks):.0%}) | "
                  f"First Fail Types: {dict((x, fail_types.count(x)) for x in set(fail_types))} | "
                  f"First Fail Gates: {gate_counts} | PosErr at fail: {mean_pos_err:.2f}m | "
                  f"Mean |dx|,|dy|: {mean_dx:.2f}m, {mean_dy:.2f}m")

if __name__ == "__main__":
    diagnose_failures()
