#!/usr/bin/env python3
"""
Comprehensive Held-Out Test Evaluation on 150 Test Tracks.

Evaluates:
1. GatePoseNet: Position MAE/RMSE, Rotation MAE/RMSE
2. DisplacementNet: Displacement MAE/RMSE
3. TrajectoryAdapterNet: Trajectory error, Velocity error, Kinematic consistency
4. TrajectoryRefinerNet: Trajectory error, Velocity error, Jerk/smoothness, Kinematic consistency
5. Full Pipeline: Gate pass rate, Safety/collision, Dynamic feasibility, Max V, Max A
"""

import sys
import os
import io
import json
import time
from pathlib import Path
import numpy as np
import h5py
import torch

if sys.platform == "win32":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.gate_pose_net import GatePoseNet
from models.displacement_net import DisplacementNet
from models.trajectory_adapter_net import TrajectoryAdapterNet
from models.trajectory_refiner_net import TrajectoryRefinerNet
from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory
from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker


def evaluate_all():
    torch.set_num_threads(4)
    device = torch.device("cpu")
    data_dir = PROJECT_ROOT / "data"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    chk_dir = PROJECT_ROOT / "checkpoints"

    eval_summary = {}

    print("=" * 65)
    print("PHASE 4: HELD-OUT EVALUATION ON 150 TEST TRACKS")
    print("=" * 65)

    # ------------------------------------------------------------------ #
    # 1. GatePoseNet Evaluation (7500 visual test samples)
    # ------------------------------------------------------------------ #
    print("\n--- [1/5] Evaluating GatePoseNet on gate_pose_test.h5 ---")
    gpn = GatePoseNet(backbone="resnet18", pretrained=False)
    gpn_ckpt = torch.load(chk_dir / "gate_pose_net_best.pt", map_location="cpu")
    gpn.load_state_dict(gpn_ckpt)
    gpn.eval()

    with h5py.File(data_dir / "gate_pose_test.h5", "r") as f:
        test_images = np.array(f["images"])
        gt_poses = np.array(f["poses"])  # (N, 6) [x, y, z, r, p, y]

    print(f"Loaded {len(test_images)} visual test samples.")
    batch_size = 128
    pred_poses = []
    with torch.no_grad():
        for i in range(0, len(test_images), batch_size):
            batch_imgs = test_images[i : i + batch_size]
            batch_tensor = (
                torch.tensor(batch_imgs, dtype=torch.float32).permute(0, 3, 1, 2)
                / 255.0
            )
            out = gpn(batch_tensor)["pose"]
            pred_poses.append(out.numpy())

    pred_poses = np.concatenate(pred_poses, axis=0)

    pos_err = np.linalg.norm(pred_poses[:, :3] - gt_poses[:, :3], axis=1)
    pos_mae = float(np.mean(pos_err))
    pos_rmse = float(np.sqrt(np.mean(pos_err**2)))

    rot_err = np.abs(pred_poses[:, 3:6] - gt_poses[:, 3:6])
    rot_mae = float(np.mean(rot_err))
    rot_rmse = float(np.sqrt(np.mean(rot_err**2)))

    eval_summary["gate_pose_net"] = {
        "samples_evaluated": len(test_images),
        "position_mae_m": pos_mae,
        "position_rmse_m": pos_rmse,
        "rotation_mae_rad": rot_mae,
        "rotation_rmse_rad": rot_rmse,
    }
    print(f"  Position MAE : {pos_mae:.4f} m | RMSE : {pos_rmse:.4f} m")
    print(f"  Rotation MAE : {rot_mae:.4f} rad | RMSE : {rot_rmse:.4f} rad")

    # ------------------------------------------------------------------ #
    # 2. DisplacementNet Evaluation (150 test tracks)
    # ------------------------------------------------------------------ #
    print("\n--- [2/5] Evaluating DisplacementNet on displacement_test.h5 ---")
    dn = DisplacementNet()
    dn_ckpt = torch.load(chk_dir / "displacement_net_best.pt", map_location="cpu")
    dn.load_state_dict(dn_ckpt)
    dn.eval()

    with h5py.File(data_dir / "displacement_test.h5", "r") as f:
        prev_gates = np.array(f["prev_gates"])  # (150, 5, 6)
        curr_gates = np.array(f["curr_gates"])  # (150, 5, 6)
        gt_displacements = np.array(f["displacements"])  # (150, 5, 6)

    with torch.no_grad():
        p_t = torch.tensor(prev_gates, dtype=torch.float32)
        c_t = torch.tensor(curr_gates, dtype=torch.float32)
        pred_disp = dn(p_t, c_t)["displacement"].numpy()

    disp_diff = pred_disp - gt_displacements
    trans_diff = disp_diff[:, :, :3]
    rot_diff = disp_diff[:, :, 3:6]

    trans_mae = float(np.mean(np.abs(trans_diff)))
    trans_rmse = float(np.sqrt(np.mean(trans_diff**2)))
    rot_mae = float(np.mean(np.abs(rot_diff)))
    rot_rmse = float(np.sqrt(np.mean(rot_diff**2)))
    total_mae = float(np.mean(np.abs(disp_diff)))
    total_rmse = float(np.sqrt(np.mean(disp_diff**2)))

    eval_summary["displacement_net"] = {
        "tracks_evaluated": len(prev_gates),
        "translation_mae_m": trans_mae,
        "translation_rmse_m": trans_rmse,
        "rotation_mae_rad": rot_mae,
        "rotation_rmse_rad": rot_rmse,
        "total_displacement_mae": total_mae,
        "total_displacement_rmse": total_rmse,
    }
    print(f"  Translation MAE : {trans_mae:.4f} m | RMSE : {trans_rmse:.4f} m")
    print(f"  Rotation MAE    : {rot_mae:.4f} rad | RMSE : {rot_rmse:.4f} rad")
    print(f"  Overall MAE     : {total_mae:.4f} | RMSE : {total_rmse:.4f}")

    # ------------------------------------------------------------------ #
    # 3. TrajectoryAdapterNet Evaluation (150 test tracks)
    # ------------------------------------------------------------------ #
    print("\n--- [3/5] Evaluating TrajectoryAdapterNet on trajectory_adaptation_test.h5 ---")
    tan = TrajectoryAdapterNet()
    tan_ckpt = torch.load(chk_dir / "trajectory_adapter_net_best.pt", map_location="cpu")
    tan.load_state_dict(tan_ckpt)
    tan.eval()

    with h5py.File(data_dir / "trajectory_adaptation_test.h5", "r") as f:
        prev_traj = np.array(f["prev_trajectories"])  # (150, 100, 6)
        displacements_flat = np.array(f["displacements"])  # (150, 30)
        target_traj = np.array(f["target_trajectories"])  # (150, 100, 6)
        durations = np.array(f["durations"])  # (150,)
        timestamps = np.array(f["timestamps"])  # (150, 100)

    with torch.no_grad():
        # TrajectoryAdapterNet expects (B, 6, N)
        pt_input = torch.tensor(prev_traj, dtype=torch.float32).permute(0, 2, 1)
        disp_input = torch.tensor(displacements_flat, dtype=torch.float32)
        pred_adapted = tan(pt_input, disp_input)["adapted_trajectory"]
        # Convert back to (B, 100, 6)
        pred_adapted = pred_adapted.permute(0, 2, 1).numpy()

    # Trajectory position error
    pos_err_tan = np.linalg.norm(pred_adapted[:, :, :3] - target_traj[:, :, :3], axis=-1)
    tan_pos_mae = float(np.mean(pos_err_tan))
    tan_pos_rmse = float(np.sqrt(np.mean(pos_err_tan**2)))

    # Velocity error
    vel_err_tan = np.linalg.norm(pred_adapted[:, :, 3:6] - target_traj[:, :, 3:6], axis=-1)
    tan_vel_mae = float(np.mean(vel_err_tan))
    tan_vel_rmse = float(np.sqrt(np.mean(vel_err_tan**2)))

    # Kinematic consistency analysis:
    # Compare raw neural predicted velocity with numerical central differences dp/dt
    tan_discrepancies = []
    for i in range(len(pred_adapted)):
        t_i = timestamps[i]
        pos_i = pred_adapted[i, :, :3]
        raw_vel_i = pred_adapted[i, :, 3:6]

        # Numerical dp/dt
        dt_i = np.gradient(t_i)
        num_vel_i = np.gradient(pos_i, axis=0) / dt_i[:, np.newaxis]

        disc = np.linalg.norm(raw_vel_i - num_vel_i, axis=-1)
        tan_discrepancies.append(disc)

    tan_discrepancies = np.array(tan_discrepancies)
    tan_kc_mean = float(np.mean(tan_discrepancies))
    tan_kc_max = float(np.max(tan_discrepancies))

    eval_summary["trajectory_adapter_net"] = {
        "tracks_evaluated": len(prev_traj),
        "position_mae_m": tan_pos_mae,
        "position_rmse_m": tan_pos_rmse,
        "velocity_mae_m_s": tan_vel_mae,
        "velocity_rmse_m_s": tan_vel_rmse,
        "kinematic_discrepancy_mean_m_s": tan_kc_mean,
        "kinematic_discrepancy_max_m_s": tan_kc_max,
    }
    print(f"  Position Error : MAE={tan_pos_mae:.4f} m | RMSE={tan_pos_rmse:.4f} m")
    print(f"  Velocity Error : MAE={tan_vel_mae:.4f} m/s | RMSE={tan_vel_rmse:.4f} m/s")
    print(f"  Kinematic Disc : Mean={tan_kc_mean:.4f} m/s | Max={tan_kc_max:.4f} m/s")

    # ------------------------------------------------------------------ #
    # 4. TrajectoryRefinerNet Evaluation (150 test tracks)
    # ------------------------------------------------------------------ #
    print("\n--- [4/5] Evaluating TrajectoryRefinerNet on refinement_test.h5 ---")
    trn = TrajectoryRefinerNet()
    trn_ckpt = torch.load(chk_dir / "trajectory_refiner_net_best.pt", map_location="cpu")
    trn.load_state_dict(trn_ckpt)
    trn.eval()

    with h5py.File(data_dir / "refinement_test.h5", "r") as f:
        coarse_traj = np.array(f["coarse_trajectories"])  # (150, 100, 6)
        target_refined = np.array(f["refined_trajectories"])  # (150, 100, 6)
        ref_timestamps = np.array(f["timestamps"])  # (150, 100)

    with torch.no_grad():
        c_tensor = torch.tensor(coarse_traj, dtype=torch.float32)
        pred_refined = trn(c_tensor)["refined_trajectory"].numpy()

    # Position & velocity error
    pos_err_trn = np.linalg.norm(pred_refined[:, :, :3] - target_refined[:, :, :3], axis=-1)
    trn_pos_mae = float(np.mean(pos_err_trn))
    trn_pos_rmse = float(np.sqrt(np.mean(pos_err_trn**2)))

    vel_err_trn = np.linalg.norm(pred_refined[:, :, 3:6] - target_refined[:, :, 3:6], axis=-1)
    trn_vel_mae = float(np.mean(vel_err_trn))
    trn_vel_rmse = float(np.sqrt(np.mean(vel_err_trn**2)))

    # Jerk & smoothness metrics
    all_jerks = []
    trn_discrepancies = []
    for i in range(len(pred_refined)):
        t_i = ref_timestamps[i]
        p_i = pred_refined[i, :, :3]
        v_i = pred_refined[i, :, 3:6]
        dt_i = np.gradient(t_i)

        # Acc & jerk
        a_i = np.gradient(v_i, axis=0) / dt_i[:, np.newaxis]
        j_i = np.gradient(a_i, axis=0) / dt_i[:, np.newaxis]
        jerk_mag = np.linalg.norm(j_i, axis=-1)
        all_jerks.append(jerk_mag)

        # Kinematic consistency
        num_v = np.gradient(p_i, axis=0) / dt_i[:, np.newaxis]
        disc = np.linalg.norm(v_i - num_v, axis=-1)
        trn_discrepancies.append(disc)

    all_jerks = np.array(all_jerks)
    mean_jerk = float(np.mean(all_jerks))
    max_jerk = float(np.max(all_jerks))
    trn_kc_mean = float(np.mean(trn_discrepancies))
    trn_kc_max = float(np.max(trn_discrepancies))

    eval_summary["trajectory_refiner_net"] = {
        "tracks_evaluated": len(coarse_traj),
        "position_mae_m": trn_pos_mae,
        "position_rmse_m": trn_pos_rmse,
        "velocity_mae_m_s": trn_vel_mae,
        "velocity_rmse_m_s": trn_vel_rmse,
        "mean_jerk_m_s3": mean_jerk,
        "max_jerk_m_s3": max_jerk,
        "kinematic_discrepancy_mean_m_s": trn_kc_mean,
        "kinematic_discrepancy_max_m_s": trn_kc_max,
    }
    print(f"  Position Error : MAE={trn_pos_mae:.4f} m | RMSE={trn_pos_rmse:.4f} m")
    print(f"  Velocity Error : MAE={trn_vel_mae:.4f} m/s | RMSE={trn_vel_rmse:.4f} m/s")
    print(f"  Jerk Metrics   : Mean={mean_jerk:.2f} m/s^3 | Max={max_jerk:.2f} m/s^3")
    print(f"  Kinematic Disc : Mean={trn_kc_mean:.4f} m/s | Max={trn_kc_max:.4f} m/s")

    # ------------------------------------------------------------------ #
    # 5. Full Pipeline End-to-End Evaluation on 150 Test Tracks
    # ------------------------------------------------------------------ #
    print("\n--- [5/5] Evaluating Full Adaptation Pipeline on 150 Test Tracks ---")
    pipeline = AdaptationPipeline(num_gates=5, num_waypoints=100)
    pipeline.load_models(str(chk_dir))

    checker = CollisionChecker()

    pipeline_modes = ["full_ml", "hybrid", "geometric_only", "no_refiner", "gt_displacement"]
    mode_results = {m: [] for m in pipeline_modes}

    # For kinematic consistency comparison across pipeline
    kc_post_recompute = []

    for i in range(len(prev_gates)):
        p_track = RaceTrack.from_pose_array(prev_gates[i])
        c_track = RaceTrack.from_pose_array(curr_gates[i])

        # Construct original Trajectory object
        orig_traj = Trajectory(
            positions=prev_traj[i, :, :3],
            velocities=prev_traj[i, :, 3:6],
            timestamps=timestamps[i],
        )

        for mode in pipeline_modes:
            out = pipeline.adapt(
                prev_trajectory=orig_traj,
                prev_track=p_track,
                curr_track=c_track,
                mode=mode,
                run_safety_check=True,
            )

            adapted_traj = out["adapted_trajectory"]
            report = out["safety_report"]

            # Dynamic limits check
            max_v = float(adapted_traj.max_velocity)
            max_a = float(adapted_traj.max_acceleration)
            feasible = (max_v <= 8.001) and (max_a <= 15.001)

            # Safety and gate passes
            is_safe = report.is_safe if report is not None else True
            gate_pass_rate = report.gate_pass_rate if report is not None else 1.0

            mode_results[mode].append({
                "gate_pass_rate": gate_pass_rate,
                "is_safe": is_safe,
                "feasible": feasible,
                "max_v": max_v,
                "max_a": max_a,
                "duration": float(adapted_traj.duration),
                "length": float(adapted_traj.total_length),
            })

            if mode == "full_ml":
                # Check kinematic consistency on reconstructed/recomputed trajectory
                p = adapted_traj.positions
                v = adapted_traj.velocities
                dt = np.gradient(adapted_traj.timestamps)
                v_num = np.gradient(p, axis=0) / dt[:, np.newaxis]
                kc_post_recompute.append(np.linalg.norm(v - v_num, axis=-1))

    # Aggregate pipeline stats
    pipeline_summary = {}
    for mode, records in mode_results.items():
        pass_rates = [r["gate_pass_rate"] for r in records]
        safes = [1.0 if r["is_safe"] else 0.0 for r in records]
        feasibles = [1.0 if r["feasible"] else 0.0 for r in records]
        max_vs = [r["max_v"] for r in records]
        max_as = [r["max_a"] for r in records]
        durations = [r["duration"] for r in records]
        lengths = [r["length"] for r in records]

        pipeline_summary[mode] = {
            "gate_pass_rate_mean": float(np.mean(pass_rates)),
            "safety_rate": float(np.mean(safes)),
            "dynamic_feasibility_rate": float(np.mean(feasibles)),
            "max_velocity_mean": float(np.mean(max_vs)),
            "max_velocity_peak": float(np.max(max_vs)),
            "max_acceleration_mean": float(np.mean(max_as)),
            "max_acceleration_peak": float(np.max(max_as)),
            "mean_duration_s": float(np.mean(durations)),
            "mean_length_m": float(np.mean(lengths)),
        }
        print(f"\n  Mode: [{mode:20s}]")
        print(f"    Gate Pass Rate       : {np.mean(pass_rates)*100:.1f}%")
        print(f"    Safety Rate          : {np.mean(safes)*100:.1f}%")
        print(f"    Dynamic Feasibility  : {np.mean(feasibles)*100:.1f}% (v<={np.max(max_vs):.3f}, a<={np.max(max_as):.3f})")
        print(f"    Mean / Peak Velocity : {np.mean(max_vs):.3f} / {np.max(max_vs):.3f} m/s")
        print(f"    Mean / Peak Accel    : {np.mean(max_as):.3f} / {np.max(max_as):.3f} m/s^2")

    kc_post_recompute = np.array(kc_post_recompute)
    kinematic_summary = {
        "raw_adapter_mean_discrepancy_m_s": tan_kc_mean,
        "raw_adapter_max_discrepancy_m_s": tan_kc_max,
        "raw_refiner_mean_discrepancy_m_s": trn_kc_mean,
        "raw_refiner_max_discrepancy_m_s": trn_kc_max,
        "pipeline_corrected_mean_discrepancy_m_s": float(np.mean(kc_post_recompute)),
        "pipeline_corrected_max_discrepancy_m_s": float(np.max(kc_post_recompute)),
    }

    print("\n--- KINEMATIC CONSISTENCY COMPARISON ---")
    print(f"  Raw AdapterNet Discrepancy  : Mean = {tan_kc_mean:.4f} m/s | Max = {tan_kc_max:.4f} m/s")
    print(f"  Raw RefinerNet Discrepancy  : Mean = {trn_kc_mean:.4f} m/s | Max = {trn_kc_max:.4f} m/s")
    print(f"  Pipeline Post-Correction    : Mean = {np.mean(kc_post_recompute):.6f} m/s | Max = {np.max(kc_post_recompute):.6f} m/s")

    eval_summary["pipeline"] = pipeline_summary
    eval_summary["kinematic_consistency"] = kinematic_summary

    out_file = results_dir / "phase4_test_metrics.json"
    with open(out_file, "w") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"\n[+] Full test metrics saved to {out_file}")

    return eval_summary


if __name__ == "__main__":
    evaluate_all()
