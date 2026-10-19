#!/usr/bin/env python3
"""
Visual Demonstration Script: Adaptive Trajectory Transfer for FPV Drone Racing.

Demonstrates:
1. Loading an original race track and its optimal trajectory.
2. Simulating a new race where gate positions and orientations have shifted.
3. Adapting the previous trajectory to the new environment using the multi-ML pipeline.
4. Comparing the adapted trajectory vs blind replay vs ground-truth optimal.
5. Performing safety and collision verification.
6. Generating 3D trajectory plots and velocity/acceleration profiles.

Usage:
    python scripts/run_demo.py
"""

import sys
import os
import io

# Ensure UTF-8 output handling on Windows consoles
if sys.platform == "win32":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import argparse
import yaml
import numpy as np
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from evaluation.metrics import TrajectoryMetrics
from evaluation.visualizer import Visualizer


def main():
    parser = argparse.ArgumentParser(
        description="Run visual demonstration of drone trajectory adaptation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--num_gates",
        type=int,
        default=5,
        help="Number of gates in the demonstration track",
    )
    parser.add_argument(
        "--pos_shift",
        type=float,
        default=1.2,
        help="Standard deviation of gate translation shift (meters)",
    )
    parser.add_argument(
        "--rot_shift",
        type=float,
        default=18.0,
        help="Standard deviation of gate rotation shift (degrees)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["full_ml", "geometric_only", "hybrid", "no_refiner", "gt_displacement"],
        help="Adaptation mode to demonstrate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/demo/",
        help="Directory to save demonstration figures",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for track generation",
    )

    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    if cfg_path.exists():
        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print("[DEMO] FPV Drone Racing -- Adaptive Trajectory Transfer Demonstration")
    print("=" * 75)
    print(f"Track Gates: {args.num_gates}")
    print(f"Gate Perturbation: Pos sigma={args.pos_shift:.2f}m, Rot sigma={args.rot_shift:.1f} deg")
    print(f"Pipeline Mode: {args.mode}")

    # 1. Create Previous Race Track
    orig_track = RaceTrack.generate_random_track(
        num_gates=args.num_gates,
        arena_size=(20.0, 20.0, 10.0),
        min_gate_distance=2.8,
        seed=args.seed,
    )
    print(f"[+] Generated original track with {len(orig_track.gates)} gates")

    # 2. Compute Previous Optimal Trajectory
    min_snap = MinSnapTrajectoryGenerator()
    orig_traj = min_snap.generate_trajectory(orig_track, num_waypoints=100)
    print(f"[+] Generated original optimal trajectory (Length: {orig_traj.total_length:.2f}m)")

    # 3. Simulate Environment Change (Current Race)
    curr_track = orig_track.randomize_gates(
        sigma_pos=args.pos_shift,
        sigma_rot=args.rot_shift,
        seed=args.seed + 99,
    )
    gt_target_traj = min_snap.generate_trajectory(curr_track, num_waypoints=100)
    print(f"[+] Simulated gate displacement for current race (Mean Shift: {args.pos_shift:.2f}m)")

    # 4. Initialize Adaptation Pipeline
    pipeline = AdaptationPipeline(num_gates=args.num_gates, num_waypoints=100)
    chk_dir = config.get("training", {}).get("checkpoint_dir", "checkpoints/")
    chk_path = Path(chk_dir)

    if chk_path.exists() and any(chk_path.glob("*.pt")):
        pipeline.load_models(chk_dir)
    else:
        pipeline.build_models(config)

    # 5. Adapt Trajectory
    print("\n[*] Running Trajectory Adaptation Pipeline...")
    adapted_traj, info = pipeline.adapt(
        previous_trajectory=orig_traj,
        previous_track=orig_track,
        current_track=curr_track,
        mode=args.mode,
    )
    print("[+] Adaptation pipeline execution finished successfully.")

    # 6. Safety & Performance Evaluation
    checker = CollisionChecker()

    # (A) Blind replay evaluation (what happens if we blindly fly the old trajectory?)
    replay_metrics = TrajectoryMetrics.evaluate_single(
        adapted_traj=orig_traj,
        gt_traj=gt_target_traj,
        track=curr_track,
        checker=checker,
    )

    # (B) Adapted trajectory evaluation
    adapted_metrics = TrajectoryMetrics.evaluate_single(
        adapted_traj=adapted_traj,
        gt_traj=gt_target_traj,
        track=curr_track,
        checker=checker,
    )

    print("\n" + "=" * 75)
    print("[METRICS] Comparison: Blind Replay vs. Adapted Trajectory")
    print("=" * 75)
    print(f"{'Metric':<32s} | {'Blind Replay':<18s} | {'Adapted (Ours)':<18s}")
    print("-" * 75)
    print(f"{'Gate Pass Rate':<32s} | {replay_metrics.gate_pass_rate*100.0:>16.1f}% | {adapted_metrics.gate_pass_rate*100.0:>16.1f}%")
    print(f"{'All Gates Passed':<32s} | {str(replay_metrics.all_gates_passed):>18s} | {str(adapted_metrics.all_gates_passed):>18s}")
    print(f"{'Collision Detected':<32s} | {str(replay_metrics.has_collision):>18s} | {str(adapted_metrics.has_collision):>18s}")
    print(f"{'Collision Count':<32s} | {replay_metrics.collision_count:>18d} | {adapted_metrics.collision_count:>18d}")
    print(f"{'Absolute Trajectory Error (RMSE)':<32s} | {replay_metrics.ate_rmse:>16.3f}m | {adapted_metrics.ate_rmse:>16.3f}m")
    print(f"{'Mean Gate Clearance':<32s} | {replay_metrics.mean_min_clearance:>16.3f}m | {adapted_metrics.mean_min_clearance:>16.3f}m")
    print(f"{'Mean Jerk (Smoothness)':<32s} | {replay_metrics.mean_jerk:>16.1f} | {adapted_metrics.mean_jerk:>16.1f}")
    print(f"{'Peak Velocity':<32s} | {replay_metrics.max_velocity:>16.2f}m/s | {adapted_metrics.max_velocity:>16.2f}m/s")
    print(f"{'Peak Acceleration':<32s} | {replay_metrics.max_acceleration:>16.2f}m/s2 | {adapted_metrics.max_acceleration:>16.2f}m/s2")
    print("=" * 75)

    # 7. Render 3D Visualizations
    print("\n[FIGURES] Generating 3D Trajectory & Dynamics Visualizations...")
    vis = Visualizer(output_dir=str(out_dir))

    plot3d_file = vis.plot_3d_adaptation(
        current_track=curr_track,
        adapted_traj=adapted_traj,
        gt_traj=gt_target_traj,
        previous_traj=orig_traj,
        previous_track=orig_track,
        title=f"Adaptive Trajectory Transfer Demo ({args.num_gates} Gates, Mode: {args.mode})",
        filename="demo_3d_adaptation.png",
    )

    plot_dyn_file = vis.plot_dynamics_profile(
        adapted_traj=adapted_traj,
        gt_traj=gt_target_traj,
        filename="demo_dynamics_profile.png",
    )

    print(f"\n[COMPLETE] Demo Complete! Results saved to:")
    print(f"   * 3D Trajectory Plot: {plot3d_file}")
    print(f"   * Dynamics Profile:   {plot_dyn_file}")


if __name__ == "__main__":
    main()
