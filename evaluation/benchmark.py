"""
Benchmark Suite for Drone Trajectory Adaptation across Dynamic Environments.

Evaluates pipeline performance across:
1. Perturbation magnitudes (small: 0.5m, medium: 1.0m, large: 2.0m)
2. Perturbation types (translation-only, rotation-only, combined)
3. Track complexity (number of gates: 4, 5, 6, 8)
4. Method comparisons:
   - Replay Baseline (blind replay of previous trajectory)
   - Geometric Alignment Baseline (classical Procrustes/affine)
   - Full ML Pipeline (GatePoseNet -> DisplacementNet -> AdapterNet -> RefinerNet)
   - Hybrid Method (Geometric + ML Refiner)
   - Ground Truth Displacement (ML Adapter with ideal perception)
"""

from __future__ import annotations

import os
import sys
import time
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from evaluation.metrics import TrajectoryMetrics, TrajectoryEvalResult


class BenchmarkSuite:
    """Automated benchmark across diverse racing track conditions."""

    def __init__(
        self,
        pipeline: AdaptationPipeline,
        config: Optional[Dict] = None,
        output_dir: str = "results/",
    ):
        """
        Args:
            pipeline: Initialized AdaptationPipeline instance.
            config: Configuration dictionary (or loads from config.yaml).
            output_dir: Path to write results and reports.
        """
        self.pipeline = pipeline
        self.config = config or {}
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.checker = CollisionChecker()

        # Parse perturbation levels
        pert_cfg = self.config.get("perturbation", {})
        pos_sigma = pert_cfg.get("position_sigma", {"small": 0.5, "medium": 1.0, "large": 2.0})
        rot_sigma = pert_cfg.get("rotation_sigma", {"small": 5.0, "medium": 15.0, "large": 30.0})

        self.levels = {
            "small": {"pos": float(pos_sigma.get("small", 0.5)), "rot": float(rot_sigma.get("small", 5.0))},
            "medium": {"pos": float(pos_sigma.get("medium", 1.0)), "rot": float(rot_sigma.get("medium", 15.0))},
            "large": {"pos": float(pos_sigma.get("large", 2.0)), "rot": float(rot_sigma.get("large", 30.0))},
        }

    # ------------------------------------------------------------------ #
    #  Track pair generation
    # ------------------------------------------------------------------ #

    def generate_eval_case(
        self,
        num_gates: int = 5,
        pos_sigma: float = 1.0,
        rot_sigma: float = 15.0,
        perturbation_type: str = "combined",
        seed: Optional[int] = None,
    ) -> Tuple[RaceTrack, RaceTrack, Trajectory, Trajectory]:
        """Create a synthetic test track, perturb it, and generate ground truths.

        Args:
            num_gates: Number of gates.
            pos_sigma: Standard deviation for position shift (meters).
            rot_sigma: Standard deviation for rotation shift (degrees).
            perturbation_type: 'combined', 'translation_only', or 'rotation_only'.
            seed: Random seed for reproducibility.

        Returns:
            Tuple of (original_track, perturbed_track, original_optimal_traj, target_optimal_traj).
        """
        rng = np.random.default_rng(seed)

        # Generate original random track in arena
        orig_track = RaceTrack.generate_random_track(
            num_gates=num_gates,
            arena_size=(20.0, 20.0, 10.0),
            min_gate_distance=2.5,
            seed=seed,
        )

        # Perturb track
        eff_pos_sigma = pos_sigma if perturbation_type != "rotation_only" else 0.0
        eff_rot_sigma = rot_sigma if perturbation_type != "translation_only" else 0.0

        pert_track = orig_track.randomize_gates(
            sigma_pos=eff_pos_sigma,
            sigma_rot=eff_rot_sigma,
            seed=seed + 1 if seed is not None else None,
        )

        # Generate optimal trajectories via minimum snap
        min_snap = MinSnapTrajectoryGenerator(
            max_velocity=self.pipeline.max_velocity,
            max_acceleration=self.pipeline.max_acceleration,
            num_waypoints=self.pipeline.num_waypoints,
        )
        orig_traj = min_snap.generate_trajectory(orig_track, num_waypoints=self.pipeline.num_waypoints)
        gt_target_traj = min_snap.generate_trajectory(pert_track, num_waypoints=self.pipeline.num_waypoints)

        return orig_track, pert_track, orig_traj, gt_target_traj

    # ------------------------------------------------------------------ #
    #  Evaluation execution
    # ------------------------------------------------------------------ #

    def evaluate_case(
        self,
        orig_track: RaceTrack,
        pert_track: RaceTrack,
        orig_traj: Trajectory,
        gt_target_traj: Trajectory,
        method: str = "full_ml",
    ) -> TrajectoryEvalResult:
        """Evaluate a single test case for a given adaptation method.

        Methods:
            - 'replay': blindly use orig_traj on pert_track
            - 'geometric_only': classical geometric alignment
            - 'hybrid': geometric alignment + ML refiner
            - 'full_ml': end-to-end ML pipeline
            - 'gt_displacement': ML adapter with perfect displacement
        """
        t0 = time.perf_counter()

        if method == "replay":
            adapted_traj = orig_traj
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_disp = None
            true_disp = None

        elif method == "minsnap_replan":
            generator = MinSnapTrajectoryGenerator(
                max_velocity=self.pipeline.max_velocity,
                max_acceleration=self.pipeline.max_acceleration,
                num_waypoints=self.pipeline.num_waypoints,
            )
            raw_replan = generator.generate_trajectory(
                pert_track, num_waypoints=self.pipeline.num_waypoints
            )
            if self.pipeline.projector is not None:
                proj_res = self.pipeline.projector.project(raw_replan, pert_track)
                if proj_res.success:
                    raw_replan = proj_res.trajectory
            feasible_replan, _ = raw_replan.enforce_dynamic_limits(
                max_velocity=self.pipeline.max_velocity,
                max_acceleration=self.pipeline.max_acceleration,
            )
            adapted_traj = feasible_replan
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_disp = None
            true_disp = None


        elif method == "geometric_only":
            adapted_traj, _ = self.pipeline.adapt(
                previous_trajectory=orig_traj,
                previous_track=orig_track,
                current_track=pert_track,
                mode="geometric_only",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_disp = None
            true_disp = None

        elif method == "hybrid":
            adapted_traj, _ = self.pipeline.adapt(
                previous_trajectory=orig_traj,
                previous_track=orig_track,
                current_track=pert_track,
                mode="hybrid",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_disp = None
            true_disp = None

        elif method == "gt_displacement":
            adapted_traj, info = self.pipeline.adapt(
                previous_trajectory=orig_traj,
                previous_track=orig_track,
                current_track=pert_track,
                mode="gt_displacement",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_disp = None
            true_disp = info.get("displacement_matrix")

        elif method in ("full_ml", "no_refiner"):
            adapted_traj, info = self.pipeline.adapt(
                previous_trajectory=orig_traj,
                previous_track=orig_track,
                current_track=pert_track,
                mode=method,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pred_disp = info.get("displacement_matrix")
            true_disp = orig_track.compute_displacements(pert_track)
        else:
            raise ValueError(f"Unknown method: {method}")

        return TrajectoryMetrics.evaluate_single(
            adapted_traj=adapted_traj,
            gt_traj=gt_target_traj,
            track=pert_track,
            checker=self.checker,
            inference_time_ms=elapsed_ms,
            pred_disp=pred_disp,
            true_disp=true_disp,
        )

    # ------------------------------------------------------------------ #
    #  Full Benchmark Run
    # ------------------------------------------------------------------ #

    def run_benchmark(
        self,
        num_eval_tracks: int = 50,
        methods: Optional[List[str]] = None,
        perturbation_levels: Optional[List[str]] = None,
        seed_start: int = 1000,
    ) -> Dict[str, Any]:
        """Run comprehensive benchmark across methods and noise levels.

        Args:
            num_eval_tracks: Number of test tracks per level.
            methods: List of method names to evaluate.
            perturbation_levels: Subset of ['small', 'medium', 'large'].
            seed_start: Base seed for reproducible evaluation tracks.

        Returns:
            Dictionary with aggregated results organized by level and method.
        """
        if methods is None:
            methods = ["replay", "minsnap_replan", "geometric_only", "hybrid", "full_ml"]
        if perturbation_levels is None:
            perturbation_levels = ["small", "medium", "large"]

        print("=" * 70)
        print(f"[START] Starting Benchmark: {len(methods)} methods across {len(perturbation_levels)} noise levels")
        print(f"   Evaluations per setting: {num_eval_tracks} tracks (Total runs: {len(methods)*len(perturbation_levels)*num_eval_tracks})")
        print("=" * 70)

        benchmark_results = {}

        for level in perturbation_levels:
            lvl_info = self.levels[level]
            pos_s = lvl_info["pos"]
            rot_s = lvl_info["rot"]
            print(f"\n[LEVEL] Testing Perturbation Level: [{level.upper()}] (Pos sigma={pos_s}m, Rot sigma={rot_s} deg)")

            benchmark_results[level] = {}

            # Pre-generate evaluation cases for fair comparison across methods
            eval_cases = []
            for i in range(num_eval_tracks):
                case = self.generate_eval_case(
                    num_gates=self.pipeline.num_gates,
                    pos_sigma=pos_s,
                    rot_sigma=rot_s,
                    perturbation_type="combined",
                    seed=seed_start + i,
                )
                eval_cases.append(case)

            for method in methods:
                method_results: List[TrajectoryEvalResult] = []
                t_start = time.perf_counter()

                for case in eval_cases:
                    orig_track, pert_track, orig_traj, gt_traj = case
                    try:
                        res = self.evaluate_case(
                            orig_track, pert_track, orig_traj, gt_traj, method=method
                        )
                        method_results.append(res)
                    except Exception as e:
                        print(f"   [!] Error evaluating {method}: {e}")

                agg = TrajectoryMetrics.aggregate_results(method_results)
                benchmark_results[level][method] = agg

                # Print summary row
                ate_mean = agg.get("ate_rmse", {}).get("mean", 0.0)
                gate_pass = agg.get("gate_pass_rate", {}).get("mean", 0.0) * 100.0
                succ_rate = agg.get("success_rate_all_gates", {}).get("mean", 0.0) * 100.0
                coll_rate = agg.get("collision_rate", {}).get("mean", 0.0) * 100.0
                lat_ms = agg.get("inference_time_ms", {}).get("mean", 0.0)

                print(
                    f"   * {method:<16s} | ATE RMSE: {ate_mean:5.3f}m | "
                    f"Pass: {gate_pass:5.1f}% | All Gates: {succ_rate:5.1f}% | "
                    f"Collisions: {coll_rate:5.1f}% | Latency: {lat_ms:5.1f}ms"
                )

        # Save to disk
        self._save_results(benchmark_results)
        self._generate_summary_markdown(benchmark_results)

        return benchmark_results

    # ------------------------------------------------------------------ #
    #  Reports & Persistence
    # ------------------------------------------------------------------ #

    def _save_results(self, results: Dict[str, Any]):
        """Save results as JSON and flat CSV."""
        json_path = self.output_dir / "benchmark_results.json"
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)

        # Also write a CSV table
        csv_path = self.output_dir / "benchmark_summary.csv"
        rows = ["level,method,ate_rmse_mean,ate_rmse_std,gate_pass_rate,all_gates_passed_rate,collision_rate,mean_jerk,latency_ms"]
        for level, methods in results.items():
            for method, agg in methods.items():
                row = [
                    level,
                    method,
                    f"{agg.get('ate_rmse', {}).get('mean', 0.0):.4f}",
                    f"{agg.get('ate_rmse', {}).get('std', 0.0):.4f}",
                    f"{agg.get('gate_pass_rate', {}).get('mean', 0.0):.4f}",
                    f"{agg.get('success_rate_all_gates', {}).get('mean', 0.0):.4f}",
                    f"{agg.get('collision_rate', {}).get('mean', 0.0):.4f}",
                    f"{agg.get('mean_jerk', {}).get('mean', 0.0):.4f}",
                    f"{agg.get('inference_time_ms', {}).get('mean', 0.0):.2f}",
                ]
                rows.append(",".join(row))

        with open(csv_path, "w") as f:
            f.write("\n".join(rows))

        print(f"\n[+] Saved benchmark results to {json_path} and {csv_path}")

    def _generate_summary_markdown(self, results: Dict[str, Any]) -> str:
        """Create a pretty markdown table suitable for research paper documentation."""
        md_lines = [
            "# Adaptive Trajectory Adaptation Benchmark Results",
            "",
            "Comparative performance across dynamic environment perturbation levels.",
            "",
            "| Level | Method | ATE RMSE (m) | Gate Pass (%) | Success Rate (%) | Collision (%) | Jerk (m/s³) | Latency (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]

        for level, methods in results.items():
            for method, agg in methods.items():
                ate = agg.get("ate_rmse", {}).get("mean", 0.0)
                ate_std = agg.get("ate_rmse", {}).get("std", 0.0)
                gate_pass = agg.get("gate_pass_rate", {}).get("mean", 0.0) * 100.0
                all_succ = agg.get("success_rate_all_gates", {}).get("mean", 0.0) * 100.0
                coll = agg.get("collision_rate", {}).get("mean", 0.0) * 100.0
                jerk = agg.get("mean_jerk", {}).get("mean", 0.0)
                lat = agg.get("inference_time_ms", {}).get("mean", 0.0)

                md_lines.append(
                    f"| **{level}** | `{method}` | {ate:.3f} ± {ate_std:.3f} | {gate_pass:.1f}% | {all_succ:.1f}% | {coll:.1f}% | {jerk:.1f} | {lat:.1f} |"
                )

        md_content = "\n".join(md_lines)
        md_path = self.output_dir / "benchmark_report.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        return md_content
