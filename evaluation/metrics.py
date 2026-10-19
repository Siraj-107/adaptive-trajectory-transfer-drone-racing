"""
Evaluation metrics for adapted drone trajectories.

Provides rigorous scientific metrics for benchmarking trajectory adaptation:
1. Absolute Trajectory Error (ATE) - RMSE, MAE, Max, Median
2. Gate Passage & Collision Metrics - Pass rate, collision rate, clearance
3. Trajectory Smoothness - Jerk integral, mean jerk, curvature
4. Dynamic Feasibility - Velocity and acceleration limit violations
5. Gate Displacement Estimation Error - Translation and rotation errors
6. Batch Aggregation - Statistical summaries across test sets
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass, asdict

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.trajectory import Trajectory
from environment.race_track import RaceTrack
from core.collision_checker import CollisionChecker, SafetyReport


@dataclass
class TrajectoryEvalResult:
    """Summary of metrics for a single adapted trajectory."""

    # ATE metrics (vs Ground Truth optimal trajectory)
    ate_rmse: float = 0.0
    ate_mean: float = 0.0
    ate_std: float = 0.0
    ate_max: float = 0.0
    ate_median: float = 0.0

    # Gate passage & safety
    gate_pass_rate: float = 0.0
    all_gates_passed: bool = False
    complete_lap_success: bool = False
    has_collision: bool = False
    collision_count: int = 0
    mean_min_clearance: float = 0.0
    min_clearance_overall: float = 0.0
    is_safe: bool = False

    # Smoothness
    mean_jerk: float = 0.0
    max_jerk: float = 0.0
    jerk_integral: float = 0.0
    mean_curvature: float = 0.0
    max_curvature: float = 0.0

    # Dynamic feasibility
    max_velocity: float = 0.0
    max_acceleration: float = 0.0
    velocity_violation_rate: float = 0.0
    acceleration_violation_rate: float = 0.0
    is_dynamically_feasible: bool = True

    # Efficiency
    total_length: float = 0.0
    total_time: float = 0.0
    inference_time_ms: float = 0.0

    # Displacement error (optional, if predicted displacements provided)
    disp_trans_rmse: Optional[float] = None
    disp_trans_mae: Optional[float] = None
    disp_rot_rmse_deg: Optional[float] = None

    def to_dict(self) -> Dict[str, Union[float, bool, int]]:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


class TrajectoryMetrics:
    """Computes research and benchmarking metrics for trajectory adaptation."""

    @staticmethod
    def compute_ate(
        adapted_traj: Trajectory,
        gt_traj: Trajectory,
    ) -> Dict[str, float]:
        """Compute Absolute Trajectory Error (ATE) against ground truth.

        Args:
            adapted_traj: Predicted/adapted trajectory.
            gt_traj: Optimal ground-truth trajectory in the new environment.

        Returns:
            Dict containing rmse, mean, std, max, median Euclidean errors (meters).
        """
        # Resample to same waypoint count if mismatched
        if adapted_traj.n_waypoints != gt_traj.n_waypoints:
            adapted_resampled = adapted_traj.resample(gt_traj.n_waypoints)
            pos_pred = adapted_resampled.positions
            pos_gt = gt_traj.positions
        else:
            pos_pred = adapted_traj.positions
            pos_gt = gt_traj.positions

        distances = np.linalg.norm(pos_pred - pos_gt, axis=1)  # (N,)

        return {
            "ate_rmse": float(np.sqrt(np.mean(distances**2))),
            "ate_mean": float(np.mean(distances)),
            "ate_std": float(np.std(distances)),
            "ate_max": float(np.max(distances)),
            "ate_median": float(np.median(distances)),
        }

    @staticmethod
    def compute_gate_metrics(
        traj: Trajectory,
        track: RaceTrack,
        checker: Optional[CollisionChecker] = None,
    ) -> Dict[str, Union[float, bool, int]]:
        """Evaluate gate passage, clearance, and collisions.

        Args:
            traj: Trajectory to evaluate.
            track: Current RaceTrack with updated gate poses.
            checker: Optional CollisionChecker instance.

        Returns:
            Dict of gate passage, collision, and clearance statistics.
        """
        if checker is None:
            checker = CollisionChecker()

        report: SafetyReport = checker.check_trajectory(traj, track)

        clearances = list(report.min_clearances.values())
        mean_clearance = float(np.mean(clearances)) if clearances else 0.0
        min_clearance = float(np.min(clearances)) if clearances else 0.0

        all_passed = (report.gate_pass_rate >= 1.0) and (len(report.gate_collisions) == 0)

        return {
            "gate_pass_rate": float(report.gate_pass_rate),
            "all_gates_passed": bool(all_passed),
            "complete_lap_success": bool(all_passed),
            "has_collision": bool(len(report.gate_collisions) > 0),
            "collision_count": int(len(report.gate_collisions)),
            "mean_min_clearance": mean_clearance,
            "min_clearance_overall": min_clearance,
            "is_safe": bool(report.is_safe),
        }

    @staticmethod
    def compute_smoothness(traj: Trajectory) -> Dict[str, float]:
        """Compute trajectory smoothness and curvature metrics.

        Args:
            traj: Trajectory to evaluate.

        Returns:
            Dict of jerk and curvature statistics.
        """
        try:
            jerk = traj.compute_jerk()  # (N, 3)
            jerk_magnitudes = np.linalg.norm(jerk, axis=1)

            # Numerical integration of jerk squared: int ||j(t)||^2 dt
            dt = np.diff(traj.timestamps)
            if len(dt) > 0:
                dt_mid = np.pad(dt, (0, 1), mode="edge")
                jerk_integral = float(np.sum(jerk_magnitudes**2 * dt_mid))
            else:
                jerk_integral = float(np.sum(jerk_magnitudes**2))

            mean_jerk = float(np.mean(jerk_magnitudes))
            max_jerk = float(np.max(jerk_magnitudes))
        except Exception:
            mean_jerk = 0.0
            max_jerk = 0.0
            jerk_integral = 0.0

        try:
            curvature = traj.compute_curvature()
            mean_curvature = float(np.mean(curvature))
            max_curvature = float(np.max(curvature))
        except Exception:
            mean_curvature = 0.0
            max_curvature = 0.0

        return {
            "mean_jerk": mean_jerk,
            "max_jerk": max_jerk,
            "jerk_integral": jerk_integral,
            "mean_curvature": mean_curvature,
            "max_curvature": max_curvature,
        }

    @staticmethod
    def compute_dynamic_feasibility(
        traj: Trajectory,
        max_velocity: float = 8.0,
        max_acceleration: float = 15.0,
    ) -> Dict[str, Union[float, bool]]:
        """Validate dynamic constraints (velocity and acceleration limits).

        Args:
            traj: Trajectory to evaluate.
            max_velocity: Maximum permitted speed (m/s).
            max_acceleration: Maximum permitted acceleration (m/s²).

        Returns:
            Dict of velocity/acceleration peaks and violation ratios.
        """
        vel_mag = np.linalg.norm(traj.velocities, axis=1)
        acc = traj.compute_accelerations()
        acc_mag = np.linalg.norm(acc, axis=1)

        v_viol = float(np.mean(vel_mag > max_velocity))
        a_viol = float(np.mean(acc_mag > max_acceleration))
        feasible = (v_viol == 0.0) and (a_viol == 0.0)

        return {
            "max_velocity": float(np.max(vel_mag)),
            "max_acceleration": float(np.max(acc_mag)),
            "velocity_violation_rate": v_viol,
            "acceleration_violation_rate": a_viol,
            "is_dynamically_feasible": bool(feasible),
        }

    @staticmethod
    def compute_displacement_error(
        pred_disp: np.ndarray,
        true_disp: np.ndarray,
    ) -> Dict[str, float]:
        """Compute gate displacement estimation error (Model 2 performance).

        Args:
            pred_disp: (G, 6) predicted displacements [dx, dy, dz, droll, dpitch, dyaw].
            true_disp: (G, 6) ground-truth displacements.

        Returns:
            Dict with translation RMSE/MAE (meters) and rotation RMSE (degrees).
        """
        pred = np.asarray(pred_disp, dtype=np.float64)
        true = np.asarray(true_disp, dtype=np.float64)

        # Translation error (dx, dy, dz)
        trans_diff = pred[:, :3] - true[:, :3]
        trans_dist = np.linalg.norm(trans_diff, axis=1)
        trans_rmse = float(np.sqrt(np.mean(trans_dist**2)))
        trans_mae = float(np.mean(trans_dist))

        # Rotation error (deg or rad; assuming degrees in input)
        rot_diff = pred[:, 3:] - true[:, 3:]
        rot_dist = np.linalg.norm(rot_diff, axis=1)
        rot_rmse = float(np.sqrt(np.mean(rot_dist**2)))

        return {
            "disp_trans_rmse": trans_rmse,
            "disp_trans_mae": trans_mae,
            "disp_rot_rmse_deg": rot_rmse,
        }

    @classmethod
    def evaluate_single(
        cls,
        adapted_traj: Trajectory,
        gt_traj: Optional[Trajectory],
        track: RaceTrack,
        checker: Optional[CollisionChecker] = None,
        inference_time_ms: float = 0.0,
        pred_disp: Optional[np.ndarray] = None,
        true_disp: Optional[np.ndarray] = None,
    ) -> TrajectoryEvalResult:
        """Run complete evaluation on a single adapted trajectory.

        Args:
            adapted_traj: Adapted trajectory.
            gt_traj: Ground truth trajectory (optional).
            track: Perturbed RaceTrack.
            checker: CollisionChecker instance.
            inference_time_ms: Adaptation pipeline runtime in ms.
            pred_disp: Optional predicted gate displacements.
            true_disp: Optional ground truth gate displacements.

        Returns:
            TrajectoryEvalResult with all calculated metrics.
        """
        result = TrajectoryEvalResult()
        result.total_length = float(adapted_traj.total_length)
        result.total_time = float(adapted_traj.timestamps[-1] - adapted_traj.timestamps[0])
        result.inference_time_ms = float(inference_time_ms)

        # ATE
        if gt_traj is not None:
            ate_res = cls.compute_ate(adapted_traj, gt_traj)
            result.ate_rmse = ate_res["ate_rmse"]
            result.ate_mean = ate_res["ate_mean"]
            result.ate_std = ate_res["ate_std"]
            result.ate_max = ate_res["ate_max"]
            result.ate_median = ate_res["ate_median"]

        # Gate & safety
        gate_res = cls.compute_gate_metrics(adapted_traj, track, checker)
        result.gate_pass_rate = gate_res["gate_pass_rate"]
        result.all_gates_passed = gate_res["all_gates_passed"]
        result.complete_lap_success = gate_res["complete_lap_success"]
        result.has_collision = gate_res["has_collision"]
        result.collision_count = gate_res["collision_count"]
        result.mean_min_clearance = gate_res["mean_min_clearance"]
        result.min_clearance_overall = gate_res["min_clearance_overall"]
        result.is_safe = gate_res["is_safe"]

        # Smoothness
        smooth_res = cls.compute_smoothness(adapted_traj)
        result.mean_jerk = smooth_res["mean_jerk"]
        result.max_jerk = smooth_res["max_jerk"]
        result.jerk_integral = smooth_res["jerk_integral"]
        result.mean_curvature = smooth_res["mean_curvature"]
        result.max_curvature = smooth_res["max_curvature"]

        # Feasibility
        feas_res = cls.compute_dynamic_feasibility(adapted_traj)
        result.max_velocity = feas_res["max_velocity"]
        result.max_acceleration = feas_res["max_acceleration"]
        result.velocity_violation_rate = feas_res["velocity_violation_rate"]
        result.acceleration_violation_rate = feas_res["acceleration_violation_rate"]
        result.is_dynamically_feasible = feas_res["is_dynamically_feasible"]

        # Displacement
        if pred_disp is not None and true_disp is not None:
            disp_res = cls.compute_displacement_error(pred_disp, true_disp)
            result.disp_trans_rmse = disp_res["disp_trans_rmse"]
            result.disp_trans_mae = disp_res["disp_trans_mae"]
            result.disp_rot_rmse_deg = disp_res["disp_rot_rmse_deg"]

        return result

    @staticmethod
    def aggregate_results(
        results: List[TrajectoryEvalResult],
    ) -> Dict[str, Dict[str, float]]:
        """Aggregate a collection of TrajectoryEvalResult into summary statistics.

        Computes mean, std, median, min, max for each metric across tracks.

        Args:
            results: List of TrajectoryEvalResult instances.

        Returns:
            Dict mapping metric_name -> {"mean": ..., "std": ..., "median": ..., "min": ..., "max": ...}
        """
        if not results:
            return {}

        keys = [
            "ate_rmse", "ate_mean", "ate_max", "ate_median",
            "gate_pass_rate", "mean_min_clearance", "min_clearance_overall",
            "mean_jerk", "max_jerk", "jerk_integral", "mean_curvature",
            "max_velocity", "max_acceleration", "total_length", "inference_time_ms",
        ]

        # Add optional keys if present
        if results[0].disp_trans_rmse is not None:
            keys.extend(["disp_trans_rmse", "disp_trans_mae", "disp_rot_rmse_deg"])

        aggregated = {}

        # Numeric float fields
        for k in keys:
            vals = [getattr(r, k) for r in results if getattr(r, k) is not None]
            if vals:
                arr = np.array(vals, dtype=np.float64)
                aggregated[k] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "median": float(np.median(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                }

        # Boolean / rate summaries
        n = len(results)
        aggregated["success_rate_all_gates"] = {
            "mean": float(sum(r.all_gates_passed for r in results) / n),
        }
        aggregated["complete_lap_success_rate"] = {
            "mean": float(sum(r.complete_lap_success for r in results) / n),
        }
        aggregated["collision_rate"] = {
            "mean": float(sum(r.has_collision for r in results) / n),
        }
        aggregated["safety_rate"] = {
            "mean": float(sum(r.is_safe for r in results) / n),
        }
        aggregated["dynamic_feasibility_rate"] = {
            "mean": float(sum(r.is_dynamically_feasible for r in results) / n),
        }

        return aggregated
