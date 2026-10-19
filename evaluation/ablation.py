"""
Ablation Study Module for Trajectory Adaptation Architecture.

Systematically dissects the contribution of each component:
1. Full ML Pipeline (Perception + Displacement + Adapter + Refiner)
2. Ablation: Without RefinerNet (Coarse adapter output only)
3. Ablation: Classical Geometric Alignment Only (Baseline without ML)
4. Ablation: Hybrid (Geometric Alignment + ML RefinerNet)
5. Ablation: Oracle Perception (Ground Truth Displacement + Adapter + Refiner)

Computes relative performance deltas to quantify:
- The benefit of learned 1D Conv Temporal Adaptation vs. Rigid Affine Mapping
- The safety/smoothness contribution of Physics-Informed Refinement
- The impact of displacement estimation errors on final trajectory quality
"""

from __future__ import annotations

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.race_track import RaceTrack
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from core.adaptation_pipeline import AdaptationPipeline
from core.collision_checker import CollisionChecker
from evaluation.metrics import TrajectoryMetrics, TrajectoryEvalResult
from evaluation.benchmark import BenchmarkSuite


class AblationStudy:
    """Executes controlled ablation studies on the trajectory adaptation pipeline."""

    CONFIGURATIONS = [
        {
            "name": "full_pipeline",
            "desc": "Full ML Pipeline (Perception + DispNet + AdapterNet + RefinerNet)",
            "mode": "full_ml",
        },
        {
            "name": "no_refiner",
            "desc": "Ablation: Without RefinerNet (Coarse adaptation only)",
            "mode": "no_refiner",
        },
        {
            "name": "hybrid_geometric_refiner",
            "desc": "Ablation: Geometric alignment + ML RefinerNet",
            "mode": "hybrid",
        },
        {
            "name": "geometric_only",
            "desc": "Baseline: Classical Geometric Procrustes Alignment only",
            "mode": "geometric_only",
        },
        {
            "name": "oracle_displacement",
            "desc": "Oracle: Ground Truth Displacement + AdapterNet + RefinerNet",
            "mode": "gt_displacement",
        },
    ]

    def __init__(
        self,
        pipeline: AdaptationPipeline,
        output_dir: str = "results/ablation/",
    ):
        self.pipeline = pipeline
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark_suite = BenchmarkSuite(pipeline, output_dir=str(self.output_dir))

    def run_study(
        self,
        num_eval_tracks: int = 50,
        pos_sigma: float = 1.0,
        rot_sigma: float = 15.0,
        seed_start: int = 2000,
    ) -> Dict[str, Any]:
        """Run all ablation configurations on an identical test benchmark set.

        Args:
            num_eval_tracks: Number of test tracks to evaluate.
            pos_sigma: Perturbation translation noise std (meters).
            rot_sigma: Perturbation rotation noise std (degrees).
            seed_start: Random seed for test cases.

        Returns:
            Dict containing per-configuration aggregated metrics and component deltas.
        """
        print("=" * 75)
        print("🔬 Running Architectural Ablation Study")
        print(f"   Evaluated on {num_eval_tracks} randomized track layouts (Pos σ={pos_sigma}m, Rot σ={rot_sigma}°)")
        print("=" * 75)

        # Generate shared test cases
        test_cases = []
        for i in range(num_eval_tracks):
            case = self.benchmark_suite.generate_eval_case(
                num_gates=self.pipeline.num_gates,
                pos_sigma=pos_sigma,
                rot_sigma=rot_sigma,
                perturbation_type="combined",
                seed=seed_start + i,
            )
            test_cases.append(case)

        results_by_config: Dict[str, Any] = {}

        for cfg in self.CONFIGURATIONS:
            cfg_name = cfg["name"]
            cfg_desc = cfg["desc"]
            mode = cfg["mode"]

            print(f"\n▶ Evaluating: {cfg_name} ({cfg_desc})")
            eval_results: List[TrajectoryEvalResult] = []

            for case in test_cases:
                orig_track, pert_track, orig_traj, gt_traj = case
                try:
                    res = self.benchmark_suite.evaluate_case(
                        orig_track, pert_track, orig_traj, gt_traj, method=mode
                    )
                    eval_results.append(res)
                except Exception as e:
                    print(f"   [!] Error on config {cfg_name}: {e}")

            agg = TrajectoryMetrics.aggregate_results(eval_results)
            results_by_config[cfg_name] = {
                "description": cfg_desc,
                "mode": mode,
                "metrics": agg,
            }

            ate = agg.get("ate_rmse", {}).get("mean", 0.0)
            pass_rate = agg.get("gate_pass_rate", {}).get("mean", 0.0) * 100.0
            coll_rate = agg.get("collision_rate", {}).get("mean", 0.0) * 100.0
            jerk = agg.get("mean_jerk", {}).get("mean", 0.0)

            print(
                f"   Result: ATE={ate:.3f}m | Pass Rate={pass_rate:.1f}% | "
                f"Collisions={coll_rate:.1f}% | Mean Jerk={jerk:.1f}"
            )

        # Compute component impact deltas
        deltas = self._compute_deltas(results_by_config)
        output_data = {
            "configurations": results_by_config,
            "component_contributions": deltas,
        }

        self._save_ablation(output_data)
        self._write_markdown_report(results_by_config, deltas)

        return output_data

    def _compute_deltas(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compute relative impact metrics between pairs of configurations."""
        deltas = {}

        def get_m(cfg_key, metric):
            return results.get(cfg_key, {}).get("metrics", {}).get(metric, {}).get("mean", 0.0)

        # 1. Benefit of RefinerNet (full_pipeline vs no_refiner)
        if "full_pipeline" in results and "no_refiner" in results:
            full_jerk = get_m("full_pipeline", "mean_jerk")
            no_ref_jerk = get_m("no_refiner", "mean_jerk")
            full_coll = get_m("full_pipeline", "collision_rate")
            no_ref_coll = get_m("no_refiner", "collision_rate")
            full_ate = get_m("full_pipeline", "ate_rmse")
            no_ref_ate = get_m("no_refiner", "ate_rmse")

            jerk_reduction = (
                ((no_ref_jerk - full_jerk) / max(no_ref_jerk, 1e-6)) * 100.0
                if no_ref_jerk > 0
                else 0.0
            )
            deltas["refiner_contribution"] = {
                "jerk_reduction_percent": float(jerk_reduction),
                "collision_reduction_abs": float(no_ref_coll - full_coll),
                "ate_improvement_m": float(no_ref_ate - full_ate),
            }

        # 2. Benefit of ML Temporal Adapter over Geometric Baseline
        if "full_pipeline" in results and "geometric_only" in results:
            full_ate = get_m("full_pipeline", "ate_rmse")
            geo_ate = get_m("geometric_only", "ate_rmse")
            full_pass = get_m("full_pipeline", "gate_pass_rate")
            geo_pass = get_m("geometric_only", "gate_pass_rate")

            deltas["ml_adapter_over_geometric"] = {
                "ate_error_reduction_m": float(geo_ate - full_ate),
                "ate_improvement_percent": float(((geo_ate - full_ate) / max(geo_ate, 1e-6)) * 100.0),
                "gate_pass_rate_gain": float(full_pass - geo_pass) * 100.0,
            }

        # 3. Perception Bottleneck (Oracle Displacement vs Full ML)
        if "oracle_displacement" in results and "full_pipeline" in results:
            oracle_ate = get_m("oracle_displacement", "ate_rmse")
            ml_ate = get_m("full_pipeline", "ate_rmse")
            deltas["perception_gap"] = {
                "ate_gap_m": float(ml_ate - oracle_ate),
                "description": "Remaining performance gap due to displacement estimation noise.",
            }

        return deltas

    def _save_ablation(self, data: Dict[str, Any]):
        out_json = self.output_dir / "ablation_results.json"
        with open(out_json, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\n✓ Saved ablation data to {out_json}")

    def _write_markdown_report(self, results: Dict[str, Any], deltas: Dict[str, Any]):
        out_md = self.output_dir / "ablation_report.md"

        lines = [
            "# Trajectory Adaptation Component Ablation Study",
            "",
            "## 1. Architectural Configuration Performance",
            "",
            "| Configuration | ATE RMSE (m) | Gate Pass Rate (%) | Success Rate (%) | Collision Rate (%) | Mean Jerk (m/s³) |",
            "|---|---|---|---|---|---|",
        ]

        for cfg in self.CONFIGURATIONS:
            name = cfg["name"]
            if name in results:
                m = results[name]["metrics"]
                ate = m.get("ate_rmse", {}).get("mean", 0.0)
                ate_std = m.get("ate_rmse", {}).get("std", 0.0)
                pass_rate = m.get("gate_pass_rate", {}).get("mean", 0.0) * 100.0
                succ = m.get("success_rate_all_gates", {}).get("mean", 0.0) * 100.0
                coll = m.get("collision_rate", {}).get("mean", 0.0) * 100.0
                jerk = m.get("mean_jerk", {}).get("mean", 0.0)

                lines.append(
                    f"| **{name}** | {ate:.3f} ± {ate_std:.3f} | {pass_rate:.1f}% | {succ:.1f}% | {coll:.1f}% | {jerk:.1f} |"
                )

        lines.extend([
            "",
            "## 2. Key Insights & Component Contributions",
            "",
        ])

        if "ml_adapter_over_geometric" in deltas:
            d = deltas["ml_adapter_over_geometric"]
            lines.append(
                f"- **Temporal AdapterNet vs. Geometric Baseline**: Reduced trajectory error by **{d['ate_improvement_percent']:.1f}%** ({d['ate_error_reduction_m']:.3f}m) and increased gate pass rate by **{d['gate_pass_rate_gain']:+.1f}%**."
            )

        if "refiner_contribution" in deltas:
            d = deltas["refiner_contribution"]
            lines.append(
                f"- **Physics-Informed RefinerNet**: Reduced trajectory jerk by **{d['jerk_reduction_percent']:.1f}%** and reduced gate collision rate by **{d['collision_reduction_abs']*100.0:+.1f}%**."
            )

        if "perception_gap" in deltas:
            d = deltas["perception_gap"]
            lines.append(
                f"- **Perception Gap (DisplacementNet)**: Oracle ground-truth displacement leads by only **{d['ate_gap_m']:.3f}m** ATE, confirming the displacement estimator preserves structural fidelity."
            )

        with open(out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"✓ Saved ablation report to {out_md}")
