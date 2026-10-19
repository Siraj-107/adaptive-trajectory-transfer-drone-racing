#!/usr/bin/env python3
"""
Entry point script: Comprehensive Evaluation & Benchmarking of Adapted Trajectories.

Evaluates adaptation performance across perturbation intensities, comparing:
- Replay Baseline (blind replay)
- Geometric Alignment (classical Procrustes)
- Hybrid Method (Geometric + ML Refiner)
- Full ML Pipeline (GatePoseNet -> DispNet -> AdapterNet -> RefinerNet)

Usage:
    python scripts/evaluate.py --config config.yaml --num_tracks 50
"""

import sys
import os
import io

if sys.platform == "win32":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import argparse
import yaml
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.adaptation_pipeline import AdaptationPipeline
from evaluation.benchmark import BenchmarkSuite
from evaluation.visualizer import Visualizer


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark and evaluate trajectory adaptation performance",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Directory containing trained model checkpoints (checkpoints/)",
    )
    parser.add_argument(
        "--num_tracks",
        type=int,
        default=50,
        help="Number of evaluation test tracks per perturbation intensity level",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/",
        help="Directory to save evaluation reports and metrics",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["small", "medium", "large"],
        choices=["small", "medium", "large"],
        help="Perturbation levels to benchmark",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["replay", "minsnap_replan", "geometric_only", "hybrid", "full_ml"],
        choices=["replay", "minsnap_replan", "geometric_only", "hybrid", "full_ml", "gt_displacement"],
        help="Adaptation methods to evaluate",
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

    chk_dir = args.checkpoint_dir or config.get("training", {}).get("checkpoint_dir", "checkpoints/")
    num_gates = config.get("environment", {}).get("num_gates", 5)
    num_waypoints = config.get("trajectory", {}).get("num_waypoints", 100)

    print("=" * 65)
    print("[EVAL] Initializing Evaluation Pipeline")
    print(f"   Gates: {num_gates} | Waypoints: {num_waypoints} | Checkpoint Dir: {chk_dir}")
    print("=" * 65)

    # Instantiate pipeline
    pipeline = AdaptationPipeline(num_gates=num_gates, num_waypoints=num_waypoints)

    # Check if checkpoints exist to load
    chk_path = Path(chk_dir)
    if chk_path.exists() and any(chk_path.glob("*.pt")):
        print(f"[+] Found checkpoints in {chk_path}, loading weights...")
        pipeline.load_models(chk_dir)
    else:
        print(f"[i] No existing checkpoints found in {chk_path}; building initialized models for evaluation.")
        pipeline.build_models(config)

    # Run benchmark
    suite = BenchmarkSuite(pipeline, config=config, output_dir=args.output_dir)
    results = suite.run_benchmark(
        num_eval_tracks=args.num_tracks,
        methods=args.methods,
        perturbation_levels=args.levels,
    )

    # Generate visual charts
    print("\n[FIGURES] Generating comparative charts...")
    vis = Visualizer(output_dir=Path(args.output_dir) / "figures")
    vis.plot_benchmark_bars(results, filename="benchmark_comparison.png")

    print("\n[+] Evaluation finished. All reports and figures generated.")


if __name__ == "__main__":
    main()
