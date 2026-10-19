#!/usr/bin/env python3
"""
Entry point script: Run Architectural Ablation Studies on Trajectory Adaptation Pipeline.

Systematically validates the necessity and contribution of:
1. Full Multi-ML Pipeline
2. Removal of TrajectoryRefinerNet (physics loss impact)
3. Classical Geometric Alignment Baseline (No-ML comparison)
4. Hybrid (Geometric alignment + ML refiner)
5. Oracle Displacement (disentangling perception errors from trajectory deformation)

Usage:
    python scripts/run_ablation.py --num_tracks 50 --output_dir results/ablation/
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
from evaluation.ablation import AblationStudy


def main():
    parser = argparse.ArgumentParser(
        description="Run architectural ablation studies for drone trajectory adaptation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--num_tracks",
        type=int,
        default=30,
        help="Number of randomized evaluation track layouts",
    )
    parser.add_argument(
        "--pos_sigma",
        type=float,
        default=1.0,
        help="Gate position perturbation noise std (meters)",
    )
    parser.add_argument(
        "--rot_sigma",
        type=float,
        default=15.0,
        help="Gate rotation perturbation noise std (degrees)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/ablation/",
        help="Directory to save ablation outputs",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Checkpoint directory with model weights",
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

    # Initialize pipeline
    pipeline = AdaptationPipeline(num_gates=num_gates, num_waypoints=num_waypoints)
    chk_path = Path(chk_dir)
    if chk_path.exists() and any(chk_path.glob("*.pt")):
        pipeline.load_models(chk_dir)
    else:
        pipeline.build_models(config)

    study = AblationStudy(pipeline=pipeline, output_dir=args.output_dir)
    study.run_study(
        num_eval_tracks=args.num_tracks,
        pos_sigma=args.pos_sigma,
        rot_sigma=args.rot_sigma,
    )

    print("\n[+] Ablation study completed. Results and markdown reports generated.")


if __name__ == "__main__":
    main()
