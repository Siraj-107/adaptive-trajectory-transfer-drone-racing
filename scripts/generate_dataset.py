#!/usr/bin/env python3
"""
Entry point script: Generate synthetic dataset for training all 4 adaptation models.

Usage:
    # Generate complete dataset with balanced perturbation levels (1000 tracks)
    python scripts/generate_dataset.py --config config.yaml --perturbation all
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

from training.data_generator import DataGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic dataset for FPV drone trajectory adaptation models",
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
        default=None,
        help="Number of race tracks to synthesize (overrides config)",
    )
    parser.add_argument(
        "--perturbation",
        type=str,
        default="all",
        choices=["all", "small", "medium", "large"],
        help="Gate displacement perturbation intensity level ('all' stratifies across small/med/large)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Target data storage directory",
    )
    parser.add_argument(
        "--max_visual_tracks",
        type=int,
        default=None,
        help="Maximum tracks for visual camera observation rendering (default: all tracks)",
    )

    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    if cfg_path.exists():
        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)
        print(f"[+] Loaded configuration from {cfg_path}")
    else:
        print(f"[!] Warning: Config file not found at {cfg_path}, using defaults.")
        config = {}

    if args.output_dir:
        config.setdefault("data_generation", {})["output_dir"] = args.output_dir

    pert_levels = ["small", "medium", "large"] if args.perturbation == "all" else [args.perturbation]

    generator = DataGenerator(config)
    generator.generate_all(
        num_tracks=args.num_tracks,
        perturbation_levels=pert_levels,
        max_visual_tracks=args.max_visual_tracks,
    )
    print("\n[+] Dataset generation finished successfully.")


if __name__ == "__main__":
    main()
