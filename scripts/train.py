#!/usr/bin/env python3
"""
Entry point script: Train trajectory adaptation models.

Usage:
    # Train all models
    python scripts/train.py --config config.yaml --epochs 50

    # Train a specific model only
    python scripts/train.py --model displacement --epochs 100 --batch_size 64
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

from training.train_all import train_all_models


def main():
    parser = argparse.ArgumentParser(
        description="Train FPV drone trajectory adaptation models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "gate_pose", "displacement", "adapter", "refiner"],
        help="Model to train ('all' trains all 4 sequentially)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs to train (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (overrides config)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Computation device ('auto', 'cuda', 'cpu')",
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

    # Apply overrides
    train_cfg = config.setdefault("training", {})
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        train_cfg["learning_rate"] = args.lr
    if args.device is not None:
        train_cfg["device"] = args.device

    print("=" * 65)
    print(f"[TRAIN] Training Mode: [{args.model.upper()}]")
    print(f"   Epochs: {train_cfg.get('epochs', 100)} | Batch Size: {train_cfg.get('batch_size', 64)} | LR: {train_cfg.get('learning_rate', 0.001)}")
    print("=" * 65)

    results = train_all_models(config, model_filter=args.model)
    print("\n[+] Training process completed.")
    return results


if __name__ == "__main__":
    main()
