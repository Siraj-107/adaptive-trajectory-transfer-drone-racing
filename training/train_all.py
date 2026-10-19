"""
Train all 4 models sequentially.

Orchestrates the training of:
1. GatePoseNet
2. DisplacementNet
3. TrajectoryAdapterNet
4. TrajectoryRefinerNet

Each model is trained independently on its specific dataset with
model-specific loss functions and forward functions.
"""

from __future__ import annotations

import sys
import os
import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    GatePoseNet,
    DisplacementNet,
    TrajectoryAdapterNet,
    TrajectoryRefinerNet,
)
from training.losses import (
    PoseLoss,
    DisplacementLoss,
    TrajectoryAdaptationLoss,
    PhysicsInformedRefinementLoss,
)
from training.datasets import (
    GatePoseDataset,
    DisplacementDataset,
    TrajectoryAdaptationDataset,
    RefinementDataset,
)
from training.trainer import Trainer


def train_all_models(config: Dict, model_filter: str = "all") -> Dict:
    """Train adaptation models and return training summaries.

    Args:
        config: Configuration dict from config.yaml.
        model_filter: 'all', 'gate_pose', 'displacement', 'adapter', or 'refiner'.

    Returns:
        Dict mapping model_name → training_results.
    """
    train_cfg = config.get("training", {})
    batch_size = train_cfg.get("batch_size", 64)
    epochs = train_cfg.get("epochs", 100)
    lr = train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 0.0001)
    lr_scheduler = train_cfg.get("lr_scheduler", "cosine")
    patience = train_cfg.get("early_stopping_patience", 15)
    gradient_clip = train_cfg.get("gradient_clip", 1.0)
    num_workers = train_cfg.get("num_workers", 0)
    checkpoint_dir = train_cfg.get("checkpoint_dir", "checkpoints/")
    log_dir = train_cfg.get("log_dir", "logs/")

    data_dir = config.get("data_generation", {}).get("output_dir", "data/")
    num_gates = config.get("environment", {}).get("num_gates", 5)
    num_waypoints = config.get("trajectory", {}).get("num_waypoints", 100)
    image_size = config.get("data_generation", {}).get("image_size", 128)

    results = {}

    # ------------------------------------------------------------------ #
    #  1. GatePoseNet
    # ------------------------------------------------------------------ #
    if model_filter in ("all", "gate_pose", "gate_pose_net"):
        print("\n" + "=" * 60)
        print("  Model 1/4: GatePoseNet")
        print("=" * 60)

        gpn_cfg = config.get("gate_pose_net", {})
        model1 = GatePoseNet(
            backbone=gpn_cfg.get("backbone", "resnet18"),
            pretrained=gpn_cfg.get("pretrained", False),
            image_size=gpn_cfg.get("image_size", image_size),
            dropout=gpn_cfg.get("dropout", 0.2),
        )

        train_ds1 = GatePoseDataset(data_dir, "train", image_size)
        val_ds1 = GatePoseDataset(data_dir, "val", image_size, augment=False)

        trainer1 = Trainer(
            model=model1,
            loss_fn=PoseLoss(),
            optimizer=optim.Adam(model1.parameters(), lr=lr, weight_decay=weight_decay),
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            model_name="gate_pose_net",
        )

        results["gate_pose_net"] = trainer1.train(
            train_loader=DataLoader(train_ds1, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            val_loader=DataLoader(val_ds1, batch_size=batch_size, num_workers=num_workers),
            epochs=epochs,
            forward_fn=Trainer.gate_pose_forward,
            lr_scheduler_type=lr_scheduler,
            early_stopping_patience=patience,
            gradient_clip=gradient_clip,
        )

    # ------------------------------------------------------------------ #
    #  2. DisplacementNet
    # ------------------------------------------------------------------ #
    if model_filter in ("all", "displacement", "displacement_net"):
        print("\n" + "=" * 60)
        print("  Model 2/4: DisplacementNet")
        print("=" * 60)

        dn_cfg = config.get("displacement_net", {})
        model2 = DisplacementNet(
            num_gates=num_gates,
            hidden_dims=tuple(dn_cfg.get("hidden_dims", [256, 128, 64])),
            dropout=dn_cfg.get("dropout", 0.1),
            use_residual=dn_cfg.get("use_residual", True),
        )

        train_ds2 = DisplacementDataset(data_dir, "train", num_gates)
        val_ds2 = DisplacementDataset(data_dir, "val", num_gates)

        trainer2 = Trainer(
            model=model2,
            loss_fn=DisplacementLoss(),
            optimizer=optim.Adam(model2.parameters(), lr=lr, weight_decay=weight_decay),
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            model_name="displacement_net",
        )

        results["displacement_net"] = trainer2.train(
            train_loader=DataLoader(train_ds2, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            val_loader=DataLoader(val_ds2, batch_size=batch_size, num_workers=num_workers),
            epochs=epochs,
            forward_fn=Trainer.displacement_forward,
            lr_scheduler_type=lr_scheduler,
            early_stopping_patience=patience,
            gradient_clip=gradient_clip,
        )

    # ------------------------------------------------------------------ #
    #  3. TrajectoryAdapterNet
    # ------------------------------------------------------------------ #
    if model_filter in ("all", "adapter", "trajectory_adapter_net"):
        print("\n" + "=" * 60)
        print("  Model 3/4: TrajectoryAdapterNet")
        print("=" * 60)

        tan_cfg = config.get("trajectory_adapter_net", {})
        disp_dim = num_gates * 6

        model3 = TrajectoryAdapterNet(
            in_channels=tan_cfg.get("in_channels", 6),
            encoder_channels=tuple(tan_cfg.get("encoder_channels", [64, 128, 256])),
            decoder_channels=tuple(tan_cfg.get("decoder_channels", [256, 128, 64])),
            displacement_dim=disp_dim,
            use_film=tan_cfg.get("use_film", True),
            kernel_size=tan_cfg.get("kernel_size", 5),
            dropout=tan_cfg.get("dropout", 0.1),
        )

        train_ds3 = TrajectoryAdaptationDataset(data_dir, "train", num_waypoints, num_gates)
        val_ds3 = TrajectoryAdaptationDataset(data_dir, "val", num_waypoints, num_gates)

        trainer3 = Trainer(
            model=model3,
            loss_fn=TrajectoryAdaptationLoss(),
            optimizer=optim.Adam(model3.parameters(), lr=lr, weight_decay=weight_decay),
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            model_name="trajectory_adapter_net",
        )

        results["trajectory_adapter_net"] = trainer3.train(
            train_loader=DataLoader(train_ds3, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            val_loader=DataLoader(val_ds3, batch_size=batch_size, num_workers=num_workers),
            epochs=epochs,
            forward_fn=Trainer.trajectory_adapter_forward,
            lr_scheduler_type=lr_scheduler,
            early_stopping_patience=patience,
            gradient_clip=gradient_clip,
        )

    # ------------------------------------------------------------------ #
    #  4. TrajectoryRefinerNet
    # ------------------------------------------------------------------ #
    if model_filter in ("all", "refiner", "trajectory_refiner_net"):
        print("\n" + "=" * 60)
        print("  Model 4/4: TrajectoryRefinerNet")
        print("=" * 60)

        trn_cfg = config.get("trajectory_refiner_net", {})
        model4 = TrajectoryRefinerNet(
            num_waypoints=num_waypoints,
            state_dim=6,
            hidden_dims=tuple(trn_cfg.get("hidden_dims", [512, 256, 128])),
            dropout=trn_cfg.get("dropout", 0.1),
            residual_mode=trn_cfg.get("residual_mode", True),
            max_correction=trn_cfg.get("max_correction", 0.5) if "max_correction" in trn_cfg else 0.5,
        )

        train_ds4 = RefinementDataset(data_dir, "train", num_waypoints)
        val_ds4 = RefinementDataset(data_dir, "val", num_waypoints)

        trainer4 = Trainer(
            model=model4,
            loss_fn=PhysicsInformedRefinementLoss(),
            optimizer=optim.Adam(model4.parameters(), lr=lr, weight_decay=weight_decay),
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            model_name="trajectory_refiner_net",
        )

        results["trajectory_refiner_net"] = trainer4.train(
            train_loader=DataLoader(train_ds4, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            val_loader=DataLoader(val_ds4, batch_size=batch_size, num_workers=num_workers),
            epochs=epochs,
            forward_fn=Trainer.refinement_forward,
            lr_scheduler_type=lr_scheduler,
            early_stopping_patience=patience,
            gradient_clip=gradient_clip,
        )

    # ------------------------------------------------------------------ #
    #  Summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("  Training Summary")
    print("=" * 60)
    for name, res in results.items():
        print(
            f"  {name:30s} | "
            f"Best Val: {res['best_val_loss']:.6f} | "
            f"Epochs: {res['epochs_trained']:3d} | "
            f"Time: {res['training_time']:.1f}s"
        )

    # Save summary
    summary_path = Path(checkpoint_dir) / "training_summary.json"
    serializable = {
        k: {kk: vv for kk, vv in v.items() if kk != "history"}
        for k, v in results.items()
    }
    with open(summary_path, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"\n✓ Summary saved to {summary_path}")

    return results


# ------------------------------------------------------------------ #
#  CLI
# ------------------------------------------------------------------ #

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train all models")
    parser.add_argument(
        "--config", type=str, default="config.yaml", help="Config file path"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "gate_pose", "displacement", "adapter", "refiner"],
        help="Which model to train",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        print(f"Config not found at {config_path}, using defaults.")
        config = {}

    if args.epochs:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size:
        config.setdefault("training", {})["batch_size"] = args.batch_size

    train_all_models(config, model_filter=args.model)


if __name__ == "__main__":
    main()
