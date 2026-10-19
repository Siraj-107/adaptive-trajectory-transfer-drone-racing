"""
Unified training loop for all models.

Provides:
- Configurable training for any of the 4 models
- Learning rate scheduling (cosine, step, plateau)
- Early stopping with patience
- Model checkpointing (best + last)
- TensorBoard logging
- Training/validation metrics tracking
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Callable
from tqdm import tqdm
import time
import json


class Trainer:
    """Unified model trainer with logging, checkpointing, and early stopping.

    Supports training any of the 4 pipeline models via a flexible
    forward_fn callback that handles model-specific input/output formatting.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: Optional[optim.Optimizer] = None,
        device: str = "auto",
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        model_name: str = "model",
    ):
        """
        Args:
            model: PyTorch model to train.
            loss_fn: Loss function module.
            optimizer: Optimizer. If None, Adam with default LR is used.
            device: Device to use ('auto', 'cuda', 'cpu').
            checkpoint_dir: Directory for model checkpoints.
            log_dir: Directory for TensorBoard logs.
            model_name: Name for logging and checkpointing.
        """
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.model_name = model_name

        # Optimizer
        if optimizer is None:
            self.optimizer = optim.Adam(
                model.parameters(), lr=1e-3, weight_decay=1e-4
            )
        else:
            self.optimizer = optimizer

        # Paths
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir) / model_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.training_history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }

    # ------------------------------------------------------------------ #
    #  Main training loop
    # ------------------------------------------------------------------ #

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        forward_fn: Optional[Callable] = None,
        lr_scheduler_type: str = "cosine",
        early_stopping_patience: int = 15,
        gradient_clip: float = 1.0,
    ) -> Dict:
        """Run the full training loop.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            epochs: Number of training epochs.
            forward_fn: Custom function(model, batch, device) → (pred_dict, target).
                        If None, a default is used.
            lr_scheduler_type: 'cosine', 'step', or 'plateau'.
            early_stopping_patience: Epochs to wait before early stopping.
            gradient_clip: Max gradient norm.

        Returns:
            Dict with training history and best metrics.
        """
        # Learning rate scheduler
        scheduler = self._create_scheduler(lr_scheduler_type, epochs)

        # Default forward function
        if forward_fn is None:
            forward_fn = self._default_forward_fn

        print(f"\n{'='*60}")
        print(f"Training: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        print(f"Epochs: {epochs}, Batch size: {train_loader.batch_size}")
        print(f"{'='*60}\n")

        start_time = time.time()

        for epoch in range(epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self._train_epoch(
                train_loader, forward_fn, gradient_clip
            )
            train_loss = train_metrics["total"]

            # Validate
            val_metrics = self._validate_epoch(val_loader, forward_fn)
            val_loss = val_metrics["total"]

            # Learning rate step
            current_lr = self.optimizer.param_groups[0]["lr"]
            if lr_scheduler_type == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

            # Logging
            self._log_epoch(epoch, train_metrics, val_metrics, current_lr)

            # History
            self.training_history["train_loss"].append(float(train_loss))
            self.training_history["val_loss"].append(float(val_loss))
            self.training_history["learning_rate"].append(current_lr)

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_checkpoint("best")
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self._save_checkpoint("last")

            # Early stopping
            if self.patience_counter >= early_stopping_patience:
                print(
                    f"\n  ⚠ Early stopping at epoch {epoch + 1} "
                    f"(patience={early_stopping_patience})"
                )
                break

        elapsed = time.time() - start_time
        print(f"\n✓ Training complete in {elapsed:.1f}s")
        print(f"  Best val loss: {self.best_val_loss:.6f}")

        # Save training history
        self._save_history()

        self.writer.close()

        return {
            "best_val_loss": float(self.best_val_loss),
            "final_train_loss": float(self.training_history["train_loss"][-1]),
            "epochs_trained": self.current_epoch + 1,
            "training_time": elapsed,
            "history": self.training_history,
        }

    # ------------------------------------------------------------------ #
    #  Epoch loops
    # ------------------------------------------------------------------ #

    def _train_epoch(
        self,
        loader: DataLoader,
        forward_fn: Callable,
        gradient_clip: float,
    ) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        epoch_losses = {}
        n_batches = 0

        for batch in loader:
            self.optimizer.zero_grad()

            # Forward
            pred, target = forward_fn(self.model, batch, self.device)
            loss_dict = self.loss_fn(pred, target)

            # Backward
            loss_dict["total"].backward()

            # Gradient clipping
            if gradient_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), gradient_clip
                )

            self.optimizer.step()

            # Accumulate losses
            for key, val in loss_dict.items():
                if key not in epoch_losses:
                    epoch_losses[key] = 0.0
                epoch_losses[key] += val.item()
            n_batches += 1

        # Average
        return {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

    @torch.no_grad()
    def _validate_epoch(
        self,
        loader: DataLoader,
        forward_fn: Callable,
    ) -> Dict[str, float]:
        """Run one validation epoch."""
        self.model.eval()
        epoch_losses = {}
        n_batches = 0

        for batch in loader:
            pred, target = forward_fn(self.model, batch, self.device)
            loss_dict = self.loss_fn(pred, target)

            for key, val in loss_dict.items():
                if key not in epoch_losses:
                    epoch_losses[key] = 0.0
                epoch_losses[key] += val.item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}

    # ------------------------------------------------------------------ #
    #  Default forward functions for each model type
    # ------------------------------------------------------------------ #

    @staticmethod
    def _default_forward_fn(model, batch, device):
        """Default: assume batch = (input, target), model returns dict."""
        inputs = batch[0].to(device)
        target = batch[-1].to(device)
        pred = model(inputs)
        return pred, target

    @staticmethod
    def gate_pose_forward(model, batch, device):
        """Forward function for GatePoseNet."""
        images, poses = batch
        images = images.to(device)
        poses = poses.to(device)
        pred = model(images)
        return pred, poses

    @staticmethod
    def displacement_forward(model, batch, device):
        """Forward function for DisplacementNet."""
        prev_gates, curr_gates, displacements = batch
        prev_gates = prev_gates.to(device)
        curr_gates = curr_gates.to(device)
        displacements = displacements.to(device)
        pred = model(prev_gates, curr_gates)
        return pred, displacements

    @staticmethod
    def trajectory_adapter_forward(model, batch, device):
        """Forward function for TrajectoryAdapterNet."""
        prev_traj, displacement, target_traj = batch
        prev_traj = prev_traj.to(device)
        displacement = displacement.to(device)
        target_traj = target_traj.to(device)
        pred = model(prev_traj, displacement)
        return pred, target_traj

    @staticmethod
    def refinement_forward(model, batch, device):
        """Forward function for TrajectoryRefinerNet."""
        coarse, refined = batch
        coarse = coarse.to(device)
        refined = refined.to(device)
        pred = model(coarse)
        return pred, refined

    # ------------------------------------------------------------------ #
    #  Scheduler
    # ------------------------------------------------------------------ #

    def _create_scheduler(self, scheduler_type: str, epochs: int):
        """Create learning rate scheduler."""
        if scheduler_type == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs
            )
        elif scheduler_type == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer, step_size=30, gamma=0.1
            )
        elif scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, patience=10, factor=0.5
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")

    # ------------------------------------------------------------------ #
    #  Logging & checkpointing
    # ------------------------------------------------------------------ #

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: Dict,
        val_metrics: Dict,
        lr: float,
    ):
        """Log epoch metrics to console and TensorBoard."""
        # Console
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1:4d} | "
                f"Train: {train_metrics['total']:.6f} | "
                f"Val: {val_metrics['total']:.6f} | "
                f"LR: {lr:.2e} | "
                f"Best: {self.best_val_loss:.6f} | "
                f"Patience: {self.patience_counter}"
            )

        # TensorBoard
        self.writer.add_scalar("loss/train_total", train_metrics["total"], epoch)
        self.writer.add_scalar("loss/val_total", val_metrics["total"], epoch)
        self.writer.add_scalar("lr", lr, epoch)

        for key, val in train_metrics.items():
            if key != "total":
                self.writer.add_scalar(f"train/{key}", val, epoch)
        for key, val in val_metrics.items():
            if key != "total":
                self.writer.add_scalar(f"val/{key}", val, epoch)

    def _save_checkpoint(self, tag: str):
        """Save model checkpoint."""
        path = self.checkpoint_dir / f"{self.model_name}_{tag}.pt"
        torch.save(self.model.state_dict(), path)

        # Also save optimizer state for resuming
        opt_path = self.checkpoint_dir / f"{self.model_name}_{tag}_optimizer.pt"
        torch.save(self.optimizer.state_dict(), opt_path)

    def _save_history(self):
        """Save training history to JSON."""
        history_path = self.checkpoint_dir / f"{self.model_name}_history.json"
        with open(history_path, "w") as f:
            json.dump(self.training_history, f, indent=2)

    def load_checkpoint(self, tag: str = "best"):
        """Load a saved checkpoint."""
        path = self.checkpoint_dir / f"{self.model_name}_{tag}.pt"
        if path.exists():
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            print(f"  ✓ Loaded checkpoint: {path}")
        else:
            print(f"  ✗ Checkpoint not found: {path}")
