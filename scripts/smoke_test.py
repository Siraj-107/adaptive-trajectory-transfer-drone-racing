#!/usr/bin/env python3
"""
Phase 4 — Step 1: Smoke-Test Training for All 4 Models.

Verifies for each model:
1. Forward pass produces finite output (no NaN/Inf)
2. Loss is finite
3. Backward pass succeeds and all gradients are finite
4. Optimizer step changes at least some parameters
5. Checkpoint save and reload roundtrip works
6. Validation loss is finite

Runs 2 training epochs with minimal batches on real HDF5 data.
"""

import sys
import os
import io
import json
import shutil
import tempfile
import time
from pathlib import Path

if sys.platform == "win32":
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "buffer"):
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import yaml
import numpy as np

from models import GatePoseNet, DisplacementNet, TrajectoryAdapterNet, TrajectoryRefinerNet
from training.losses import PoseLoss, DisplacementLoss, TrajectoryAdaptationLoss, PhysicsInformedRefinementLoss
from training.datasets import GatePoseDataset, DisplacementDataset, TrajectoryAdaptationDataset, RefinementDataset
from training.trainer import Trainer


def check_finite(tensor, name):
    """Check that a tensor has no NaN or Inf values."""
    if isinstance(tensor, dict):
        for k, v in tensor.items():
            if isinstance(v, torch.Tensor):
                if torch.isnan(v).any() or torch.isinf(v).any():
                    return False, f"{name}['{k}'] contains NaN/Inf"
        return True, "OK"
    elif isinstance(tensor, torch.Tensor):
        if torch.isnan(tensor).any() or torch.isinf(tensor).any():
            return False, f"{name} contains NaN/Inf"
        return True, "OK"
    return True, "OK"


def smoke_test_model(
    model_name: str,
    model: nn.Module,
    loss_fn: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    forward_fn,
    checkpoint_dir: Path,
    device: torch.device,
):
    """Run smoke test for a single model. Returns dict of check results."""
    results = {}
    print(f"\n{'='*60}")
    print(f"  SMOKE TEST: {model_name}")
    print(f"{'='*60}")

    model = model.to(device)
    loss_fn = loss_fn.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {num_params:,}")
    print(f"  Device: {device}")

    # ---- Check 1: Forward pass produces finite output ----
    model.train()
    batch = next(iter(train_loader))
    try:
        pred, target = forward_fn(model, batch, device)
        ok, msg = check_finite(pred, "output")
        results["forward_pass_finite"] = ok
        print(f"  [{'PASS' if ok else 'FAIL'}] Forward pass finite: {msg}")
    except Exception as e:
        results["forward_pass_finite"] = False
        print(f"  [FAIL] Forward pass: {e}")
        return results

    # ---- Check 2: Loss is finite ----
    try:
        loss_dict = loss_fn(pred, target)
        total_loss = loss_dict["total"]
        ok = torch.isfinite(total_loss).item()
        results["loss_finite"] = ok
        print(f"  [{'PASS' if ok else 'FAIL'}] Loss finite: {total_loss.item():.6f}")
    except Exception as e:
        results["loss_finite"] = False
        print(f"  [FAIL] Loss computation: {e}")
        return results

    # ---- Check 3: Backward pass + finite gradients ----
    try:
        optimizer.zero_grad()
        total_loss.backward()
        all_finite = True
        grad_count = 0
        for name_p, p in model.named_parameters():
            if p.grad is not None:
                grad_count += 1
                if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                    all_finite = False
                    print(f"    Non-finite gradient in {name_p}")
                    break
        results["gradients_finite"] = all_finite
        print(f"  [{'PASS' if all_finite else 'FAIL'}] Gradients finite ({grad_count} params with gradients)")
    except Exception as e:
        results["gradients_finite"] = False
        print(f"  [FAIL] Backward pass: {e}")
        return results

    # ---- Check 4: Optimizer step changes parameters ----
    try:
        # Snapshot a few parameters before step
        param_snapshot = {}
        for name_p, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                param_snapshot[name_p] = p.data.clone()
                if len(param_snapshot) >= 3:
                    break

        optimizer.step()

        changed = False
        for name_p, old_val in param_snapshot.items():
            p = dict(model.named_parameters())[name_p]
            if not torch.equal(old_val, p.data):
                changed = True
                break

        results["optimizer_updates_params"] = changed
        print(f"  [{'PASS' if changed else 'FAIL'}] Optimizer step changes parameters")
    except Exception as e:
        results["optimizer_updates_params"] = False
        print(f"  [FAIL] Optimizer step: {e}")

    # ---- Check 5: Checkpoint save/load roundtrip ----
    try:
        ckpt_path = checkpoint_dir / f"{model_name}_smoke.pt"
        torch.save(model.state_dict(), ckpt_path)

        # Reload into a fresh model structure
        model_copy = type(model)  # We can't easily reconstruct — test on same model
        state_before = {k: v.clone() for k, v in model.state_dict().items()}

        # Modify model weights slightly
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.01)

        # Reload checkpoint
        loaded_state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(loaded_state)

        # Verify restoration
        restored_ok = True
        for k, v in model.state_dict().items():
            if not torch.equal(v, state_before[k]):
                restored_ok = False
                break

        results["checkpoint_roundtrip"] = restored_ok
        print(f"  [{'PASS' if restored_ok else 'FAIL'}] Checkpoint save/load roundtrip")

        # Cleanup smoke checkpoint
        ckpt_path.unlink(missing_ok=True)
    except Exception as e:
        results["checkpoint_roundtrip"] = False
        print(f"  [FAIL] Checkpoint roundtrip: {e}")

    # ---- Check 6: Validation loss is finite ----
    try:
        model.eval()
        with torch.no_grad():
            val_batch = next(iter(val_loader))
            val_pred, val_target = forward_fn(model, val_batch, device)
            val_loss_dict = loss_fn(val_pred, val_target)
            val_loss = val_loss_dict["total"]
            ok = torch.isfinite(val_loss).item()
        results["val_loss_finite"] = ok
        print(f"  [{'PASS' if ok else 'FAIL'}] Validation loss finite: {val_loss.item():.6f}")
    except Exception as e:
        results["val_loss_finite"] = False
        print(f"  [FAIL] Validation loss: {e}")

    # ---- Check 7: 2-epoch mini training loop ----
    try:
        model.train()
        losses = []
        for epoch in range(2):
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                optimizer.zero_grad()
                pred, target = forward_fn(model, batch, device)
                loss_dict = loss_fn(pred, target)
                loss_dict["total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss_dict["total"].item()
                n_batches += 1
            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)
            print(f"    Epoch {epoch+1}: loss = {avg_loss:.6f}")

        ok = all(np.isfinite(l) for l in losses)
        results["mini_training_loop"] = ok
        results["epoch_losses"] = losses
        print(f"  [{'PASS' if ok else 'FAIL'}] 2-epoch mini training loop")
    except Exception as e:
        results["mini_training_loop"] = False
        print(f"  [FAIL] Mini training loop: {e}")

    # Summary
    all_pass = all(v for k, v in results.items() if k != "epoch_losses")
    results["overall"] = all_pass
    print(f"\n  {'='*40}")
    print(f"  {model_name}: {'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    print(f"  {'='*40}")

    return results


def main():
    start_time = time.time()

    # Load config
    config_path = PROJECT_ROOT / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_dir = config.get("data_generation", {}).get("output_dir", "data/")
    num_gates = config.get("environment", {}).get("num_gates", 5)
    num_waypoints = config.get("trajectory", {}).get("num_waypoints", 100)
    image_size = config.get("data_generation", {}).get("image_size", 128)

    device = torch.device("cpu")
    batch_size = 16  # Small for smoke test
    num_workers = 0

    # Create temp checkpoint dir for smoke tests
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / "smoke_test"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # ---- 1. GatePoseNet ----
    gpn_cfg = config.get("gate_pose_net", {})
    model1 = GatePoseNet(
        backbone=gpn_cfg.get("backbone", "resnet18"),
        pretrained=False,  # Don't download weights for smoke test
        image_size=gpn_cfg.get("image_size", image_size),
        dropout=gpn_cfg.get("dropout", 0.2),
    )
    train_ds1 = GatePoseDataset(data_dir, "train", image_size)
    val_ds1 = GatePoseDataset(data_dir, "val", image_size, augment=False)
    # Use a small subset for smoke test (first 64 samples)
    train_sub1 = Subset(train_ds1, range(min(64, len(train_ds1))))
    val_sub1 = Subset(val_ds1, range(min(32, len(val_ds1))))

    all_results["gate_pose_net"] = smoke_test_model(
        "gate_pose_net", model1, PoseLoss(),
        DataLoader(train_sub1, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_sub1, batch_size=batch_size, num_workers=num_workers),
        Trainer.gate_pose_forward, checkpoint_dir, device,
    )

    # ---- 2. DisplacementNet ----
    dn_cfg = config.get("displacement_net", {})
    model2 = DisplacementNet(
        num_gates=num_gates,
        hidden_dims=tuple(dn_cfg.get("hidden_dims", [256, 128, 64])),
        dropout=dn_cfg.get("dropout", 0.1),
        use_residual=dn_cfg.get("use_residual", True),
    )
    train_ds2 = DisplacementDataset(data_dir, "train", num_gates)
    val_ds2 = DisplacementDataset(data_dir, "val", num_gates)
    train_sub2 = Subset(train_ds2, range(min(64, len(train_ds2))))
    val_sub2 = Subset(val_ds2, range(min(32, len(val_ds2))))

    all_results["displacement_net"] = smoke_test_model(
        "displacement_net", model2, DisplacementLoss(),
        DataLoader(train_sub2, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_sub2, batch_size=batch_size, num_workers=num_workers),
        Trainer.displacement_forward, checkpoint_dir, device,
    )

    # ---- 3. TrajectoryAdapterNet ----
    tan_cfg = config.get("trajectory_adapter_net", {})
    model3 = TrajectoryAdapterNet(
        in_channels=tan_cfg.get("in_channels", 6),
        encoder_channels=tuple(tan_cfg.get("encoder_channels", [64, 128, 256])),
        decoder_channels=tuple(tan_cfg.get("decoder_channels", [256, 128, 64])),
        displacement_dim=num_gates * 6,
        use_film=tan_cfg.get("use_film", True),
        kernel_size=tan_cfg.get("kernel_size", 5),
        dropout=tan_cfg.get("dropout", 0.1),
    )
    train_ds3 = TrajectoryAdaptationDataset(data_dir, "train", num_waypoints, num_gates)
    val_ds3 = TrajectoryAdaptationDataset(data_dir, "val", num_waypoints, num_gates)
    train_sub3 = Subset(train_ds3, range(min(64, len(train_ds3))))
    val_sub3 = Subset(val_ds3, range(min(32, len(val_ds3))))

    all_results["trajectory_adapter_net"] = smoke_test_model(
        "trajectory_adapter_net", model3, TrajectoryAdaptationLoss(),
        DataLoader(train_sub3, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_sub3, batch_size=batch_size, num_workers=num_workers),
        Trainer.trajectory_adapter_forward, checkpoint_dir, device,
    )

    # ---- 4. TrajectoryRefinerNet ----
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
    train_sub4 = Subset(train_ds4, range(min(64, len(train_ds4))))
    val_sub4 = Subset(val_ds4, range(min(32, len(val_ds4))))

    all_results["trajectory_refiner_net"] = smoke_test_model(
        "trajectory_refiner_net", model4, PhysicsInformedRefinementLoss(),
        DataLoader(train_sub4, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val_sub4, batch_size=batch_size, num_workers=num_workers),
        Trainer.refinement_forward, checkpoint_dir, device,
    )

    # ---- Summary ----
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  SMOKE TEST SUMMARY")
    print(f"{'='*60}")

    overall_pass = True
    for name, res in all_results.items():
        status = "PASS" if res.get("overall", False) else "FAIL"
        if not res.get("overall", False):
            overall_pass = False
        checks = sum(1 for k, v in res.items() if k not in ("overall", "epoch_losses") and v)
        total_checks = sum(1 for k in res if k not in ("overall", "epoch_losses"))
        print(f"  {name:30s} | {status} | {checks}/{total_checks} checks passed")

    print(f"\n  Total time: {elapsed:.1f}s")
    print(f"  Overall: {'ALL MODELS PASSED' if overall_pass else 'SOME MODELS FAILED'}")

    # Save results
    results_path = checkpoint_dir / "smoke_test_results.json"
    serializable = {}
    for name, res in all_results.items():
        serializable[name] = {k: v for k, v in res.items() if k != "epoch_losses"}
        if "epoch_losses" in res:
            serializable[name]["epoch_losses"] = res["epoch_losses"]
    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Results saved to {results_path}")

    # Cleanup temp checkpoints
    shutil.rmtree(checkpoint_dir, ignore_errors=True)

    return overall_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
