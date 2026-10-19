#!/usr/bin/env python3
"""
Train GatePoseNet using pretrained ResNet-18 feature extraction.

Extracts features from pretrained ResNet-18 backbone and trains
the PoseRegressionHead to minimize PoseLoss across train and val splits.
Saves complete GatePoseNet state_dict checkpoints and history.
"""

import sys
import os
import io
import json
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
from torch.utils.data import DataLoader, Subset, TensorDataset
import yaml

from models.gate_pose_net import GatePoseNet
from training.datasets import GatePoseDataset
from training.losses import PoseLoss


def train_gate_pose_net(
    config_path: str = "config.yaml",
    n_train_samples: int = 5000,
    n_val_samples: int = 1000,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 0.001,
):
    print("=" * 60)
    print("  Model 1/4: GatePoseNet Training (Transfer Learning)")
    print("=" * 60)
    
    torch.set_num_threads(4)
    device = torch.device("cpu")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    data_dir = config.get("data_generation", {}).get("output_dir", "data/")
    checkpoint_dir = Path(config.get("training", {}).get("checkpoint_dir", "checkpoints/"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Instantiate full GatePoseNet with pretrained backbone
    model = GatePoseNet(backbone="resnet18", pretrained=True, dropout=0.2).to(device)
    model.eval()
    
    # Load dataset
    print(f"[1/3] Loading raw image datasets from {data_dir}...")
    train_ds = GatePoseDataset(data_dir, "train", augment=False)
    val_ds = GatePoseDataset(data_dir, "val", augment=False)
    
    n_train = min(n_train_samples, len(train_ds))
    n_val = min(n_val_samples, len(val_ds))
    print(f"      Extracting features for {n_train} train samples, {n_val} val samples...")
    
    train_sub = Subset(train_ds, range(n_train))
    val_sub = Subset(val_ds, range(n_val))
    
    train_loader = DataLoader(train_sub, batch_size=128, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_sub, batch_size=128, shuffle=False, num_workers=0)
    
    t0 = time.time()
    
    # Feature extraction
    def extract_features(loader):
        feats, poses = [], []
        with torch.no_grad():
            for imgs, p in loader:
                imgs = imgs.to(device)
                f = model.avgpool(model.backbone(imgs)).flatten(1)
                feats.append(f.cpu())
                poses.append(p.cpu())
        return torch.cat(feats, dim=0), torch.cat(poses, dim=0)

    train_feats, train_poses = extract_features(train_loader)
    val_feats, val_poses = extract_features(val_loader)
    extract_time = time.time() - t0
    print(f"      Feature extraction completed in {extract_time:.1f}s.")
    print(f"      Train features shape: {train_feats.shape}, Val features shape: {val_feats.shape}")
    
    # Train PoseRegressionHead
    print(f"[2/3] Training PoseRegressionHead for {epochs} epochs...")
    feat_train_ds = TensorDataset(train_feats, train_poses)
    feat_val_ds = TensorDataset(val_feats, val_poses)
    
    f_train_loader = DataLoader(feat_train_ds, batch_size=batch_size, shuffle=True)
    f_val_loader = DataLoader(feat_val_ds, batch_size=batch_size, shuffle=False)
    
    loss_fn = PoseLoss().to(device)
    optimizer = optim.Adam(model.pose_head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {"train_loss": [], "val_loss": [], "learning_rate": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_head_state = None
    
    train_start = time.time()
    for epoch in range(epochs):
        model.pose_head.train()
        train_loss = 0.0
        n_train_batches = 0
        for f_batch, p_batch in f_train_loader:
            optimizer.zero_grad()
            pred = model.pose_head(f_batch)
            loss_dict = loss_fn(pred, p_batch)
            loss = loss_dict["total"]
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_train_batches += 1
            
        train_loss /= n_train_batches
        
        # Validation
        model.pose_head.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for f_batch, p_batch in f_val_loader:
                pred = model.pose_head(f_batch)
                loss_dict = loss_fn(pred, p_batch)
                val_loss += loss_dict["total"].item()
                n_val_batches += 1
        val_loss /= n_val_batches
        
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["learning_rate"].append(current_lr)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_head_state = {k: v.cpu().clone() for k, v in model.pose_head.state_dict().items()}
            
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | LR: {current_lr:.2e} | Best Val: {best_val_loss:.6f}")

    train_elapsed = time.time() - train_start
    print(f"      Head training completed in {train_elapsed:.1f}s.")
    print(f"      Best Epoch: {best_epoch} | Best Val Loss: {best_val_loss:.6f}")
    
    # Save checkpoints with full GatePoseNet model state_dict
    print(f"[3/3] Saving GatePoseNet checkpoints...")
    # 1. Best checkpoint
    model.pose_head.load_state_dict(best_head_state)
    best_ckpt_path = checkpoint_dir / "gate_pose_net_best.pt"
    torch.save(model.state_dict(), best_ckpt_path)
    
    # 2. Last checkpoint
    last_ckpt_path = checkpoint_dir / "gate_pose_net_last.pt"
    torch.save(model.state_dict(), last_ckpt_path)
    
    # 3. Default name for pipeline loading
    default_ckpt_path = checkpoint_dir / "gate_pose_net.pt"
    torch.save(model.state_dict(), default_ckpt_path)
    
    # 4. History
    history_path = checkpoint_dir / "gate_pose_net_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
        
    print(f"[+] Saved checkpoints to {best_ckpt_path} and history to {history_path}")
    
    # Update training summary JSON
    summary_path = checkpoint_dir / "training_summary.json"
    summary = {}
    if summary_path.exists():
        with open(summary_path, "r") as f:
            summary = json.load(f)
    summary["gate_pose_net"] = {
        "best_val_loss": float(best_val_loss),
        "final_train_loss": float(history["train_loss"][-1]),
        "epochs_trained": epochs,
        "training_time": extract_time + train_elapsed,
        "best_epoch": best_epoch,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        
    return {
        "best_val_loss": best_val_loss,
        "final_train_loss": history["train_loss"][-1],
        "epochs_trained": epochs,
        "best_epoch": best_epoch,
        "history": history,
    }


if __name__ == "__main__":
    train_gate_pose_net()
