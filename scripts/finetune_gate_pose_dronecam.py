#!/usr/bin/env python3
"""
Fine-tune GatePoseNet for the drone-mounted camera (compute-light).

Reuses the existing trained backbone (checkpoints/gate_pose_net.pt).
By default (or with --freeze-backbone), features from the full pretrained backbone
are cached once, and the spatial-pooled pose regression head is trained on drone-view
renders (training/drone_view_data.py). This runs in ~2-3 minutes on CPU and achieves
reliable lateral & depth localization.
The original checkpoints and datasets are left untouched; results go to new files:

    data/gate_pose_dronecam_{train,val}.h5
    checkpoints/gate_pose_net_dronecam.pt  (+ .json sidecar with spatial_pool)
    results/visual_perception/finetune_summary.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.gate_pose_net import GatePoseNet
from training.drone_view_data import generate_drone_view_samples
from core.visual_perception import symmetric_rotation_error_deg


def load_or_generate(path: Path, seeds, data_seed):
    if path.exists():
        with h5py.File(path, "r") as f:
            return {k: f[k][:] for k in f}
    t = time.time()
    d = generate_drone_view_samples(seeds, data_seed=data_seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for k, v in d.items():
            f.create_dataset(k, data=v, compression="gzip", compression_opts=1)
    print(f"  generated {len(d['poses'])} samples -> {path.name} in {time.time() - t:.0f}s", flush=True)
    return d


@torch.no_grad()
def cache_features_stem(stem, images, bs=64):
    stem.eval()
    out = []
    for i in range(0, len(images), bs):
        x = torch.from_numpy(images[i:i + bs]).float().permute(0, 3, 1, 2) / 255.0
        out.append(stem(x).half())
    return torch.cat(out)


@torch.no_grad()
def cache_features_full_backbone(model, images, bs=64):
    model.eval()
    out = []
    for i in range(0, len(images), bs):
        x = torch.from_numpy(images[i:i + bs]).float().permute(0, 3, 1, 2) / 255.0
        f = model.backbone(x)
        f = model.avgpool(f).flatten(1)
        out.append(f)
    return torch.cat(out)


def head_forward_stem(model, feats):
    f = model.backbone[7](feats.float())
    f = model.avgpool(f).flatten(1)
    return model.pose_head(f)["pose"]


@torch.no_grad()
def evaluate_preds(pred, y):
    pos_err = np.linalg.norm(pred[:, :3] - y[:, :3], axis=1)
    rot = [
        symmetric_rotation_error_deg(
            Rotation.from_euler("xyz", p[3:]).as_matrix(), Rotation.from_euler("xyz", t[3:]).as_matrix()
        )
        for p, t in zip(pred, y)
    ]
    xy_err = np.linalg.norm(pred[:, :2] - y[:, :2], axis=1)
    return {
        "pos_err_mean_m": float(pos_err.mean()),
        "pos_err_median_m": float(np.median(pos_err)),
        "lateral_xy_err_mean_m": float(xy_err.mean()),
        "rot_err_mean_deg": float(np.mean(rot)),
        "rot_err_median_deg": float(np.median(rot)),
        "rot_err_p90_deg": float(np.percentile(rot, 90)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tracks", type=int, default=1200)
    ap.add_argument("--val-tracks", type=int, default=300)
    ap.add_argument("--spatial-pool", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--train-layer4", action="store_true", help="Train layer4 in addition to head")
    ap.add_argument("--out", default="checkpoints/gate_pose_net_dronecam.pt")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    print("[1/4] Drone-view data", flush=True)
    tr = load_or_generate(ROOT / "data/gate_pose_dronecam_train.h5",
                          range(400000, 400000 + args.train_tracks), 1)
    va = load_or_generate(ROOT / "data/gate_pose_dronecam_val.h5",
                          range(410000, 410000 + args.val_tracks), 2)

    print("[2/4] Model (reusing existing backbone weights)", flush=True)
    model = GatePoseNet(backbone="resnet18", pretrained=False, spatial_pool=args.spatial_pool)
    sd = torch.load(ROOT / "checkpoints/gate_pose_net.pt", map_location="cpu", weights_only=True)
    model.backbone.load_state_dict({k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")})

    ytr = torch.from_numpy(tr["poses"])
    yva = va["poses"]
    mean_pose = tr["poses"].mean(0)
    ref_pos = float(np.linalg.norm(va["poses"][:, :3] - mean_pose[:3], axis=1).mean())

    if not args.train_layer4:
        # Fast compute-light mode: cache full backbone (all layers frozen)
        print("[3/4] Caching full backbone features (fast mode)", flush=True)
        t = time.time()
        ftr = cache_features_full_backbone(model, tr["images"])
        fva = cache_features_full_backbone(model, va["images"])
        print(f"  cached features {tuple(ftr.shape)} in {time.time() - t:.0f}s", flush=True)

        print("[4/4] Training pose head", flush=True)
        opt = torch.optim.AdamW(model.pose_head.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best, best_state = None, None
        bs = args.batch_size

        for ep in range(args.epochs):
            model.pose_head.train()
            perm = torch.randperm(len(ftr))
            tot = 0.0
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                pred = model.pose_head(ftr[idx])["pose"]
                loss = F.smooth_l1_loss(pred, ytr[idx], beta=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            sched.step()

            if ep % 5 == 4 or ep == args.epochs - 1:
                model.pose_head.eval()
                with torch.no_grad():
                    pred_va = torch.cat([model.pose_head(fva[i:i + 256])["pose"] for i in range(0, len(fva), 256)]).numpy()
                m = evaluate_preds(pred_va, yva)
                print(f"  ep {ep + 1:3d} train_loss {tot / len(perm):.4f} | val pos {m['pos_err_mean_m']:.3f} m "
                      f"rot {m['rot_err_mean_deg']:.1f} deg", flush=True)
                score = m["pos_err_mean_m"] + m["rot_err_mean_deg"] / 90.0
                if best is None or score < best:
                    best = score
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        with torch.no_grad():
            pred_va = torch.cat([model.pose_head(fva[i:i + 256])["pose"] for i in range(0, len(fva), 256)]).numpy()
        final = evaluate_preds(pred_va, yva)

    else:
        # Stem caching mode: trains layer4 + head
        stem = model.backbone[:7]
        for p in stem.parameters():
            p.requires_grad = False
        print("[3/4] Caching frozen stem features", flush=True)
        t = time.time()
        ftr = cache_features_stem(stem, tr["images"])
        fva = cache_features_stem(stem, va["images"])
        print(f"  cached stem {tuple(ftr.shape)} in {time.time() - t:.0f}s", flush=True)

        print("[4/4] Training layer4 + head", flush=True)
        params = list(model.backbone[7].parameters()) + list(model.pose_head.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best, best_state = None, None

        for ep in range(args.epochs):
            model.train()
            model.backbone[:7].eval()
            perm = torch.randperm(len(ftr))
            tot = 0.0
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                pred = head_forward_stem(model, ftr[idx])
                loss = F.smooth_l1_loss(pred, ytr[idx], beta=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            sched.step()

            if ep % 5 == 4 or ep == args.epochs - 1:
                model.eval()
                with torch.no_grad():
                    pred_va = torch.cat([head_forward_stem(model, fva[i:i + 256]) for i in range(0, len(fva), 256)]).numpy()
                m = evaluate_preds(pred_va, yva)
                print(f"  ep {ep + 1:3d} train_loss {tot / len(perm):.4f} | val pos {m['pos_err_mean_m']:.3f} m "
                      f"rot {m['rot_err_mean_deg']:.1f} deg", flush=True)
                score = m["pos_err_mean_m"] + m["rot_err_mean_deg"] / 90.0
                if best is None or score < best:
                    best = score
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        with torch.no_grad():
            pred_va = torch.cat([head_forward_stem(model, fva[i:i + 256]) for i in range(0, len(fva), 256)]).numpy()
        final = evaluate_preds(pred_va, yva)

    final["mean_pose_baseline_pos_err_m"] = ref_pos
    print("FINAL val (camera frame):", json.dumps(final, indent=2), flush=True)

    if not args.no_save:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        out.with_suffix(".json").write_text(json.dumps({
            "spatial_pool": args.spatial_pool,
            "backbone": "resnet18",
            "train_samples": int(len(tr["poses"])),
            "val_samples": int(len(va["poses"])),
            "val_metrics": final,
            "note": "backbone init from gate_pose_net.pt; head trained on drone-view renders with spatial_pool",
        }, indent=2))
        res = ROOT / "results/visual_perception"
        res.mkdir(parents=True, exist_ok=True)
        (res / "finetune_summary.json").write_text(json.dumps({"args": vars(args), "val": final}, indent=2))
        print("saved", out, flush=True)


if __name__ == "__main__":
    main()
