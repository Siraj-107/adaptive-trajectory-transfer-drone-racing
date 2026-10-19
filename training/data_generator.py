"""
Synthetic data generation for FPV drone trajectory adaptation models.

Generates training data for all 4 models:
1. Gate pose images + labels for GatePoseNet
2. Gate displacement pairs for DisplacementNet
3. Trajectory adaptation triplets for TrajectoryAdapterNet
4. Coarse-to-refined trajectory pairs for TrajectoryRefinerNet

Features:
- Strict track-level splitting FIRST (zero data leakage)
- Deterministic random seeds (seed=42)
- Stratified perturbations (small, medium, large)
- Full trajectory dynamic limit enforcement (v <= 8.0 m/s, a <= 15.0 m/s²)
- Memory-efficient streaming to HDF5 files
- Full visual dataset (50,000 observations = 1000 tracks * 5 gates * 10 views)
"""

from __future__ import annotations

import numpy as np
import h5py
import json
from pathlib import Path
from typing import Optional, Dict, Tuple, List
from tqdm import tqdm

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from environment.visual_renderer import PinholeGateRenderer
from core.geometric_alignment import GeometricAligner


class DataGenerator:
    """Generates synthetic training data with strict track-level split isolation."""

    def __init__(self, config: Dict):
        self.config = config

        # Environment settings
        env_cfg = config.get("environment", {})
        self.num_gates = env_cfg.get("num_gates", 5)
        self.gate_width = env_cfg.get("gate_width", 1.5)
        self.gate_height = env_cfg.get("gate_height", 1.5)
        self.arena_size = tuple(env_cfg.get("arena_size", [20.0, 20.0, 10.0]))

        # Trajectory settings
        traj_cfg = config.get("trajectory", {})
        self.num_waypoints = traj_cfg.get("num_waypoints", 100)
        self.max_velocity = traj_cfg.get("max_velocity", 8.0)
        self.max_acceleration = traj_cfg.get("max_acceleration", 15.0)

        # Data generation settings
        data_cfg = config.get("data_generation", {})
        self.num_tracks = data_cfg.get("num_tracks", 1000)
        self.train_split = data_cfg.get("train_split", 0.7)
        self.val_split = data_cfg.get("val_split", 0.15)
        self.test_split = data_cfg.get("test_split", 0.15)
        self.images_per_gate = data_cfg.get("images_per_gate", 10)
        self.image_size = data_cfg.get("image_size", 128)
        self.output_dir = Path(data_cfg.get("output_dir", "data/"))

        # Perturbation settings
        perturb_cfg = config.get("perturbation", {})
        self.position_sigmas = perturb_cfg.get(
            "position_sigma", {"small": 0.5, "medium": 1.0, "large": 2.0}
        )
        self.rotation_sigmas = perturb_cfg.get(
            "rotation_sigma", {"small": 5.0, "medium": 15.0, "large": 30.0}
        )
        self.seed = perturb_cfg.get("seed", 42)

        # Trajectory generator
        self.traj_gen = MinSnapTrajectoryGenerator(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
            num_waypoints=self.num_waypoints,
        )

        # Visual renderer
        self.renderer = PinholeGateRenderer(
            image_size=self.image_size,
            fov_deg=90.0,
        )

    def partition_track_ids(self, n_tracks: int) -> Dict[str, np.ndarray]:
        """Pre-partition track IDs into train, validation, and test splits."""
        rng = np.random.default_rng(self.seed)
        track_ids = np.arange(n_tracks)
        shuffled = rng.permutation(track_ids)

        n_train = int(n_tracks * self.train_split)
        n_val = int(n_tracks * self.val_split)

        train_ids = np.sort(shuffled[:n_train])
        val_ids = np.sort(shuffled[n_train : n_train + n_val])
        test_ids = np.sort(shuffled[n_train + n_val :])

        train_set = set(train_ids.tolist())
        val_set = set(val_ids.tolist())
        test_set = set(test_ids.tolist())

        assert len(train_set & val_set) == 0, "Leakage detected between train and val!"
        assert len(train_set & test_set) == 0, "Leakage detected between train and test!"
        assert len(val_set & test_set) == 0, "Leakage detected between val and test!"
        assert len(train_set) + len(val_set) + len(test_set) == n_tracks, "Total track count mismatch!"

        return {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        }

    def generate_all(
        self,
        num_tracks: Optional[int] = None,
        perturbation_levels: Optional[List[str]] = None,
        max_visual_tracks: Optional[int] = None,
    ) -> Dict:
        """Generate complete dataset for all 4 models using streaming HDF5 writes."""
        n_tracks = num_tracks or self.num_tracks
        if perturbation_levels is None:
            perturbation_levels = ["small", "medium", "large"]

        self.output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*65}")
        print(f"[DATASET GENERATION] Total Tracks: {n_tracks}")
        print(f"Perturbation levels: {perturbation_levels}")
        print(f"Split ratio: {self.train_split:.0%} train | {self.val_split:.0%} val | {self.test_split:.0%} test")
        print(f"Waypoints: {self.num_waypoints} | Max V: {self.max_velocity} m/s | Max A: {self.max_acceleration} m/s²")
        print(f"Image views per gate: {self.images_per_gate} | Image size: {self.image_size}x{self.image_size}")
        print(f"{'='*65}\n")

        # Step 1: Track-level partitioning FIRST
        splits = self.partition_track_ids(n_tracks)
        train_set = set(splits["train"].tolist())
        val_set = set(splits["val"].tolist())
        test_set = set(splits["test"].tolist())

        split_metadata = {
            "num_tracks": n_tracks,
            "seed": self.seed,
            "train_count": len(splits["train"]),
            "val_count": len(splits["val"]),
            "test_count": len(splits["test"]),
            "train_ids": splits["train"].tolist(),
            "val_ids": splits["val"].tolist(),
            "test_ids": splits["test"].tolist(),
            "leakage_verification": {
                "train_val_overlap": len(train_set & val_set),
                "train_test_overlap": len(train_set & test_set),
                "val_test_overlap": len(val_set & test_set),
                "is_zero_leakage": bool(
                    len(train_set & val_set) == 0
                    and len(train_set & test_set) == 0
                    and len(val_set & test_set) == 0
                ),
            },
        }

        meta_path = self.output_dir / "split_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(split_metadata, f, indent=2)
        print(f"[+] Verified zero track leakage. Saved split metadata to {meta_path}")

        # Map each track_id to split name
        track_to_split = {}
        for s_name, ids in splits.items():
            for tid in ids:
                track_to_split[int(tid)] = s_name

        # Calculate visual rendering flag per track
        render_visual_for_track = {}
        if max_visual_tracks is not None and max_visual_tracks < n_tracks:
            vis_rng = np.random.default_rng(self.seed + 200)
            vis_train = set(vis_rng.choice(splits["train"], size=int(max_visual_tracks * self.train_split), replace=False))
            vis_val = set(vis_rng.choice(splits["val"], size=int(max_visual_tracks * self.val_split), replace=False))
            vis_test = set(vis_rng.choice(splits["test"], size=int(max_visual_tracks * self.test_split), replace=False))
            for tid in range(n_tracks):
                render_visual_for_track[tid] = (tid in vis_train or tid in vis_val or tid in vis_test)
        else:
            for tid in range(n_tracks):
                render_visual_for_track[tid] = True

        total_potential_visual_samples = n_tracks * self.num_gates * self.images_per_gate

        # Initialize HDF5 files for streaming
        hdf_files = {}
        hdf_dsets = {}
        str_dt = h5py.string_dtype()

        for s in ["train", "val", "test"]:
            # 1. Displacement
            f_disp = h5py.File(self.output_dir / f"displacement_{s}.h5", "w")
            hdf_files[f"disp_{s}"] = f_disp
            hdf_dsets[f"disp_{s}"] = {
                "prev_gates": f_disp.create_dataset("prev_gates", shape=(0, self.num_gates, 6), maxshape=(None, self.num_gates, 6), dtype=np.float32),
                "curr_gates": f_disp.create_dataset("curr_gates", shape=(0, self.num_gates, 6), maxshape=(None, self.num_gates, 6), dtype=np.float32),
                "displacements": f_disp.create_dataset("displacements", shape=(0, self.num_gates, 6), maxshape=(None, self.num_gates, 6), dtype=np.float32),
                "track_ids": f_disp.create_dataset("track_ids", shape=(0,), maxshape=(None,), dtype=np.int32),
                "perturbation_levels": f_disp.create_dataset("perturbation_levels", shape=(0,), maxshape=(None,), dtype=str_dt),
            }

            # 2. Trajectory Adaptation
            f_adapt = h5py.File(self.output_dir / f"trajectory_adaptation_{s}.h5", "w")
            hdf_files[f"adapt_{s}"] = f_adapt
            hdf_dsets[f"adapt_{s}"] = {
                "prev_trajectories": f_adapt.create_dataset("prev_trajectories", shape=(0, self.num_waypoints, 6), maxshape=(None, self.num_waypoints, 6), dtype=np.float32),
                "displacements": f_adapt.create_dataset("displacements", shape=(0, self.num_gates * 6), maxshape=(None, self.num_gates * 6), dtype=np.float32),
                "target_trajectories": f_adapt.create_dataset("target_trajectories", shape=(0, self.num_waypoints, 6), maxshape=(None, self.num_waypoints, 6), dtype=np.float32),
                "durations": f_adapt.create_dataset("durations", shape=(0,), maxshape=(None,), dtype=np.float32),
                "timestamps": f_adapt.create_dataset("timestamps", shape=(0, self.num_waypoints), maxshape=(None, self.num_waypoints), dtype=np.float32),
                "track_ids": f_adapt.create_dataset("track_ids", shape=(0,), maxshape=(None,), dtype=np.int32),
                "perturbation_levels": f_adapt.create_dataset("perturbation_levels", shape=(0,), maxshape=(None,), dtype=str_dt),
            }

            # 3. Refinement
            f_ref = h5py.File(self.output_dir / f"refinement_{s}.h5", "w")
            hdf_files[f"ref_{s}"] = f_ref
            hdf_dsets[f"ref_{s}"] = {
                "coarse_trajectories": f_ref.create_dataset("coarse_trajectories", shape=(0, self.num_waypoints, 6), maxshape=(None, self.num_waypoints, 6), dtype=np.float32),
                "refined_trajectories": f_ref.create_dataset("refined_trajectories", shape=(0, self.num_waypoints, 6), maxshape=(None, self.num_waypoints, 6), dtype=np.float32),
                "durations": f_ref.create_dataset("durations", shape=(0,), maxshape=(None,), dtype=np.float32),
                "timestamps": f_ref.create_dataset("timestamps", shape=(0, self.num_waypoints), maxshape=(None, self.num_waypoints), dtype=np.float32),
                "track_ids": f_ref.create_dataset("track_ids", shape=(0,), maxshape=(None,), dtype=np.int32),
                "perturbation_levels": f_ref.create_dataset("perturbation_levels", shape=(0,), maxshape=(None,), dtype=str_dt),
            }

            # 4. Gate Pose
            f_pose = h5py.File(self.output_dir / f"gate_pose_{s}.h5", "w")
            hdf_files[f"pose_{s}"] = f_pose
            hdf_dsets[f"pose_{s}"] = {
                "images": f_pose.create_dataset("images", shape=(0, self.image_size, self.image_size, 3), maxshape=(None, self.image_size, self.image_size, 3), dtype=np.uint8, chunks=(16, self.image_size, self.image_size, 3)),
                "poses": f_pose.create_dataset("poses", shape=(0, 6), maxshape=(None, 6), dtype=np.float32),
                "track_ids": f_pose.create_dataset("track_ids", shape=(0,), maxshape=(None,), dtype=np.int32),
                "gate_indices": f_pose.create_dataset("gate_indices", shape=(0,), maxshape=(None,), dtype=np.int32),
            }

        track_counts = {"train": 0, "val": 0, "test": 0}
        image_counts = {"train": 0, "val": 0, "test": 0}
        track_rng = np.random.default_rng(self.seed + 100)
        invalid_sample_count = 0

        # Generation Loop
        for track_id in tqdm(range(n_tracks), desc="Generating & streaming tracks"):
            split_name = track_to_split[track_id]
            pert_level = perturbation_levels[track_id % len(perturbation_levels)]
            pos_sigma = self.position_sigmas[pert_level]
            rot_sigma = self.rotation_sigmas[pert_level]

            sample = self._generate_single_track(
                track_id=track_id,
                rng=track_rng,
                pos_sigma=pos_sigma,
                rot_sigma=rot_sigma,
                render_images=render_visual_for_track[track_id],
            )

            is_valid, reason = self._verify_sample(sample)
            if not is_valid:
                invalid_sample_count += 1
                retry_rng = np.random.default_rng(self.seed + 10000 + track_id)
                sample = self._generate_single_track(
                    track_id=track_id,
                    rng=retry_rng,
                    pos_sigma=pos_sigma,
                    rot_sigma=rot_sigma,
                    render_images=render_visual_for_track[track_id],
                )
                is_valid, reason = self._verify_sample(sample)
                assert is_valid, f"Track {track_id} regeneration failed: {reason}"

            # Stream track sample to HDF5
            idx = track_counts[split_name]

            # 1. Displacement
            d_dsets = hdf_dsets[f"disp_{split_name}"]
            for k in ["prev_gates", "curr_gates", "displacements", "track_ids", "perturbation_levels"]:
                d_dsets[k].resize(idx + 1, axis=0)
            d_dsets["prev_gates"][idx] = sample["prev_gates"].astype(np.float32)
            d_dsets["curr_gates"][idx] = sample["curr_gates"].astype(np.float32)
            d_dsets["displacements"][idx] = sample["displacements"].astype(np.float32)
            d_dsets["track_ids"][idx] = int(track_id)
            d_dsets["perturbation_levels"][idx] = pert_level

            # 2. Trajectory Adaptation
            a_dsets = hdf_dsets[f"adapt_{split_name}"]
            for k in ["prev_trajectories", "displacements", "target_trajectories", "durations", "timestamps", "track_ids", "perturbation_levels"]:
                a_dsets[k].resize(idx + 1, axis=0)
            a_dsets["prev_trajectories"][idx] = sample["prev_trajectory"].astype(np.float32)
            a_dsets["displacements"][idx] = sample["displacements"].flatten().astype(np.float32)
            a_dsets["target_trajectories"][idx] = sample["target_trajectory"].astype(np.float32)
            a_dsets["durations"][idx] = float(sample["duration"])
            a_dsets["timestamps"][idx] = sample["timestamps"].astype(np.float32)
            a_dsets["track_ids"][idx] = int(track_id)
            a_dsets["perturbation_levels"][idx] = pert_level

            # 3. Refinement
            r_dsets = hdf_dsets[f"ref_{split_name}"]
            for k in ["coarse_trajectories", "refined_trajectories", "durations", "timestamps", "track_ids", "perturbation_levels"]:
                r_dsets[k].resize(idx + 1, axis=0)
            r_dsets["coarse_trajectories"][idx] = sample["coarse_trajectory"].astype(np.float32)
            r_dsets["refined_trajectories"][idx] = sample["target_trajectory"].astype(np.float32)
            r_dsets["durations"][idx] = float(sample["duration"])
            r_dsets["timestamps"][idx] = sample["timestamps"].astype(np.float32)
            r_dsets["track_ids"][idx] = int(track_id)
            r_dsets["perturbation_levels"][idx] = pert_level

            track_counts[split_name] += 1

            # 4. Gate Pose Images
            if sample.get("images") is not None and len(sample["images"]) > 0:
                p_dsets = hdf_dsets[f"pose_{split_name}"]
                n_imgs = len(sample["images"])
                start_img_idx = image_counts[split_name]
                end_img_idx = start_img_idx + n_imgs

                for k in ["images", "poses", "track_ids", "gate_indices"]:
                    p_dsets[k].resize(end_img_idx, axis=0)

                p_dsets["images"][start_img_idx:end_img_idx] = np.array(sample["images"], dtype=np.uint8)
                p_dsets["poses"][start_img_idx:end_img_idx] = np.array(sample["image_poses"], dtype=np.float32)
                p_dsets["track_ids"][start_img_idx:end_img_idx] = np.array([track_id] * n_imgs, dtype=np.int32)
                p_dsets["gate_indices"][start_img_idx:end_img_idx] = np.array(sample["gate_indices"], dtype=np.int32)

                image_counts[split_name] += n_imgs

        # Close all HDF5 files cleanly
        for f in hdf_files.values():
            f.close()

        print(f"\n[+] Generated {n_tracks} tracks successfully.")
        print(f"    Train: {track_counts['train']} tracks, {image_counts['train']} images")
        print(f"    Val:   {track_counts['val']} tracks, {image_counts['val']} images")
        print(f"    Test:  {track_counts['test']} tracks, {image_counts['test']} images")
        print(f"    Invalid regenerations: {invalid_sample_count}")

        summary = {
            "total_tracks": n_tracks,
            "train_tracks": track_counts["train"],
            "val_tracks": track_counts["val"],
            "test_tracks": track_counts["test"],
            "total_visual_potential": total_potential_visual_samples,
            "train_visual_samples": image_counts["train"],
            "val_visual_samples": image_counts["val"],
            "test_visual_samples": image_counts["test"],
            "invalid_sample_count": invalid_sample_count,
        }

        return summary

    def _generate_single_track(
        self,
        track_id: int,
        rng: np.random.Generator,
        pos_sigma: float,
        rot_sigma: float,
        render_images: bool = True,
    ) -> Dict:
        """Generate a single track with reference, perturbed, and coarse trajectories."""
        # 1. Reference Track
        prev_track = RaceTrack.generate_random(
            num_gates=self.num_gates,
            arena_size=self.arena_size,
            gate_width=self.gate_width,
            gate_height=self.gate_height,
            rng=rng,
        )

        # 2. Reference Trajectory
        raw_prev_traj = self.traj_gen.generate_from_gates(prev_track.gates)
        prev_traj = raw_prev_traj.resample(self.num_waypoints)
        prev_traj, _ = prev_traj.enforce_dynamic_limits(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )

        # 3. Perturbed Track
        curr_track = prev_track.perturb(
            position_sigma=pos_sigma,
            rotation_sigma_deg=rot_sigma,
            rng=rng,
        )

        # 4. Displacements
        displacements = prev_track.compute_displacements(curr_track)

        # 5. Target Trajectory
        raw_target_traj = self.traj_gen.generate_from_gates(curr_track.gates)
        target_traj = raw_target_traj.resample(self.num_waypoints)
        target_traj, _ = target_traj.enforce_dynamic_limits(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )

        # 6. Coarse Trajectory
        coarse_traj = GeometricAligner.align(
            prev_track, curr_track, prev_traj,
            method="local_deformation",
        )
        coarse_traj = coarse_traj.resample(self.num_waypoints)
        coarse_traj, _ = coarse_traj.enforce_dynamic_limits(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )

        # 7. Render Gate Views
        images = []
        image_poses = []
        gate_indices = []
        if render_images:
            for g_idx, gate in enumerate(curr_track.gates):
                views = self.renderer.render_gate_views(
                    gate,
                    num_views=self.images_per_gate,
                    rng=rng,
                )
                for img, pose in views:
                    images.append(img)
                    image_poses.append(pose)
                    gate_indices.append(g_idx)

        return {
            "track_id": track_id,
            "prev_gates": prev_track.to_pose_array(),
            "curr_gates": curr_track.to_pose_array(),
            "displacements": displacements,
            "prev_trajectory": prev_traj.to_state_matrix(),
            "target_trajectory": target_traj.to_state_matrix(),
            "coarse_trajectory": coarse_traj.to_state_matrix(),
            "duration": target_traj.duration,
            "timestamps": target_traj.timestamps,
            "prev_traj_obj": prev_traj,
            "target_traj_obj": target_traj,
            "coarse_traj_obj": coarse_traj,
            "images": images,
            "image_poses": image_poses,
            "gate_indices": gate_indices,
        }

    def _verify_sample(self, sample: Dict) -> Tuple[bool, str]:
        """Verify dynamic feasibility, NaN/Inf absence, and dimensions."""
        for key in ["prev_gates", "curr_gates", "displacements",
                    "prev_trajectory", "target_trajectory", "coarse_trajectory"]:
            arr = np.asarray(sample[key])
            if np.isnan(arr).any():
                return False, f"NaN found in {key}"
            if np.isinf(arr).any():
                return False, f"Inf found in {key}"

        if sample["target_trajectory"].shape[0] != self.num_waypoints:
            return False, f"Waypoint count {sample['target_trajectory'].shape[0]} != {self.num_waypoints}"

        p_traj = sample["prev_traj_obj"]
        t_traj = sample["target_traj_obj"]
        c_traj = sample["coarse_traj_obj"]

        if p_traj.max_velocity > self.max_velocity + 0.05:
            return False, f"prev_traj max velocity {p_traj.max_velocity:.2f} exceeds {self.max_velocity}"
        if p_traj.max_acceleration > self.max_acceleration + 0.05:
            return False, f"prev_traj max acceleration {p_traj.max_acceleration:.2f} exceeds {self.max_acceleration}"

        if t_traj.max_velocity > self.max_velocity + 0.05:
            return False, f"target_traj max velocity {t_traj.max_velocity:.2f} exceeds {self.max_velocity}"
        if t_traj.max_acceleration > self.max_acceleration + 0.05:
            return False, f"target_traj max acceleration {t_traj.max_acceleration:.2f} exceeds {self.max_acceleration}"

        if c_traj.max_velocity > self.max_velocity + 0.05:
            return False, f"coarse_traj max velocity {c_traj.max_velocity:.2f} exceeds {self.max_velocity}"
        if c_traj.max_acceleration > self.max_acceleration + 0.05:
            return False, f"coarse_traj max acceleration {c_traj.max_acceleration:.2f} exceeds {self.max_acceleration}"

        return True, "Valid"
