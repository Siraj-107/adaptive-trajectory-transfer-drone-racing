"""
Visualization Suite for Drone Trajectory Adaptation.

Provides:
1. 3D Race Track & Trajectory Plotting:
   - Renders 3D rectangular gate frames with orientation vectors
   - Overlays Previous, Adapted, and Ground-Truth trajectories
   - Highlights gate passage and collision points
2. Dynamic Profile Plots:
   - Position, Velocity, Acceleration, and Jerk vs. Time/Waypoint
3. Benchmark & Ablation Comparison Charts:
   - Bar plots for ATE, Gate Pass Rate, Collision Rate, Smoothness
4. Training Convergence Curves:
   - Multi-model loss history visualizer
"""

from __future__ import annotations

import os
import sys
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend suitable for headless scripts
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.gate import Gate
from environment.race_track import RaceTrack
from environment.trajectory import Trajectory


class Visualizer:
    """Scientific visualization utility for trajectory adaptation research."""

    def __init__(self, output_dir: str = "results/figures/"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Matplotlib style presets
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "lines.linewidth": 1.8,
            "grid.alpha": 0.3,
        })

    # ------------------------------------------------------------------ #
    #  3D Trajectory & Track Visualization
    # ------------------------------------------------------------------ #

    def plot_3d_adaptation(
        self,
        current_track: RaceTrack,
        adapted_traj: Trajectory,
        gt_traj: Optional[Trajectory] = None,
        previous_traj: Optional[Trajectory] = None,
        previous_track: Optional[RaceTrack] = None,
        title: str = "3D Trajectory Adaptation in Dynamic Gate Layout",
        filename: str = "trajectory_3d_adaptation.png",
        show_arrows: bool = True,
    ) -> Path:
        """Plot 3D visualization comparing previous, adapted, and ground truth trajectories.

        Args:
            current_track: RaceTrack with perturbed gates.
            adapted_traj: Output adapted trajectory from pipeline.
            gt_traj: Optional ground truth optimal trajectory.
            previous_traj: Optional original previous trajectory.
            previous_track: Optional original gate layout (plotted translucent).
            title: Title for the figure.
            filename: Output filename.
            show_arrows: Whether to plot gate normal direction arrows.

        Returns:
            Path to saved image.
        """
        fig = plt.figure(figsize=(12, 9), dpi=200)
        ax = fig.add_subplot(111, projection="3d")

        # 1. Plot Previous Track (Translucent Ghost)
        if previous_track is not None:
            self._draw_track_gates(ax, previous_track, color="gray", alpha=0.25, label="Previous Gates")

        # 2. Plot Current Track (Solid Blue/Orange)
        self._draw_track_gates(ax, current_track, color="#1f77b4", alpha=0.85, label="Current Gates", show_arrows=show_arrows)

        # 3. Plot Previous Trajectory (dashed gray)
        if previous_traj is not None:
            p_pos = previous_traj.positions
            ax.plot(
                p_pos[:, 0], p_pos[:, 1], p_pos[:, 2],
                linestyle="--", color="#7f7f7f", alpha=0.6, label="Previous Trajectory (Replay)",
            )

        # 4. Plot Ground Truth Trajectory (dotted red)
        if gt_traj is not None:
            gt_pos = gt_traj.positions
            ax.plot(
                gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2],
                linestyle=":", color="#d62728", alpha=0.85, label="Ground Truth Optimal Trajectory",
            )

        # 5. Plot Adapted Trajectory (solid bright green/cyan)
        ad_pos = adapted_traj.positions
        ax.plot(
            ad_pos[:, 0], ad_pos[:, 1], ad_pos[:, 2],
            linestyle="-", color="#2ca02c", linewidth=2.2, label="Adapted Trajectory (Ours)",
        )

        # Mark start and end points
        ax.scatter(ad_pos[0, 0], ad_pos[0, 1], ad_pos[0, 2], color="green", s=60, marker="o", label="Start")
        ax.scatter(ad_pos[-1, 0], ad_pos[-1, 1], ad_pos[-1, 2], color="red", s=60, marker="x", label="Finish")

        ax.set_title(title, pad=15)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend(loc="upper right", framealpha=0.9)
        ax.grid(True)

        self._set_equal_aspect_3d(ax)

        save_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

        print(f"✓ Saved 3D plot to {save_path}")
        return save_path

    # ------------------------------------------------------------------ #
    #  Trajectory Dynamic Profiles
    # ------------------------------------------------------------------ #

    def plot_dynamics_profile(
        self,
        adapted_traj: Trajectory,
        gt_traj: Optional[Trajectory] = None,
        max_vel: float = 8.0,
        max_acc: float = 15.0,
        filename: str = "dynamics_profile.png",
    ) -> Path:
        """Plot velocity, acceleration, and jerk profiles along the trajectory.

        Args:
            adapted_traj: Adapted trajectory.
            gt_traj: Optional ground truth trajectory.
            max_vel: Velocity threshold line.
            max_acc: Acceleration threshold line.
            filename: Output filename.

        Returns:
            Path to saved image.
        """
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, dpi=180)

        t = adapted_traj.timestamps
        v_mag = np.linalg.norm(adapted_traj.velocities, axis=1)
        a_mag = np.linalg.norm(adapted_traj.compute_accelerations(), axis=1)
        j_mag = np.linalg.norm(adapted_traj.compute_jerk(), axis=1)

        # 1. Velocity Profile
        axes[0].plot(t, v_mag, color="#2ca02c", label="Adapted Trajectory")
        if gt_traj is not None:
            gt_v = np.linalg.norm(gt_traj.velocities, axis=1)
            axes[0].plot(gt_traj.timestamps, gt_v, color="#d62728", linestyle=":", label="Ground Truth")
        axes[0].axhline(max_vel, color="red", linestyle="--", alpha=0.7, label=f"Max Limit ({max_vel} m/s)")
        axes[0].set_ylabel("Velocity (m/s)")
        axes[0].set_title("Trajectory Dynamics Feasibility & Smoothness Profiles")
        axes[0].legend(loc="upper right")
        axes[0].grid(True)

        # 2. Acceleration Profile
        axes[1].plot(t, a_mag, color="#1f77b4", label="Adapted Trajectory")
        if gt_traj is not None:
            gt_a = np.linalg.norm(gt_traj.compute_accelerations(), axis=1)
            axes[1].plot(gt_traj.timestamps, gt_a, color="#d62728", linestyle=":", label="Ground Truth")
        axes[1].axhline(max_acc, color="red", linestyle="--", alpha=0.7, label=f"Max Limit ({max_acc} m/s²)")
        axes[1].set_ylabel("Accel (m/s²)")
        axes[1].legend(loc="upper right")
        axes[1].grid(True)

        # 3. Jerk Profile
        axes[2].plot(t, j_mag, color="#ff7f0e", label="Adapted Jerk")
        if gt_traj is not None:
            gt_j = np.linalg.norm(gt_traj.compute_jerk(), axis=1)
            axes[2].plot(gt_traj.timestamps, gt_j, color="#d62728", linestyle=":", label="Ground Truth")
        axes[2].set_ylabel("Jerk (m/s³)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(loc="upper right")
        axes[2].grid(True)

        save_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

        print(f"✓ Saved dynamics profile to {save_path}")
        return save_path

    # ------------------------------------------------------------------ #
    #  Benchmark Comparison Plots
    # ------------------------------------------------------------------ #

    def plot_benchmark_bars(
        self,
        benchmark_results: Dict[str, Any],
        filename: str = "benchmark_comparison.png",
    ) -> Path:
        """Plot comparative bar charts across methods and perturbation levels.

        Args:
            benchmark_results: Output from BenchmarkSuite.run_benchmark().
            filename: Output filename.

        Returns:
            Path to saved image.
        """
        levels = list(benchmark_results.keys())
        if not levels:
            return self.output_dir

        # Extract methods
        first_level = levels[0]
        methods = list(benchmark_results[first_level].keys())

        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
        axes = axes.flatten()

        metric_configs = [
            ("ate_rmse", "ATE RMSE (m)", False, "Trajectory Error (Lower is Better)", axes[0]),
            ("gate_pass_rate", "Gate Pass Rate (%)", True, "Gate Passage Rate (Higher is Better)", axes[1]),
            ("collision_rate", "Collision Rate (%)", True, "Gate Collision Rate (Lower is Better)", axes[2]),
            ("mean_jerk", "Mean Jerk (m/s³)", False, "Smoothness / Jerk (Lower is Better)", axes[3]),
        ]

        colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

        x = np.arange(len(levels))
        width = 0.8 / max(len(methods), 1)

        for key, ylabel, as_percent, title, ax in metric_configs:
            for i, method in enumerate(methods):
                vals = []
                for lvl in levels:
                    agg = benchmark_results[lvl].get(method, {})
                    val = agg.get(key, {}).get("mean", 0.0)
                    if as_percent:
                        val *= 100.0
                    vals.append(val)

                offset = (i - len(methods) / 2 + 0.5) * width
                ax.bar(
                    x + offset,
                    vals,
                    width,
                    label=method,
                    color=colors[i % len(colors)],
                    alpha=0.85,
                )

            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.set_xticks(x)
            ax.set_xticklabels([l.upper() for l in levels])
            ax.grid(True, axis="y")
            if ax == axes[0]:
                ax.legend(loc="upper left")

        fig.suptitle("Performance Comparison Across Dynamic Environment Perturbations", fontsize=14, y=0.99)
        save_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

        print(f"✓ Saved benchmark bar chart to {save_path}")
        return save_path

    # ------------------------------------------------------------------ #
    #  Training Curves Visualizer
    # ------------------------------------------------------------------ #

    def plot_training_curves(
        self,
        histories: Dict[str, Dict[str, List[float]]],
        filename: str = "training_curves.png",
    ) -> Path:
        """Plot loss convergence curves for all trained models.

        Args:
            histories: Dict mapping model_name -> {"train_loss": [...], "val_loss": [...]}.
            filename: Output filename.

        Returns:
            Path to saved image.
        """
        n_models = len(histories)
        if n_models == 0:
            return self.output_dir

        cols = min(n_models, 2)
        rows = (n_models + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows), dpi=180)
        axes = np.atleast_1d(axes).flatten()

        for i, (name, hist) in enumerate(histories.items()):
            ax = axes[i]
            tr = hist.get("train_loss", [])
            va = hist.get("val_loss", [])
            epochs = range(1, len(tr) + 1)

            ax.plot(epochs, tr, label="Train Loss", color="#1f77b4")
            if va:
                ax.plot(epochs, va, label="Val Loss", color="#d62728", linestyle="--")

            ax.set_title(f"{name.replace('_', ' ').title()}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_yscale("log")
            ax.grid(True)
            ax.legend()

        # Hide extra unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        fig.suptitle("Model Training & Validation Convergence", fontsize=14)
        save_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

        print(f"✓ Saved training curves to {save_path}")
        return save_path

    # ------------------------------------------------------------------ #
    #  Internal Helpers
    # ------------------------------------------------------------------ #

    def _draw_track_gates(
        self,
        ax: Axes3D,
        track: RaceTrack,
        color: str = "#1f77b4",
        alpha: float = 0.8,
        label: Optional[str] = None,
        show_arrows: bool = False,
    ):
        """Draw 3D wireframe/polygonal gate frames on an Axes3D."""
        labeled = False
        for i, gate in enumerate(track.gates):
            # Compute 4 corner points in world coordinates
            corners = gate.get_corners()  # (4, 3)
            # Close rectangle
            poly = np.vstack([corners, corners[0:1]])
            lbl = label if not labeled else None
            labeled = True

            ax.plot(
                poly[:, 0], poly[:, 1], poly[:, 2],
                color=color, alpha=alpha, linewidth=2.5, label=lbl,
            )

            # Gate center marker
            ax.scatter(gate.position[0], gate.position[1], gate.position[2], color=color, s=25)
            ax.text(
                gate.position[0], gate.position[1], gate.position[2] + 0.3,
                f"G{i+1}", color=color, fontsize=8, weight="bold",
            )

            # Gate normal arrow (passage direction)
            if show_arrows:
                normal = gate.normal_vector * 0.8
                ax.quiver(
                    gate.position[0], gate.position[1], gate.position[2],
                    normal[0], normal[1], normal[2],
                    color=color, alpha=alpha * 0.9, arrow_length_ratio=0.3,
                )

    def _set_equal_aspect_3d(self, ax: Axes3D):
        """Set equal aspect ratio for 3D plot to prevent geometric distortion."""
        try:
            ax.set_box_aspect([1, 1, 0.5])
        except Exception:
            pass
