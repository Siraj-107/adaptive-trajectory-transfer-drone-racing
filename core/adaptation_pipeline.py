"""
End-to-end Adaptation Pipeline — orchestrates all 4 ML models.

Provides multiple operating modes for research ablation:
- full_ml: All 4 models in sequence
- geometric_only: Classical geometric alignment baseline
- hybrid: Geometric alignment + ML refinement
- gt_displacement: Ground-truth displacement + ML adaptation

Each mode produces an adapted trajectory from the same inputs, enabling
fair comparison in evaluation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path

from models import (
    GatePoseNet,
    DisplacementNet,
    TrajectoryAdapterNet,
    TrajectoryRefinerNet,
)
from core.geometric_alignment import GeometricAligner
from core.collision_checker import CollisionChecker, SafetyReport
from core.trajectory_projector import TrajectoryProjector, ProjectionResult
from environment.trajectory import Trajectory
from environment.race_track import RaceTrack



class PipelineOutput(dict):
    """Pipeline result supporting both dict access and tuple unpacking:
    adapted_traj, info = pipeline.adapt(...)
    """

    @property
    def adapted_trajectory(self) -> Trajectory:
        return self["adapted_trajectory"]

    def __iter__(self):
        return iter((self["adapted_trajectory"], self))


class AdaptationPipeline:
    """End-to-end trajectory adaptation pipeline.

    Orchestrates the flow:
        Previous trajectory + Gate observations
            → Gate pose estimation (Model 1)
            → Displacement estimation (Model 2)
            → Trajectory adaptation (Model 3)
            → Trajectory refinement (Model 4)
            → Collision/safety check
            → Adapted trajectory

    Supports multiple modes for ablation studies.
    """

    MODES = [
        "full_ml",
        "geometric_only",
        "hybrid",
        "no_refiner",
        "gt_displacement",
        "adapter_only",
        "adapter_plus_refiner",
        "full_pipeline",
    ]

    def __init__(
        self,
        num_gates: int = 5,
        num_waypoints: int = 100,
        max_velocity: float = 8.0,
        max_acceleration: float = 15.0,
        device: str = "auto",
    ):
        """
        Args:
            num_gates: Number of gates in the track.
            num_waypoints: Trajectory waypoint count.
            max_velocity: Maximum permitted velocity (m/s).
            max_acceleration: Maximum permitted acceleration (m/s²).
            device: 'auto', 'cuda', or 'cpu'.
        """
        self.num_gates = num_gates
        self.num_waypoints = num_waypoints
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        # Models (initialized to None, loaded via load_models)
        self.gate_pose_net: Optional[GatePoseNet] = None
        self.displacement_net: Optional[DisplacementNet] = None
        self.trajectory_adapter: Optional[TrajectoryAdapterNet] = None
        self.trajectory_refiner: Optional[TrajectoryRefinerNet] = None

        # Classical components
        self.geometric_aligner = GeometricAligner()
        self.collision_checker = CollisionChecker(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )
        self.projector = TrajectoryProjector(
            min_clearance=0.20,
            delta_crossing=0.15,
            delta_corridor=0.25,
            w_tracking=1.0,
            w_smoothness=4.0,
            w_jerk=1.0,
            max_iterations=100,
            tolerance=0.05,
        )
        # Lazily-built perception-aware projector (see adapt_visual); cached so it is
        # constructed once rather than on every call.
        self._centered_projector: Optional[TrajectoryProjector] = None


    # ------------------------------------------------------------------ #
    #  Model loading
    # ------------------------------------------------------------------ #

    def build_models(self, config: Optional[dict] = None):
        """Initialize all 4 models with default or provided config.

        Args:
            config: Optional configuration dict with model hyperparameters.
        """
        cfg = config or {}

        self.gate_pose_net = GatePoseNet(
            backbone=cfg.get("backbone", "resnet18"),
            pretrained=cfg.get("pretrained", False),
            dropout=cfg.get("gate_dropout", 0.2),
        ).to(self.device)

        self.displacement_net = DisplacementNet(
            num_gates=self.num_gates,
            hidden_dims=tuple(cfg.get("disp_hidden", [256, 128, 64])),
            dropout=cfg.get("disp_dropout", 0.1),
        ).to(self.device)

        disp_dim = self.num_gates * 6
        self.trajectory_adapter = TrajectoryAdapterNet(
            in_channels=6,
            encoder_channels=tuple(cfg.get("enc_channels", [64, 128, 256])),
            decoder_channels=tuple(cfg.get("dec_channels", [256, 128, 64])),
            displacement_dim=disp_dim,
            use_film=cfg.get("use_film", True),
            dropout=cfg.get("adapter_dropout", 0.1),
        ).to(self.device)

        self.trajectory_refiner = TrajectoryRefinerNet(
            num_waypoints=self.num_waypoints,
            state_dim=6,
            hidden_dims=tuple(cfg.get("refiner_hidden", [512, 256, 128])),
            dropout=cfg.get("refiner_dropout", 0.1),
            max_correction=cfg.get("max_correction", 0.5),
        ).to(self.device)

        # Set models to evaluation mode for inference
        self.gate_pose_net.eval()
        self.displacement_net.eval()
        self.trajectory_adapter.eval()
        self.trajectory_refiner.eval()

    def load_checkpoints(self, checkpoint_dir: str):
        """Load trained model weights from checkpoint directory.

        Automatically builds model instances if they haven't been
        initialized yet (i.e., if build_models() was not called first).

        Expected files:
            checkpoint_dir/gate_pose_net.pt
            checkpoint_dir/displacement_net.pt
            checkpoint_dir/trajectory_adapter_net.pt
            checkpoint_dir/trajectory_refiner_net.pt
        """
        ckpt_dir = Path(checkpoint_dir)

        # Auto-build models if they haven't been initialized yet
        if self.gate_pose_net is None and self.displacement_net is None \
                and self.trajectory_adapter is None and self.trajectory_refiner is None:
            # Check if any checkpoint files actually exist before building
            has_checkpoints = any(
                (ckpt_dir / f"{name}.pt").exists()
                for name in ["gate_pose_net", "displacement_net",
                             "trajectory_adapter_net", "trajectory_refiner_net"]
            )
            if has_checkpoints:
                print("  -> Auto-building model instances for checkpoint loading...")
                self.build_models()

        model_files = {
            "gate_pose_net": self.gate_pose_net,
            "displacement_net": self.displacement_net,
            "trajectory_adapter_net": self.trajectory_adapter,
            "trajectory_refiner_net": self.trajectory_refiner,
        }

        for name, model in model_files.items():
            if model is None:
                continue
            ckpt_path = ckpt_dir / f"{name}.pt"
            if ckpt_path.exists():
                state_dict = torch.load(
                    ckpt_path, map_location=self.device, weights_only=True
                )
                model.load_state_dict(state_dict)
                model.eval()
                print(f"  [OK] Loaded {name} from {ckpt_path}")
            else:
                print(f"  [MISSING] Checkpoint not found: {ckpt_path}")

    load_models = load_checkpoints

    # ------------------------------------------------------------------ #
    #  Adaptation (main entry point)
    # ------------------------------------------------------------------ #

    def adapt(
        self,
        prev_trajectory: Optional[Trajectory] = None,
        prev_track: Optional[RaceTrack] = None,
        curr_track: Optional[RaceTrack] = None,
        mode: str = "full_ml",
        gate_images: Optional[np.ndarray] = None,
        run_safety_check: bool = True,
        *,
        previous_trajectory: Optional[Trajectory] = None,
        previous_track: Optional[RaceTrack] = None,
        current_track: Optional[RaceTrack] = None,
        use_projector: bool = True,
        projector: Optional[TrajectoryProjector] = None,
    ) -> PipelineOutput:
        """Adapt a previous trajectory to a new gate configuration.

        Args:
            prev_trajectory / previous_trajectory: Previous race's optimal trajectory.
            prev_track / previous_track: Previous gate layout.
            curr_track / current_track: Current (changed) gate layout.
            mode: Pipeline mode (see MODES).
            gate_images: Optional camera images for gate pose estimation.
            run_safety_check: Whether to run collision/safety check.

        Returns:
            PipelineOutput (dict supporting both dict keys and tuple unpacking):
                - 'adapted_trajectory': Final Trajectory object
                - 'safety_report': SafetyReport (if run_safety_check)
                - 'displacement': Estimated displacement array
                - 'intermediate': Dict of intermediate results
                - 'mode': Pipeline mode used
        """
        p_traj = prev_trajectory if prev_trajectory is not None else previous_trajectory
        p_track = prev_track if prev_track is not None else previous_track
        c_track = curr_track if curr_track is not None else current_track

        if p_traj is None or p_track is None or c_track is None:
            raise ValueError("Trajectory, previous track, and current track must all be provided.")

        if gate_images is not None:
            # Previously this argument was accepted and silently ignored, which
            # made it look like images influenced adaptation when they did not.
            raise ValueError(
                "adapt() consumes an explicit current_track and never uses images. "
                "Use adapt_visual() to adapt from camera observations."
            )

        if mode not in self.MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from: {self.MODES}")

        result = PipelineOutput({
            "mode": mode,
            "intermediate": {},
        })

        # Map mode aliases
        mode_mapping = {
            "adapter_only": "no_refiner",
            "adapter_plus_refiner": "full_ml",
            "full_pipeline": "hybrid",
        }
        internal_mode = mode_mapping.get(mode, mode)

        # ---- Step 1: Get gate displacement ----
        if internal_mode == "geometric_only":
            displacement = self._compute_gt_displacement(p_track, c_track)
        elif internal_mode == "gt_displacement":
            displacement = self._compute_gt_displacement(p_track, c_track)
        elif internal_mode in ("full_ml", "no_refiner", "hybrid"):
            if self.displacement_net is not None:
                displacement = self._estimate_displacement_ml(
                    p_track, c_track
                )
                result["intermediate"]["ml_displacement"] = displacement
            else:
                displacement = self._compute_gt_displacement(
                    p_track, c_track
                )

        result["displacement"] = displacement
        result["displacement_matrix"] = displacement

        # ---- Step 2: Adapt trajectory ----
        if internal_mode == "geometric_only" or internal_mode == "hybrid":
            # Classical geometric alignment
            adapted = self.geometric_aligner.align(
                p_track, c_track, p_traj,
                method="local_deformation",
            )
            result["intermediate"]["geometric_trajectory"] = adapted
        else:
            # ML-based adaptation
            if self.trajectory_adapter is not None:
                adapted = self._adapt_trajectory_ml(
                    p_traj, displacement
                )
            else:
                # Fallback to geometric
                adapted = self.geometric_aligner.align(
                    p_track, c_track, p_traj,
                    method="local_deformation",
                )

        result["intermediate"]["pre_refinement_trajectory"] = adapted

        # ---- Step 3: Refine trajectory ----
        if internal_mode in ("full_ml", "hybrid", "gt_displacement"):
            if self.trajectory_refiner is not None:
                adapted = self._refine_trajectory_ml(adapted)
                result["intermediate"]["refinement_applied"] = True
            else:
                result["intermediate"]["refinement_applied"] = False
        else:
            result["intermediate"]["refinement_applied"] = False

        # ---- Step 3.5: Constrained Trajectory Projection (QP Collocation) ----
        # Enforces forward, ordered gate crossings within apertures before time scaling
        active_projector = projector if projector is not None else self.projector
        if use_projector and active_projector is not None and c_track is not None and c_track.num_gates > 0:
            proj_res = active_projector.project(adapted, c_track)
            result["intermediate"]["projection_success"] = proj_res.success
            result["intermediate"]["projection_latency_ms"] = proj_res.latency_ms
            result["intermediate"]["projection_violation"] = proj_res.max_constraint_violation
            result["intermediate"]["projection_gate_indices"] = proj_res.gate_indices
            if proj_res.success:
                adapted = proj_res.trajectory
            else:
                result["intermediate"]["projection_fallback"] = True
        else:
            result["intermediate"]["projection_success"] = False

        # ---- Step 4: Physics feasibility / time scaling ----
        # Strictly enforces ||v(t)|| <= max_velocity and ||a(t)|| <= max_acceleration
        # via physical time scaling without distorting the spatial path in 3D space.
        feasible_adapted, time_scale = adapted.enforce_dynamic_limits(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )
        result["intermediate"]["time_scaling_factor"] = time_scale
        result["intermediate"]["unscaled_trajectory"] = adapted
        result["adapted_trajectory"] = feasible_adapted
        adapted = feasible_adapted

        # ---- Step 5: Safety check ----
        if run_safety_check:
            report = self.collision_checker.check_trajectory(
                adapted, c_track
            )
            result["safety_report"] = report
        else:
            result["safety_report"] = None

        return result

    # ------------------------------------------------------------------ #
    #  Visual (camera-based) adaptation
    # ------------------------------------------------------------------ #

    VISUAL_MODES = ("geometric_only", "hybrid", "full_ml", "no_refiner")

    def load_visual_perception(self, checkpoint_path: str):
        """Load the drone-camera GatePoseNet (weights + its sidecar .json config).

        Replaces self.gate_pose_net for this pipeline instance only; the
        original checkpoint files on disk are not modified.
        """
        import json
        ckpt = Path(checkpoint_path)
        cfg_path = ckpt.with_suffix(".json")
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        net = GatePoseNet(
            backbone=cfg.get("backbone", "resnet18"),
            pretrained=False,
            spatial_pool=int(cfg.get("spatial_pool", 1)),
        ).to(self.device)
        net.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
        net.eval()
        self.gate_pose_net = net
        return net

    def adapt_visual(
        self,
        previous_trajectory: Trajectory,
        previous_track: RaceTrack,
        observations,
        mode: str = "full_ml",
        run_safety_check: bool = True,
        perceiver=None,
        use_lead_in: bool = False,
        use_centered_corridor: bool = False,
        projector: Optional[TrajectoryProjector] = None,
    ) -> PipelineOutput:
        """Adapt a trajectory using ONLY camera observations of the new layout.

        Flow:  drone camera images -> GatePoseNet -> estimated gate poses
               (invalid/missing -> explicit fallback to previous-race pose)
               -> estimated track -> the normal adapt() pipeline.

        The current ground-truth track is never an argument here, so it cannot
        leak into displacement estimation, geometric alignment, trajectory
        projection, or the safety report. Everything downstream plans on the
        estimated track; evaluate the result against the real track outside.
        """
        from core.visual_perception import VisualGatePerceiver

        if mode not in self.VISUAL_MODES:
            raise ValueError(
                f"Visual adaptation supports modes {self.VISUAL_MODES}; got '{mode}'. "
                "'gt_displacement' is ground-truth by definition."
            )
        if perceiver is None:
            if self.gate_pose_net is None:
                raise RuntimeError(
                    "No GatePoseNet loaded; refusing to fall back to ground-truth poses."
                )
            perceiver = VisualGatePerceiver(self.gate_pose_net, self.device)

        perception = perceiver.perceive(observations, previous_track)

        active_projector = projector
        if active_projector is None and use_centered_corridor:
            if self._centered_projector is None:
                self._centered_projector = TrajectoryProjector.centered_for_perception(
                    drone_radius=self.collision_checker.drone_radius
                )
            active_projector = self._centered_projector

        will_lead_in = bool(
            use_lead_in
            and perception.estimated_track is not None
            and perception.estimated_track.num_gates > 0
        )

        # The safety report is computed once, on the FINAL trajectory (after the
        # optional lead-in), so it is not evaluated twice.
        out = self.adapt(
            previous_trajectory=previous_trajectory,
            previous_track=previous_track,
            current_track=perception.estimated_track,
            mode=mode,
            run_safety_check=run_safety_check and not will_lead_in,
            projector=active_projector,
        )

        out["perception"] = perception
        out["ground_truth_used"] = False
        out["planning_track"] = perception.estimated_track
        out["safety_report_basis"] = "estimated_track"

        if will_lead_in:
            est_g0 = perception.estimated_track.gates[0]
            window = self._lead_in_join_window(
                out.adapted_trajectory, perception.estimated_track, out["intermediate"]
            )
            lead_in_traj = self._apply_gate0_lead_in(
                out.adapted_trajectory, est_g0, join_window=window
            )
            out["lead_in_applied"] = lead_in_traj is not out.adapted_trajectory
            out["adapted_trajectory"] = lead_in_traj
            if run_safety_check:
                out["safety_report"] = self.collision_checker.check_trajectory(
                    lead_in_traj, perception.estimated_track
                )
        return out

    @staticmethod
    def _lead_in_join_window(trajectory, estimated_track, intermediate) -> Tuple[int, Optional[int]]:
        """(min, max) waypoint index the Gate 0 lead-in may join at.

        Uses ONLY estimated quantities. min = Gate 0's exit waypoint (k0 + 1); max =
        two waypoints before Gate 1's approach waypoint (k1 - 1), from the projector's
        collocation indices for the estimated track, or -- if projection did not run --
        the waypoint closest to the estimated Gate 1 centre.
        """
        idx = intermediate.get("projection_gate_indices")
        have = bool(intermediate.get("projection_success") and idx)
        lo = int(idx[0]) + 1 if have else 0
        if estimated_track.num_gates < 2:
            return lo, None
        if have and len(idx) > 1:
            return lo, max(lo + 2, int(idx[1]) - 2)
        d = np.linalg.norm(trajectory.positions - estimated_track.gates[1].position, axis=1)
        return lo, max(lo + 2, int(np.argmin(d)) - 3)

    def _apply_gate0_lead_in(
        self,
        trajectory: Trajectory,
        estimated_gate0,
        standoff_distance: float = 2.5,
        exit_corridor_distance: float = 0.8,
        num_lead_waypoints: int = 20,
        join_window: Optional[Tuple[int, Optional[int]]] = None,
    ) -> Trajectory:
        """Construct a dedicated smooth lead-in trajectory through estimated Gate 0.

        Builds a C1-continuous Hermite spline from an upstream standoff point
        aligned with the estimated gate normal, passing through the estimated gate
        center, extending through an exit corridor, and smoothly joining the
        downstream adapted trajectory toward Gate 1.

        Args:
            trajectory: Adapted trajectory from the pipeline.
            estimated_gate0: Gate object representing the estimated Gate 0.
            standoff_distance: Upstream lead-in distance along the gate normal.
            exit_corridor_distance: Downstream distance along normal before joining adapted trajectory.
            num_lead_waypoints: Number of waypoints along the lead-in approach.

        Returns:
            New Trajectory with smooth lead-in prepended and dynamic limits enforced.
        """
        from scipy.interpolate import CubicHermiteSpline

        c0 = np.asarray(estimated_gate0.position, dtype=np.float64)
        n0 = np.asarray(estimated_gate0.normal_vector, dtype=np.float64)
        n0 = n0 / max(np.linalg.norm(n0), 1e-8)

        # Find join waypoint downstream of Gate 0, restricted to the join window so the
        # splice can never delete Gate 1+ crossings (verified defect, seeds 700003/700009).
        n_pts = len(trajectory.positions)
        lo, hi = join_window if join_window is not None else (0, None)
        stop = n_pts if hi is None else min(int(hi), n_pts - 1) + 1
        if stop <= lo:
            stop = min(n_pts, lo + 4)
        join_idx = None
        for i in range(max(0, int(lo)), stop):
            if np.dot(n0, trajectory.positions[i] - c0) >= exit_corridor_distance:
                join_idx = i
                break
        if join_idx is None:
            if hi is None:
                join_idx = min(7, n_pts - 1)
            else:
                for i in range(max(0, int(lo)), stop):
                    if np.dot(n0, trajectory.positions[i] - c0) >= 0.3:
                        join_idx = i
                        break
                if join_idx is None:
                    dots = [np.dot(n0, trajectory.positions[i] - c0) for i in range(max(0, int(lo)), stop)]
                    if len(dots) > 0 and max(dots) >= 0.15:
                        join_idx = max(0, int(lo)) + int(np.argmax(dots))
                    else:
                        return trajectory
        join_idx = max(1, join_idx)

        p_join = trajectory.positions[join_idx]
        v_join = trajectory.velocities[join_idx]
        n_join = float(np.dot(n0, p_join - c0))
        if n_join < 0.3:
            # Too little room downstream of Gate 0 to blend without doubling back
            # through the gate plane: keep the original, valid trajectory.
            return trajectory

        # Keep the lead-in start inside the arena (same bounds/margins as the
        # projector); shorten the standoff only when the nominal start is outside.
        half = np.asarray(self.collision_checker.arena_size, dtype=np.float64) / 2.0
        z_top = float(self.collision_checker.arena_size[2])

        def _inside(p) -> bool:
            return bool(abs(p[0]) <= half[0] - 0.5 and abs(p[1]) <= half[1] - 0.5
                        and 0.3 <= p[2] <= z_top - 0.5)

        while standoff_distance > 1.0 and not _inside(c0 - standoff_distance * n0):
            standoff_distance -= 0.25

        # Standoff / entrance / exit knots
        p_start = c0 - standoff_distance * n0
        p_exit = c0 + exit_corridor_distance * n0

        # Maintain smooth, safe approach speed within dynamic limits (<= 8 m/s)
        speed = float(np.clip(np.linalg.norm(v_join), 2.5, 4.0))
        v_start = n0 * speed
        v_center = n0 * speed
        v_exit = n0 * speed

        t_start = 0.0
        t_center = standoff_distance / speed
        if n_join >= exit_corridor_distance:
            t_exit = (standoff_distance + exit_corridor_distance) / speed
            dist_to_join = float(np.linalg.norm(p_join - p_exit))
            t_join = t_exit + max(dist_to_join, 0.05) / speed
            knots_t = [t_start, t_center, t_exit, t_join]
            knots_p = np.array([p_start, c0, p_exit, p_join])
            knots_v = np.array([v_start, v_center, v_exit, v_join])
        else:
            # join is close to the gate plane: blend directly from the gate centre
            dist_to_join = float(np.linalg.norm(p_join - c0))
            t_join = t_center + max(dist_to_join, 0.05) / speed
            knots_t = [t_start, t_center, t_join]
            knots_p = np.array([p_start, c0, p_join])
            knots_v = np.array([v_start, v_center, v_join])

        chs = CubicHermiteSpline(knots_t, knots_p, knots_v)

        t_fine_lead = np.linspace(0.0, t_join, num_lead_waypoints, endpoint=False)
        p_lead = chs(t_fine_lead)
        v_lead = chs(t_fine_lead, 1)

        p_rest = trajectory.positions[join_idx:]
        v_rest = trajectory.velocities[join_idx:]
        dt_rest = np.diff(trajectory.timestamps[join_idx:])
        t_rest = t_join + np.concatenate([[0.0], np.cumsum(dt_rest)])

        combined_p = np.vstack([p_lead, p_rest])
        combined_v = np.vstack([v_lead, v_rest])
        combined_t = np.concatenate([t_fine_lead, t_rest])

        candidate_traj = Trajectory(combined_p, combined_v, combined_t)
        feasible_traj, _ = candidate_traj.enforce_dynamic_limits(
            max_velocity=self.max_velocity,
            max_acceleration=self.max_acceleration,
        )
        return feasible_traj


    # ------------------------------------------------------------------ #
    #  Internal ML steps
    # ------------------------------------------------------------------ #

    def _compute_gt_displacement(
        self, prev_track: RaceTrack, curr_track: RaceTrack
    ) -> np.ndarray:
        """Compute ground-truth displacement from track geometry."""
        return prev_track.compute_displacements(curr_track)

    def _estimate_displacement_ml(
        self, prev_track: RaceTrack, curr_track: RaceTrack
    ) -> np.ndarray:
        """Estimate displacement using the DisplacementNet."""
        prev_poses = torch.tensor(
            prev_track.to_pose_array(), dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        curr_poses = torch.tensor(
            curr_track.to_pose_array(), dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            result = self.displacement_net(prev_poses, curr_poses)

        return result["displacement"].squeeze(0).cpu().numpy()

    def _adapt_trajectory_ml(
        self, trajectory: Trajectory, displacement: np.ndarray
    ) -> Trajectory:
        """Adapt trajectory using the TrajectoryAdapterNet."""
        traj_tensor = trajectory.to_tensor(include_velocity=True)  # (T, 6)
        traj_tensor = traj_tensor.unsqueeze(0).permute(0, 2, 1)   # (1, 6, T)
        traj_tensor = traj_tensor.to(self.device)

        disp_tensor = torch.tensor(
            displacement.flatten(), dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            result = self.trajectory_adapter(traj_tensor, disp_tensor)

        adapted_tensor = result["adapted_trajectory"].squeeze(0)  # (6, T)
        adapted_tensor = adapted_tensor.permute(1, 0)  # (T, 6)

        traj = Trajectory.from_tensor(
            adapted_tensor,
            duration=trajectory.duration,
            has_velocity=True,
        )
        # Verify kinematic consistency; reconstruct velocity if model output diverges
        consistency = traj.check_kinematic_consistency()
        if consistency["mean_discrepancy"] > 1.0:
            traj = traj.recompute_velocities()
        return traj

    def _refine_trajectory_ml(self, trajectory: Trajectory) -> Trajectory:
        """Refine trajectory using the TrajectoryRefinerNet."""
        traj_tensor = trajectory.to_tensor(include_velocity=True)  # (T, 6)

        # Resample to expected size if needed
        if traj_tensor.shape[0] != self.num_waypoints:
            trajectory = trajectory.resample(self.num_waypoints)
            traj_tensor = trajectory.to_tensor(include_velocity=True)

        traj_tensor = traj_tensor.unsqueeze(0).to(self.device)  # (1, T, 6)

        with torch.no_grad():
            result = self.trajectory_refiner(traj_tensor)

        refined = result["refined_trajectory"].squeeze(0)  # (T, 6)
        traj = Trajectory.from_tensor(
            refined,
            duration=trajectory.duration,
            has_velocity=True,
        )
        # Verify kinematic consistency; reconstruct velocity if model output diverges
        consistency = traj.check_kinematic_consistency()
        if consistency["mean_discrepancy"] > 1.0:
            traj = traj.recompute_velocities()
        return traj

    # ------------------------------------------------------------------ #
    #  Model info
    # ------------------------------------------------------------------ #

    def get_model_summary(self) -> Dict:
        """Return summary of all models' parameter counts."""
        summary = {}
        models = {
            "GatePoseNet": self.gate_pose_net,
            "DisplacementNet": self.displacement_net,
            "TrajectoryAdapterNet": self.trajectory_adapter,
            "TrajectoryRefinerNet": self.trajectory_refiner,
        }

        total = 0
        for name, model in models.items():
            if model is not None:
                n_params = model.get_num_params()
                summary[name] = {
                    "params": n_params,
                    "params_str": f"{n_params:,}",
                }
                total += n_params
            else:
                summary[name] = {"params": 0, "params_str": "not loaded"}

        summary["total"] = {
            "params": total,
            "params_str": f"{total:,}",
        }

        return summary
