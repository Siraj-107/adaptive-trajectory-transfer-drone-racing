# Adaptive Trajectory Transfer for Drone Racing: Progress & Technical Audit

**Date:** September 4, 2026  
**Auditor:** Autonomous Flight Systems Technical Evaluation Group  
**Project Root:** `C:\Users\Siraj\Documents\DroneRacingResearch\`

---

## 1. CURRENT STATE SUMMARY

The repository represents an ambitious, well-structured research framework designed to adapt drone racing trajectories when gates are perturbed (shifted/rotated). The theoretical multi-model architecture consists of four distinct deep networks (`GatePoseNet`, `DisplacementNet`, `TrajectoryAdapterNet`, and `TrajectoryRefinerNet`) alongside classical baselines (Procrustes rigid alignment, segment-wise affine deformation, local gate deformation) and verification tools (collision checking via OBB/AABB, gate passage analysis, curvature/jerk dynamics metrics).

However, the current project **cannot yet be considered research-grade or publication-ready** due to fundamental mathematical flaws in trajectory representation, derivative computation, and dynamic feasibility enforcement. Most notably, **the critical acceleration violation bug (30–35 m/s² peak acceleration despite a 15.0 m/s² limit)** has been pinpointed to specific derivative scaling bugs and missing time-parameterization enforcement. Furthermore, no models have been trained with physically valid constraints (checkpoints directory is empty), no automated test suite exists, and experiments have not been systematically conducted.

---

## 2. COMPLETED WORK

The previous engineering efforts established a strong architectural foundation and modular layout:

1. **Overall Project Architecture & Configuration:**
   - Unified master configuration: `config.yaml` specifying arena geometry, trajectory limits ($v_{\max} = 8.0\,\text{m/s}, a_{\max} = 15.0\,\text{m/s}^2$), model hyperparameters, and benchmark settings.
   - Comprehensive documentation in `README.md` outlining the multi-model pipeline.
   - Standard dependencies listed in `requirements.txt`.

2. **Environment & Track Representation (`environment/`):**
   - `environment/gate.py`: 6-DoF Gate dataclass with quaternion representation, Euler conversions, 4×4 transformation matrices, and corner coordinate calculations.
   - `environment/race_track.py`: `RaceTrack` container with track generation, minimum gate distance constraints, displacement field extraction, and gate layout perturbation routines.
   - `environment/drone_env.py`: PyBullet simulation wrapper with quadrotor physics, onboard camera rendering, and trajectory playback.

3. **Neural Network Model Architectures (`models/`):**
   - `models/gate_pose_net.py` (Model 1): ResNet-18 backbone with 6-DoF pose regression head.
   - `models/displacement_net.py` (Model 2): Residual MLP with skip connections mapping concatenated previous and current track poses to gate displacement vectors.
   - `models/trajectory_adapter_net.py` (Model 3): 1D Temporal ConvNet encoder-decoder featuring FiLM (Feature-wise Linear Modulation) conditioning on gate displacements.
   - `models/trajectory_refiner_net.py` (Model 4): Physics-informed MLP with residual prediction blocks and dual heads (position correction + velocity correction).

4. **Classical Baselines & Pipeline Orchestration (`core/`):**
   - `core/geometric_alignment.py`: Classical Procrustes (SVD rigid-body), segment-wise affine mapping, and local Gaussian deformation.
   - `core/collision_checker.py`: Oriented Bounding Box (OBB) gate frame collision detection, gate plane crossing detection, arena boundary checking, and preliminary feasibility checks.
   - `core/adaptation_pipeline.py`: Orchestrator class supporting multiple operating modes (`full_ml`, `geometric_only`, `hybrid`, `no_refiner`, `gt_displacement`).

5. **Evaluation, Benchmarking & Visualization Framework (`evaluation/`):**
   - `evaluation/metrics.py`: Metrics definitions including ATE (RMSE, MAE, Max), gate pass rate, clearance, jerk integral, and feasibility indicators.
   - `evaluation/benchmark.py`: Systematic benchmark across noise levels (`small`, `medium`, `large`) and gate numbers.
   - `evaluation/ablation.py`: Controlled ablation study harness across 5 configurations.
   - `evaluation/visualizer.py`: Matplotlib-based 3D track/trajectory renderer and multi-panel dynamic profile generator.

---

## 3. BROKEN WORK (CRITICAL DEFECTS IDENTIFIED)

### 🔴 Defect 1: Resampling Chain Rule Bug Inflating Velocity & Acceleration (`environment/trajectory.py:120-139`)
- **Location:** `Trajectory.resample()`
- **Mechanism:**
  ```python
  t_norm = (self.timestamps - self.timestamps[0]) / max(self.timestamps[-1] - self.timestamps[0], 1e-10)
  cs = CubicSpline(t_norm, self.positions, bc_type="clamped")
  new_t_norm = np.linspace(0, 1, n_points)
  new_positions = cs(new_t_norm)
  new_velocities = cs(new_t_norm, 1)  # <--- CRITICAL BUG: Derivative w.r.t t_norm, NOT physical time t!
  ```
- **Mathematical Impact:**
  $\frac{dp}{dt_{\text{norm}}} = \frac{dp}{dt} \cdot \frac{dt}{dt_{\text{norm}}} = T_{\text{total}} \cdot v(t)$.
  Because `new_velocities` is NOT divided by $T_{\text{total}}$, it is scaled by a factor of $T_{\text{total}}$. For a 5-second trajectory, velocities are artificially inflated by **5×**! When accelerations are subsequently evaluated via $\Delta v / \Delta t$, accelerations explode to **30–60 m/s²**, directly causing the observed anomaly.

### 🔴 Defect 2: MinSnap Generator Ignores Acceleration Limits (`environment/trajectory.py:311-412`)
- **Location:** `MinSnapTrajectoryGenerator.generate()`
- **Mechanism:**
  - Trajectory duration is estimated purely from distance and an average velocity heuristic ($0.8 \times v_{\max}$).
  - Spline derivatives are fitted to gate positions and entrance angles.
  - While velocity is clipped point-wise:
    ```python
    scale = np.where(speeds > self.max_velocity, self.max_velocity / speeds, 1.0)
    velocities = velocities * scale
    ```
    (which destroys kinematic consistency with positions), **`max_acceleration` is NEVER evaluated, checked, or enforced anywhere in the generator!**
  - High-curvature turns at gates with velocities near 7–8 m/s produce centripetal acceleration $a = v^2 / r$. With gate turn radii around 1.5–2.0 m, $a \approx 8^2 / 2 = 32\,\text{m/s}^2$, directly explaining why the reference trajectories themselves produce ~32 m/s².

### 🔴 Defect 3: Physics-Informed Refinement Loss Lacks $\Delta t$ Normalization (`training/losses.py:307-316`)
- **Location:** `PhysicsInformedRefinementLoss.forward()`
- **Mechanism:**
  ```python
  # Acceleration limits: penalize accelerations exceeding max
  acceleration = pred_vel[:, 1:, :] - pred_vel[:, :-1, :]
  acc_magnitude = torch.norm(acceleration, dim=-1)
  acc_violation = F.relu(acc_magnitude - self.max_acceleration)
  acc_penalty = torch.mean(acc_violation ** 2)
  ```
- **Mathematical Impact:**
  `pred_vel[:, 1:, :] - pred_vel[:, :-1, :]` is $\Delta v$, NOT $\frac{\Delta v}{\Delta t}$!
  For 100 waypoints across a 4.0-second trajectory, $\Delta t \approx 0.0404\,\text{s}$.
  Comparing $\Delta v$ directly against `max_acceleration = 15.0` penalizes physical acceleration only when $\frac{\Delta v}{\Delta t} > \frac{15.0}{0.0404} \approx 371\,\text{m/s}^2$. The model was trained with an effective acceleration threshold that was **25× too lenient**, providing zero regularization at 15 m/s².
  Similarly, the jerk penalty $j = \Delta a$ is also unscaled by $\Delta t$.

### 🔴 Defect 4: Syntax / Indentation Bug in `training/train_all.py` (Lines 88–115)
- **Location:** `training/train_all.py`
- **Mechanism:**
  Lines 88–115 are dedented outside the conditional block `if model_filter in ("all", "gate_pose", "gate_pose_net"):`. Running `train_all.py` with a filter like `--model displacement` unconditionally instantiates and attempts to train `GatePoseNet`, causing an unhandled failure.

### 🔴 Defect 5: ML Models Output Unconstrained Disconnected Velocities
- **Location:** `TrajectoryRefinerNet` & `TrajectoryAdapterNet`
- **Mechanism:**
  Both networks output 6-dimensional waypoints $[x, y, z, v_x, v_y, v_z]$. However, there is no hard or soft constraint enforcing $\mathbf{v}(t) \equiv \dot{\mathbf{p}}(t)$. When `AdaptationPipeline` packages the output into `Trajectory.from_tensor(refined, has_velocity=True)`, the unchecked neural network velocities are accepted as true drone velocity, disconnecting position history from velocity and acceleration profiles.

---

## 4. INCOMPLETE WORK

1. **Physical Time Scaling in Adaptation Pipeline:**
   - The adaptation specification requires a dedicated **Physics feasibility / time scaling** stage before gate and collision validation:
     $$v \propto \frac{1}{s}, \quad a \propto \frac{1}{s^2}, \quad j \propto \frac{1}{s^3}$$
   - This phase does not exist in `core/adaptation_pipeline.py`. When an adapted trajectory violates $v_{\max}$ or $a_{\max}$, the pipeline simply passes it directly to safety checking without resolving the physical infeasibility.

2. **Model Training & Checkpoints:**
   - The directory `checkpoints/` is empty. No models have been trained or validated with corrected physics losses.
   - Synthetic dataset in `data/` contains minimal dummy records generated prior to bug fixes.

3. **Ablation Studies & Benchmarking Execution:**
   - `scripts/run_ablation.py` and `scripts/evaluate.py` have never been run on valid checkpoints. Results in `results/` are restricted to an initial demo run.

---

## 5. MISSING RESEARCH COMPONENTS

1. **Automated Unit & Integration Test Suite (`tests/`):**
   - Zero test files currently exist in the repository.
   - Missing mathematical tests for derivative consistency, time-scaling invariance, cubic spline resampling fidelity, gate collision accuracy, and loss formulation correctness.

2. **Kinematic Consistency Reconstructor:**
   - Need a principled module to reconstruct physically consistent continuous-time trajectories (e.g., via clamped B-splines or quintic polynomials) from discrete predicted positions, guaranteeing that $\mathbf{v} = \dot{\mathbf{p}}$, $\mathbf{a} = \ddot{\mathbf{p}}$, and $\mathbf{j} = \dddot{\mathbf{p}}$ everywhere.

3. **Time-Optimal / Feasibility Time-Stretching Algorithm:**
   - An exact numerical time-dilation solver:
     $$s = \max\left(1.0, \; \frac{\max \|\mathbf{v}(t)\|}{v_{\max}}, \; \sqrt{\frac{\max \|\mathbf{a}(t)\|}{a_{\max}}}\right)$$
     with iterative refinement to enforce dynamic feasibility without distorting the spatial flight path through gate centers.

4. **Experimental Results & Benchmark Data:**
   - Multi-seed evaluations across small, medium, and large perturbations ($0.5\,\text{m}, 1.0\,\text{m}, 2.0\,\text{m}$).
   - Evaluations across variable gate counts (4, 5, 6, 8 gates).
   - Statistical significance tests (paired t-tests / Wilcoxon signed-rank tests) comparing proposed pipeline vs. baselines.

5. **Formal Research Documentation & Paper (`research/`):**
   - Literature review, problem formulation, methodology, experimental results, and comprehensive manuscript.

---

## 6. NEXT STEPS (ACTIONABLE PLAN)

To adhere strictly to research integrity and resolve the underlying issues incrementally:

### Phase 1: Fix Trajectory Mathematics & Physics Feasibility (Immediate Priority)
1. **Fix `Trajectory.resample()`:**
   Correct the spline derivative calculation so velocity accounts for the chain rule: $v(t) = \frac{1}{T_{\text{total}}} \cdot \frac{dp}{dt_{\text{norm}}}$.
2. **Implement Kinematically Consistent Derivatives:**
   Ensure positions, velocities, accelerations, and jerks are analytically consistent across the entire `Trajectory` class.
3. **Implement Exact Time-Scaling (`apply_time_scaling`):**
   Add a rigorous time dilation method that guarantees $\|\mathbf{v}(t)\| \le 8.0\,\text{m/s}$ and $\|\mathbf{a}(t)\| \le 15.0\,\text{m/s}^2$ by stretching physical timestamps while maintaining identical geometric paths.
4. **Update `MinSnapTrajectoryGenerator`:**
   Enforce time allocation that respects both $v_{\max}$ and $a_{\max}$ simultaneously, preventing high-curvature gates from causing acceleration spikes.

### Phase 2: Fix Losses and Pipeline Integration
1. **Fix `PhysicsInformedRefinementLoss`:**
   Scale finite difference terms by actual $\Delta t$ ($\Delta v / \Delta t$ and $\Delta a / \Delta t$) so penalties reflect true physical SI units ($m/s^2$ and $m/s^3$).
2. **Add Kinematic Consistency Loss:**
   Add penalty term $\mathcal{L}_{\text{kin}} = \|\mathbf{v}_{\text{pred}} - \frac{\Delta \mathbf{p}_{\text{pred}}}{\Delta t}\|^2$ during refiner training.
3. **Integrate Time-Scaling in `AdaptationPipeline`:**
   Insert dynamic time scaling into the pipeline before safety and collision evaluation.
4. **Fix `training/train_all.py` Indentation Bug.**

### Phase 3: Comprehensive Automated Testing
1. Create `tests/test_trajectory_math.py` to verify:
   - Resampling derivative invariance.
   - Acceleration and velocity limit satisfaction under time scaling.
   - Dynamic consistency between position, velocity, and acceleration.
2. Create `tests/test_collision_checker.py` and `tests/test_pipeline.py`.

### Phase 4: Training, Benchmarking, and Paper
1. Regenerate synthetic training data with physically feasible reference trajectories.
2. Train all models cleanly with proper checkpoints.
3. Run comprehensive benchmark and ablation studies.
4. Produce publication-grade tables, figures, and paper.
