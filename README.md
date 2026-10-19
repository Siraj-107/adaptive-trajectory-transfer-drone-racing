# Adaptive Trajectory Transfer for FPV Drone Racing in Dynamic Environments

A multi-model deep learning and geometric framework for adapting previous optimal drone racing trajectories to changing gate positions and orientations in dynamic race environments.

---

## 📌 Problem Formulation

In autonomous FPV (First-Person View) drone racing, an optimal time-energy trajectory calculated from a previous race is available. However, in real-world racing circuits, gate positions and orientations can shift due to wind, physical impacts, or deliberate track reconfigurations. 

**Blindly replaying the previous trajectory leads to severe collisions and missed gates.** 

Instead of recomputing the full global trajectory from scratch (which is computationally prohibitive for high-speed micro-aerial vehicles), this system **adapts the previous optimal trajectory** to the newly observed gate geometry using a dedicated multi-stage pipeline:

```
Previous Successful Trajectory
             ↓
Previous Gate Map
             ↓
Current Visual / Map Observation
             ↓
Gate Displacement Field (Δ) ── [Model 1: GatePoseNet & Model 2: DisplacementNet]
             ↓
Trajectory Alignment ───────── [Model 3: TrajectoryAdapterNet]
             ↓
Local Optimization ─────────── [Model 4: TrajectoryRefinerNet (Physics-Informed)]
             ↓
Collision & Safety Check ───── [CollisionChecker (AABB/OBB + Feasibility)]
             ↓
Adapted Safe Trajectory
```

---

## 🧠 Multi-Model Architecture

| # | Model | Architecture | Input | Output | Purpose |
|---|---|---|---|---|---|
| **1** | **GatePoseNet** | ResNet-18 Backbone + 6-DoF Head | RGB Image (128×128) | $[x, y, z, \phi, \theta, \psi]$ | Estimates 6-DoF gate pose from onboard camera views |
| **2** | **DisplacementNet** | Deep Residual MLP (256→128→64) | Concat $[P_{\text{prev}}, P_{\text{curr}}]$ | $[\Delta x, \Delta y, \Delta z, \Delta \mathbf{r}]$ per gate | Estimates spatial displacement field of the race gates |
| **3** | **TrajectoryAdapterNet** | 1D Temporal Conv1D + FiLM Conditioning | Trajectory Waypoints $(N \times 6)$ + $\Delta$ | Deformed Waypoints $(N \times 6)$ | Non-rigid temporal adaptation matching new track topology |
| **4** | **TrajectoryRefinerNet** | Physics-Informed MLP + Residual Head | Coarse Trajectory $(N \times 6)$ | Refined Trajectory $(N \times 6)$ | Enforces velocity/accel bounds, jerk minimization, and clearance |

---

## 📂 Project Structure

```
DroneRacingResearch/
├── README.md                      # Project documentation & research guide
├── requirements.txt               # Dependencies
├── config.yaml                    # Master configuration file
│
├── environment/                   # PyBullet simulation & track primitives
│   ├── __init__.py
│   ├── gate.py                    # 6-DoF Gate geometry, corners, passage planes
│   ├── race_track.py              # Track representation, gate randomization, perturbations
│   ├── trajectory.py              # Trajectory representation, Min-Snap generation, dynamics
│   └── drone_env.py               # PyBullet environment with physics & camera rendering
│
├── models/                        # Deep learning models
│   ├── __init__.py
│   ├── gate_pose_net.py           # Model 1: CNN for gate pose estimation
│   ├── displacement_net.py        # Model 2: Residual MLP for displacement vectors
│   ├── trajectory_adapter_net.py  # Model 3: 1D Temporal ConvNet with FiLM
│   └── trajectory_refiner_net.py  # Model 4: Physics-informed trajectory refiner
│
├── core/                          # Pipeline logic & validation
│   ├── __init__.py
│   ├── geometric_alignment.py     # Classical Procrustes baseline & initial mapping
│   ├── collision_checker.py       # Gate frame collision (OBB) & dynamic feasibility
│   └── adaptation_pipeline.py     # End-to-end multi-model orchestrator
│
├── training/                      # Training infrastructure
│   ├── __init__.py
│   ├── data_generator.py         # Synthetic track & trajectory generation from PyBullet
│   ├── datasets.py                # PyTorch datasets for all 4 models
│   ├── losses.py                  # Custom loss functions (Chamfer, Physics, Smoothness)
│   ├── trainer.py                 # Training loops, early stopping, LR schedulers
│   └── train_all.py               # Sequential multi-model training script
│
├── evaluation/                    # Research evaluation & benchmarking
│   ├── __init__.py
│   ├── metrics.py                 # ATE, Gate Pass Rate, Jerk, Feasibility, Latency
│   ├── benchmark.py               # Systematic evaluation across noise levels
│   ├── ablation.py                # Component ablation study runner
│   └── visualizer.py              # 3D trajectory plots and dynamics profile charts
│
└── scripts/                       # Executable CLI entry points
    ├── run_demo.py                # Visual 3D demonstration
    ├── generate_dataset.py        # Synthesize training datasets
    ├── train.py                   # Train single or all ML models
    ├── evaluate.py                # Benchmark against baselines
    └── run_ablation.py            # Run ablation study experiments
```

---

## 🚀 Quickstart & Usage

### 1. Installation

```bash
# Clone or navigate to the workspace
cd C:\Users\Siraj\Documents\DroneRacingResearch

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Visual Demonstration

Runs a full simulated race adaptation and renders 3D comparative visualizations:

```bash
python scripts/run_demo.py --num_gates 5 --pos_shift 1.2 --rot_shift 18.0 --mode hybrid
```

Outputs generated:
- `results/demo/demo_3d_adaptation.png`: 3D comparison showing previous trajectory, adapted trajectory, shifted gates, and ground truth.
- `results/demo/demo_dynamics_profile.png`: Velocity, acceleration, and jerk profiles validating dynamic feasibility.

### 3. Generate Synthetic Datasets

Synthesizes race tracks, computes optimal reference trajectories with minimum snap, perturbs gate geometry, and stores datasets in HDF5 format:

```bash
python scripts/generate_dataset.py --num_tracks 500 --perturbation medium
```

### 4. Train the Models

Train all 4 models sequentially or individually:

```bash
# Train all models
python scripts/train.py --epochs 50 --batch_size 64

# Or train a specific model (e.g. DisplacementNet)
python scripts/train.py --model displacement --epochs 100
```

### 5. Benchmark & Validation

Compares the pipeline across perturbation magnitudes (**Small**: 0.5m, **Medium**: 1.0m, **Large**: 2.0m) against:
- **Blind Replay Baseline** (replaying old trajectory)
- **Classical Geometric Alignment** (Procrustes / affine)
- **Hybrid Adaptation** (Geometric + ML Refiner)
- **Full ML Pipeline** (End-to-end deep learning)

```bash
python scripts/evaluate.py --num_tracks 50 --output_dir results/
```

Generates:
- `results/benchmark_report.md`: Markdown summary table.
- `results/benchmark_summary.csv`: Full metric log.
- `results/figures/benchmark_comparison.png`: Four-panel comparison bar chart.

### 6. Architectural Ablation Studies

Quantifies the specific contribution of each component (e.g., removing the RefinerNet to measure smoothness degradation, comparing against Oracle displacement):

```bash
python scripts/run_ablation.py --num_tracks 30 --output_dir results/ablation/
```

Generates `results/ablation/ablation_report.md` detailing component gain percentages.

---

## 📊 Scientific Metrics

- **Absolute Trajectory Error (ATE)**: Root Mean Squared Error (RMSE) against the ground-truth optimal trajectory $\sqrt{\frac{1}{N}\sum \|\mathbf{p}_{\text{adapted}} - \mathbf{p}_{\text{gt}}\|^2}$.
- **Gate Pass Rate (%)**: Percentage of track gates cleanly passed through within frame apertures.
- **Collision Rate (%)**: Percentage of trajectories intersecting gate physical frames (using Oriented Bounding Boxes).
- **Trajectory Smoothness**: Jerk metric $\int \|\mathbf{j}(t)\|^2 dt$ measuring control effort and aerodynamic stability.
- **Dynamic Feasibility**: Adherence to drone physical bounds ($v_{\max} = 8.0 \text{ m/s}, a_{\max} = 15.0 \text{ m/s}^2$).
- **Inference Latency**: Total pipeline runtime in milliseconds, validating real-time onboard feasibility.
