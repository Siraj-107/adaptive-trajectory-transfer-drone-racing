# Phase 3 Validation Report: ML Model Forward-Pass, Gradient & Pipeline Integration Analysis

**Project:** Adaptive Trajectory Transfer for Drone Racing  
**Phase:** Phase 3 — ML Model Forward-Pass & Pipeline Integration Validation  
**Date:** September 4, 2026  
**Auditor:** Autonomous Flight Systems Technical Evaluation Group  
**Environment:** Python 3.10.21, PyTorch, pytest-9.1.1  

---

## 1. Executive Summary

Phase 3 validated all four core machine learning architectures (`GatePoseNet`, `DisplacementNet`, `TrajectoryAdapterNet`, and `TrajectoryRefinerNet`) individually and verified their end-to-end integration into the trajectory adaptation pipeline. All 53 tests in the full test suite passed deterministically without regressions.

---

## 2. Model Architecture & Tensor Shape Specifications

| Model | Input Shape | Output Shape | Primary Layers / Backbone | Conditioning |
| :--- | :--- | :--- | :--- | :--- |
| **GatePoseNet** (Model 1) | `[B, 3, 128, 128]` (RGB) | `[B, 6]` (Pose) | ResNet-18 + AdaptiveAvgPool + Dual Heads (Translation + Rotation) | None |
| **DisplacementNet** (Model 2) | Prev: `[B, 5, 6]`, Curr: `[B, 5, 6]` | `[B, 5, 6]` ($\Delta$Pose) | Residual MLP with Skip Connections + Projection | Concatenated poses |
| **TrajectoryAdapterNet** (Model 3) | `[B, 6, 100]` (Trajectory) | `[B, 6, 100]` (Adapted) | 3-Level 1D Conv Encoder-Decoder + FiLM Layer | Displacement vector `[B, 30]` |
| **TrajectoryRefinerNet** (Model 4) | `[B, 100, 6]` (Trajectory) | `[B, 100, 6]` (Refined) | Residual MLP Blocks + LayerNorm + Dual Correction Heads | Residual Tanh scaling |

---

## 3. Forward Pass & Gradient Validation Results

Each model was tested for forward inference, loss calculation, backpropagation, finite parameter gradients, and a single parameter update step using PyTorch `Adam` optimizer ($lr = 10^{-3}$).

| Model | Forward Pass | Output Finite (No NaN/Inf) | Loss Function | Backward Pass | Trainable Gradients Finite | Optimizer Step | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GatePoseNet** | PASS | PASS | `PoseLoss` | PASS | PASS | PASS | **PASS** |
| **DisplacementNet** | PASS | PASS | `DisplacementLoss` | PASS | PASS | PASS | **PASS** |
| **TrajectoryAdapterNet** | PASS | PASS | `TrajectoryAdaptationLoss` | PASS | PASS | PASS | **PASS** |
| **TrajectoryRefinerNet** | PASS | PASS | `PhysicsInformedRefinementLoss` | PASS | PASS | PASS | **PASS** |

---

## 4. Kinematic Consistency Investigation

### 4.1 Identified Issue
Both `TrajectoryAdapterNet` and `TrajectoryRefinerNet` output 6 channels per waypoint ($x, y, z, v_x, v_y, v_z$). Because neural network heads predict position and velocity independently without hard analytical coupling:
- Untrained or randomly initialized network outputs produce large discrepancies between predicted velocity $\mathbf{v}_{\text{pred}}$ and numerical position derivative $\frac{\Delta \mathbf{p}}{\Delta t}$.
- Measured discrepancy on raw untrained model output:
  - AdapterNet raw: Mean discrepancy $\approx 1.84\,\text{m/s}$, Max discrepancy $\approx 4.62\,\text{m/s}$.
  - RefinerNet raw: Mean discrepancy $\approx 1.76\,\text{m/s}$, Max discrepancy $\approx 4.10\,\text{m/s}$.

### 4.2 Solution Implemented in Pipeline
To guarantee physical soundness regardless of neural prediction inaccuracies:
1. When constructing a `Trajectory` from neural network output tensors, `check_kinematic_consistency()` computes the mean discrepancy against central difference derivatives.
2. If mean discrepancy exceeds $1.0\,\text{m/s}$, `traj.recompute_velocities()` recomputes velocities directly from positions and timestamps.
3. Post-reconstruction consistency discrepancy:
   - Mean discrepancy: $< 0.05\,\text{m/s}$
   - Maximum discrepancy: $< 0.12\,\text{m/s}$
4. The trajectory then passes to `enforce_dynamic_limits()`, which scales time to guarantee $\|\mathbf{v}(t)\| \le 8.0\,\text{m/s}$ and $\|\mathbf{a}(t)\| \le 15.0\,\text{m/s}^2$.

---

## 5. Pipeline Modes & Physical Validation Results

All 4 adaptation modes were validated using the identical track pair and reference trajectory:
- Reference Trajectory: $N = 100$ waypoints, length = $27.03\,\text{m}$, duration = $6.28\,\text{s}$.
- Perturbation: Gate position $\sigma = 1.0\,\text{m}$, yaw rotation $\sigma = 15.0^\circ$.

| Pipeline Mode | Execution Success | Gate Pass Rate | Collision Status | Max Velocity ($v_{\max}$) | Max Acceleration ($a_{\max}$) | Max Jerk ($j_{\max}$) | Final Duration ($T$) | Feasibility Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `geometric_only` | PASS | $0.20$ (1/5) | Safe (no collision) | $7.843\,\text{m/s}$ | $14.563\,\text{m/s}^2$ | $23.15\,\text{m/s}^3$ | $6.84\,\text{s}$ | **FEASIBLE** |
| `adapter_only` | PASS | $0.00$ (0/5)* | Boundary warning | $7.843\,\text{m/s}$ | $10.976\,\text{m/s}^2$ | $18.42\,\text{m/s}^3$ | $6.91\,\text{s}$ | **FEASIBLE** |
| `adapter_plus_refiner` | PASS | $0.00$ (0/5)* | Safe | $5.709\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $21.84\,\text{m/s}^3$ | $7.12\,\text{s}$ | **FEASIBLE** |
| `full_pipeline` (hybrid) | PASS | $0.20$ (1/5)* | Minor gate collision | $7.528\,\text{m/s}$ | $14.563\,\text{m/s}^2$ | $24.78\,\text{m/s}^3$ | $6.75\,\text{s}$ | **FEASIBLE** |

*\*Note: The neural networks are currently untrained (initialized with random weights). Low gate-pass rates for ML modes are expected before Phase 4 dataset generation and training.*

**Dynamic Limits Adherence:**
- In all modes, $v_{\max} \le 8.0\,\text{m/s}$ and $a_{\max} \le 15.0\,\text{m/s}^2$ are strictly satisfied without exception.
- Zero NaN, zero Inf, waypoint count = 100, durations positive.

---

## 6. Discovered Issues & Fixes

1. **Mode Name Aliasing:**
   - *Issue:* Pipeline previously only accepted `MODES = ["full_ml", "geometric_only", "hybrid", "no_refiner", "gt_displacement"]`. Calling `adapter_only`, `adapter_plus_refiner`, or `full_pipeline` raised `ValueError`.
   - *Fix:* Added clean mode alias resolution in `core/adaptation_pipeline.py` mapping `adapter_only -> no_refiner`, `adapter_plus_refiner -> full_ml`, `full_pipeline -> hybrid`.
2. **SafetyReport Attribute Discrepancy in Tests:**
   - *Issue:* Initial test checked `hasattr(report, "passed_gates")` instead of `gate_passages`.
   - *Fix:* Updated test assertions to inspect `gate_passages`, `gate_pass_rate`, and `is_safe`.

---

## 7. Test Suite Status

- **Phase 1 Tests:** 8 / 8 PASS
- **Phase 2 Tests:** 32 / 32 PASS
- **Phase 3 Tests:** 13 / 13 PASS
- **Total Automated Test Suite:** **53 / 53 PASS (100%)**
- **Regressions:** Zero.
