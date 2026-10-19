# Phase 1 Audit Report: Virtual 3D LiDAR Implementation

**Project:** Adaptive Trajectory Transfer for Drone Racing  
**Phase:** Phase 1 — Virtual LiDAR Audit & Verification  
**Date:** October 18, 2026  
**Auditor:** Autonomous Flight Systems Technical Evaluation Group  
**Environment:** Python 3.10.21 (MSC v.1944 64-bit AMD64), Windows 10 (10.0.19045-SP0), Intel64 Family 6 Model 142 Stepping 9, pytest-9.1.1  

---

## 1. Executive Summary

This audit rigorously verifies the completed Phase 1 Virtual 3D LiDAR sensor implementation prior to any Phase 2 integration work. In accordance with strict review boundaries:
- **Zero Modifications:** No camera parameters, neural network models, adaptation pipelines, trajectory projectors, or collision checkers were altered.
- **Empirical Ground-Truth:** All package availability and latency claims were subjected to direct runtime inspection rather than inferred from mocks or documentation.
- **Key Audit Findings:**
  1. **Test Taxonomy:** All 36 LiDAR tests pass ($100\%$). However, they consist of **18 configuration tests**, **16 analytical ray-box/track tests**, and **2 mocked PyBullet tests**. There are currently **0 real in-engine PyBullet integration tests** executing against a live PyBullet C-client.
  2. **PyBullet Environment Availability:** `pybullet` **cannot be imported** in the active Python environment (`ImportError: No module named 'pybullet'`). PyPI provides only source distributions (`.tar.gz`) for Windows cp310, which require MSVC Build Tools (`cl.exe`) that are not installed on this host.
  3. **Latency Verification:** The analytical scan latency of $\sim 133\,\text{ms}$ was empirically reproduced ($132.55 \pm 17.06\,\text{ms}$ across 50 sweeps of 675 rays $\times$ 20 obstacle boxes = 13,500 tests/sweep). The previously reported `< 1 ms` PyBullet latency is **unverified on this machine** and is explicitly classified as a theoretical projection.
  4. **Gate Geometry Discrepancy:** In `DroneRacingEnv._create_gate_body`, the bottom frame bar is anchored at `basePosition = gate.position` ($[0, 0, 0]$ local) rather than $[0, -hh, 0]$, placing a physical bar directly across the center aperture in PyBullet. Empirical testing confirms this causes a **15.4% sensor measurement mismatch** (104 of 675 rays mismatched, with the central optical axis falsely hitting an obstacle at $2.95\,\text{m}$ instead of passing through empty space).
  5. **Full Test Suite Integrity:** The complete repository test suite passes with **225 passed tests in 34.57s (0 failures, 0 regressions)**.

---

## 2. Test Suite Inspection & Categorization (36 Tests)

Execution of `pytest tests/test_drone_lidar.py -v` yields **36 passed in 5.82s**. Inspection of test implementations in `tests/test_drone_lidar.py` reveals four distinct categories:

```
========================================================================================
 TEST TAXONOMY: tests/test_drone_lidar.py (36 Total Tests)
========================================================================================
 ├── Configuration & Validation (18 tests)       [Unit / Spec Verification]
 ├── Analytical Ray-Box / Track (16 tests)       [Vectorized Geometric Ray-Tracer]
 ├── Mocked PyBullet Interface  (2 tests)        [Mocked Unit Tests via unittest.mock]
 └── Real In-Engine PyBullet    (0 tests)        [NO live PyBullet C-client test]
========================================================================================
```

### 2.1 Configuration & Parameter Validation (18 Tests)
Tests dataclass initialization, boundary validation, and default enforcement in `LidarConfig`:
- `TestLidarConfig::test_default_config`: Validates default parameters ($90^\circ \times 30^\circ$, $2^\circ$ resolution, $[0.2, 20.0]\,\text{m}$).
- `TestLidarConfig::test_from_dict_loading`: Tests dictionary loading and unknown key filtering.
- `TestLidarConfig::test_euler_offset_orientation_conversion`: Validates 3-DoF Euler conversion to unit quaternion.
- `TestLidarConfig::test_invalid_range_limits` (3 parametrized cases): $r_{\min} < 0$, $r_{\max} < r_{\min}$, $r_{\max} = r_{\min}$.
- `TestLidarConfig::test_invalid_fov` (5 parametrized cases): $\text{fov}_h \le 0^\circ, > 360^\circ$; $\text{fov}_v < 0^\circ, > 180^\circ$.
- `TestLidarConfig::test_invalid_resolution` (4 parametrized cases): $\Delta\theta_h \le 0$, $\Delta\theta_v \le 0$.
- `TestLidarConfig::test_invalid_scan_rate`: Rejects $\le 0\,\text{Hz}$.
- `TestLidarConfig::test_invalid_noise_and_dropout`: Rejects $\sigma < 0$, $p_{\text{drop}} < 0$, $p_{\text{drop}} > 1$.
- `TestLidarConfig::test_invalid_orientation_shape`: Rejects non-3/4 shape arrays.

### 2.2 Analytical Ray-Box & Track Intersection Tests (16 Tests)
Executes analytical Kay-Kajiya slab ray-tracing against oriented bounding boxes (OBBs) and gate track structures:
- `TestObstacleDistances::test_flat_barrier_distance` (5 parametrized cases: $d \in \{1.0, 2.0, 5.0, 10.0, 18.0\}\,\text{m}$): Verifies distance measurement accuracy within $10^{-5}\,\text{m}$ along optical axis.
- `TestObstacleDistances::test_slanted_barrier_normal`: Tests outward normal computation on a $45^\circ$-rotated barrier.
- `TestCoordinateTransforms::test_mounting_position_offset`: Tests translation extrinsics $[0.2, 0.0, 0.1]\,\text{m}$.
- `TestCoordinateTransforms::test_drone_yaw_rotation`: Tests $90^\circ$ yaw rotation transforming $+X$ to $+Y$.
- `TestCoordinateTransforms::test_point_cloud_consistency`: Tests $\mathbf{p}_w = \mathbf{p}_s + \mathbf{R}_s \mathbf{p}_{\text{loc}}$ and $\|\mathbf{p}_{\text{loc}}\| = r$.
- `TestRangeLimits::test_obstacle_beyond_max_range`: Tests truncation at $r > r_{\max}$ ($r = \infty$, `hit_mask = False`).
- `TestRangeLimits::test_obstacle_closer_than_min_range`: Tests near-field blind spot exclusion ($r < r_{\min}$).
- `TestGateAperturePassThrough::test_gate_center_pass_through_and_frame_hits`: Tests that optical rays through the $1.5 \times 1.5\,\text{m}$ center aperture pass with zero hits, while frame bars return valid hits.
- `TestNoiseAndRepeatability::test_noise_disabled_repeatability`: Verifies bitwise deterministic repeatability when noise/dropout are $0.0$.
- `TestNoiseAndRepeatability::test_gaussian_noise_statistics`: Verifies $\sigma = 0.05\,\text{m}$ noise distribution.
- `TestNoiseAndRepeatability::test_dropout_statistics`: Verifies $p = 0.30$ random dropout rate.
- `TestPlanarMode::test_planar_rays`: Tests 2D planar mode generating 45 elevation-$0^\circ$ rays.

### 2.3 Mocked PyBullet Interface Tests (2 Tests)
Tests code paths using `unittest.mock.MagicMock` and `patch`:
- `TestPyBulletInterface::test_pybullet_missing_runtime_error`: Patches `HAS_PYBULLET = False` and asserts `RuntimeError` is raised.
- `TestPyBulletInterface::test_pybullet_raytestbatch_mock`: Mocks `p.rayTestBatch` to verify that `physicsClientId`, `parentObjectUniqueId`, and ray coordinates are correctly packed, and that hits where `body_id == drone_body_id` are excluded.

### 2.4 Real In-Engine PyBullet Integration Tests (0 Tests)
- **Count: 0.** There are currently no tests that launch `p.connect(p.DIRECT)`, spawn a MultiBody, and query a live Bullet physics world.

---

## 3. PyBullet Environment Availability

### 3.1 Direct Python Runtime Verification
Direct execution of an import probe in the active virtual environment:
```powershell
.venv\Scripts\python -c "import pybullet"
```
**Output:**
```
ImportError: No module named 'pybullet'
```

### 3.2 Environment Specifications
- **Python Binary:** `C:\Users\Siraj\Documents\DroneRacingResearch\.venv\Scripts\python.exe`
- **Python Version:** `3.10.21 (main, Aug 25 2026, 13:58:42) [MSC v.1944 64 bit (AMD64)]`
- **Operating System:** Windows 10 Pro 64-bit (`10.0.19045-SP0`)
- **Package Inventory:** 51 packages installed (`numpy 2.2.6`, `torch 2.14.0`, `scipy 1.15.3`, `opencv-python 5.0.0.93`, etc.). `pybullet` is absent.

### 3.3 Root Cause Analysis
A verbose dependency resolution via `uv pip install pybullet --dry-run -v` yields:
```
DEBUG Selecting: pybullet==3.2.7 [compatible] (pybullet-3.2.7.tar.gz)
```
- PyPI does not host pre-compiled Windows binary wheels (`.whl`) for `pybullet` on CPython 3.10.
- Pre-built Windows wheels on PyPI only extend up to Python 3.9 (e.g., `pybullet-3.2.5-cp39-cp39-win_amd64.whl`).
- For Python 3.10+, pip/uv downloads the source distribution `pybullet-3.2.7.tar.gz`, which requires the MSVC C++ compiler (`cl.exe`). Because Visual Studio Build Tools are not installed on this system, compiling from source fails.

---

## 4. Reproducible Validation Path for Real PyBullet Engine

To validate `scan_pybullet` against a real PyBullet engine without blindly altering the project's active Python 3.10 virtual environment, three reproducible validation paths are available:

### Path A: Parallel Isolated Python Virtual Environment (Recommended)
On Windows, Python 3.9 or Python 3.11 have binary wheels available or pre-built wheels through alternate channels.
```powershell
# 1. Create a dedicated verification virtual environment with Python 3.9 or 3.11
uv venv .venv_pybullet --python 3.11

# 2. Install numpy, scipy, and pre-built pybullet
uv pip install numpy scipy pybullet pytest --python .venv_pybullet\Scripts\python.exe

# 3. Run the live PyBullet validation script (provided below)
.venv_pybullet\Scripts\python scripts/verify_pybullet_live.py
```

### Path B: Conda / Mamba Pre-Built Binary
Conda-forge maintains pre-compiled Windows x86_64 binaries for `pybullet` across all Python versions:
```bash
conda create -n drone_pybullet python=3.10 pybullet numpy scipy -c conda-forge
conda activate drone_pybullet
python scripts/verify_pybullet_live.py
```

### Path C: Standalone In-Engine Validation Script
The following standalone script validates live PyBullet ray casting:
```python
"""scripts/verify_pybullet_live.py: Standalone verification of live PyBullet ray casting."""
import numpy as np
import pybullet as p
from environment.drone_lidar import DroneLidar, LidarConfig

# 1. Connect to headless physics engine
client_id = p.connect(p.DIRECT)

# 2. Spawn a simple box obstacle at [3.0, 0.0, 1.0]
col_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 1.0, 1.0], physicsClientId=client_id)
body_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col_shape, basePosition=[3.0, 0.0, 1.0], physicsClientId=client_id)

# 3. Spawn drone collision sphere at [0.0, 0.0, 1.0]
drone_col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.15, physicsClientId=client_id)
drone_id = p.createMultiBody(baseMass=1.0, baseCollisionShapeIndex=drone_col, basePosition=[0.0, 0.0, 1.0], physicsClientId=client_id)

# 4. Execute scan_pybullet
lidar = DroneLidar(LidarConfig(fov_h_deg=20.0, fov_v_deg=10.0, resolution_h_deg=2.0, resolution_v_deg=2.0))
scan = lidar.scan_pybullet(
    physics_client_id=client_id,
    drone_position=np.array([0.0, 0.0, 1.0]),
    drone_orientation=np.array([0.0, 0.0, 0.0, 1.0]),
    drone_body_id=drone_id,
)

# 5. Assertions
assert scan.num_hits > 0, "Failed to detect obstacle in live PyBullet!"
assert not np.any(scan.hit_body_ids == drone_id), "Drone self-hit was not excluded!"
hit_ranges = scan.ranges[scan.hit_mask]
assert np.isclose(np.min(hit_ranges), 2.9, atol=0.05), f"Expected ~2.9m hit, got {np.min(hit_ranges)}"
print(f"PyBullet Live Validation Passed: {scan.num_hits} hits, min range {np.min(hit_ranges):.3f} m, latency {scan.latency_ms:.2f} ms")
p.disconnect(client_id)
```

---

## 5. Mathematical & Implementation Verification

Each core component of `environment/drone_lidar.py` was inspected and verified against analytical mechanics:

### 5.1 Ray Directions & Optical Boresight
- **Spherical Representation:** Elevation $\phi \in [-\text{fov}_v/2, \text{fov}_v/2]$, Azimuth $\theta \in [-\text{fov}_h/2, \text{fov}_h/2]$.
  $$\mathbf{d}_{\text{sensor}} = [\cos\phi \cos\theta, \cos\phi \sin\theta, \sin\phi]^T$$
  $+X$ points forward (optical axis), $+Y$ points left, $+Z$ points up.
- **Boresight Centering:** When $N_h, N_v$ are odd integers, the center index $i_c = (N-1)/2$ evaluates to $\theta = 0.0, \phi = 0.0$, yielding $\mathbf{d}_{\text{sensor}} = [1.0, 0.0, 0.0]^T$.

### 5.2 Kinematic Transforms & Mounting Extrinsics
- `compute_sensor_pose` accurately computes rigid-body kinematics:
  $$\mathbf{p}_{\text{sensor}} = \mathbf{p}_{\text{drone}} + \mathbf{R}_{\text{drone}} \mathbf{p}_{\text{offset}}$$
  $$\mathbf{R}_{\text{sensor}} = \mathbf{R}_{\text{drone}} \mathbf{R}_{\text{offset}}$$
- Point cloud back-projection is strictly isometric:
  $$\mathbf{p}_{\text{sensor}}^{(i)} = \mathbf{R}_{\text{sensor}}^T (\mathbf{p}_{\text{world}}^{(i)} - \mathbf{p}_{\text{sensor}})$$
  $$\|\mathbf{p}_{\text{sensor}}^{(i)}\| = r^{(i)} \quad (\text{error } < 10^{-12}\,\text{m})$$

### 5.3 Sensor Mounting Orientation
- Accepts either Euler angles $(3,)$ or quaternion $(4,)$ $[x, y, z, w]$.
- Automatically normalizes non-unit quaternions and constructs $\mathbf{R}_{\text{offset}} \in SO(3)$.

### 5.4 Range Handling & Blind Spots
- Any ray with $r < r_{\min}$ is filtered out (`hit_mask = False`, $r = \infty$).
- Any ray with $r > r_{\max}$ is truncated (`hit_mask = False`, $r = \infty$).
- Empty rays with no intersection assign $r = \infty$, `point_cloud = nan`, `hit_body_id = -1`.

### 5.5 Gate Frame Geometry & Normals
- Kay-Kajiya slab intersection tests each frame bar as an oriented bounding box (OBB).
- Outward surface normal is extracted from the intersection slab axis and transformed to world coordinates:
  $$\mathbf{n}_{\text{world}} = \mathbf{R}_{\text{box}} \mathbf{n}_{\text{local}}$$

### 5.6 Drone Self-Hit Filtering
- `scan_pybullet` passes `parentObjectUniqueId = drone_body_id` to Bullet physics.
- In addition, an explicit post-filter (`if body_id == drone_body_id: continue`) guarantees that no rays detect the drone's own collision sphere.

---

## 6. Empirical Latency Reproduction & Benchmark Audit

### 6.1 Analytical Latency Reproduction
A dedicated 50-repetition benchmark was executed on the current hardware:
- **Environment:** Windows 10, Intel64 Family 6 Model 142 Stepping 9, Python 3.10.21.
- **Track Layout:** Standard 5-gate track (seed 42), generating 20 oriented frame bars ($5 \times 4$).
- **LiDAR Configuration:** 675 rays/sweep ($90^\circ \times 30^\circ$, $2^\circ$ resolution).
- **Intersections Computed:** $675 \times 20 = \mathbf{13,500\text{ ray-box tests}}$ per sweep.
- **Measured Latency Across 50 Sweeps:**
  - Mean: **$132.55\,\text{ms} \pm 17.06\,\text{ms}$**
  - Min: **$101.71\,\text{ms}$**
  - Max: **$185.35\,\text{ms}$**
- **Conclusion:** The previously reported $140.56\,\text{ms}$ is **confirmed and reproducible** within expected operating variance.

### 6.2 PyBullet Latency Audit: Status of the `< 1 ms` Claim
- **Status:** **UNVERIFIED ON THIS HOST ENVIRONMENT**.
- **Explanation:** The `< 1 ms` latency figure was cited in the Phase 1 report based on standard Bullet C++ `rayTestBatch` performance characteristics documented in literature. Because `pybullet` is not compiled/installed in the active Windows Python 3.10 environment, **no empirical measurement of PyBullet latency could be performed on this machine**.
- **Correction:** The claim of `< 1 ms` is officially marked as an **unverified theoretical projection**.

---

## 7. Investigation of Gate Geometry Discrepancy

### 7.1 Root Cause in `DroneRacingEnv._create_gate_body`
In `environment/drone_env.py#L180-L235`, `_create_gate_body` defines the four gate frame bars as:
```python
sides = [
    ([hw + t, t / 2, t / 2], [0, -hh, 0]),  # Bottom bar
    ([hw + t, t / 2, t / 2], [0,  hh, 0]),  # Top bar
    ([t / 2, hh, t / 2], [-hw, 0, 0]),      # Left bar
    ([t / 2, hh, t / 2], [ hw, 0, 0]),      # Right bar
]
```
However, when creating the multi-body:
```python
gate_body = p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=col_shapes[0],   # col_shapes[0] is the bottom bar
    baseVisualShapeIndex=vis_shapes[0],
    basePosition=gate.position.tolist(),      # Anchors base AT gate.position!
    baseOrientation=gate.orientation.tolist(),
    linkMasses=[0] * 3,
    linkCollisionShapeIndices=col_shapes[1:],
    linkVisualShapeIndices=vis_shapes[1:],
    linkPositions=positions[1:],              # positions[0] ([0, -hh, 0]) was OMITTED
    linkOrientations=orientations[1:],
    ...
)
```
- In PyBullet's C API, `basePosition` defines the world pose of the base link itself.
- Because `col_shapes[0]` is assigned to the base link and `basePosition = gate.position`, the bottom bar is placed **at $[0, 0, 0]$ local (the center of the gate)** instead of $[0, -hh, 0]$.
- Child links 1, 2, and 3 are placed at $[0, hh, 0]$, $[-hw, 0, 0]$, and $[hw, 0, 0]$ relative to the base link.
- **Physical Result in PyBullet:**
  - A horizontal bar sits directly across the center opening at $Y = 0$.
  - The upper half has a bar at $Y = +hh$ and left/right bars at $X = \pm hw$.
  - The lower half $Y \in [-hh, 0]$ is completely open with **no bottom bar**.

### 7.2 Contrast with `scan_track`, `CollisionChecker`, and `PinholeGateRenderer`
In all other project components:
- `core/collision_checker.py`: Bottom bar center is $[0, -hh, 0]$.
- `environment/visual_renderer.py`: Bottom bar center is $[0, -hh, 0]$.
- `environment/drone_lidar.py` (`scan_track`): Bottom bar center is $[0, -hh, 0]$.

### 7.3 Quantitative Impact on Sensor Measurements
An empirical ray-casting experiment was conducted comparing the true gate geometry against the PyBullet spawned body from a drone positioned $3.0\,\text{m}$ in front of the gate looking directly at the aperture:

| Measurement Parameter | True Gate Frame (`scan_track`) | PyBullet Gate Body (`_create_gate_body`) | Impact / Discrepancy |
| :--- | :--- | :--- | :--- |
| **Total Hits (out of 675)** | 316 hits | 266 hits | $\Delta = 50$ hits |
| **Mismatched Rays** | — | — | **104 rays mismatched (15.4%)** |
| **Center Boresight Ray** | `hit = False`, range $= \infty$ | `hit = True`, range $= 2.95\,\text{m}$ | **Center aperture falsely obstructed** |
| **Bottom Bar Region ($Z \approx -hh$)** | Valid hits ($r \approx 2.95\,\text{m}$) | `hit = False`, range $= \infty$ | **Missing bottom frame detection** |

### 7.4 Proposed Fix for Future Integration
When PyBullet integration is undertaken in a future phase, `_create_gate_body` should be updated to offset `basePosition` or use an empty base link:
```diff
- basePosition=gate.position.tolist(),
+ basePosition=(gate.position + R_gate @ np.array([0, -hh, 0])).tolist(),
```
Or, more cleanly, use a compound collision shape or dummy base link so all 4 bars sit at their exact physical coordinates.  
*Note: In accordance with audit instructions, this fix is proposed only and has NOT been applied to `drone_env.py`.*

---

## 8. Full Test Suite Results

The entire project test suite was executed across all 15 test files:
```powershell
.venv\Scripts\pytest
============================= test session starts =============================
platform win32 -- Python 3.10.21, pytest-9.1.1, pluggy-1.6.0
collected 225 items

tests\test_adaptation_pipeline.py ...                                    [  1%]
tests\test_collision_checker_bugs.py ...............                     [  8%]
tests\test_constrained_track_generator.py .......                        [ 11%]
tests\test_critical_pipeline_bugs.py ......                              [ 13%]
tests\test_dataset_acceleration_root_cause.py ..                         [ 14%]
tests\test_drone_lidar.py ....................................           [ 30%]
tests\test_gate_corridor_regression.py ................................. [ 45%]
..............                                                           [ 51%]
tests\test_gate_visibility_search.py .......                             [ 54%]
tests\test_models_forward.py .............                               [ 60%]
tests\test_trajectory_boundary_fix.py ......                             [ 63%]
tests\test_trajectory_edge_cases.py ................................     [ 77%]
tests\test_trajectory_math.py .....                                      [ 79%]
tests\test_trajectory_projector.py ...............                       [ 86%]
tests\test_visual_perception_pipeline.py ..........................      [ 97%]
tests\test_visual_renderer.py .....                                      [100%]

============================ 225 passed in 34.57s =============================
```

- **Total Test Files:** 15 files
- **Total Tests:** **225 passed**
- **Failures:** **0**
- **Execution Time:** **34.57 seconds**

---

## 9. Audit Verdict & Sign-Off

| Audit Item | Verdict | Evidence / Status |
| :--- | :--- | :--- |
| **1. 36 LiDAR Tests Inspection** | **VERIFIED** | 18 config, 16 analytical, 2 mock, 0 live PyBullet. |
| **2. PyBullet Import Capability** | **VERIFIED (UNAVAILABLE)** | Confirmed `ImportError`. CPython 3.10 Windows wheel absent. |
| **3. PyBullet Validation Path** | **DOCUMENTED** | Three reproducible paths provided (Python 3.11 venv, conda, script). |
| **4. Kinematics & Mathematical Precision** | **VERIFIED** | Boresight ray $(0, 0)$, transforms, ranges, normals verified. |
| **5. Latency Benchmark Reproduction** | **VERIFIED / AUDITED** | Analytical: $132.55\,\text{ms}$ confirmed. PyBullet $<1\,\text{ms}$: Marked UNVERIFIED. |
| **6. Gate Geometry Discrepancy** | **VERIFIED & QUANTIFIED** | Bottom bar at $[0, 0, 0]$ in `drone_env.py` causes $15.4\%$ measurement error. Fix proposed. |
| **7. Full Suite Regression Test** | **VERIFIED** | 225/225 passed in 34.57s. Zero regressions. |

**Phase 1 Status:** Audit complete. All findings documented. Ready for user review before any Phase 2 work begins.
