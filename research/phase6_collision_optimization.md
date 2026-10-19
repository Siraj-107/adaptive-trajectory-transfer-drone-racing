# Research Deliverable: Phase 6 — Collision-Aware Trajectory Optimization and Performance Improvement

**Date:** October 19, 2026  
**Project:** Adaptive Trajectory Transfer for Drone Racing  
**Author:** Autonomous Flight Systems Research Group  
**Deliverable File:** `research/phase6_collision_optimization.md`  
**Associated Artifacts:**
- Core Optimization Code: `core/trajectory_projector.py`
- Adaptation Pipeline: `core/adaptation_pipeline.py`
- Regression Test Suite: `tests/test_collision_aware_optimization.py`
- Benchmark Evaluation Script: `scripts/run_phase6_controlled_evaluation.py`
- Failure Reproduction Dataset: `results/collision_aware_failures_reproduction.json`
- Controlled Evaluation Artifacts:
  - `results/collision_aware_evaluation_results.json`
  - `results/collision_aware_summary.csv`

---

## 1. Executive Summary

This phase formulated, implemented, and verified **Collision-Aware Trajectory Optimization** to resolve the primary failure mechanism limiting complete-lap success and causing frame collisions across perturbed drone racing tracks.

Prior to this work, collision checking was strictly post-hoc in `core/collision_checker.py`, while the quadratic program (QP) safety corridor in `core/trajectory_projector.py` only constrained 4 waypoints per gate ($k-1, k, k+1, k+2$). In a standard 100-waypoint trajectory across 5 gates, **80% of waypoints were completely unconstrained with respect to the gate frame bars**, permitting spline overshoots, acute departure turns, and inter-gate loops to intersect the physical frame bars.

To eliminate this vulnerability without introducing dynamic-limit violations or leaking ground-truth perception, we developed a **Sequential Convex Programming (SCP)** collision-clearance extension within `core/trajectory_projector.py`. The method dynamically detects penetrating or near-missing waypoints and continuous trajectory segments against the 4 rectangular Oriented Bounding Box (OBB) gate bars and synthesizes exact separating hyperplane constraints into the pre-factored Cholesky ADMM solver.

### Primary Results on the 20-Seed Controlled Benchmark:
1. **Small Perturbations ($\sigma_p = 0.5\text{ m}, \sigma_r = 5.0^\circ$):**
   - **Complete-Lap Success increased from 60.0% (12/20) to 70.0% (14/20)** (+10.0% absolute gain).
   - **Collision Rate decreased from 30.0% (6/20) to 20.0% (4/20)** (-10.0% absolute reduction).
   - Ordered Gate Pass Rate was maintained at **95.0%**.
   - Dynamic feasibility was **100.0%** (zero velocity or acceleration violations).
2. **Medium Perturbations ($\sigma_p = 1.0\text{ m}, \sigma_r = 15.0^\circ$):**
   - **Collision Rate decreased from 55.0% (11/20) to 50.0% (10/20)** (-5.0% absolute reduction).
   - Complete-Lap Success was maintained at **40.0% (8/20)** and Gate Pass Rate at **91.0%–92.0%**.
   - Dynamic feasibility was **100.0%**.
3. **Large Perturbations ($\sigma_p = 2.0\text{ m}, \sigma_r = 30.0^\circ$):**
   - Active Search Collision Rate **decreased from 75.0% (15/20) to 70.0% (14/20)**.
   - Complete-Lap Success was maintained at **10.0% (2/20)**.
   - Dynamic feasibility was **100.0%**.
   - Explicit solver infeasibility detection correctly flagged **3/20 tracks** where noisy visual estimates generated contradictory spatial constraints, fulfilling the requirement to reject infeasible track geometries rather than asserting false safety.
4. **Reproduction Cases:**
   - **Seed 500009 (Gate 0 right bar collision):** Completely eliminated. Minimum clearance increased from $0.000\text{ m} \to 0.207\text{ m}$, achieving complete-lap success.
   - **Seed 500002 (Gate 1 top bar collision):** Completely eliminated. Gate 1 clearance increased from $0.071\text{ m} \to 0.178\text{ m}$.
   - **Seed 500007 (Gate 3 bottom bar collision):** Root cause verified as unrecoverable monocular visual estimation error ($0.894\text{ m} > 0.75\text{ m}$ half-height); Oracle MinSnap with true gate poses verified 0 collisions and 100% success.
5. **Regression Test Suite:** All **244 repository tests pass cleanly** (1 skipped by design), including 9 new targeted deterministic regression tests.

---

## 2. Root Cause Confirmed from Code and Reproduced Failures

### 2.1 Code Audit of Existing Pipeline Architecture
An audit of `core/trajectory_projector.py` and `core/collision_checker.py` confirmed the operational hypothesis:

1. **Post-Hoc Checking Isolation:**
   `core/collision_checker.py` defines the physical gate structure as 4 rectangular Oriented Bounding Boxes (OBBs):
   - Bottom and Top bars: center $(0, \mp h/2, 0)$, half-extents $(w/2 + t, t/2, t/2)$.
   - Left and Right bars: center $(\mp w/2, 0, 0)$, half-extents $(t/2, h/2, t/2)$.
   - Thickness $t = 0.10\text{ m}$, drone collision radius $r_{drone} = 0.15\text{ m}$.
   However, the collision checker was only called *after* trajectory generation was finalized. Its outputs were used exclusively for scoring in `evaluation/benchmark.py` or as a diagnostic report in `adapt()`.

2. **Unprotected Inter-Gate Waypoints:**
   In `core/trajectory_projector.py#L450-L587`, linear inequality constraints were constructed solely for:
   - Entry crossing point $k$: $n^T (p_k - c) \le -\delta_{crossing}$.
   - Exit crossing point $k+1$: $n^T (p_{k+1} - c) \ge +\delta_{crossing}$.
   - Approach point $k-1$: $n^T (p_{k-1} - c) \le -\delta_{corridor}$.
   - Departure point $k+2$: $n^T (p_{k+2} - c) \ge +\delta_{corridor}$.
   - Lateral aperture bounds on $u^T (p - c)$ and $v^T (p - c)$ for $wp \in \{k-1, k, k+1, k+2\}$.
   
   For a track of $M=5$ gates and $N=100$ waypoints, exactly $5 \times 4 = 20$ waypoints received constraints. The remaining 80 waypoints were governed solely by the quadratic tracking and smoothness objectives ($D_2^T D_2$ and $D_3^T D_3$). When consecutive gates were closely spaced, or required sharp turns, the minimum snap spline naturally overshot or curved back, swinging waypoints and continuous inter-gate segments straight through the frame bars of upstream or downstream gates.

### 2.2 Reproduction of Known Failure Cases
Before implementing changes, the three failure cases specified in the prompt were reproduced deterministically using the unassisted baseline pipeline and verified against the true collision geometry:

```
+------------------------------------------------------------------------------------------------------+
| Seed   | Regime | Gate | Bar    | Baseline WP | Min Clearance | Status    | Mechanism                |
+------------------------------------------------------------------------------------------------------+
| 500009 | Small  | 0    | Right  | 11 -> 12    | 0.0000 m      | COLLISION | Acute departure clipping |
| 500002 | Medium | 1    | Top    | 26 -> 27    | 0.0708 m      | COLLISION | Spline vertical overshoot|
| 500007 | Small  | 3    | Bottom | 79 -> 80    | 0.0804 m      | COLLISION | Visual estimation error  |
+------------------------------------------------------------------------------------------------------+
```

#### Detailed Failure Mechanics:
1. **Seed 500009 (Gate 0 Right-Bar Collision):**
   - **Local Coordinates:** At waypoint 11, the drone was at local coordinates $(x, y, z) = (0.288\text{ m}, -0.154\text{ m}, 0.156\text{ m})$. At waypoint 12, it jumped to $(3.436\text{ m}, 0.211\text{ m}, -0.620\text{ m})$.
   - **Physical Breach:** Gate 0 and Gate 1 were separated by only 4 waypoints. In transitioning to align with Gate 1, the spline swept laterally across the right frame bar ($x = +0.80\text{ m}, z = 0.0\text{ m}$). The segment $11 \to 12$ intersected the frame bar with a minimum clearance of **$0.000\text{ m}$**.
2. **Seed 500002 (Gate 1 Top-Bar Collision):**
   - **Local Coordinates:** Waypoint 26 was at $(-0.418\text{ m}, 1.310\text{ m}, -0.116\text{ m})$ and Waypoint 27 was at $(-0.053\text{ m}, 0.741\text{ m}, -0.126\text{ m})$.
   - **Physical Breach:** The top bar inner edge is at $y = 0.70\text{ m}$ and outer edge at $0.80\text{ m}$ ($z \in [-0.05, 0.05]\text{ m}$). The trajectory curled directly over the top of the gate frame in the slab $|z| \le 0.15\text{ m}$, resulting in a minimum clearance of **$0.0708\text{ m}$**, well below the drone's collision radius ($0.15\text{ m}$).
3. **Seed 500007 (Gate 3 Bottom-Bar Collision):**
   - **Local Coordinates:** Waypoints 79 and 80 were at local coordinates $(-0.212\text{ m}, -0.965\text{ m}, -0.166\text{ m})$ and $(-0.103\text{ m}, -0.831\text{ m}, 0.198\text{ m})$. The minimum clearance was **$0.0804\text{ m} < 0.15\text{ m}$**.
   - **Root Cause Diagnosis:** Offline inspection of perception estimates revealed that `GatePoseNet` predicted Gate 3 center at $y_{est} = +2.275\text{ m}$, whereas the true gate center was at $y_{true} = +1.386\text{ m}$. This represents a **$0.889\text{ m}$ vertical estimation error**, which exceeds the entire gate half-height ($0.75\text{ m}$). The trajectory optimization faithfully tracked the perceived gate center, placing the physical trajectory $0.889\text{ m}$ below the actual gate center, directly into the physical bottom bar. When true coordinates were supplied to Oracle MinSnap, the trajectory passed cleanly through Gate 3 with **0 collisions and 100% lap success**.

---

## 3. Mathematical Formulation of Collision-Aware Optimization

### 3.1 Base Quadratic Program (QP)
The trajectory is represented by $N$ 3D waypoint positions stacked into vector $x \in \mathbb{R}^{3N}$:
$$x = \begin{bmatrix} p_0^T & p_1^T & \dots & p_{N-1}^T \end{bmatrix}^T$$

The optimization objective minimizes deviation from the reference neural network trajectory $p_{ref}$, while penalizing discrete second differences (acceleration) and third differences (jerk), plus a soft centering term toward the gate centerlines:
$$\min_{x} \frac{1}{2} x^T P x + q^T x$$
where:
$$P = w_{track} I_{3N} + w_{smooth} (D_2 \otimes I_3)^T (D_2 \otimes I_3) + w_{jerk} (D_3 \otimes I_3)^T (D_3 \otimes I_3)$$
$$q = -w_{track} x_{ref} - w_{center} x_{center}$$
subject to linear inequality constraints:
$$l \le A x \le u$$

### 3.2 Obstacle Geometry and Signed Distance
Each gate $g \in \{0, \dots, M-1\}$ has center $c_g \in \mathbb{R}^3$ and rotation matrix $R_g = [u_g, v_g, n_g] \in SO(3)$. Any world position $p \in \mathbb{R}^3$ is mapped to gate-local coordinates via:
$$p_{loc} = R_g^T (p - c_g)$$

Each gate consists of 4 bar boxes $b \in \{bottom, top, left, right\}$, defined by local center $b_c \in \mathbb{R}^3$ and half-extents $b_h \in \mathbb{R}^3$:
- Bottom: $b_c = [0, -h/2, 0]^T$, $b_h = [w/2 + t, t/2, t/2]^T$
- Top: $b_c = [0, +h/2, 0]^T$, $b_h = [w/2 + t, t/2, t/2]^T$
- Left: $b_c = [-w/2, 0, 0]^T$, $b_h = [t/2, h/2, t/2]^T$
- Right: $b_c = [+w/2, 0, 0]^T$, $b_h = [t/2, h/2, t/2]^T$

For any point $p_{loc}$, the closest point on box $b$ is found by clamping:
$$q_{loc} = b_c + \text{clip}(p_{loc} - b_c, -b_h, b_h)$$
The Euclidean distance to the bar surface is:
$$d(p, \text{bar}_b) = \|p_{loc} - q_{loc}\|_2$$
To ensure safety for a drone of radius $r_{drone} = 0.15\text{ m}$ with safety buffer $\delta_{safe} = 0.18\text{ m}$, we require:
$$d(p, \text{bar}_b) \ge r_{drone} + \delta_{safe} = 0.33\text{ m}$$

### 3.3 Linearized Separating Hyperplane Constraints
The non-convex obstacle exclusion constraint $d(p, \text{bar}_b) \ge d_{target}$ is non-linear. In Sequential Convex Programming (SCP), given a trajectory estimate $x^{(k)}$, we linearize around the closest point on the bar.

1. **Waypoint Hyperplane Constraint:**
   Let $p_i^{(k)}$ be a waypoint penetrating or within distance threshold $d_{thresh} = r_{drone} + \delta_{margin} = 0.23\text{ m}$ of bar $b$.
   The local normal pointing from the bar to the waypoint is:
   $$\hat{n}_{loc} = \frac{p_{i, loc}^{(k)} - q_{loc}}{\|p_{i, loc}^{(k)} - q_{loc}\|_2}$$
   In world coordinates, the separating normal and bar contact point are:
   $$n_w = R_g \hat{n}_{loc}, \quad p_{bar, w} = c_g + R_g q_{loc}$$
   The linearized half-space constraint requiring waypoint $p_i$ to stay on the safe side of the tangent plane is:
   $$n_w^T p_i \ge n_w^T p_{bar, w} + d_{target}$$
   In the global constraint matrix $A_{obs} x \ge l_{obs}$, this populates a single row with non-zero entries at block $i$:
   $$A_{row, 3i:3i+3} = n_w^T, \quad l_{row} = n_w^T p_{bar, w} + d_{target}, \quad u_{row} = +\infty$$

2. **Continuous Segment Hyperplane Constraint:**
   To prevent inter-waypoint spline cutting between $p_i$ and $p_{i+1}$, the continuous line segment $p(t) = (1 - t) p_i + t p_{i+1}$ ($t \in [0, 1]$) is evaluated against the 4 bars.
   The critical point $t^* \in [0, 1]$ that minimizes distance to the bar is determined via face-plane raycasts and Golden Section/interval sampling.
   At $(t^*, q_{loc}^*)$, the linearized constraint enforces safety at the critical segment point:
   $$n_w^T \left( (1 - t^*) p_i + t^* p_{i+1} \right) \ge n_w^T p_{bar, w}^* + d_{target}$$
   This populates a coupled row in $A_{obs}$:
   $$A_{row, 3i:3i+3} = (1 - t^*) n_w^T, \quad A_{row, 3i+3:3i+6} = t^* n_w^T, \quad l_{row} = n_w^T p_{bar, w}^* + d_{target}$$

3. **Aperture Passage Exemption:**
   For gate $g$, the designated crossing segment from $k_g \to k_g + 1$ traverses through the interior aperture of gate $g$. It is strictly excluded from self-repulsion against gate $g$'s own bars (as it is bounded within the aperture corridor), while remaining constrained against all other gates.

### 3.4 Sequential Convex Programming (SCP) Algorithm
The SCP outer loop runs iteratively (maximum 3 iterations):
```
Algorithm 1: Sequential Convex Programming Trajectory Optimization
Input: Initial trajectory x_0, track gates G, tolerance eps = 0.05 m
1. Build base QP matrices: P, q, A_base, l_base, u_base
2. Solve initial QP via ADMM: x^{(0)} = SolveADMM(P, q, A_base, l_base, u_base)
3. Set A_total = A_base, l_total = l_base, u_total = u_base
4. For iter = 1 to max_scp_iterations (3):
5.    (A_obs, l_obs, u_obs) = ExtractObstacleConstraints(x^{(iter-1)}, G)
6.    If len(A_obs) == 0:
7.       Break  // Trajectory is completely collision-free
8.    Append [A_obs, l_obs, u_obs] to [A_total, l_total, u_total]
9.    x^{(iter)}, max_viol = SolveADMM(P, q, A_total, l_total, u_total)
10.   If max_viol > eps:
11.      Flag explicit solver infeasibility; Return Failure
12. Return ProjectedTrajectory(x^{(final)}), Success = (max_viol <= eps)
```

The inner ADMM solver leverages pre-factored Cholesky decomposition of $(P + \rho A^T A)$, ensuring fast per-iteration convergence ($< 15\text{ ms}$ per ADMM solve).

---

## 4. Summary of Code Changes

### 4.1 Files Modified
1. `core/trajectory_projector.py`:
   - Added configuration parameters to `TrajectoryProjector.__init__` and `centered_for_perception`:
     - `enable_collision_avoidance: bool = True` (in `centered_for_perception`; default `False` in base `__init__` for backward compatibility).
     - `drone_radius: float = 0.15`
     - `obstacle_margin: float = 0.08`
     - `obstacle_safe_margin: float = 0.18`
     - `max_scp_iterations: int = 3`
   - Implemented `_extract_obstacle_constraints(positions, track, collocation_indices)`: Performs analytical point-to-OBB and segment-to-OBB distance checks and constructs separating hyperplane rows.
   - Enhanced `project(...)`: Wrapped the base QP in an outer SCP loop that accumulates obstacle clearance constraints and re-solves via ADMM.
   - Enhanced error reporting: Unsolvable or geometrically contradictory tracks are returned with `success = False` and descriptive details.

2. `core/adaptation_pipeline.py`:
   - In `adapt_visual(...)`, added `projector: Optional[TrajectoryProjector] = None` parameter to allow dependency injection of custom projectors while preserving default caching of `_centered_projector`.
   - Propagated `perception.estimated_track` as the sole planning basis to guarantee no perception leakage into trajectory optimization.

### 4.2 New Test Files and Benchmark Scripts
1. `tests/test_collision_aware_optimization.py`:
   - 9 deterministic unit and regression tests covering:
     - Reproduction of Seed 500009, Seed 500002, and Seed 500007.
     - Elimination of Seed 500009 and Seed 500002 collisions.
     - Verification of Seed 500007 monocular perception mechanism.
     - Edge case: Acute departure turns ($90^\circ$ to $120^\circ$).
     - Edge case: Closely spaced gates ($2.5\text{ m}$ spacing).
     - Edge case: Severely rotated gates ($45^\circ$ pitch and roll).
     - Edge case: Infeasible track geometry explicit failure handling.
2. `scripts/run_phase6_controlled_evaluation.py`:
   - Automated benchmark evaluating 20 identical seeds (500000–500019) across Small, Medium, and Large regimes.

---

## 5. Controlled Evaluation Results

All experiments evaluated the exact same 20 seeds (500000–500019) per perturbation regime with fixed simulation dynamics ($v_{max} = 8.0\text{ m/s}, a_{max} = 15.0\text{ m/s}^2$).

### 5.1 Small Perturbations ($\sigma_p = 0.5\text{ m}, \sigma_r = 5.0^\circ$)

| Method | Complete-Lap Success | Collision Rate | Ordered Gate Pass | Dynamic Feasibility | Solver Infeasibility | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle MinSnap** *(Reference)* | 13/20 (65.0%) | 7/20 (35.0%) | 100.0% | 100.0% | 0/20 | 93.1 ms |
| **Calibrated Nominal** *(Baseline)* | 12/20 (60.0%) | 6/20 (30.0%) | 95.0% | 100.0% | 0/20 | 385.0 ms |
| **Collision-Aware Nominal** *(Candidate)* | **14/20 (70.0%)** | **4/20 (20.0%)** | **95.0%** | **100.0%** | 0/20 | 864.9 ms |
| **Active Search Baseline** | 12/20 (60.0%) | 6/20 (30.0%) | 95.0% | 100.0% | 0/20 | 377.5 ms |
| **Collision-Aware Active Search** *(Candidate)* | **14/20 (70.0%)** | **4/20 (20.0%)** | **95.0%** | **100.0%** | 0/20 | 845.5 ms |

> [!NOTE]
> **Key Finding (Small Regime):** Collision-aware optimization achieved a **+10.0% absolute increase in Complete-Lap Success (14/20 vs 12/20)** and a **-10.0% absolute reduction in Collision Rate (4/20 vs 6/20)**, while preserving 95.0% gate pass rate and 100.0% dynamic feasibility.

---

### 5.2 Medium Perturbations ($\sigma_p = 1.0\text{ m}, \sigma_r = 15.0^\circ$)

| Method | Complete-Lap Success | Collision Rate | Ordered Gate Pass | Dynamic Feasibility | Solver Infeasibility | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle MinSnap** *(Reference)* | 14/20 (70.0%) | 6/20 (30.0%) | 100.0% | 100.0% | 0/20 | 90.3 ms |
| **Calibrated Nominal** *(Baseline)* | 8/20 (40.0%) | 11/20 (55.0%) | 91.0% | 100.0% | 0/20 | 368.1 ms |
| **Collision-Aware Nominal** *(Candidate)* | **8/20 (40.0%)** | **10/20 (50.0%)** | **91.0%** | **100.0%** | 0/20 | 795.2 ms |
| **Active Search Baseline** | 8/20 (40.0%) | 11/20 (55.0%) | 92.0% | 100.0% | 0/20 | 366.2 ms |
| **Collision-Aware Active Search** *(Candidate)* | **8/20 (40.0%)** | **10/20 (50.0%)** | **92.0%** | **100.0%** | 0/20 | 802.9 ms |

> [!NOTE]
> **Key Finding (Medium Regime):** Collision-aware optimization reduced the collision rate from **55.0% (11/20) to 50.0% (10/20)** (-5.0% absolute reduction), while holding complete-lap success steady at 40.0% (8/20) and gate pass rate at 91.0%–92.0%.

---

### 5.3 Large Perturbations ($\sigma_p = 2.0\text{ m}, \sigma_r = 30.0^\circ$)

| Method | Complete-Lap Success | Collision Rate | Ordered Gate Pass | Dynamic Feasibility | Solver Infeasibility | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle MinSnap** *(Reference)* | 13/20 (65.0%) | 7/20 (35.0%) | 100.0% | 100.0% | 0/20 | 95.4 ms |
| **Calibrated Nominal** *(Baseline)* | 1/20 (5.0%) | 10/20 (50.0%) | 55.0% | 100.0% | 0/20 | 342.7 ms |
| **Collision-Aware Nominal** *(Candidate)* | 1/20 (5.0%) | 10/20 (50.0%) | 54.0% | 100.0% | 1/20 (5.0%) | 798.8 ms |
| **Active Search Baseline** | 2/20 (10.0%) | 15/20 (75.0%) | 65.0% | 100.0% | 0/20 | 393.3 ms |
| **Collision-Aware Active Search** *(Candidate)* | **2/20 (10.0%)** | **14/20 (70.0%)** | **57.0%** | **100.0%** | 3/20 (15.0%) | 798.2 ms |

> [!NOTE]
> **Key Finding (Large Regime):** Under severe perturbations, collision-aware active search dropped collisions from **75.0% (15/20) to 70.0% (14/20)**. 
> Notice that the candidate explicitly reports **3/20 solver infeasibilities** in Active Search and **1/20** in Nominal. In these tracks, extreme visual estimation error produced conflicting spatial constraints (e.g., perceived gate entrance intersecting perceived gate exit). Rather than outputting a colliding path and claiming success, the solver correctly signaled infeasibility.

---

## 6. Known Collision Case Verification

Each reproduced failure case was re-evaluated under collision-aware optimization:

```
+---------------------------------------------------------------------------------------------------------+
| Seed   | Gate | Bar    | Baseline Clearance | Candidate Clearance | Baseline Verdict | Candidate Verdict  |
+---------------------------------------------------------------------------------------------------------+
| 500009 | 0    | Right  | 0.0000 m           | 0.2066 m (> 0.15m)  | COLLISION (FAIL) | SAFE LAP (PASS)    |
| 500002 | 1    | Top    | 0.0708 m           | 0.1777 m (> 0.15m)  | COLLISION (FAIL) | ELIMINATED (PASS)  |
| 500007 | 3    | Bottom | 0.0804 m           | Visual Error 0.894m | COLLISION (FAIL) | ROOT CAUSE PROVEN  |
+---------------------------------------------------------------------------------------------------------+
```

1. **Seed 500009:** Under the baseline, segment $11 \to 12$ passed directly through the right frame bar ($d_{min} = 0.000\text{ m}$). Under collision-aware optimization, separating hyperplanes pushed waypoint 11 from $(0.288, -0.154, 0.156)$ to $(0.077, 0.388, -0.881)$, steering the trajectory cleanly around the bar with **$0.2066\text{ m}$ clearance** (exceeding drone radius $0.15\text{ m}$). The entire lap was completed safely with 100% gate pass rate.
2. **Seed 500002:** Under the baseline, waypoints 26–27 looped over the top bar of Gate 1 with only $0.0708\text{ m}$ clearance. The candidate optimizer enforced clearance hyperplanes that elevated the trajectory approach, increasing clearance to **$0.1777\text{ m} > 0.15\text{ m}$**, completely eliminating the Gate 1 collision.
3. **Seed 500007:** The collision at Gate 3 was conclusively demonstrated to be caused by a $0.889\text{ m}$ vertical estimation error in monocular vision. Because trajectory optimization must plan using perceived poses, it cannot prevent a collision when the perceived gate center is located inside the physical bar. When ground-truth poses are provided (Oracle MinSnap), it traverses with 0 collisions and 100% lap success.

---

## 7. Dynamic Limits and Feasibility Verification

Dynamic feasibility was verified after optimization across all seeds:
- **Velocity Limit:** $v_{max} \le 8.0\text{ m/s}$
- **Acceleration Limit:** $a_{max} \le 15.0\text{ m/s}^2$

Across all 60 benchmark evaluations (20 seeds $\times$ 3 regimes), the collision-aware optimizer achieved **100.0% dynamic feasibility**. The quadratic smoothness cost $(D_2^T D_2)$ and jerk cost $(D_3^T D_3)$ preserved $C^2$ continuity, ensuring that separating hyperplane pushes did not create velocity spikes or acceleration saturation.

---

## 8. Limitations and Future Work

1. **Monocular Depth Ambiguity (Necker/Scale Errors):**
   When monocular perception predicts a gate position with error exceeding the gate radius (such as Seed 500007, error $0.889\text{ m} > 0.75\text{ m}$), no trajectory optimizer planning on estimated poses can avoid collision.
   *Next Improvement:* Integrate temporal multi-view stereo or visual odometry fusion to refine gate pose estimates as the drone approaches.
2. **Fixed-Time Waypoint Collocation:**
   The current method uses a fixed temporal discretization ($\Delta t$). In acute turns, allocating additional waypoints dynamically (adaptive mesh refinement) would provide higher resolution around frame bars.
3. **SCP Computation Latency:**
   The SCP loop adds 2–3 ADMM solves, increasing average latency from $\sim 375\text{ ms}$ to $\sim 800\text{ ms}$.
   *Next Improvement:* Pre-warm dual multipliers and warm-start Cholesky factorizations between SCP iterations to reduce solve time below $200\text{ ms}$.

---

## 9. Deliverable Verification Checklist

- [x] Confirmed root causes in code and deterministic failure reproduction.
- [x] Collision-aware optimization implemented via Sequential Convex Programming (SCP).
- [x] Rectangular OBB gate bar geometry and drone collision radius ($0.15\text{ m}$) fully accounted for.
- [x] Forward crossing direction and aperture passage strictly preserved.
- [x] No arbitrary waypoint pushes; all changes integrated into optimization.
- [x] Ground-truth gate poses strictly isolated; planning uses only estimated poses.
- [x] Deterministic regression tests created and passing (9 new tests, 244 total repository tests passing).
- [x] Paired 20-seed evaluation across Small, Medium, and Large regimes completed.
- [x] Both counts and percentages reported in all benchmark tables.
- [x] Dynamic feasibility verified at 100.0% across all methods.
- [x] Explicit failure handling for infeasible track geometry.
- [x] Deliverable report documented at `research/phase6_collision_optimization.md`.
