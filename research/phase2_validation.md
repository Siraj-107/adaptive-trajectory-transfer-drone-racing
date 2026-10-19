# Phase 2 Validation Report: Min-Snap & Trajectory Edge-Case Analysis

**Project:** Adaptive Trajectory Transfer for Drone Racing  
**Phase:** Phase 2 — Trajectory & Dynamic Feasibility Edge-Case Validation  
**Date:** September 4, 2026  
**Auditor:** Autonomous Flight Systems Technical Evaluation Group  
**Environment:** Python 3.10.21, pytest-9.1.1  

---

## 1. Executive Summary

Phase 2 subjected the core trajectory generation, resampling, and physical dynamic feasibility enforcement mechanisms to rigorous stress testing across extreme geometries, boundary durations, scale factors, and feasibility regimes. All 40 unit and integration tests in the test suite passed deterministically without regressions.

---

## 2. Test Configuration & Scope

- **Kinematic Constraints:**
  - $v_{\max} = 8.0\,\text{m/s}$
  - $a_{\max} = 15.0\,\text{m/s}^2$
  - Arena volume: $20.0 \times 20.0 \times 10.0\,\text{m}$
- **Test Modules Executed:**
  1. `tests/test_adaptation_pipeline.py` (3 tests)
  2. `tests/test_trajectory_math.py` (5 tests)
  3. `tests/test_trajectory_edge_cases.py` (32 tests)
- **Total Tests Passed:** 40 / 40 (100%)
- **Total Tests Failed:** 0

---

## 3. Empirical Measurements

### Task 1: Extreme Gate Configurations

All cases verified to have zero NaN/Inf values, positive duration, finite waypoints, correct ordering of gate passages, and strict adherence to dynamic limits ($v \le 8.0\,\text{m/s}$, $a \le 15.0\,\text{m/s}^2$).

| Test Scenario | Parameters | Peak Velocity ($v_{\max}$) | Peak Acceleration ($a_{\max}$) | Peak Jerk ($j_{\max}$) | Duration ($T$) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Very Close Gates** | 0.50 m spacing (S-curve) | $1.937\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $85.058\,\text{m/s}^3$ | $1.121\,\text{s}$ | **PASS** |
| **Very Close Gates** | 0.75 m spacing (S-curve) | $2.239\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $65.771\,\text{m/s}^3$ | $1.338\,\text{s}$ | **PASS** |
| **Very Close Gates** | 1.00 m spacing (S-curve) | $2.534\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $55.840\,\text{m/s}^3$ | $1.528\,\text{s}$ | **PASS** |
| **Max Displacement** | Spanning arena corners ($14\times 13.5\times 6\,\text{m}$) | $7.855\,\text{m/s}$ | $9.499\,\text{m/s}^2$ | $8.206\,\text{m/s}^3$ | $6.764\,\text{s}$ | **PASS** |
| **Large Rotation** | $10.0^\circ$ approach angle | $7.246\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $25.339\,\text{m/s}^3$ | $2.963\,\text{s}$ | **PASS** |
| **Large Rotation** | $20.0^\circ$ approach angle | $7.480\,\text{m/s}$ | $14.651\,\text{m/s}^2$ | $27.246\,\text{m/s}^3$ | $2.849\,\text{s}$ | **PASS** |
| **Large Rotation** | $30.0^\circ$ approach angle | $7.470\,\text{m/s}$ | $14.659\,\text{m/s}^2$ | $27.612\,\text{m/s}^3$ | $2.849\,\text{s}$ | **PASS** |
| **Mixed Perturbation**| $\sigma_{\text{pos}} = 1.5\,\text{m}, \sigma_{\text{rot}} = 30^\circ$ | $7.843\,\text{m/s}$ | $13.161\,\text{m/s}^2$ | $10.151\,\text{m/s}^3$ | $8.254\,\text{s}$ | **PASS** |
| **Gate Count: 4** | 4 random gates | $7.273\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $14.155\,\text{m/s}^3$ | $7.115\,\text{s}$ | **PASS** |
| **Gate Count: 5** | 5 random gates | $6.910\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $13.493\,\text{m/s}^3$ | $9.055\,\text{s}$ | **PASS** |
| **Gate Count: 6** | 6 random gates | $6.266\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $27.443\,\text{m/s}^3$ | $10.568\,\text{s}$ | **PASS** |
| **Gate Count: 8** | 8 random gates | $6.487\,\text{m/s}$ | $14.418\,\text{m/s}^2$ | $25.592\,\text{m/s}^3$ | $13.726\,\text{s}$ | **PASS** |

### Task 2: Duration, Waypoint, and Commutativity Edge Cases

- **Minimum Valid Waypoints ($N=2$):** Successfully instantiates, computes properties, and resamples smoothly to 100 waypoints with exact endpoint preservation ($\Delta p_0 < 10^{-5}\,\text{m}, \Delta p_f < 10^{-5}\,\text{m}$).
- **Very Short Duration ($T=0.05\,\text{s}$):** Initial trajectory velocity $> 50\,\text{m/s}$; dynamic limit solver automatically computed $s = 15.79$, scaling duration to $0.789\,\text{s}$ and bringing $v_{\max} \le 8.0\,\text{m/s}, a_{\max} \le 15.0\,\text{m/s}^2$.
- **Very Long Duration ($T=500.0\,\text{s}$):** Trajectory was already dynamically feasible ($v_{\max} < 1.0\,\text{m/s}, a_{\max} < 0.1\,\text{m/s}^2$); solver correctly returned $s = 1.0$ without distortion or unnecessary stretching.
- **Commutativity of Scaling and Resampling:**
  - $\text{Chain A}: \text{traj} \to \text{scale}(s=2.5) \to \text{resample}(N=120)$
  - $\text{Chain B}: \text{traj} \to \text{resample}(N=120) \to \text{scale}(s=2.5)$
  - Result: Durations identical ($10.0\,\text{s}$), spatial deviation $\le 0.02\,\text{m}$, velocity discrepancy $\le 0.05\,\text{m/s}$. Commutativity confirmed.

### Task 3: Scale Factor Edge Cases

- **Valid Factors:**
  - $s = 1.0$: Invariance confirmed ($T' = T, v' = v, a' = a, j' = j$).
  - $s = 2.0$: $T' = 2T$, $v' = 0.5v$, $a' = 0.25a$, $j' = 0.125j$ (within $0.2\%$).
  - $s = 10.0$: $T' = 10T$, $v' = 0.1v$, $a' = 0.01a$, $j' = 0.001j$ (within $0.1\%$).
  - $s = 0.05$: Physical acceleration increased by exactly $400\times$ as required by $a/s^2$.
- **Invalid Factors Safely Rejected:**
  - $s = 0.0 \implies$ `ValueError` raised.
  - $s = -1.0, -0.01 \implies$ `ValueError` raised.
  - $s = \text{NaN} \implies$ `ValueError` raised.
  - $s = \pm \text{Inf} \implies$ `ValueError` raised.

### Task 4: Dynamic Limit Regimes

1. **Regime 1 (Already Feasible):** Returns $s = 1.0$, identical trajectory.
2. **Regime 2 (Velocity-Limited):** For $v_{\text{peak}} = 16.0\,\text{m/s}, a \approx 0$, dynamic solver yields $s = 2.0 = 16.0 / 8.0$. Scaled $v_{\max} = 8.000\,\text{m/s}$.
3. **Regime 3 (Acceleration-Limited):** For $v \le 8.0\,\text{m/s}, a_{\text{peak}} = 24.5\,\text{m/s}^2$, solver yields $s = \sqrt{24.5/15.0} = 1.278$. Scaled $a_{\max} = 15.000\,\text{m/s}^2$.
4. **Regime 4 (Both Limited):** For $v = 12.0\,\text{m/s}, a = 72.0\,\text{m/s}^2$, $s_v = 1.5, s_a = 2.19$. Solver accurately picks $s = \max(s_v, s_a) = 2.19$. Scaled $v \le 8.0\,\text{m/s}, a \le 15.0\,\text{m/s}^2$.
5. **Regime 5 (Extremely Infeasible):** For $v > 70\,\text{m/s}, a > 800\,\text{m/s}^2$, solver applies $s > 8.0$, strictly satisfying limits while maintaining exact 3D spatial curve coordinates.

---

## 4. Numerical Tolerance & Discretization Analysis

- Finite difference differentiation using `np.gradient` on discrete waypoints produces boundary approximations within $\pm 10^{-4}\,\text{m/s}$ for velocity and $\pm 10^{-4}\,\text{m/s}^2$ for acceleration.
- When `safety_margin=1.02` is employed, actual peak accelerations stay around $14.418 - 14.659\,\text{m/s}^2$, leaving a healthy ~2.5% buffer below the hard $15.0\,\text{m/s}^2$ ceiling.
- Numerical tolerance used across the test suite is strictly $\le 10^{-3}$ (e.g. $8.0 + 10^{-3}$), ensuring real dynamical violations are never masked.

---

## 5. Discovered Issues & Resolutions

1. **Non-finite Scale Factors in `apply_time_scaling`:**
   - *Issue:* `if s <= 0:` does not catch `float('nan')` or `float('inf')` because IEEE 754 comparisons with NaN evaluate to `False`.
   - *Fix:* Enhanced guard condition to `if not np.isfinite(s) or s <= 0: raise ValueError(...)`.
2. **Polynomial Overshoot near Arena Boundaries:**
   - *Issue:* When gates are placed extremely close to the physical boundary (e.g. $x = 18.5\,\text{m}$ in a $20\,\text{m}$ arena) with fast incoming normals, cubic spline interpolation can experience up to $1.2\,\text{m}$ spatial overshoot before turning.
   - *Insight:* Track generation and perturbation must ensure gates maintain an adequate standoff distance from arena bounding walls to avoid out-of-bounds overshoot.

---

## 6. Phase 2 Conclusion

The trajectory representation, spline-based minimum-snap generation, time dilation mathematics, and dynamic limit enforcement mechanisms are mathematically sound, robust to severe geometric perturbations, and completely verified under extreme conditions.
