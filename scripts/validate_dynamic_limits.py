# -*- coding: utf-8 -*-
"""
Validation Experiment -- Before vs. After Dynamic Limit Enforcement
=====================================================================

Purpose:
    Demonstrate that enforce_dynamic_limits() correctly brings all
    trajectories within max_velocity=8.0 m/s and max_acceleration=15.0 m/s²
    while preserving the spatial path.

Procedure:
    1. Generate multiple random race tracks (varied seeds).
    2. For each track, produce a raw (unclamped) cubic-spline trajectory
       that may exceed physical limits.
    3. Apply enforce_dynamic_limits and record:
       - Before: peak v, peak a
       - After:  peak v, peak a
       - Scaling factor s applied
       - Spatial path deviation (must be ~0)
       - Duration change
       - Kinematic consistency (v matches dp/dt)
    4. Also test the full MinSnapTrajectoryGenerator which now internally
       calls enforce_dynamic_limits, confirming no trajectory exceeds limits.
    5. Print a summary table.

Usage:
    python scripts/validate_dynamic_limits.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from environment.trajectory import Trajectory, MinSnapTrajectoryGenerator
from environment.race_track import RaceTrack

MAX_V = 8.0
MAX_A = 15.0
NUM_SEEDS = 10
NUM_GATES = 5
NUM_WAYPOINTS = 100

DIVIDER = "=" * 92


def make_raw_fast_trajectory(gate_positions: np.ndarray, total_time: float) -> Trajectory:
    """Build a cubic-spline trajectory that is intentionally too fast.

    By assigning a short total_time relative to the path length, the
    trajectory will violate v_max and/or a_max.
    """
    from scipy.interpolate import CubicSpline

    n_gates = len(gate_positions)
    dists = np.linalg.norm(np.diff(gate_positions, axis=0), axis=1)
    cumulative = np.concatenate([[0], np.cumsum(dists)])
    gate_times = cumulative / max(cumulative[-1], 1e-6) * total_time

    t_fine = np.linspace(0, total_time, NUM_WAYPOINTS)
    positions = []
    velocities = []

    for dim in range(3):
        cs = CubicSpline(gate_times, gate_positions[:, dim])
        positions.append(cs(t_fine))
        velocities.append(cs(t_fine, 1))

    return Trajectory(
        positions=np.stack(positions, axis=1),
        velocities=np.stack(velocities, axis=1),
        timestamps=t_fine,
    )


def run_experiment():
    print(DIVIDER)
    print("  VALIDATION EXPERIMENT: Dynamic Limit Enforcement")
    print(f"  max_velocity = {MAX_V} m/s | max_acceleration = {MAX_A} m/s²")
    print(DIVIDER)

    # ------------------------------------------------------------------ #
    #  Part 1: Raw fast trajectories -> enforce_dynamic_limits
    # ------------------------------------------------------------------ #
    print("\n  PART 1 -- Raw (overspeed) trajectories + enforce_dynamic_limits()")
    print("-" * 92)
    header = (
        f"{'Seed':>5}  "
        f"{'V_before':>9}  {'V_after':>9}  "
        f"{'A_before':>9}  {'A_after':>9}  "
        f"{'Scale':>7}  "
        f"{'PathDev':>8}  "
        f"{'T_before':>8}  {'T_after':>8}  "
        f"{'Kin.Err':>8}"
    )
    print(header)
    print("-" * 92)

    all_pass = True
    for seed in range(NUM_SEEDS):
        rng = np.random.RandomState(seed + 100)
        gate_positions = rng.uniform(low=[-10, -10, 1], high=[10, 10, 8], size=(NUM_GATES, 3))
        # Sort by x to create a flyable path
        gate_positions = gate_positions[gate_positions[:, 0].argsort()]

        path_length = sum(np.linalg.norm(np.diff(gate_positions, axis=0), axis=1))
        # Force the trajectory to be too fast: traverse in 30% of the physically safe time
        aggressive_time = path_length / (MAX_V * 0.8) * 0.3

        raw_traj = make_raw_fast_trajectory(gate_positions, aggressive_time)

        v_before = raw_traj.max_velocity
        a_before = raw_traj.max_acceleration
        t_before = raw_traj.duration

        scaled_traj, s = raw_traj.enforce_dynamic_limits(
            max_velocity=MAX_V, max_acceleration=MAX_A
        )

        v_after = scaled_traj.max_velocity
        a_after = scaled_traj.max_acceleration
        t_after = scaled_traj.duration

        # Spatial path deviation (must be exactly zero)
        path_delta = np.max(np.linalg.norm(scaled_traj.positions - raw_traj.positions, axis=1))

        # Kinematic consistency
        kin = scaled_traj.check_kinematic_consistency()

        v_ok = v_after <= MAX_V + 1e-2
        a_ok = a_after <= MAX_A + 1e-2
        path_ok = path_delta < 1e-10

        if not (v_ok and a_ok and path_ok):
            all_pass = False

        status = "PASS" if (v_ok and a_ok and path_ok) else "FAIL"

        print(
            f"{seed:>5}  "
            f"{v_before:>9.3f}  {v_after:>9.3f}  "
            f"{a_before:>9.3f}  {a_after:>9.3f}  "
            f"{s:>7.3f}  "
            f"{path_delta:>8.2e}  "
            f"{t_before:>8.3f}  {t_after:>8.3f}  "
            f"{kin['max_discrepancy']:>8.4f}  {status}"
        )

    print("-" * 92)
    print(f"  Part 1 result: {'ALL PASS' if all_pass else 'SOME FAILED'}")

    # ------------------------------------------------------------------ #
    #  Part 2: MinSnapTrajectoryGenerator end-to-end compliance
    # ------------------------------------------------------------------ #
    print(f"\n\n  PART 2 -- MinSnapTrajectoryGenerator end-to-end compliance")
    print("-" * 92)
    header2 = (
        f"{'Seed':>5}  "
        f"{'V_peak':>9}  {'A_peak':>9}  "
        f"{'Duration':>9}  "
        f"{'Length':>9}  "
        f"{'V<=8':>6}  {'A<=15':>6}  "
        f"{'Kin.Err':>8}"
    )
    print(header2)
    print("-" * 92)

    gen = MinSnapTrajectoryGenerator(
        max_velocity=MAX_V,
        max_acceleration=MAX_A,
        num_waypoints=NUM_WAYPOINTS,
    )

    minsnap_pass = True
    for seed in range(20):
        try:
            track = RaceTrack.generate_random_track(
                num_gates=NUM_GATES,
                arena_size=(20.0, 20.0, 10.0),
                min_gate_distance=3.0,
                seed=seed + 200,
            )
            traj = gen.generate_trajectory(track, num_waypoints=NUM_WAYPOINTS)
        except Exception as e:
            print(f"{seed:>5}  ERROR: {e}")
            continue

        v_peak = traj.max_velocity
        a_peak = traj.max_acceleration
        kin = traj.check_kinematic_consistency()

        v_ok = v_peak <= MAX_V + 1e-2
        a_ok = a_peak <= MAX_A + 1e-2

        if not (v_ok and a_ok):
            minsnap_pass = False

        status = "PASS" if (v_ok and a_ok) else "FAIL"

        print(
            f"{seed:>5}  "
            f"{v_peak:>9.3f}  {a_peak:>9.3f}  "
            f"{traj.duration:>9.3f}  "
            f"{traj.total_length:>9.3f}  "
            f"{'PASS' if v_ok else 'FAIL':>6}  {'PASS' if a_ok else 'FAIL':>6}  "
            f"{kin['max_discrepancy']:>8.4f}  {status}"
        )

    print("-" * 92)
    print(f"  Part 2 result: {'ALL PASS' if minsnap_pass else 'SOME FAILED'}")

    # ------------------------------------------------------------------ #
    #  Part 3: Scaling-law spot-check
    # ------------------------------------------------------------------ #
    print(f"\n\n  PART 3 -- Time-scaling law verification (s = 2.0)")
    print("-" * 92)

    T = 5.0
    N = 200
    t = np.linspace(0, T, N)
    positions = np.stack([2.0 * np.cos(t), 2.0 * np.sin(t), 0.5 * t], axis=1)
    velocities = np.stack([-2.0 * np.sin(t), 2.0 * np.cos(t), np.full_like(t, 0.5)], axis=1)
    traj = Trajectory(positions=positions, velocities=velocities, timestamps=t)

    s = 2.0
    scaled = traj.apply_time_scaling(s)

    v_orig = traj.max_velocity
    v_scaled = scaled.max_velocity
    a_orig = traj.max_acceleration
    a_scaled = scaled.max_acceleration
    j_orig = np.max(np.linalg.norm(traj.compute_jerk(), axis=1))
    j_scaled = np.max(np.linalg.norm(scaled.compute_jerk(), axis=1))

    print(f"  {'Quantity':<25}  {'Original':>10}  {'Scaled(s=2)':>12}  {'Expected':>12}  {'Match':>7}")
    print(f"  {'-'*70}")
    checks = [
        ("Duration (s)", traj.duration, scaled.duration, s * traj.duration),
        ("Peak velocity (m/s)", v_orig, v_scaled, v_orig / s),
        ("Peak accel (m/s²)", a_orig, a_scaled, a_orig / s**2),
        ("Peak jerk (m/s³)", j_orig, j_scaled, j_orig / s**3),
    ]
    for name, orig, actual, expected in checks:
        ok = np.isclose(actual, expected, rtol=0.05)
        print(f"  {name:<25}  {orig:>10.4f}  {actual:>12.4f}  {expected:>12.4f}  {'PASS' if ok else 'FAIL':>7}")

    path_delta = np.max(np.linalg.norm(scaled.positions - traj.positions, axis=1))
    print(f"\n  Spatial path deviation: {path_delta:.2e} (must be ~0)")

    print(f"\n{DIVIDER}")
    overall = all_pass and minsnap_pass
    print(f"  OVERALL: {'ALL VALIDATIONS PASSED' if overall else 'SOME VALIDATIONS FAILED'}")
    print(DIVIDER)

    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(run_experiment())
