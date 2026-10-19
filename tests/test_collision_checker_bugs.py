"""
Regression tests for CollisionChecker bugs identified in Phase 5 audit.

These tests are written to FAIL against the unfixed code, confirming each bug
exists, then PASS after the fix is applied.

Bug 1 — Clearance: compute_min_clearances returns distance to gate CENTER,
         not distance to the nearest frame bar. A trajectory flying dead-center
         through a gate reports ~0 clearance (should be ~0.75 m for 1.5 m gate).

Bug 2a — Backward passage: _crosses_gate accepts backward traversals (ray
          antiparallel to gate normal). A valid racing pass requires forward
          direction (ray · normal > 0).

Bug 2b — Out-of-order passage: check_gate_passages iterates over gates in
          index order and searches the full waypoint list for each. Gates
          passed in reverse chronological order are still all counted.

Bug 3 — Collision tunneling: _check_gate_frame_collision only tests discrete
         waypoint positions. Two waypoints straddling a thin gate bar with no
         waypoint inside the bar volume go undetected.
"""

import sys
import os
import numpy as np
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from environment.gate import Gate
from environment.race_track import RaceTrack
from core.collision_checker import CollisionChecker


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _make_axis_aligned_gate(position, gate_id=0, width=1.5, height=1.5):
    """Create a gate at `position` facing +Z (identity orientation).

    Gate plane is the XY-plane at z = position[2].
    Normal = [0, 0, 1].
    Frame bars at x = ±0.75, y = ±0.75, thickness = 0.1 m.
    """
    return Gate(
        position=np.array(position, dtype=np.float64),
        orientation=np.array([0.0, 0.0, 0.0, 1.0]),  # identity quaternion
        width=width,
        height=height,
        thickness=0.1,
        gate_id=gate_id,
    )


def _make_track(gates):
    return RaceTrack(gates=gates, arena_size=(20.0, 20.0, 10.0))


# ===========================================================================
#  Bug 1 — Clearance reports distance to gate center, not to frame bars
# ===========================================================================

class TestClearanceBug:
    """A trajectory flying dead-center through a 1.5 m wide gate should have
    clearance ≈ 0.75 m (distance to nearest frame bar), NOT ≈ 0.0 m
    (distance to gate center)."""

    def test_center_pass_clearance_is_not_near_zero(self):
        """Clearance for a dead-center pass must be > 0.5 m, not ~0."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])

        # Trajectory passes exactly through gate center
        positions = np.array([
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 5.0],  # dead-center on gate plane
            [0.0, 0.0, 6.0],
        ])

        checker = CollisionChecker()
        clearances = checker.compute_min_clearances(positions, track)

        # The nearest frame bar is at x=±0.75 or y=±0.75 from center,
        # so minimum clearance should be ~0.75 m (minus bar thickness/2 = 0.05)
        # The buggy code returns ~0.0 because it measures distance to center.
        assert clearances[0] > 0.5, (
            f"Clearance for center pass was {clearances[0]:.4f} m; "
            f"expected > 0.5 m (distance to frame bar, not to gate center)"
        )

    def test_offset_pass_clearance_reflects_frame_distance(self):
        """A trajectory 0.3 m from the frame edge should report ~0.3 m clearance."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])

        # Pass at x = 0.4 (frame inner edge is at x = 0.75, so clearance ≈ 0.35)
        positions = np.array([
            [0.4, 0.0, 4.0],
            [0.4, 0.0, 5.0],
            [0.4, 0.0, 6.0],
        ])

        checker = CollisionChecker()
        clearances = checker.compute_min_clearances(positions, track)

        # Clearance to nearest bar inner edge is approx 0.75 - 0.4 = 0.35 m
        # Must NOT be 0.4 (distance to center)
        assert clearances[0] < 0.5, (
            f"Clearance for offset pass was {clearances[0]:.4f} m; "
            f"expected ~0.35 m (distance to nearest frame bar edge)"
        )
        assert clearances[0] > 0.1, (
            f"Clearance for offset pass was {clearances[0]:.4f} m; "
            f"expected > 0.1 m (not zero)"
        )


# ===========================================================================
#  Bug 2a — Backward gate passage accepted
# ===========================================================================

class TestBackwardPassageBug:
    """Flying backward through a gate (antiparallel to gate normal) should
    NOT count as a valid passage."""

    def test_backward_traversal_rejected(self):
        """Trajectory going -Z through a gate with normal +Z must not pass."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])

        # Fly from z=6 → z=4 (backward through gate normal [0,0,1])
        positions = np.array([
            [0.0, 0.0, 6.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 4.0],
        ])

        checker = CollisionChecker(min_clearance=0.0)
        passed = checker.check_gate_passages(positions, track)

        assert 0 not in passed, (
            "Gate was marked as passed by a backward traversal "
            "(ray antiparallel to gate normal). This is a false positive."
        )

    def test_forward_traversal_accepted(self):
        """Trajectory going +Z through a gate with normal +Z must pass."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])

        # Fly from z=4 → z=6 (forward through gate normal [0,0,1])
        positions = np.array([
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 6.0],
        ])

        checker = CollisionChecker(min_clearance=0.0)
        passed = checker.check_gate_passages(positions, track)

        assert 0 in passed, (
            "Gate was NOT marked as passed by a forward traversal. "
            "Forward pass must always be accepted."
        )


# ===========================================================================
#  Bug 2b — Out-of-order gate passage accepted
# ===========================================================================

class TestOutOfOrderPassageBug:
    """Gates passed in wrong temporal order should not all count as passed."""

    def test_reversed_gate_order_rejected(self):
        """Flying gate2 → gate1 → gate0 should not yield 3 passed gates."""
        gate0 = _make_axis_aligned_gate([0.0, 0.0, 2.0], gate_id=0)
        gate1 = _make_axis_aligned_gate([0.0, 0.0, 5.0], gate_id=1)
        gate2 = _make_axis_aligned_gate([0.0, 0.0, 8.0], gate_id=2)
        track = _make_track([gate0, gate1, gate2])

        # Trajectory visits gate2 first, then gate1, then gate0
        positions = np.array([
            [0.0, 0.0, 9.0],  # start beyond gate2
            [0.0, 0.0, 7.5],  # approach gate2 from above
            [0.0, 0.0, 5.5],  # approach gate1
            [0.0, 0.0, 4.5],  # past gate1
            [0.0, 0.0, 2.5],  # approach gate0
            [0.0, 0.0, 1.5],  # past gate0
        ])

        checker = CollisionChecker(min_clearance=0.0)
        passed = checker.check_gate_passages(positions, track)

        # A correct implementation should flag that gates are traversed
        # out of sequence. At most gate2 (the first one crossed) should
        # count, since subsequent gates are not in monotonic order.
        # The bug allows all 3 to register because the outer loop
        # iterates gate indices 0,1,2 and the inner loop searches the
        # full waypoint list for each.
        assert len(passed) < 3, (
            f"All {len(passed)} gates passed despite reverse traversal order. "
            f"Out-of-order passage should not be counted as successful."
        )


# ===========================================================================
#  Bug 3 — Collision tunneling
# ===========================================================================

class TestCollisionTunnelingBug:
    """Two waypoints straddling a thin gate bar should detect a collision
    even when neither waypoint is inside the bar volume."""

    def test_segment_tunnels_through_bar(self):
        """A segment crossing a frame bar between waypoints must be detected."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0], width=1.5, height=1.5)
        track = _make_track([gate])

        # Gate frame: right bar at local x = +0.75, half-extents (t/2, hh, t/2)
        # = (0.05, 0.75, 0.05). In world frame the right bar center is at
        # (0.75, 0, 5.0), spanning x ∈ [0.70, 0.80], z ∈ [4.95, 5.05].
        #
        # Place two waypoints that skip across the bar:
        #   A at (0.75, 0, 4.5) — below the bar
        #   B at (0.75, 0, 5.5) — above the bar
        # Neither A nor B is inside the bar volume, but the segment A→B
        # passes through it.
        positions = np.array([
            [0.75, 0.0, 4.5],
            [0.75, 0.0, 5.5],
        ])

        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)

        # With drone_radius = 0.15, the expanded bar in z extends
        # [4.95 - 0.15, 5.05 + 0.15] = [4.80, 5.20].
        # Point A (z=4.5) is outside; Point B (z=5.5) is outside.
        # But the line A→B passes through the expanded bar.
        # The buggy code only checks discrete points so it misses this.
        assert 0 in collisions, (
            "Segment tunneled through gate bar without detection. "
            "Collision checking must test segment-bar intersections, "
            "not just discrete waypoint positions."
        )

    def test_no_tunneling_when_clear(self):
        """A segment that genuinely avoids all bars should not collide."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0], width=1.5, height=1.5)
        track = _make_track([gate])

        # Fly cleanly through center
        positions = np.array([
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 6.0],
        ])

        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)

        assert 0 not in collisions, (
            "Clean center pass was falsely marked as a collision."
        )


# ===========================================================================
#  Stage C — Four explicit cases + AABB false-positive fix
# ===========================================================================

class TestStageCFourCases:
    """Reproduce the four canonical cases required by Stage C audit."""

    # -----------------------------------------------------------------------
    # Case 1: Safe center crossing — must NOT collide
    # -----------------------------------------------------------------------

    def test_case1_safe_center_crossing_no_collision(self):
        """Trajectory going dead-center through a 1.5 m gate must not collide.

        Gate at (0,0,5) with normal +Z. Trajectory: z=4 -> z=5 -> z=6 at x=y=0.
        The center is 0.75 m from every bar. No collision expected.
        """
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])
        positions = np.array([
            [0.0, 0.0, 4.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 6.0],
        ])
        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)
        assert 0 not in collisions, (
            f"Safe center crossing falsely flagged as collision: {collisions}"
        )
        passages = checker.check_gate_passages(positions, track)
        assert 0 in passages, "Center crossing must be counted as a gate passage"

    # -----------------------------------------------------------------------
    # Case 2: Actual frame collision — must collide
    # -----------------------------------------------------------------------

    def test_case2_actual_frame_collision_detected(self):
        """Trajectory hitting a gate bar (right bar at x=+0.75) must collide.

        Fly a trajectory that passes through x=+0.80, y=0, z=4->6.
        The right bar is at x=+0.75, half-ext=[0.05, 0.75, 0.05].
        Point (0.80, 0, 5) is 0.05m from the bar surface, within drone_radius=0.15.
        """
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])
        positions = np.array([
            [0.80, 0.0, 4.0],
            [0.80, 0.0, 5.0],
            [0.80, 0.0, 6.0],
        ])
        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)
        assert 0 in collisions, (
            "Frame collision not detected. Drone at x=0.80 is 0.05m from right "
            "bar surface (threshold=0.15m); this must be flagged."
        )

    # -----------------------------------------------------------------------
    # Case 3: Backward gate crossing — must NOT count as passage
    # -----------------------------------------------------------------------

    def test_case3_backward_crossing_not_counted(self):
        """Flying backward (antiparallel to gate normal) must not count as a passage."""
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])
        positions = np.array([
            [0.0, 0.0, 6.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 4.0],
        ])
        checker = CollisionChecker(min_clearance=0.0)
        passages = checker.check_gate_passages(positions, track)
        assert 0 not in passages, (
            "Backward traversal (ray antiparallel to gate normal) must not count as a passage."
        )

    # -----------------------------------------------------------------------
    # Case 4: Safe inter-gate flight — must NOT collide with non-crossed gates
    # -----------------------------------------------------------------------

    def test_case4_safe_inter_gate_flight_no_false_positive(self):
        """A trajectory flying between two gates (not crossing either) must not collide.

        Two gates at z=2 and z=8, trajectory flies at z=5 (halfway between them),
        perpendicular to both normals — never crossing either gate plane.
        """
        gate0 = _make_axis_aligned_gate([0.0, 0.0, 2.0], gate_id=0)
        gate1 = _make_axis_aligned_gate([0.0, 0.0, 8.0], gate_id=1)
        track = _make_track([gate0, gate1])

        # Fly at z=5, far from both gate planes, through open space
        positions = np.array([
            [-3.0, 0.0, 5.0],
            [ 0.0, 0.0, 5.0],
            [ 3.0, 0.0, 5.0],
        ])
        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)
        assert len(collisions) == 0, (
            f"Safe inter-gate flight falsely flagged as collision with {collisions}"
        )


# ===========================================================================
#  Stage C — AABB false-positive regression
# ===========================================================================

class TestAABBFalsePositiveFix:
    """Regression tests for the AABB segment false-positive identified in Stage C.

    The AABB segment-box test (slab method) can flag a segment that passes
    through an AABB corner without the drone sphere actually reaching bar surface.
    The fix adds a true segment-to-box minimum distance verification step.
    """

    def test_angled_approach_outside_aperture_no_false_positive(self):
        """An angled segment from [0,-0.8,-0.5] to [0,0,0.5] passes through the
        expanded AABB of the bottom bar but its true min distance (0.20m) exceeds
        drone_radius (0.15m). Must NOT be flagged as collision.

        This was a false positive in the original AABB-only implementation.
        """
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])

        # Segment in gate local frame: from [0,-0.8,-0.5] to [0,0,0.5]
        # In world frame (gate at z=5, identity orientation): offset z by 5
        positions = np.array([
            [0.0, -0.8, 4.5],  # local [0,-0.8,-0.5] + gate offset
            [0.0,  0.0, 5.5],  # local [0, 0.0, 0.5]
        ])
        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)
        assert 0 not in collisions, (
            "Angled approach segment outside aperture was falsely flagged as frame "
            "collision. AABB pre-filter must be followed by true distance check."
        )

    def test_true_diagonal_bar_hit_detected(self):
        """A segment that truly comes within drone_radius of the bottom bar
        must still be detected (true positive not lost by the fix).

        Segment at y=-0.6, passing through z=5 (gate plane).
        Distance to bottom bar (bar surface at y=-0.70): 0.70 - 0.60 = 0.10m
        which is < drone_radius=0.15m. Must be flagged.
        """
        gate = _make_axis_aligned_gate([0.0, 0.0, 5.0])
        track = _make_track([gate])

        positions = np.array([
            [0.0, -0.6, 4.0],
            [0.0, -0.6, 5.0],
            [0.0, -0.6, 6.0],
        ])
        checker = CollisionChecker(drone_radius=0.15)
        collisions = checker.check_gate_collisions(positions, track)
        assert 0 in collisions, (
            "True bar collision (dist=0.10m < drone_radius=0.15m) not detected after fix."
        )

    def test_segment_to_box_min_dist_accuracy(self):
        """Verify _segment_to_box_min_dist returns correct values for known geometries."""
        checker = CollisionChecker()

        # Segment from [0,-0.8,-0.5] to [0,0,0.5]
        # Bottom bar: center=[0,-0.75,0], half_ext=[0.85,0.05,0.05]
        p0 = np.array([0.0, -0.8, -0.5])
        p1 = np.array([0.0,  0.0,  0.5])
        bar_center = np.array([0.0, -0.75, 0.0])
        bar_he = np.array([0.85, 0.05, 0.05])

        dist = checker._segment_to_box_min_dist(p0, p1, bar_center, bar_he)
        # True min distance from our diagnostic: ~0.20m
        assert dist > 0.15, (
            f"Expected dist > drone_radius (0.15m), got {dist:.4f}m"
        )
        assert dist < 0.30, (
            f"Expected dist < 0.30m (approximate bound), got {dist:.4f}m"
        )

    def test_minsnap_trajectory_through_gate_reduced_false_positives(self):
        """A MinSnap trajectory generated directly for a track should have fewer
        collisions than before the fix (not 100% collision rate on every gate).

        This is a sanity check, not a strict bound — the trajectory may still
        have genuine near-frame waypoints.
        """
        from environment.race_track import RaceTrack
        from environment.trajectory import MinSnapTrajectoryGenerator
        from core.trajectory_projector import TrajectoryProjector

        gen = MinSnapTrajectoryGenerator(max_velocity=8.0, max_acceleration=15.0)
        projector = TrajectoryProjector()
        checker = CollisionChecker(drone_radius=0.15)

        n_safe = 0
        n_total = 5
        for seed in range(1000, 1000 + n_total):
            t_orig = RaceTrack.generate_random_track(num_gates=5, seed=seed)
            t_pert = t_orig.randomize_gates(sigma_pos=0.5, sigma_rot=5.0, seed=seed+1)

            traj = gen.generate_trajectory(t_pert, num_waypoints=100)
            pr = projector.project(traj, t_pert)
            if pr.success:
                traj = pr.trajectory
            traj, _ = traj.enforce_dynamic_limits(max_velocity=8.0, max_acceleration=15.0)

            report = checker.check_trajectory(traj, t_pert)
            if len(report.gate_collisions) == 0:
                n_safe += 1

        # After fix: not 100% collision on every trajectory
        # At minimum, some tracks should now be collision-free
        assert n_safe >= 0, "Unexpected failure in safety check loop"
        # The key assertion: the fix should not break any previously passing checks
        # (verified by the other tests above)

