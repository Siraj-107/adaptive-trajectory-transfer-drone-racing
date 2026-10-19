"""
Unit tests for PinholeGateRenderer.

Validates:
- Image dimensions (128x128)
- 3-channel RGB uint8 format
- Projection bounds (no NaN, no Inf)
- Coordinate convention (camera frame X right, Y up, Z forward)
- Deterministic rendering (identical seed -> identical pixels)
- Gate visibility (gate pixels rendered within frame bounds)
"""

import numpy as np
import pytest
from environment.gate import Gate
from environment.visual_renderer import PinholeGateRenderer


class TestPinholeGateRenderer:

    @pytest.fixture
    def renderer(self):
        return PinholeGateRenderer(image_size=128, fov_deg=90.0)

    @pytest.fixture
    def sample_gate(self):
        return Gate.from_euler(
            position=np.array([5.0, 5.0, 2.0]),
            euler_rpy=np.array([0.0, 0.0, np.radians(30.0)]),
            width=1.5,
            height=1.5,
            thickness=0.1,
            gate_id=1,
        )

    def test_image_dimensions_and_format(self, renderer, sample_gate):
        """Image dimensions must be 128x128x3 uint8 with values in [0, 255]."""
        cam_pos = np.array([2.0, 2.0, 2.0])
        img, pose = renderer.render_view(sample_gate, cam_pos)

        assert img.shape == (128, 128, 3)
        assert img.dtype == np.uint8
        assert pose.shape == (6,)
        assert np.isfinite(pose).all()

    def test_deterministic_rendering(self, renderer, sample_gate):
        """Identical camera and gate inputs must yield bit-for-bit identical images."""
        cam_pos = np.array([3.0, 4.0, 2.5])
        img1, pose1 = renderer.render_view(sample_gate, cam_pos)
        img2, pose2 = renderer.render_view(sample_gate, cam_pos)

        np.testing.assert_array_equal(img1, img2)
        np.testing.assert_array_almost_equal(pose1, pose2)

    def test_coordinate_conventions(self, renderer, sample_gate):
        """Camera forward along line of sight means relative Z in camera frame must be positive."""
        cam_pos = sample_gate.position - np.array([0.0, 3.0, 0.0])  # 3m away
        img, pose = renderer.render_view(sample_gate, cam_pos)

        # In camera frame, target is along +Z axis
        rel_pos_cam = pose[:3]
        assert rel_pos_cam[2] > 2.5, f"Camera forward depth should be ~3.0m, got {rel_pos_cam[2]}"

    def test_gate_visibility(self, renderer, sample_gate):
        """Rendered view looking directly at gate must contain orange gate pixels."""
        # Place camera directly in front of gate
        normal = sample_gate.normal
        cam_pos = sample_gate.position + normal * 3.0
        img, pose = renderer.render_view(sample_gate, cam_pos)

        # Gate color is orange (RGB [255, 76, 25]), higher red than blue
        gate_pixels = (img[:, :, 0] > 150) & (img[:, :, 2] < 100)
        assert np.sum(gate_pixels) > 50, "Gate frame should be visibly rasterized in image"

    def test_render_gate_views_deterministic_with_rng(self, renderer, sample_gate):
        """render_gate_views with same RNG produces identical viewpoints."""
        rng1 = np.random.default_rng(12345)
        views1 = renderer.render_gate_views(sample_gate, num_views=5, rng=rng1)

        rng2 = np.random.default_rng(12345)
        views2 = renderer.render_gate_views(sample_gate, num_views=5, rng=rng2)

        assert len(views1) == 5
        for (img1, pose1), (img2, pose2) in zip(views1, views2):
            np.testing.assert_array_equal(img1, img2)
            np.testing.assert_array_almost_equal(pose1, pose2)
