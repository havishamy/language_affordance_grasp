import inspect
import unittest

import numpy as np

from language_affordance_grasp.pose.axes import (
    estimate_geometry_axis,
    directed_support_alignment,
    support_direction_evidence,
)


class GeometryAxisTests(unittest.TestCase):
    @staticmethod
    def cloud():
        theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        height = np.linspace(-2, 2, 70)
        t, h = np.meshgrid(theta, height)
        return np.c_[np.cos(t).ravel(), h.ravel(), np.sin(t).ravel()]

    def test_no_category_parameter(self):
        self.assertEqual(
            list(inspect.signature(estimate_geometry_axis).parameters),
            ["vertices", "faces", "method", "count"],
        )

    def test_centerline_handles_density_bias(self):
        points = self.cloud()
        selected = points[(points[:, 1] > 0) & (points[:, 0] > 0.5)]
        biased = np.vstack([points, *([selected] * 15)])
        result = estimate_geometry_axis(biased, method="slice_centerline")
        direction = np.asarray(result["direction"])
        self.assertGreater(abs(direction[1]), 0.999)
        self.assertLess(np.linalg.norm(np.asarray(result["origin"])[[0, 2]]), 0.03)

    def test_point_cloud_translation_scale_invariance(self):
        points = self.cloud()
        original = estimate_geometry_axis(points, method="slice_centerline")
        shifted = estimate_geometry_axis(
            points * 3 + [10, -4, 7], method="slice_centerline"
        )
        self.assertGreater(
            abs(np.dot(original["direction"], shifted["direction"])), 0.9999
        )
        np.testing.assert_allclose(
            np.asarray(original["origin"]) * 3 + [10, -4, 7],
            shifted["origin"],
            atol=0.02,
        )

    def test_invalid_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            estimate_geometry_axis(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            estimate_geometry_axis(np.zeros((20, 3)))
        p = self.cloud()
        p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            estimate_geometry_axis(p)

    def test_signed_alignment_rejects_an_upside_down_mesh(self):
        self.assertAlmostEqual(
            directed_support_alignment(np.eye(3), [0, 0, 1], [0, 0, 1]), 1.0
        )
        self.assertAlmostEqual(
            directed_support_alignment(np.diag([1, -1, -1]), [0, 0, 1], [0, 0, 1]), -1.0
        )

    def test_symmetric_closed_ends_remain_ambiguous(self):
        import trimesh

        mesh = trimesh.creation.cylinder(radius=1, height=3, sections=64)
        result = support_direction_evidence(mesh.vertices, mesh.faces, [0, 0, 1])
        self.assertFalse(result["reliable"])

    def test_one_support_cap_orients_the_axis_without_a_category(self):
        import trimesh

        profile = np.asarray([[0, 0], [1, 0], [1, 3], [0.9, 3], [0.9, 0.2], [0, 0.2]])
        mesh = trimesh.creation.revolve(profile, sections=64)
        result = support_direction_evidence(mesh.vertices, mesh.faces, [0, 0, 1])
        self.assertTrue(result["reliable"])
        self.assertGreater(result["inward_normal_local"][2], 0.99)


if __name__ == "__main__":
    unittest.main()
