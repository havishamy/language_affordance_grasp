import inspect
import unittest
from unittest.mock import patch

import numpy as np

from language_affordance_grasp.pose.axes import (
    estimate_geometry_axis,
    directed_support_alignment,
    support_direction_evidence,
    choose_direction_index,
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

    @staticmethod
    def cup(height=1.2):
        import trimesh

        profile = np.array(
            [[0, 0], [1, 0], [1, height], [0.9, height], [0.9, 0.12], [0, 0.12]]
        )
        return trimesh.creation.revolve(profile, sections=64)

    def test_support_cap_corrects_lateral_axis_of_a_short_open_mesh(self):
        mesh = self.cup()
        old = estimate_geometry_axis(mesh.vertices, mesh.faces, "slice_centerline")
        new = estimate_geometry_axis(mesh.vertices, mesh.faces, "support_centerline")
        self.assertLess(abs(old["direction"][2]), 0.2)
        self.assertGreater(abs(new["direction"][2]), 0.99)
        self.assertIn(
            new["effective_method"], ("support_seeded_centerline", "support_plane")
        )

    def test_support_correction_handles_noise_rotation_and_scale(self):
        import trimesh

        mesh = self.cup()
        rng = np.random.default_rng(21)
        mesh.vertices += rng.normal(0, 0.001, mesh.vertices.shape)
        rotation = trimesh.transformations.euler_matrix(0.4, 0.8, -0.6)[:3, :3]
        vertices = mesh.vertices @ rotation.T * 0.08 + [1, -2, 0.3]
        result = estimate_geometry_axis(vertices, mesh.faces, "support_centerline")
        self.assertGreater(abs(np.array(result["direction"]) @ rotation[:, 2]), 0.99)

    def test_already_aligned_centerline_is_preserved_exactly(self):
        mesh = self.cup(height=4)
        old = estimate_geometry_axis(mesh.vertices, mesh.faces, "slice_centerline")
        new = estimate_geometry_axis(mesh.vertices, mesh.faces, "support_centerline")
        np.testing.assert_array_equal(new["direction"], old["direction"])
        np.testing.assert_array_equal(new["origin"], old["origin"])
        self.assertEqual(
            new["diagnostics"]["selection_reason"], "centerline agrees with support cap"
        )

    def test_missing_support_evidence_keeps_solving_with_original_line(self):
        points = self.cloud()
        old = estimate_geometry_axis(points, method="slice_centerline")
        with patch(
            "language_affordance_grasp.pose.axes.support_axis",
            return_value=(
                np.array(old["direction"]),
                np.array(old["origin"]),
                {"fallback": "no cap"},
            ),
        ):
            new = estimate_geometry_axis(points, method="support_centerline")
        np.testing.assert_array_equal(new["direction"], old["direction"])
        self.assertEqual(new["effective_method"], "slice_centerline")

    def test_competing_support_axes_and_fit_errors_are_soft_fallbacks(self):
        points = self.cloud()
        old = estimate_geometry_axis(points, method="slice_centerline")
        first = dict(axis=[0, 0, 1], score=0.1)
        second = dict(axis=[1, 0, 0], score=0.09)
        data = (
            np.array(first["axis"]),
            np.zeros(3),
            dict(planar_candidates=[first, second], selected_plane=first),
        )
        for options in (
            {"return_value": data},
            {"side_effect": RuntimeError("noisy plane fit")},
        ):
            with (
                self.subTest(options=options),
                patch("language_affordance_grasp.pose.axes.support_axis", **options),
            ):
                new = estimate_geometry_axis(points, method="support_centerline")
            np.testing.assert_array_equal(new["direction"], old["direction"])

    def test_near_equal_directions_prefer_supported_upright_pose(self):
        candidates = [
            dict(final_fullres_iou=0.7815, orientation_validation={"valid": True}),
            dict(final_fullres_iou=0.7885, orientation_validation={"valid": False}),
        ]
        self.assertEqual(choose_direction_index(candidates, "support_tiebreak"), 0)
        self.assertEqual(choose_direction_index(candidates, "final_iou"), 1)

    def test_support_tiebreak_does_not_reject_missing_or_conflicting_evidence(self):
        cases = [
            (
                [
                    dict(final_fullres_iou=0.7, orientation_validation=None),
                    dict(final_fullres_iou=0.8, orientation_validation=None),
                ],
                1,
            ),
            (
                [
                    dict(final_fullres_iou=0.7, orientation_validation={"valid": True}),
                    dict(
                        final_fullres_iou=0.9, orientation_validation={"valid": False}
                    ),
                ],
                1,
            ),
            ([dict(final_fullres_iou=0.6, orientation_validation=None)], 0),
        ]
        for candidates, expected in cases:
            with self.subTest(candidates=candidates):
                self.assertEqual(
                    choose_direction_index(candidates, "support_tiebreak"), expected
                )


if __name__ == "__main__":
    unittest.main()
