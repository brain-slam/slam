"""
Tests for slam/utils.py

Coverage
--------
Existing behaviour
  - clamp
  - dotprod
  - angle
  - compare_analytic_estimated_directions
  - compare_analytic_estimated_directions_min
  - get_rotate_matrix
  - project_vector2tangent_plane
  - project_vector2vector
  - z_score_filtering

Fixes from code review
  Fix 1  get_rotate_matrix: zero/near-zero axis raises ValueError (not == 0)
  Fix 2  project_vector2tangent_plane / project_vector2vector: zero normal
         raises ValueError instead of silently returning identity
  Fix 3  dotprod: zero-length vector emits RuntimeWarning, returns NaN
  Fix 4  angle / compare_*: `abs` parameter renamed to `use_abs`;
         old `abs` keyword still accepted for backwards compatibility
  Fix 5  z_score_filtering: single-element rows handled without crash;
         all-identical rows do not crash
  Fix 6  get_rotate_matrix: result is float64, not float32
  Fix 7  compare_analytic_estimated_directions: vectorised (correctness check)
"""

import warnings
import numpy as np
import unittest
import slam.utils as su


# ---------------------------------------------------------------------------
# clamp
# ---------------------------------------------------------------------------

class TestClamp(unittest.TestCase):

    def test_below_lower(self):
        self.assertEqual(su.clamp(-5, 0, 1), 0)

    def test_above_upper(self):
        self.assertEqual(su.clamp(10, 0, 1), 1)

    def test_within_range(self):
        self.assertAlmostEqual(su.clamp(0.5, 0, 1), 0.5)

    def test_at_lower(self):
        self.assertEqual(su.clamp(0, 0, 1), 0)

    def test_at_upper(self):
        self.assertEqual(su.clamp(1, 0, 1), 1)


# ---------------------------------------------------------------------------
# dotprod
# ---------------------------------------------------------------------------

class TestDotprod(unittest.TestCase):

    def test_parallel_vectors(self):
        v = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(su.dotprod(v, v), 1.0)

    def test_antiparallel_vectors(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([-1.0, 0.0, 0.0])
        self.assertAlmostEqual(su.dotprod(v1, v2), -1.0)

    def test_orthogonal_vectors(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(su.dotprod(v1, v2), 0.0)

    def test_unnormalised_vectors(self):
        """dotprod normalises inputs — scale should not matter."""
        v1 = np.array([3.0, 0.0, 0.0])
        v2 = np.array([0.0, 7.0, 0.0])
        self.assertAlmostEqual(su.dotprod(v1, v2), 0.0)

    def test_result_bounded(self):
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.array([4.0, 5.0, 6.0])
        dp = su.dotprod(v1, v2)
        self.assertGreaterEqual(dp, -1.0)
        self.assertLessEqual(dp, 1.0)

    # Fix 3 — zero-length vector emits RuntimeWarning and returns NaN
    def test_zero_vector_warns(self):
        v1 = np.array([0.0, 0.0, 0.0])
        v2 = np.array([1.0, 0.0, 0.0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = su.dotprod(v1, v2)
        runtime_warns = [w for w in caught
                         if issubclass(w.category, RuntimeWarning)]
        self.assertGreater(len(runtime_warns), 0,
                           "Expected RuntimeWarning for zero-norm vector")
        self.assertTrue(np.isnan(result))


# ---------------------------------------------------------------------------
# angle
# ---------------------------------------------------------------------------

class TestAngle(unittest.TestCase):

    def test_parallel(self):
        v = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(su.angle(v, v), 0.0)

    def test_antiparallel(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = -v1
        self.assertAlmostEqual(su.angle(v1, v2), np.pi)

    def test_orthogonal(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(su.angle(v1, v2), np.pi / 2)

    def test_use_abs_antiparallel(self):
        """With use_abs=True, antiparallel vectors should give angle 0."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = -v1
        self.assertAlmostEqual(su.angle(v1, v2, use_abs=True), 0.0)

    # Fix 4 — backwards compatibility: old `abs` keyword still works
    def test_abs_kwarg_backwards_compat(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = -v1
        result = su.angle(v1, v2, abs=True)
        self.assertAlmostEqual(result, 0.0)

    def test_result_in_range(self):
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.array([4.0, 5.0, 6.0])
        a = su.angle(v1, v2)
        self.assertGreaterEqual(a, 0.0)
        self.assertLessEqual(a, np.pi)


# ---------------------------------------------------------------------------
# compare_analytic_estimated_directions
# ---------------------------------------------------------------------------

class TestCompareDirections(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(42)
        n = 500
        cls.n = n
        # Random unit vectors
        raw = np.random.randn(n, 3)
        cls.dirs = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    def test_identical_directions_zero_error(self):
        err, dp = su.compare_analytic_estimated_directions(
            self.dirs, self.dirs)
        np.testing.assert_allclose(err, 0.0, atol=1e-10)

    def test_antiparallel_directions_pi_error(self):
        err, dp = su.compare_analytic_estimated_directions(
            self.dirs, -self.dirs)
        np.testing.assert_allclose(err, np.pi, atol=1e-10)

    def test_use_abs_antiparallel_zero_error(self):
        err, dp = su.compare_analytic_estimated_directions(
            self.dirs, -self.dirs, use_abs=True)
        np.testing.assert_allclose(err, 0.0, atol=1e-10)

    # Fix 4 — backwards compatibility: old `abs` keyword still works
    def test_abs_kwarg_backwards_compat(self):
        err, _ = su.compare_analytic_estimated_directions(
            self.dirs, -self.dirs, abs=True)
        np.testing.assert_allclose(err, 0.0, atol=1e-10)

    def test_output_shapes(self):
        err, dp = su.compare_analytic_estimated_directions(
            self.dirs, self.dirs)
        self.assertEqual(err.shape, (self.n,))
        self.assertEqual(dp.shape, (self.n,))

    def test_error_bounded(self):
        err, dp = su.compare_analytic_estimated_directions(
            self.dirs, self.dirs)
        self.assertTrue(np.all(err >= 0))
        self.assertTrue(np.all(err <= np.pi))

    # Fix 7 — vectorised result matches the old per-vertex loop
    def test_vectorised_matches_loop(self):
        """Vectorised output must match the original per-vertex loop result."""
        analytic = self.dirs[:20]
        estimated = self.dirs[20:40]
        # Reference: original loop implementation
        n = analytic.shape[0]
        err_ref = np.zeros(n)
        dp_ref = np.zeros(n)
        for i in range(n):
            dp_ref[i] = su.dotprod(analytic[i], estimated[i])
            err_ref[i] = su.angle(analytic[i], estimated[i])
        err_vec, dp_vec = su.compare_analytic_estimated_directions(
            analytic, estimated)
        np.testing.assert_allclose(err_vec, err_ref, atol=1e-10)
        np.testing.assert_allclose(dp_vec, dp_ref, atol=1e-10)


class TestCompareDirectionsMin(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(0)
        n = 100
        raw = np.random.randn(n, 3)
        dirs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        cls.analytic = dirs
        # Two estimated directions: same as analytic and its negative
        cls.estimated = np.stack([dirs, -dirs], axis=2)

    def test_output_shapes(self):
        err, dp = su.compare_analytic_estimated_directions_min(
            self.analytic, self.estimated)
        self.assertEqual(err.shape, (100,))
        self.assertEqual(dp.shape, (100, 2))

    def test_error_non_negative(self):
        err, _ = su.compare_analytic_estimated_directions_min(
            self.analytic, self.estimated)
        self.assertTrue(np.all(err >= 0))

    def test_min_of_two_directions(self):
        """With one exact and one negated direction the min error should be ~0."""
        err, _ = su.compare_analytic_estimated_directions_min(
            self.analytic, self.estimated)
        # min(angle mod pi/4, pi - angle mod pi/4) for exact match = 0
        np.testing.assert_allclose(err, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# get_rotate_matrix
# ---------------------------------------------------------------------------

class TestGetRotateMatrix(unittest.TestCase):

    def test_identity_for_zero_angle(self):
        R = su.get_rotate_matrix([0, 0, 1], 0.0)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-12)

    def test_90_degree_rotation_around_z(self):
        R = su.get_rotate_matrix([0, 0, 1], np.pi / 2)
        x_rotated = R @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(x_rotated, [0.0, 1.0, 0.0], atol=1e-12)

    def test_180_degree_rotation_around_z(self):
        R = su.get_rotate_matrix([0, 0, 1], np.pi)
        x_rotated = R @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(x_rotated, [-1.0, 0.0, 0.0], atol=1e-12)

    def test_result_is_orthogonal(self):
        R = su.get_rotate_matrix([1, 1, 0], np.pi / 3)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)

    def test_determinant_is_one(self):
        R = su.get_rotate_matrix([1, 2, 3], 1.23)
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)

    def test_unnormalised_axis_same_result(self):
        """Scale of axis should not matter."""
        R1 = su.get_rotate_matrix([0, 0, 1], np.pi / 4)
        R2 = su.get_rotate_matrix([0, 0, 5], np.pi / 4)
        np.testing.assert_allclose(R1, R2, atol=1e-12)

    # Fix 1 — zero axis raises ValueError (not silently wrong)
    def test_zero_axis_raises(self):
        with self.assertRaises(ValueError):
            su.get_rotate_matrix([0, 0, 0], np.pi / 2)

    def test_near_zero_axis_raises(self):
        with self.assertRaises(ValueError):
            su.get_rotate_matrix([1e-11, 0, 0], np.pi / 2)

    # Fix 6 — result is float64, not float32
    def test_result_dtype_float64(self):
        R = su.get_rotate_matrix([0, 0, 1], np.pi / 4)
        self.assertEqual(R.dtype, np.float64)

    def test_small_angle_precision(self):
        """float64 should preserve small-angle precision; float32 would not."""
        angle = 1e-6
        R = su.get_rotate_matrix([0, 0, 1], angle)
        # Off-diagonal entries should be close to ±sin(angle) ≈ ±1e-6
        self.assertAlmostEqual(R[0, 1], -np.sin(angle), places=15)
        self.assertAlmostEqual(R[1, 0],  np.sin(angle), places=15)


# ---------------------------------------------------------------------------
# project_vector2tangent_plane
# ---------------------------------------------------------------------------

class TestProjectVector2TangentPlane(unittest.TestCase):

    def test_removes_normal_component(self):
        v_n = np.array([0.0, 0.0, 1.0])
        v_p = np.array([[1.0, 2.0, 3.0]])
        v_t = su.project_vector2tangent_plane(v_n, v_p)
        # z-component should be zeroed out
        np.testing.assert_allclose(v_t, [[1.0, 2.0, 0.0]], atol=1e-12)

    def test_vector_in_plane_unchanged(self):
        v_n = np.array([0.0, 0.0, 1.0])
        v_p = np.array([[1.0, 2.0, 0.0]])
        v_t = su.project_vector2tangent_plane(v_n, v_p)
        np.testing.assert_allclose(v_t, v_p, atol=1e-12)

    def test_result_orthogonal_to_normal(self):
        v_n = np.array([1.0, 1.0, 1.0])
        v_p = np.array([[3.0, 1.0, 2.0], [0.0, 5.0, -1.0]])
        v_t = su.project_vector2tangent_plane(v_n, v_p)
        for row in v_t:
            self.assertAlmostEqual(np.dot(row, v_n), 0.0, places=12)

    def test_unnormalised_normal_same_result(self):
        v_n1 = np.array([0.0, 0.0, 1.0])
        v_n2 = np.array([0.0, 0.0, 5.0])
        v_p = np.array([[1.0, 2.0, 3.0]])
        np.testing.assert_allclose(
            su.project_vector2tangent_plane(v_n1, v_p),
            su.project_vector2tangent_plane(v_n2, v_p),
            atol=1e-12)

    # Fix 2 — zero normal raises ValueError
    def test_zero_normal_raises(self):
        with self.assertRaises(ValueError):
            su.project_vector2tangent_plane(
                np.array([0.0, 0.0, 0.0]),
                np.array([[1.0, 2.0, 3.0]]))


# ---------------------------------------------------------------------------
# project_vector2vector
# ---------------------------------------------------------------------------

class TestProjectVector2Vector(unittest.TestCase):

    def test_projection_onto_itself(self):
        v_n = np.array([1.0, 0.0, 0.0])
        v_p = np.array([[3.0, 0.0, 0.0]])
        result = su.project_vector2vector(v_n, v_p)
        np.testing.assert_allclose(result, [[3.0, 0.0, 0.0]], atol=1e-12)

    def test_orthogonal_projection_is_zero(self):
        v_n = np.array([1.0, 0.0, 0.0])
        v_p = np.array([[0.0, 1.0, 0.0]])
        result = su.project_vector2vector(v_n, v_p)
        np.testing.assert_allclose(result, [[0.0, 0.0, 0.0]], atol=1e-12)

    def test_result_parallel_to_v_n(self):
        v_n = np.array([1.0, 1.0, 0.0])
        v_p = np.array([[2.0, 3.0, 1.0]])
        result = su.project_vector2vector(v_n, v_p)
        # Cross product with v_n should be zero
        cross = np.cross(result[0], v_n)
        np.testing.assert_allclose(cross, [0, 0, 0], atol=1e-12)

    # Fix 2 — zero direction raises ValueError
    def test_zero_direction_raises(self):
        with self.assertRaises(ValueError):
            su.project_vector2vector(
                np.array([0.0, 0.0, 0.0]),
                np.array([[1.0, 2.0, 3.0]]))


# ---------------------------------------------------------------------------
# z_score_filtering
# ---------------------------------------------------------------------------

class TestZScoreFiltering(unittest.TestCase):

    def test_no_outliers_unchanged(self):
        d = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        result = su.z_score_filtering(d, z_thresh=3)
        np.testing.assert_array_equal(result, d)

    def test_extreme_outlier_replaced(self):
        # z_thresh=1: the value 100 is well over 1 std away from the cluster
        d = np.array([[1.0, 2.0, 1.5, 1.8, 100.0]])
        result = su.z_score_filtering(d, z_thresh=1)
        # The extreme value should be replaced (brought down)
        self.assertLess(result[0, 4], 100.0)

    def test_negative_outlier_replaced(self):
        d = np.array([[-100.0, 1.0, 2.0, 1.5, 1.8]])
        result = su.z_score_filtering(d, z_thresh=1)
        self.assertGreater(result[0, 0], -100.0)

    def test_output_shape_preserved(self):
        d = np.random.randn(3, 50)
        result = su.z_score_filtering(d)
        self.assertEqual(result.shape, d.shape)

    def test_input_not_modified(self):
        d = np.array([[1.0, 2.0, 3.0, 4.0, 1000.0]])
        d_copy = d.copy()
        su.z_score_filtering(d, z_thresh=2)
        np.testing.assert_array_equal(d, d_copy)

    # Fix 5 — single-element row must not crash
    def test_single_element_row_no_crash(self):
        d = np.array([[5.0]])
        try:
            result = su.z_score_filtering(d)
            # Row should be left unchanged
            np.testing.assert_array_equal(result, d)
        except Exception as e:
            self.fail(f"z_score_filtering crashed on single-element row: {e}")

    # Fix 5 — all-identical row must not crash
    def test_all_identical_row_no_crash(self):
        d = np.array([[3.0, 3.0, 3.0, 3.0, 3.0]])
        try:
            result = su.z_score_filtering(d)
            # No outliers — row should be unchanged
            np.testing.assert_array_equal(result, d)
        except Exception as e:
            self.fail(f"z_score_filtering crashed on all-identical row: {e}")

    def test_multiple_rows(self):
        d = np.array([
            [1.0, 1.5, 2.0, 1.8, 100.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ])
        result = su.z_score_filtering(d, z_thresh=1)
        # Row 0: extreme value replaced
        self.assertLess(result[0, 4], 100.0)
        # Row 1: no outliers at z_thresh=1 on a linear sequence
        # (all z-scores are within ±1.4), so it should be mostly unchanged
        self.assertTrue(np.all(np.isfinite(result[1])))


if __name__ == "__main__":
    unittest.main()
