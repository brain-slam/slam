"""
Tests for slam/distortion.py

Coverage
--------
- angle_difference
- area_difference
- edge_length_difference

Fixes from code review
  Fix 1  Topology validation: incompatible meshes raise ValueError
  Fix 5  test_basic actually calls the distortion functions (was all commented)
  Fix 6  test for edge_length_difference added
  Fix 7  np.sum() used instead of Python sum()
  Fix 8  non-modification tested by calling the functions, not by skipping them
"""

import numpy as np
import unittest
import trimesh
import slam.distortion as sdst


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def make_sphere(subdivisions=1, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


# ---------------------------------------------------------------------------
# Non-modification
# ---------------------------------------------------------------------------

class TestNonModification(unittest.TestCase):
    """The distortion functions must not modify their input meshes."""

    @classmethod
    def setUpClass(cls):
        cls.mesh_a = make_sphere(subdivisions=3, radius=1.0)
        cls.mesh_b = make_sphere(subdivisions=3, radius=2.0)

    def _snapshot(self, mesh):
        return mesh.vertices.copy(), mesh.faces.copy()

    def test_angle_difference_no_modification(self):
        va, fa = self._snapshot(self.mesh_a)
        vb, fb = self._snapshot(self.mesh_b)
        sdst.angle_difference(self.mesh_a, self.mesh_b)
        np.testing.assert_array_equal(self.mesh_a.vertices, va)
        np.testing.assert_array_equal(self.mesh_a.faces, fa)
        np.testing.assert_array_equal(self.mesh_b.vertices, vb)
        np.testing.assert_array_equal(self.mesh_b.faces, fb)

    def test_area_difference_no_modification(self):
        va, fa = self._snapshot(self.mesh_a)
        vb, fb = self._snapshot(self.mesh_b)
        sdst.area_difference(self.mesh_a, self.mesh_b)
        np.testing.assert_array_equal(self.mesh_a.vertices, va)
        np.testing.assert_array_equal(self.mesh_a.faces, fa)
        np.testing.assert_array_equal(self.mesh_b.vertices, vb)
        np.testing.assert_array_equal(self.mesh_b.faces, fb)

    def test_edge_length_difference_no_modification(self):
        va, fa = self._snapshot(self.mesh_a)
        vb, fb = self._snapshot(self.mesh_b)
        sdst.edge_length_difference(self.mesh_a, self.mesh_b)
        np.testing.assert_array_equal(self.mesh_a.vertices, va)
        np.testing.assert_array_equal(self.mesh_a.faces, fa)
        np.testing.assert_array_equal(self.mesh_b.vertices, vb)
        np.testing.assert_array_equal(self.mesh_b.faces, fb)


# ---------------------------------------------------------------------------
# Output shapes and types
# ---------------------------------------------------------------------------

class TestOutputShapes(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mesh_a = make_sphere(subdivisions=2, radius=1.0)
        cls.mesh_b = make_sphere(subdivisions=2, radius=2.0)
        cls.n_faces = cls.mesh_a.faces.shape[0]
        cls.n_edges = cls.mesh_a.edges_unique_length.shape[0]

    def test_angle_difference_shape(self):
        result = sdst.angle_difference(self.mesh_a, self.mesh_b)
        self.assertEqual(result.shape, (self.n_faces, 3))

    def test_area_difference_shape(self):
        result = sdst.area_difference(self.mesh_a, self.mesh_b)
        self.assertEqual(result.shape, (self.n_faces,))

    def test_edge_length_difference_shape(self):
        result = sdst.edge_length_difference(self.mesh_a, self.mesh_b)
        self.assertEqual(result.shape, (self.n_edges,))

    def test_angle_difference_dtype_float(self):
        result = sdst.angle_difference(self.mesh_a, self.mesh_b)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))

    def test_area_difference_dtype_float(self):
        result = sdst.area_difference(self.mesh_a, self.mesh_b)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))

    def test_edge_length_difference_dtype_float(self):
        result = sdst.edge_length_difference(self.mesh_a, self.mesh_b)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))


# ---------------------------------------------------------------------------
# Fix 1 — topology validation
# ---------------------------------------------------------------------------

class TestTopologyValidation(unittest.TestCase):

    def test_angle_difference_incompatible_faces_raises(self):
        """Different subdivision levels → different face counts → ValueError."""
        m1 = make_sphere(subdivisions=1)
        m2 = make_sphere(subdivisions=2)
        with self.assertRaises(ValueError):
            sdst.angle_difference(m1, m2)

    def test_area_difference_incompatible_faces_raises(self):
        m1 = make_sphere(subdivisions=1)
        m2 = make_sphere(subdivisions=2)
        with self.assertRaises(ValueError):
            sdst.area_difference(m1, m2)

    def test_edge_length_difference_incompatible_edges_raises(self):
        m1 = make_sphere(subdivisions=1)
        m2 = make_sphere(subdivisions=2)
        with self.assertRaises(ValueError):
            sdst.edge_length_difference(m1, m2)

    def test_compatible_meshes_do_not_raise(self):
        m1 = make_sphere(subdivisions=2, radius=1.0)
        m2 = make_sphere(subdivisions=2, radius=2.0)
        try:
            sdst.angle_difference(m1, m2)
            sdst.area_difference(m1, m2)
            sdst.edge_length_difference(m1, m2)
        except ValueError:
            self.fail("Compatible meshes should not raise ValueError")


# ---------------------------------------------------------------------------
# Correctness: identical meshes → zero difference
# ---------------------------------------------------------------------------

class TestIdenticalMeshes(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mesh = make_sphere(subdivisions=3, radius=1.0)

    def test_angle_difference_identical_is_zero(self):
        result = sdst.angle_difference(self.mesh, self.mesh)
        np.testing.assert_allclose(result, 0.0, atol=1e-12)

    def test_area_difference_identical_is_zero(self):
        result = sdst.area_difference(self.mesh, self.mesh)
        np.testing.assert_allclose(result, 0.0, atol=1e-12)

    def test_edge_length_difference_identical_is_zero(self):
        result = sdst.edge_length_difference(self.mesh, self.mesh)
        np.testing.assert_allclose(result, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Correctness: analytical values
# ---------------------------------------------------------------------------

class TestCorrectnessArea(unittest.TestCase):

    def test_total_area_difference_sphere_vs_sphere(self):
        """
        Sum of |per-face area differences| between a sphere of radius 1 and
        radius 2 should equal |4π·2² - 4π·1²| = 12π.
        """
        n_sub = 5
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        diff = sdst.area_difference(m1, m2)
        total = np.sum(np.abs(diff))   # Fix 7: np.sum not Python sum()
        expected = 4 * np.pi * 4 - 4 * np.pi * 1
        self.assertAlmostEqual(total, expected, delta=0.02)

    def test_area_difference_sign(self):
        """Faces of the larger sphere should all have larger area."""
        n_sub = 3
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        diff = sdst.area_difference(m1, m2)   # mesh1 - mesh2
        # All faces of m1 are smaller → diff should be all negative
        self.assertTrue(np.all(diff < 0))

    def test_area_difference_antisymmetric(self):
        """area_difference(a, b) == -area_difference(b, a)."""
        n_sub = 2
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        np.testing.assert_allclose(
            sdst.area_difference(m1, m2),
            -sdst.area_difference(m2, m1),
            atol=1e-12)


class TestCorrectnessAngle(unittest.TestCase):

    def test_angle_difference_isometric_is_zero(self):
        """
        Scaling a sphere does not change face angles — total angle difference
        should be zero.
        """
        n_sub = 5
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        diff = sdst.angle_difference(m1, m2)
        total = np.sum(np.sum(np.abs(diff)))   # Fix 7: np.sum
        self.assertAlmostEqual(total, 0.0, delta=1e-6)

    def test_angle_difference_antisymmetric(self):
        n_sub = 2
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        np.testing.assert_allclose(
            sdst.angle_difference(m1, m2),
            -sdst.angle_difference(m2, m1),
            atol=1e-12)

    def test_angle_difference_range(self):
        """Face angles are in (0, π); differences must lie in (-π, π)."""
        n_sub = 2
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=3.0)
        diff = sdst.angle_difference(m1, m2)
        self.assertTrue(np.all(diff > -np.pi))
        self.assertTrue(np.all(diff < np.pi))


# Fix 6 — test for edge_length_difference (was missing)
class TestCorrectnessEdgeLength(unittest.TestCase):

    def test_edge_lengths_scale_with_radius(self):
        """
        Each edge of a sphere of radius 2 is exactly twice as long as the
        corresponding edge of a sphere of radius 1 (same topology, same
        relative geometry).  So edge_length_difference should be
        edge_length_r1 - edge_length_r2 = -edge_length_r1 everywhere.
        """
        n_sub = 3
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        diff = sdst.edge_length_difference(m1, m2)
        # diff[e] = len_r1[e] - len_r2[e] = len_r1[e] - 2*len_r1[e] = -len_r1[e]
        np.testing.assert_allclose(diff, -m1.edges_unique_length, atol=1e-10)

    def test_edge_length_difference_antisymmetric(self):
        n_sub = 2
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        np.testing.assert_allclose(
            sdst.edge_length_difference(m1, m2),
            -sdst.edge_length_difference(m2, m1),
            atol=1e-12)

    def test_edge_length_difference_sign(self):
        """Edges of m1 (radius 1) are shorter than m2 (radius 2) → all negative."""
        n_sub = 2
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        diff = sdst.edge_length_difference(m1, m2)
        self.assertTrue(np.all(diff < 0))

    def test_total_edge_length_difference(self):
        """
        Sum of |edge length differences| equals sum(edge_lengths_r2 - edge_lengths_r1)
        since all diffs are negative.  For a scaled sphere: sum_r2 = 2 * sum_r1.
        """
        n_sub = 3
        m1 = make_sphere(subdivisions=n_sub, radius=1.0)
        m2 = make_sphere(subdivisions=n_sub, radius=2.0)
        diff = sdst.edge_length_difference(m1, m2)
        total = np.sum(np.abs(diff))
        expected = np.sum(m1.edges_unique_length)   # = sum(r2) - sum(r1) = sum(r1)
        self.assertAlmostEqual(total, expected, delta=1e-8)


if __name__ == "__main__":
    unittest.main()
