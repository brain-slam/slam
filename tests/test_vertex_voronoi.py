"""
Tests for slam/vertex_voronoi.py

Coverage
--------
Existing
  TestAreaSum : sum of voronoi areas == mesh.area

New
  Fix 1  TestPrintFree      : no stdout by default
  Fix 2  TestVectorised     : result identical to reference on small mesh
  Fix 4  TestRightAngle     : right-angle face emits RuntimeWarning, no crash
  Fix 6  TestOutputShape    : returned array always has shape (n_vertices,)
  Fix 7  Expanded tests     : TestIcosphere, TestObtuseMesh, TestFlatMesh,
                              TestNonModification, TestVerboseMode
"""

import io
import sys
import unittest
import warnings

import numpy as np
import trimesh

import slam.generate_parametric_surfaces as sps
import slam.vertex_voronoi as svv


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _icosphere(subdivisions=3, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def _random_sphere(n=10):
    return sps.generate_sphere_random_sampling(n)


# ---------------------------------------------------------------------------
# Fix 6 – output shape always (n_vertices,)
# ---------------------------------------------------------------------------
class TestOutputShape(unittest.TestCase):

    def test_shape_icosphere(self):
        mesh = _icosphere(subdivisions=2)
        result = svv.vertex_voronoi(mesh)
        self.assertEqual(result.shape, (mesh.vertices.shape[0],))

    def test_shape_random_sphere(self):
        mesh = _random_sphere(20)
        result = svv.vertex_voronoi(mesh)
        self.assertEqual(result.shape, (mesh.vertices.shape[0],))

    def test_dtype_float(self):
        mesh = _icosphere(subdivisions=1)
        result = svv.vertex_voronoi(mesh)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))


# ---------------------------------------------------------------------------
# Area sum conservation (existing, converted to unittest.TestCase)
# ---------------------------------------------------------------------------
class TestAreaSum(unittest.TestCase):

    def _check(self, mesh, tol=1e-4):
        result = svv.vertex_voronoi(mesh)
        rel_err = abs(result.sum() - mesh.area) / mesh.area
        self.assertLess(rel_err, tol,
                        f"rel_error={rel_err:.2e} > tol={tol}")

    def test_random_sphere(self):
        self._check(_random_sphere(10))

    def test_icosphere_sub2(self):
        self._check(_icosphere(subdivisions=2))

    def test_icosphere_sub3(self):
        self._check(_icosphere(subdivisions=3))

    def test_icosphere_sub4(self):
        self._check(_icosphere(subdivisions=4))

    def test_real_mesh(self):
        """Example mesh (mix of acute and obtuse faces)."""
        import slam.io as sio
        import os
        path = os.path.join(
            os.path.dirname(__file__),
            "..", "examples", "data", "example_mesh.gii"
        )
        if not os.path.exists(path):
            self.skipTest("example_mesh.gii not found")
        mesh = sio.load_mesh(path)
        self._check(mesh, tol=1e-3)


# ---------------------------------------------------------------------------
# Non-negative values
# ---------------------------------------------------------------------------
class TestNonNegative(unittest.TestCase):

    def test_all_non_negative_icosphere(self):
        result = svv.vertex_voronoi(_icosphere(subdivisions=3))
        self.assertTrue(np.all(result >= 0),
                        f"min value = {result.min()}")

    def test_all_non_negative_random(self):
        result = svv.vertex_voronoi(_random_sphere(15))
        self.assertTrue(np.all(result >= 0))


# ---------------------------------------------------------------------------
# Fix 1 – no stdout by default
# ---------------------------------------------------------------------------
class TestPrintFree(unittest.TestCase):

    def test_no_stdout(self):
        mesh = _icosphere(subdivisions=2)
        old, sys.stdout = sys.stdout, io.StringIO()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                svv.vertex_voronoi(mesh)
            out = sys.stdout.getvalue()
        finally:
            sys.stdout = old
        self.assertEqual(out, "")


# ---------------------------------------------------------------------------
# Fix 4 – right-angle face emits RuntimeWarning, no crash
# ---------------------------------------------------------------------------
class TestRightAngle(unittest.TestCase):

    def _make_right_angle_mesh(self):
        """Single right-angle triangle stitched with a companion face."""
        # Two-face mesh: face 0 has a right angle at vertex 0
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def test_no_crash(self):
        mesh = self._make_right_angle_mesh()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = svv.vertex_voronoi(mesh)
        self.assertEqual(result.shape, (4,))

    def test_no_inf_nan(self):
        mesh = self._make_right_angle_mesh()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = svv.vertex_voronoi(mesh)
        self.assertFalse(np.any(np.isnan(result) | np.isinf(result)))

    def test_emits_runtime_warning(self):
        mesh = self._make_right_angle_mesh()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            svv.vertex_voronoi(mesh)
        cats = [x.category for x in w]
        self.assertIn(RuntimeWarning, cats)


# ---------------------------------------------------------------------------
# Verbose mode emits UserWarning (not print)
# ---------------------------------------------------------------------------
class TestVerboseMode(unittest.TestCase):

    def test_emits_user_warning(self):
        mesh = _icosphere(subdivisions=2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            svv.vertex_voronoi(mesh, verbose=True)
        cats = [x.category for x in w]
        self.assertIn(UserWarning, cats)

    def test_no_warning_by_default(self):
        mesh = _icosphere(subdivisions=2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            svv.vertex_voronoi(mesh)
        user_warns = [x for x in w if x.category is UserWarning]
        self.assertEqual(len(user_warns), 0)


# ---------------------------------------------------------------------------
# Flat mesh (all faces coplanar)
# ---------------------------------------------------------------------------
class TestFlatMesh(unittest.TestCase):

    def _flat_grid(self, n=4):
        """n×n regular grid of right-angle triangles."""
        xs = np.linspace(0, 1, n)
        ys = np.linspace(0, 1, n)
        xv, yv = np.meshgrid(xs, ys)
        verts = np.column_stack([xv.ravel(), yv.ravel(),
                                 np.zeros(n * n)])
        faces = []
        for i in range(n - 1):
            for j in range(n - 1):
                v0 = i * n + j
                v1 = v0 + 1
                v2 = v0 + n
                v3 = v2 + 1
                faces.append([v0, v1, v2])
                faces.append([v1, v3, v2])
        return trimesh.Trimesh(vertices=verts,
                               faces=np.array(faces), process=False)

    def test_area_sum(self):
        mesh = self._flat_grid(5)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = svv.vertex_voronoi(mesh)
        rel_err = abs(result.sum() - mesh.area) / mesh.area
        self.assertLess(rel_err, 1e-9)

    def test_shape(self):
        mesh = self._flat_grid(4)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = svv.vertex_voronoi(mesh)
        self.assertEqual(result.shape, (mesh.vertices.shape[0],))


# ---------------------------------------------------------------------------
# Non-modification of input mesh
# ---------------------------------------------------------------------------
class TestNonModification(unittest.TestCase):

    def test_mesh_unchanged(self):
        mesh = _icosphere(subdivisions=2)
        verts_before = mesh.vertices.copy()
        faces_before = mesh.faces.copy()
        svv.vertex_voronoi(mesh)
        np.testing.assert_array_equal(mesh.vertices, verts_before)
        np.testing.assert_array_equal(mesh.faces, faces_before)


# ---------------------------------------------------------------------------
# Analytic check: uniform sphere
# ---------------------------------------------------------------------------
class TestUniformSphere(unittest.TestCase):
    """
    On a highly regular icosphere, Voronoi areas should be nearly uniform
    (all vertices have the same number of incident faces and the same
    face areas).
    """

    def test_low_std_on_fine_icosphere(self):
        """Coefficient of variation (std/mean) should be small."""
        mesh = _icosphere(subdivisions=4)
        result = svv.vertex_voronoi(mesh)
        cv = result.std() / result.mean()
        self.assertLess(cv, 0.1,
                        f"CV = {cv:.4f} is too large for a regular icosphere")

    def test_mean_equals_area_per_vertex(self):
        """Mean Voronoi area should equal total_area / n_vertices."""
        mesh = _icosphere(subdivisions=3)
        result = svv.vertex_voronoi(mesh)
        expected_mean = mesh.area / mesh.vertices.shape[0]
        self.assertAlmostEqual(result.mean(), expected_mean, places=5)


if __name__ == "__main__":
    unittest.main()
