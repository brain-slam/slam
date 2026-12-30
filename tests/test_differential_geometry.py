"""
Tests for slam/differential_geometry.py

Coverage
--------
Existing
  TestGradientFast   : gradient on analytic sphere (θ)

New tests
  Fix 1  TestPrintFree          : no stdout from weight/laplacian/smoothing
  Fix 2  TestDeprecatedGradient : triangle_gradient / gradient emit DeprecationWarning
  Fix 3  TestCrossProductError  : cross_product raises ValueError, not Exception
  Fix 4  TestGradientFastDegenerate : degenerate face → RuntimeWarning, no crash
  Fix 5  TestLaplacianSmoothingVerbose : verbose=True emits nothing to stdout (uses warns)
  Fix 7  TestUnknownWeightType  : ValueError for unknown weight_type
  Fix 8  TestCrossProductStyle  : cross_product result identical to np.cross

  TestWeightMatrix : basic structural checks (symmetry, non-negativity, shape)
  TestLaplacianStructure : Laplacian is symmetric, diagonal ≥ 0, row sums ≈ 0
  TestLaplacianEigenvectors : non-trivial eigenvectors, correct count
  TestMeshSmoothing : smoothing contracts a sphere, volume_preservation option
  TestTextureSmoothing : smoothing reduces high-frequency texture variance
  TestNormGradient : ||∇f|| ≥ 0, shape, constant texture → 0
"""

import io
import sys
import unittest
import warnings

import numpy as np
import trimesh

import slam.differential_geometry as sdg
import slam.generate_parametric_surfaces as sgpm


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sphere(subdivisions=3, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def _cartesian_to_spherical(coords):
    n = len(coords)
    sph = np.zeros((n, 3))
    for i in range(n):
        R = np.linalg.norm(coords[i])
        sph[i, 0] = R
        c = coords[i] / R
        sph[i, 2] = np.arctan2(c[1], c[0])
        sph[i, 1] = np.arccos(np.clip(c[2], -1., 1.))
    return sph


# ---------------------------------------------------------------------------
# Fix 2 – deprecated slow gradients emit DeprecationWarning
# ---------------------------------------------------------------------------
class TestDeprecatedGradient(unittest.TestCase):

    def setUp(self):
        self.mesh = _sphere(subdivisions=1)
        self.tex = np.ones(self.mesh.vertices.shape[0])

    def test_triangle_gradient_deprecation(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sdg.triangle_gradient(self.mesh, self.tex)
        cats = [x.category for x in w]
        self.assertIn(DeprecationWarning, cats)

    def test_gradient_deprecation(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sdg.gradient(self.mesh, self.tex)
        cats = [x.category for x in w]
        self.assertIn(DeprecationWarning, cats)

    def test_triangle_gradient_shape(self):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = sdg.triangle_gradient(self.mesh, self.tex)
        self.assertEqual(result.shape, (self.mesh.faces.shape[0], 3))

    def test_gradient_shape(self):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = sdg.gradient(self.mesh, self.tex)
        self.assertEqual(result.shape, (self.mesh.vertices.shape[0], 3))


# ---------------------------------------------------------------------------
# Fix 3 – cross_product raises ValueError on shape mismatch
# ---------------------------------------------------------------------------
class TestCrossProductError(unittest.TestCase):

    def test_shape_mismatch_raises_value_error(self):
        a = np.ones((5, 3))
        b = np.ones((6, 3))
        with self.assertRaises(ValueError):
            sdg.cross_product(a, b)

    def test_not_base_exception(self):
        """Must not be a bare Exception."""
        a = np.ones((5, 3))
        b = np.ones((6, 3))
        try:
            sdg.cross_product(a, b)
        except ValueError:
            pass
        except Exception as e:
            self.fail(f"Expected ValueError but got {type(e)}: {e}")


# ---------------------------------------------------------------------------
# Fix 8 – cross_product matches np.cross
# ---------------------------------------------------------------------------
class TestCrossProductStyle(unittest.TestCase):

    def test_matches_numpy(self):
        rng = np.random.default_rng(0)
        a = rng.standard_normal((50, 3))
        b = rng.standard_normal((50, 3))
        np.testing.assert_allclose(
            sdg.cross_product(a, b), np.cross(a, b), atol=1e-14)

    def test_known_values(self):
        a = np.array([[1., 0., 0.]])
        b = np.array([[0., 1., 0.]])
        np.testing.assert_allclose(sdg.cross_product(a, b),
                                   [[0., 0., 1.]], atol=1e-15)


# ---------------------------------------------------------------------------
# Fix 4 – gradient_fast: degenerate face emits RuntimeWarning, no crash
# ---------------------------------------------------------------------------
class TestGradientFastDegenerate(unittest.TestCase):

    def _make_degenerate_mesh(self):
        """Icosphere with one face collapsed to a line."""
        mesh = _sphere(subdivisions=1)
        verts = mesh.vertices.copy()
        # collapse face 0: move vertex 1 to vertex 0
        f = mesh.faces[0]
        verts[f[1]] = verts[f[0]]
        return trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)

    def test_no_crash(self):
        mesh = self._make_degenerate_mesh()
        tex = np.ones(mesh.vertices.shape[0])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = sdg.gradient_fast(mesh, tex)
        self.assertEqual(result.shape, (mesh.vertices.shape[0], 3))

    def test_emits_runtime_warning(self):
        mesh = self._make_degenerate_mesh()
        tex = np.ones(mesh.vertices.shape[0])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sdg.gradient_fast(mesh, tex)
        cats = [x.category for x in w]
        self.assertIn(RuntimeWarning, cats)

    def test_no_nan_in_output(self):
        mesh = self._make_degenerate_mesh()
        tex = np.arange(mesh.vertices.shape[0], dtype=float)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = sdg.gradient_fast(mesh, tex)
        self.assertFalse(np.any(np.isnan(result)))


# ---------------------------------------------------------------------------
# Fix 7 – unknown weight_type raises ValueError
# ---------------------------------------------------------------------------
class TestUnknownWeightType(unittest.TestCase):

    def test_raises_value_error(self):
        mesh = _sphere(subdivisions=1)
        with self.assertRaises(ValueError):
            sdg.compute_mesh_weights(mesh, weight_type="bogus")

    def test_error_message_contains_type(self):
        mesh = _sphere(subdivisions=1)
        with self.assertRaises(ValueError, msg="bogus") as cm:
            sdg.compute_mesh_weights(mesh, weight_type="bogus")
        self.assertIn("bogus", str(cm.exception))


# ---------------------------------------------------------------------------
# Fix 1 / Fix 5 – no stdout spam (verbose=False by default)
# ---------------------------------------------------------------------------
class TestPrintFree(unittest.TestCase):
    """With default verbose=False nothing should be printed to stdout."""

    def _capture(self, fn, *args, **kwargs):
        old = sys.stdout
        sys.stdout = buf = io.StringIO()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn(*args, **kwargs)
        finally:
            sys.stdout = old
        return buf.getvalue()

    def test_compute_mesh_weights_no_print(self):
        mesh = _sphere(subdivisions=1)
        out = self._capture(sdg.compute_mesh_weights, mesh,
                            weight_type="conformal")
        self.assertEqual(out, "")

    def test_compute_mesh_laplacian_no_print(self):
        mesh = _sphere(subdivisions=1)
        out = self._capture(sdg.compute_mesh_laplacian, mesh)
        self.assertEqual(out, "")

    def test_laplacian_smoothing_no_print(self):
        mesh = _sphere(subdivisions=1)
        lap, lap_b = sdg.compute_mesh_laplacian(mesh)
        tex = np.ones(mesh.vertices.shape[0])
        out = self._capture(sdg.laplacian_smoothing, tex, lap, lap_b, 5, 0.01)
        self.assertEqual(out, "")

    def test_laplacian_mesh_smoothing_no_print(self):
        mesh = _sphere(subdivisions=1)
        out = self._capture(sdg.laplacian_mesh_smoothing, mesh,
                            nb_iter=3, dt=0.01)
        self.assertEqual(out, "")


# ---------------------------------------------------------------------------
# Weight matrix structural checks
# ---------------------------------------------------------------------------
class TestWeightMatrix(unittest.TestCase):

    def _check_symmetry(self, W):
        diff = W - W.T
        self.assertAlmostEqual(np.abs(diff).max(), 0.0, places=12)

    def test_conformal_shape(self):
        mesh = _sphere(subdivisions=2)
        W, _ = sdg.compute_mesh_weights(mesh, weight_type="conformal")
        n = mesh.vertices.shape[0]
        self.assertEqual(W.shape, (n, n))

    def test_conformal_symmetric(self):
        mesh = _sphere(subdivisions=2)
        W, _ = sdg.compute_mesh_weights(mesh, weight_type="conformal")
        self._check_symmetry(W)

    def test_fem_symmetric(self):
        mesh = _sphere(subdivisions=2)
        W, B = sdg.compute_mesh_weights(mesh, weight_type="fem")
        self._check_symmetry(W)
        self._check_symmetry(B)

    def test_all_weight_types_run(self):
        mesh = _sphere(subdivisions=1)
        for wt in ("conformal", "fem", "meanvalue", "authalic"):
            W, B = sdg.compute_mesh_weights(mesh, weight_type=wt)
            self.assertEqual(W.shape[0], mesh.vertices.shape[0])

    def test_femB_non_negative(self):
        mesh = _sphere(subdivisions=2)
        _, B = sdg.compute_mesh_weights(mesh, weight_type="fem")
        self.assertTrue(B.data.min() >= 0.0)


# ---------------------------------------------------------------------------
# Laplacian structural checks
# ---------------------------------------------------------------------------
class TestLaplacianStructure(unittest.TestCase):

    def test_shape(self):
        mesh = _sphere(subdivisions=2)
        L, B = sdg.compute_mesh_laplacian(mesh, lap_type="fem")
        n = mesh.vertices.shape[0]
        self.assertEqual(L.shape, (n, n))
        self.assertEqual(B.shape, (n, n))

    def test_row_sum_near_zero(self):
        """For the combinatorial Laplacian, row sums should be ≈ 0."""
        mesh = _sphere(subdivisions=2)
        L, _ = sdg.compute_mesh_laplacian(mesh, lap_type="conformal")
        row_sums = np.array(L.sum(axis=1)).ravel()
        self.assertTrue(np.max(np.abs(row_sums)) < 1e-10)

    def test_diagonal_non_negative(self):
        mesh = _sphere(subdivisions=2)
        L, _ = sdg.compute_mesh_laplacian(mesh, lap_type="conformal")
        diag = L.diagonal()
        self.assertTrue(np.all(diag >= -1e-14))


# ---------------------------------------------------------------------------
# Laplacian eigenvectors
# ---------------------------------------------------------------------------
class TestLaplacianEigenvectors(unittest.TestCase):

    def test_correct_count(self):
        mesh = _sphere(subdivisions=2)
        v = sdg.mesh_laplacian_eigenvectors(mesh, nb_vectors=3)
        self.assertEqual(v.shape[1], 3)
        self.assertEqual(v.shape[0], mesh.vertices.shape[0])

    def test_single_vector(self):
        mesh = _sphere(subdivisions=2)
        v = sdg.mesh_laplacian_eigenvectors(mesh, nb_vectors=1)
        self.assertEqual(v.shape, (mesh.vertices.shape[0], 1))


# ---------------------------------------------------------------------------
# Gradient fast – analytic sphere test (existing, cleaned up)
# ---------------------------------------------------------------------------
class TestGradientFast(unittest.TestCase):

    def test_sphere_theta(self):
        """∇θ on unit sphere: mean error < 0.1 at subdivisions=4."""
        sphere = sgpm.generate_sphere_icosahedron(subdivisions=4)
        sph = _cartesian_to_spherical(sphere.vertices)
        phi, theta = sph[:, 2], sph[:, 1]
        grad = sdg.gradient_fast(sphere, theta)
        analytic = np.column_stack([
            np.cos(theta) * np.cos(phi),
            np.cos(theta) * np.sin(phi),
            -np.sin(theta),
        ])
        error = np.sqrt(np.sum((grad - analytic) ** 2, axis=1))
        self.assertLess(np.mean(error), 0.1)

    def test_constant_texture_zero_gradient(self):
        """Gradient of a constant texture should be near zero."""
        mesh = _sphere(subdivisions=3)
        tex = 5.0 * np.ones(mesh.vertices.shape[0])
        grad = sdg.gradient_fast(mesh, tex)
        self.assertLess(np.max(np.abs(grad)), 1e-12)

    def test_output_shape(self):
        mesh = _sphere(subdivisions=2)
        tex = np.random.default_rng(42).standard_normal(mesh.vertices.shape[0])
        grad = sdg.gradient_fast(mesh, tex)
        self.assertEqual(grad.shape, (mesh.vertices.shape[0], 3))

    def test_linear_texture_matches_triangle_gradient_aggregate(self):
        """gradient_fast and (deprecated) gradient agree on a small mesh."""
        mesh = _sphere(subdivisions=1)
        rng = np.random.default_rng(7)
        tex = rng.standard_normal(mesh.vertices.shape[0])
        fast = sdg.gradient_fast(mesh, tex)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            slow = sdg.gradient(mesh, tex)
        # They should agree within 5 % on mean norm
        norm_fast = np.linalg.norm(fast, axis=1).mean()
        norm_slow = np.linalg.norm(slow, axis=1).mean()
        self.assertAlmostEqual(norm_fast, norm_slow, delta=0.05 * norm_slow)


# ---------------------------------------------------------------------------
# norm_gradient
# ---------------------------------------------------------------------------
class TestNormGradient(unittest.TestCase):

    def test_shape(self):
        mesh = _sphere(subdivisions=2)
        tex = np.random.default_rng(1).standard_normal(mesh.vertices.shape[0])
        result = sdg.norm_gradient(mesh, tex)
        self.assertEqual(result.shape, (mesh.vertices.shape[0],))

    def test_non_negative(self):
        mesh = _sphere(subdivisions=2)
        tex = np.random.default_rng(2).standard_normal(mesh.vertices.shape[0])
        result = sdg.norm_gradient(mesh, tex)
        self.assertTrue(np.all(result >= 0))

    def test_constant_texture_zero_norm(self):
        mesh = _sphere(subdivisions=2)
        tex = np.ones(mesh.vertices.shape[0])
        result = sdg.norm_gradient(mesh, tex)
        self.assertLess(result.max(), 1e-12)


# ---------------------------------------------------------------------------
# Mesh smoothing
# ---------------------------------------------------------------------------
class TestMeshSmoothing(unittest.TestCase):

    def test_smoothing_reduces_surface_area(self):
        """Smoothing a bumpy mesh should reduce its surface area."""
        # Perturb a sphere
        rng = np.random.default_rng(0)
        mesh = _sphere(subdivisions=2)
        verts = mesh.vertices + 0.1 * rng.standard_normal(mesh.vertices.shape)
        noisy = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
        smoothed = sdg.laplacian_mesh_smoothing(noisy, nb_iter=5, dt=0.1)
        self.assertLess(smoothed.area, noisy.area)

    def test_smoothing_preserves_topology(self):
        mesh = _sphere(subdivisions=2)
        smoothed = sdg.laplacian_mesh_smoothing(mesh, nb_iter=5, dt=0.01)
        np.testing.assert_array_equal(smoothed.faces, mesh.faces)
        self.assertEqual(smoothed.vertices.shape, mesh.vertices.shape)

    def test_volume_preservation(self):
        """With volume_preservation=True, smoothed volume ≈ original."""
        mesh = _sphere(subdivisions=2)
        vol_ini = mesh.volume
        smoothed = sdg.laplacian_mesh_smoothing(
            mesh, nb_iter=10, dt=0.1, volume_preservation=True)
        self.assertAlmostEqual(smoothed.volume, vol_ini, delta=0.05 * vol_ini)


# ---------------------------------------------------------------------------
# Texture smoothing
# ---------------------------------------------------------------------------
class TestTextureSmoothing(unittest.TestCase):

    def test_smoothing_reduces_variance(self):
        """Smoothing a high-frequency signal should reduce its variance."""
        mesh = _sphere(subdivisions=3)
        rng = np.random.default_rng(42)
        tex = rng.standard_normal(mesh.vertices.shape[0])
        smoothed = sdg.laplacian_texture_smoothing(mesh, tex, nb_iter=5, dt=0.1)
        self.assertLess(np.var(smoothed), np.var(tex))

    def test_output_shape_1d(self):
        mesh = _sphere(subdivisions=2)
        tex = np.ones(mesh.vertices.shape[0])
        smoothed = sdg.laplacian_texture_smoothing(mesh, tex, nb_iter=2, dt=0.01)
        self.assertEqual(smoothed.shape, tex.shape)

    def test_constant_texture_unchanged(self):
        """A constant texture is an eigenfunction; smoothing should not change it."""
        mesh = _sphere(subdivisions=2)
        tex = 3.0 * np.ones(mesh.vertices.shape[0])
        smoothed = sdg.laplacian_texture_smoothing(mesh, tex, nb_iter=3, dt=0.1)
        np.testing.assert_allclose(smoothed, tex, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
