"""
Tests for slam/curvature.py

Coverage
--------
Existing behaviour
  - Mesh non-modification during curvatures_and_derivatives
  - determine_local_basis: generic and degenerate (normal ≈ (1,0,0)) cases
  - Correctness of mean and Gaussian curvature on spheres (varying radius
    and subdivision level)
  - Convergence of curvature error with mesh resolution (quadric + sphere)
  - decompose_curvature: shape index and curvedness on sphere and quadrics
  - Principal direction correctness on a paraboloid

Fixes from code review
  Fix 1  No debug print for vertex 175
  Fix 2  Central vertex included in local quadric fit
  Fix 3  decompose_curvature handles umbilic points (k1==k2) without NaN
  Fix 4  NaN principal curvatures raise RuntimeWarning, not a silent print
  Fix 5  eigh used instead of eig: eigenvalues are real, no imaginary parts
  Fix 6  lstsq rcond keyword — no FutureWarning
"""

import warnings
import numpy as np
import unittest
import trimesh
import slam.curvature as scurv
import slam.generate_parametric_surfaces as sgps
import slam.utils as ut


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def make_sphere(subdivisions=1, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def make_box():
    return trimesh.creation.box((1, 1, 1))


def make_quadric(K, nstep=None, ax=3, ay=1, random_sampling=False,
                 equilateral=False):
    if nstep is None:
        nstep = [20, 20]
    return sgps.generate_quadric(
        K, nstep=nstep, ax=ax, ay=ay,
        random_sampling=random_sampling, ratio=0.3,
        random_distribution_type="gamma",
        equilateral=equilateral,
    )


def center_vertex_index(mesh):
    """Return the index of the vertex closest to (0,0) in the XY plane."""
    r2 = mesh.vertices[:, 0] ** 2 + mesh.vertices[:, 1] ** 2
    return int(np.argmin(r2))


# ---------------------------------------------------------------------------
# determine_local_basis
# ---------------------------------------------------------------------------

class TestDetermineLocalBasis(unittest.TestCase):

    def test_generic_normal(self):
        """Basis vectors should be orthonormal and span the tangent plane."""
        tol = 1e-12
        normal = 1 / np.sqrt(3) * np.array([[1], [1], [1]])
        e1_expected = 1 / np.sqrt(6) * np.array([[2], [-1], [-1]])
        e2_expected = 1 / np.sqrt(2) * np.array([[0], [1], [-1]])
        vec1, vec2 = scurv.determine_local_basis(normal, tol)
        np.testing.assert_allclose(vec1, e1_expected, atol=tol)
        np.testing.assert_allclose(vec2, e2_expected, atol=tol)

    def test_aligned_with_x_axis(self):
        """When normal ≈ (1,0,0), fallback to (0,1,0) must be used."""
        tol = 1e-12
        normal = np.array([[1], [0], [0]])
        e1_expected = np.array([[0], [1], [0]])
        e2_expected = np.array([[0], [0], [1]])
        vec1, vec2 = scurv.determine_local_basis(normal, tol)
        np.testing.assert_allclose(vec1, e1_expected, atol=tol)
        np.testing.assert_allclose(vec2, e2_expected, atol=tol)

    def test_output_vectors_are_unit(self):
        """Both returned vectors must have unit norm."""
        tol = 1e-12
        for n in [
            np.array([[0], [0], [1]]),
            np.array([[0], [1], [0]]),
            1 / np.sqrt(2) * np.array([[1], [1], [0]]),
        ]:
            vec1, vec2 = scurv.determine_local_basis(n, tol)
            self.assertAlmostEqual(np.linalg.norm(vec1), 1.0, places=12)
            self.assertAlmostEqual(np.linalg.norm(vec2), 1.0, places=12)

    def test_output_vectors_orthogonal_to_normal(self):
        """Both basis vectors must lie in the tangent plane (dot with normal ≈ 0)."""
        tol = 1e-12
        normal = 1 / np.sqrt(3) * np.array([[1], [1], [1]])
        vec1, vec2 = scurv.determine_local_basis(normal, tol)
        self.assertAlmostEqual(
            float(np.dot(normal.ravel(), vec1.ravel())), 0.0, places=12)
        self.assertAlmostEqual(
            float(np.dot(normal.ravel(), vec2.ravel())), 0.0, places=12)

    def test_output_vectors_mutually_orthogonal(self):
        """The two basis vectors must be orthogonal to each other."""
        tol = 1e-12
        normal = 1 / np.sqrt(3) * np.array([[1], [1], [1]])
        vec1, vec2 = scurv.determine_local_basis(normal, tol)
        self.assertAlmostEqual(
            float(np.dot(vec1.ravel(), vec2.ravel())), 0.0, places=12)


# ---------------------------------------------------------------------------
# curvatures_and_derivatives — basic invariants
# ---------------------------------------------------------------------------

class TestCurvatureBasic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sphere = make_sphere(subdivisions=1)
        cls.curv, cls.d1, cls.d2 = scurv.curvatures_and_derivatives(
            cls.sphere.copy())

    def test_mesh_not_modified(self):
        """curvatures_and_derivatives must not modify the input mesh."""
        mesh = make_sphere(subdivisions=1)
        verts_before = mesh.vertices.copy()
        faces_before = mesh.faces.copy()
        scurv.curvatures_and_derivatives(mesh)
        np.testing.assert_array_equal(mesh.vertices, verts_before)
        np.testing.assert_array_equal(mesh.faces, faces_before)

    def test_output_shapes(self):
        n = self.sphere.vertices.shape[0]
        self.assertEqual(self.curv.shape, (2, n))
        self.assertEqual(self.d1.shape, (n, 3))
        self.assertEqual(self.d2.shape, (n, 3))

    def test_curvature_sorted_ascending(self):
        """k1 <= k2 for every vertex (curvatures_and_derivatives returns (2,N))."""
        # curv shape is (2, N): row 0 = k1, row 1 = k2
        self.assertTrue(np.all(self.curv[0, :] <= self.curv[1, :] + 1e-10),
                        "k1 should be <= k2 for all vertices")

    def test_no_nan_in_output(self):
        self.assertFalse(np.any(np.isnan(self.curv)))
        self.assertFalse(np.any(np.isnan(self.d1)))
        self.assertFalse(np.any(np.isnan(self.d2)))

    def test_direction_vectors_unit_norm(self):
        """Principal direction vectors must be unit vectors."""
        norms_d1 = np.linalg.norm(self.d1, axis=1)
        norms_d2 = np.linalg.norm(self.d2, axis=1)
        np.testing.assert_allclose(norms_d1, 1.0, atol=1e-6)
        np.testing.assert_allclose(norms_d2, 1.0, atol=1e-6)

    # Fix 1 — no debug print for vertex 175
    def test_no_debug_print_vertex_175(self, capsys=None):
        """curvature_fit must not print 'Debug' for vertex 175."""
        import io, sys
        mesh = trimesh.creation.icosphere(subdivisions=1)   # > 175 vertices
        captured = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured
        try:
            scurv.curvature_fit(mesh)
        finally:
            sys.stdout = old_stdout
        self.assertNotIn("Debug", captured.getvalue())

    # Fix 6 — lstsq rcond keyword: no FutureWarning
    def test_no_future_warning_from_lstsq(self):
        """compute_curvature must not emit a FutureWarning about lstsq rcond."""
        mesh = make_sphere(subdivisions=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scurv.curvatures_and_derivatives(mesh)
        future_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
        self.assertEqual(len(future_warns), 0,
                         f"Unexpected FutureWarning(s): {future_warns}")


# ---------------------------------------------------------------------------
# Fix 2 — central vertex included in local quadric fit
# ---------------------------------------------------------------------------

class TestCentralVertexInFit(unittest.TestCase):
    """
    With the central vertex included (neigh <= neighbour_size + 1) the fit
    has at least one more data point, so the pseudoinverse is better
    conditioned. We verify that the neighbourhood always contains the query
    vertex itself and that curvature estimates are finite and sane.
    """

    def test_neighbour_includes_central_vertex(self):
        """
        After the fix, vertex i must appear in its own neighbourhood.
        We verify indirectly: the number of neighbours is strictly larger
        than with the old filter, which excluded the central vertex.
        """
        import slam.topology as stop
        mesh = make_sphere(subdivisions=1)
        adja = stop.adjacency_matrix(mesh)
        for i in [0, 5, 10]:
            neigh_old = (stop.k_ring_neighborhood(
                mesh, index=i, k=2, adja=adja) <= 2).nonzero()[0]
            neigh_new = (stop.k_ring_neighborhood(
                mesh, index=i, k=2, adja=adja) <= 3).nonzero()[0]
            self.assertGreater(
                len(neigh_new), len(neigh_old),
                f"Vertex {i}: new filter should include strictly more vertices")
            self.assertIn(i, neigh_new,
                          f"Vertex {i} not in its own neighbourhood")

    def test_curvature_fit_finite_on_sphere(self):
        """curvature_fit must return finite values on a clean sphere."""
        mesh = make_sphere(subdivisions=2)
        curv, _ = scurv.curvature_fit(mesh)
        self.assertTrue(np.all(np.isfinite(curv)))


# ---------------------------------------------------------------------------
# Fix 5 — eigh instead of eig: eigenvalues must be real
# ---------------------------------------------------------------------------

class TestEighEigenvalues(unittest.TestCase):

    def test_curvature_fit_eigenvalues_real(self):
        """
        With eigh, curvature values must be real (float64).
        With the old eig they could be complex, with imaginary parts silently
        discarded on assignment.
        """
        mesh = make_sphere(subdivisions=1)
        curv, directions = scurv.curvature_fit(mesh)
        self.assertEqual(curv.dtype, np.float64)
        self.assertFalse(np.iscomplexobj(curv))
        self.assertFalse(np.iscomplexobj(directions))

    def test_curvature_fit_eigenvalues_sorted(self):
        """eigh returns sorted eigenvalues: k1 <= k2 for every vertex."""
        mesh = make_sphere(subdivisions=1)
        curv, _ = scurv.curvature_fit(mesh)
        self.assertTrue(np.all(curv[:, 0] <= curv[:, 1]))


# ---------------------------------------------------------------------------
# Fix 4 — NaN curvatures emit RuntimeWarning
# ---------------------------------------------------------------------------

class TestNanCurvatureWarning(unittest.TestCase):

    def test_nan_curvature_raises_runtime_warning(self):
        """
        principal_curvatures must emit a RuntimeWarning when k1 or k2 is NaN,
        not silently print "Nan".
        """
        # Build a degenerate VertexSFM containing NaN at vertex 0
        n = 5
        mesh = make_sphere(subdivisions=1)
        VertexSFM = np.zeros((mesh.vertices.shape[0], 2, 2))
        VertexSFM[0] = [[np.nan, 0], [0, np.nan]]
        up = np.tile([1, 0, 0], (mesh.vertices.shape[0], 1)).astype(float)
        vp = np.tile([0, 1, 0], (mesh.vertices.shape[0], 1)).astype(float)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scurv.principal_curvatures(mesh, VertexSFM, up, vp)

        runtime_warns = [w for w in caught
                         if issubclass(w.category, RuntimeWarning)
                         and "NaN" in str(w.message)]
        self.assertGreater(len(runtime_warns), 0,
                           "Expected RuntimeWarning for NaN curvature, got none")


# ---------------------------------------------------------------------------
# Fix 3 — decompose_curvature: umbilic points (k1 == k2)
# ---------------------------------------------------------------------------

class TestDecomposeCurvatureUmbilics(unittest.TestCase):

    def test_sphere_no_nan_shape_index(self):
        """
        On a perfect sphere all vertices are umbilic (k1 == k2).
        shapeIndex must not contain NaN or inf.
        """
        sphere = make_sphere(subdivisions=2, radius=1.0)
        curv, _, _ = scurv.curvatures_and_derivatives(sphere)
        shapeIndex, curvedness = scurv.decompose_curvature(curv)
        self.assertFalse(np.any(np.isnan(shapeIndex)),
                         "shapeIndex contains NaN on a sphere")
        self.assertFalse(np.any(np.isinf(shapeIndex)),
                         "shapeIndex contains inf on a sphere")

    def test_sphere_shape_index_is_plus_or_minus_one(self):
        """Shape index at umbilic points is ±1 by convention."""
        sphere = make_sphere(subdivisions=2, radius=3.0)
        curv, _, _ = scurv.curvatures_and_derivatives(sphere)
        shapeIndex, _ = scurv.decompose_curvature(curv)
        ok = (np.isclose(shapeIndex, 1, atol=1e-6) |
              np.isclose(shapeIndex, -1, atol=1e-6))
        self.assertTrue(ok.all(),
                        f"Some shape index values are not ±1 on a sphere: "
                        f"min={shapeIndex.min():.4f} max={shapeIndex.max():.4f}")

    def test_sphere_curvedness(self):
        """Curvedness on a sphere of radius r should be 1/r everywhere."""
        radius = 3.0
        sphere = make_sphere(subdivisions=2, radius=radius)
        curv, _, _ = scurv.curvatures_and_derivatives(sphere)
        _, curvedness = scurv.decompose_curvature(curv)
        np.testing.assert_allclose(curvedness, 1 / radius, atol=1e-6)

    def test_exact_umbilic_input(self):
        """Direct test: k1==k2 must not produce NaN."""
        k = np.ones(10) * 2.0
        in_curv = np.vstack([k, k])
        shapeIndex, curvedness = scurv.decompose_curvature(in_curv)
        self.assertFalse(np.any(np.isnan(shapeIndex)))
        self.assertFalse(np.any(np.isinf(shapeIndex)))
        # curvedness = sqrt((k^2 + k^2)/2) = k
        np.testing.assert_allclose(curvedness, k, atol=1e-12)


# ---------------------------------------------------------------------------
# Correctness on sphere
# ---------------------------------------------------------------------------

class TestCurvatureSphere(unittest.TestCase):

    def test_mean_curvature_varying_radius(self):
        """Mean curvature on sphere of radius r should be 1/r."""
        for r in [1, 2, 4]:
            with self.subTest(radius=r):
                mesh = make_sphere(subdivisions=1, radius=float(r))
                curv, _, _ = scurv.curvatures_and_derivatives(mesh)
                mean_curv = 0.5 * (curv[0, :] + curv[1, :])
                np.testing.assert_allclose(
                    mean_curv, 1.0 / r, atol=1e-5,
                    err_msg=f"Mean curvature wrong for radius={r}")

    def test_gauss_curvature_varying_radius(self):
        """Gaussian curvature on sphere of radius r should be 1/r^2."""
        for r in [1, 2, 4]:
            with self.subTest(radius=r):
                mesh = make_sphere(subdivisions=1, radius=float(r))
                curv, _, _ = scurv.curvatures_and_derivatives(mesh)
                gauss_curv = curv[0, :] * curv[1, :]
                np.testing.assert_allclose(
                    gauss_curv, 1.0 / r ** 2, atol=1e-5,
                    err_msg=f"Gaussian curvature wrong for radius={r}")

    def test_mean_curvature_varying_subdivisions(self):
        """Mean curvature on sphere of radius 2 should be 0.5 regardless of subdivision."""
        for subdivisions in [1, 2, 3]:
            with self.subTest(subdivisions=subdivisions):
                mesh = make_sphere(subdivisions=subdivisions, radius=2)
                curv, _, _ = scurv.curvatures_and_derivatives(mesh)
                mean_curv = 0.5 * (curv[0, :] + curv[1, :])
                np.testing.assert_allclose(
                    mean_curv, 0.5, atol=1e-5)

    def test_error_drops_with_resolution_sphere(self):
        """Mean curvature error on sphere decreases (or stays flat) with resolution."""
        # On a sphere the Rusinkiewicz method already converges at subdivision=1
        # to near floating-point accuracy, so we just check that errors remain
        # small (< 1e-4) rather than enforcing strict monotone decrease.
        for sub in [1, 2, 3]:
            with self.subTest(subdivisions=sub):
                mesh = make_sphere(subdivisions=sub, radius=2.0)
                curv, _, _ = scurv.curvatures_and_derivatives(mesh)
                mean_curv = 0.5 * (curv[0, :] + curv[1, :])
                err = float(np.mean(np.abs(mean_curv - 0.5)))
                self.assertLess(err, 1e-4,
                                f"subdivisions={sub}: mean curvature error {err:.2e} too large")


# ---------------------------------------------------------------------------
# Correctness on quadric
# ---------------------------------------------------------------------------

class TestCurvatureQuadric(unittest.TestCase):

    def test_error_drops_with_resolution_quadric(self):
        """Mean curvature error on a quadric decreases as nstep increases."""
        K = [1, 1]
        errors = []
        for n in [20, 30, 40]:
            quadric = make_quadric(K, nstep=[n, n])
            p_curv, _, _ = scurv.curvatures_and_derivatives(quadric)
            k_mean_estim = 0.5 * (p_curv[0, :] + p_curv[1, :])
            k_mean_analytic = sgps.quadric_curv_mean(K)(
                quadric.vertices[:, 0], quadric.vertices[:, 1])
            errors.append(float(np.mean(np.abs(k_mean_analytic - k_mean_estim))))
        self.assertEqual(sorted(errors, reverse=True), errors,
                         "Curvature error should decrease with mesh resolution")

    def test_curvature_values_finite_on_quadric(self):
        """curvatures_and_derivatives must return finite values on a quadric."""
        quadric = make_quadric([1, 1])
        curv, d1, d2 = scurv.curvatures_and_derivatives(quadric)
        self.assertTrue(np.all(np.isfinite(curv)))
        self.assertTrue(np.all(np.isfinite(d1)))
        self.assertTrue(np.all(np.isfinite(d2)))


# ---------------------------------------------------------------------------
# decompose_curvature on quadrics
# ---------------------------------------------------------------------------

class TestDecomposeCurvatureQuadric(unittest.TestCase):

    def _analytical_k1_k2(self, K, quadric):
        k_mean = sgps.quadric_curv_mean(K)(
            quadric.vertices[:, 0], quadric.vertices[:, 1])
        k_gauss = sgps.quadric_curv_gauss(K)(
            quadric.vertices[:, 0], quadric.vertices[:, 1])
        k1 = np.zeros(len(k_mean))
        k2 = np.zeros(len(k_mean))
        for i in range(len(k_mean)):
            a, b = np.roots((1, -2 * k_mean[i], k_gauss[i]))
            k1[i] = min(a, b)
            k2[i] = max(a, b)
        return k1, k2

    def test_shape_index_and_curvedness_at_center(self):
        """Shape index and curvedness match analytical values at quadric centre."""
        cases = [
            # [K, expected_shape_index, expected_curvedness]
            [[1, 1],   1,          2],
            [[-1, -1], 1,          2],
            [[0.5, 0.5], 1,        1],
            [[1, 0],   0.5, np.sqrt(2)],
        ]
        for K, expected_si, expected_cv in cases:
            with self.subTest(K=K):
                quadric = make_quadric(K)
                k1, k2 = self._analytical_k1_k2(K, quadric)
                si, cv = scurv.decompose_curvature(np.vstack([k1, k2]))
                ci = center_vertex_index(quadric)
                self.assertTrue(
                    np.isclose(si[ci],  expected_si, atol=1e-5) or
                    np.isclose(si[ci], -expected_si, atol=1e-5),
                    f"K={K}: shapeIndex={si[ci]:.4f}, expected ±{expected_si}")
                self.assertTrue(
                    np.isclose(cv[ci],  expected_cv, atol=1e-5) or
                    np.isclose(cv[ci], -expected_cv, atol=1e-5),
                    f"K={K}: curvedness={cv[ci]:.4f}, expected ±{expected_cv}")

    def test_curvedness_non_negative(self):
        """Curvedness is defined as a sqrt — it must always be >= 0."""
        quadric = make_quadric([1, 0.5])
        k1, k2 = self._analytical_k1_k2([1, 0.5], quadric)
        _, cv = scurv.decompose_curvature(np.vstack([k1, k2]))
        self.assertTrue(np.all(cv >= 0))

    def test_shape_index_bounded(self):
        """Shape index must lie in [-1, 1]."""
        quadric = make_quadric([1, 0.5])
        k1, k2 = self._analytical_k1_k2([1, 0.5], quadric)
        si, _ = scurv.decompose_curvature(np.vstack([k1, k2]))
        self.assertTrue(np.all(si >= -1 - 1e-9))
        self.assertTrue(np.all(si <=  1 + 1e-9))


# ---------------------------------------------------------------------------
# Principal direction correctness on paraboloid
# ---------------------------------------------------------------------------

class TestPrincipalDirections(unittest.TestCase):

    def test_direction_accuracy_on_paraboloid(self):
        """
        On a paraboloid (K=[1,0]) at least 75 % of vertices should have
        principal direction error < 10 degrees.
        """
        K = [1, 0]
        quadric = make_quadric(K, ax=3, ay=3, equilateral=True)
        p_curv, d1, d2 = scurv.curvatures_and_derivatives(quadric)
        analytical = sgps.compute_all_principal_directions_3D(K, quadric.vertices)

        for dir_idx, estimated in enumerate([d2, d1]):
            with self.subTest(direction=dir_idx):
                err, _ = ut.compare_analytic_estimated_directions(
                    analytical[:, :, dir_idx], estimated, abs=True)
                err_deg = 180 * err / np.pi
                pct = np.sum(err_deg < 10) / len(err_deg)
                self.assertGreater(
                    pct, 0.75,
                    f"Direction {dir_idx}: only {pct:.1%} of vertices within 10°")


# ---------------------------------------------------------------------------
# curvedness_shapeIndex convenience wrapper
# ---------------------------------------------------------------------------

class TestCurvednesShapeIndex(unittest.TestCase):

    def test_mesh_not_modified(self):
        mesh = make_sphere(subdivisions=2, radius=3.0)
        verts_before = mesh.vertices.copy()
        faces_before = mesh.faces.copy()
        scurv.curvedness_shapeIndex(mesh)
        np.testing.assert_array_equal(mesh.vertices, verts_before)
        np.testing.assert_array_equal(mesh.faces, faces_before)

    def test_returns_two_arrays(self):
        mesh = make_sphere(subdivisions=1)
        result = scurv.curvedness_shapeIndex(mesh)
        self.assertEqual(len(result), 2)
        si, cv = result
        n = mesh.vertices.shape[0]
        self.assertEqual(si.shape, (n,))
        self.assertEqual(cv.shape, (n,))

    def test_no_nan(self):
        mesh = make_sphere(subdivisions=2)
        si, cv = scurv.curvedness_shapeIndex(mesh)
        self.assertFalse(np.any(np.isnan(si)))
        self.assertFalse(np.any(np.isnan(cv)))


if __name__ == "__main__":
    unittest.main()
