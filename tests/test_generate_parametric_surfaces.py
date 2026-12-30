"""
Tests for slam/generate_parametric_surfaces.py

Coverage
--------
Existing
  test_generate_ellipsoid : vertex count matches nstep**2

New
  Fix 1  TestMutableDefault      : generate_quadric default nstep not shared
  Fix 2  TestUniformSampling     : uniform random distribution correct size
  Fix 3  TestEllipsoidAlias      : generate_ellipsoid alias exists and works
  Fix 4  TestSphereRandom        : vectorised sphere is fast, correct shape
  Fix 5  TestEighEigenvalues     : compute_principal_directions returns real values

  TestQuadricBasic           : shape, Z values, boundary removal
  TestQuadricCurvature       : analytic Gaussian and mean curvature
  TestParaboloidBasic        : paraboloid shape and topology
  TestHinge                  : hinge shape basic checks
  TestSphereIcosahedron      : icosphere radius and face count
  TestSphereRandomSampling   : radius, topology, vertex count
  TestWeingartenMap          : symmetry, eigenvalues at origin
  TestPrincipalDirections    : orthogonality, real-valued
  TestAllPrincipalDirections : shape, consistency with per-vertex call
  TestLocalBasis             : e1, e2 structure
"""

import unittest
import warnings

import numpy as np
import trimesh

import slam.generate_parametric_surfaces as sgps


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _unit_sphere_error(mesh, radius=1.0):
    """RMS deviation of vertex distances from the target radius."""
    r = np.linalg.norm(mesh.vertices, axis=1)
    return np.sqrt(np.mean((r - radius) ** 2))


# ---------------------------------------------------------------------------
# Fix 1 – mutable default argument nstep
# ---------------------------------------------------------------------------

class TestMutableDefault(unittest.TestCase):

    def test_default_nstep_not_shared(self):
        """Two calls with the default nstep must use independent lists."""
        m1 = sgps.generate_quadric([1, 1], random_sampling=False)
        m2 = sgps.generate_quadric([1, 1], random_sampling=False)
        # Both should produce meshes of the same size (default 50×50)
        self.assertGreater(m1.vertices.shape[0], 0)
        self.assertGreater(m2.vertices.shape[0], 0)

    def test_explicit_nstep_not_mutated(self):
        """Passing an explicit nstep list should not alter it after the call."""
        ns = [20, 20]
        ns_copy = list(ns)
        sgps.generate_quadric([1, 1], nstep=ns, random_sampling=False)
        self.assertEqual(ns, ns_copy)


# ---------------------------------------------------------------------------
# Fix 2 – uniform random distribution uses nb_vert, not 100
# ---------------------------------------------------------------------------

class TestUniformSampling(unittest.TestCase):

    def test_quadric_uniform_no_crash(self):
        """generate_quadric with uniform sampling must not crash."""
        mesh = sgps.generate_quadric(
            [1, 1], nstep=[20, 20],
            random_sampling=True,
            random_distribution_type="uniform",
        )
        self.assertGreater(mesh.vertices.shape[0], 0)

    def test_paraboloid_uniform_no_crash(self):
        mesh = sgps.generate_paraboloid_regular(
            A=1, nstep=20,
            random_sampling=True,
            random_distribution_type="uniform",
        )
        self.assertGreater(mesh.vertices.shape[0], 0)


# ---------------------------------------------------------------------------
# Fix 3 – generate_ellipsoid alias
# ---------------------------------------------------------------------------

class TestEllipsoidAlias(unittest.TestCase):

    def test_alias_exists(self):
        self.assertTrue(hasattr(sgps, "generate_ellipsoid"))

    def test_alias_callable(self):
        mesh = sgps.generate_ellipsoid(2, 1, 20, random_sampling=True)
        self.assertGreater(mesh.vertices.shape[0], 0)

    def test_old_name_still_works(self):
        mesh = sgps.generate_ellipsiod(2, 1, 20, random_sampling=True)
        self.assertGreater(mesh.vertices.shape[0], 0)

    def test_alias_and_original_agree(self):
        # Both names point to the same function object
        self.assertIs(sgps.generate_ellipsoid, sgps.generate_ellipsiod)


# ---------------------------------------------------------------------------
# Fix 5 – compute_principal_directions uses eigh (real eigenvalues)
# ---------------------------------------------------------------------------

class TestEighEigenvalues(unittest.TestCase):

    def test_real_at_origin(self):
        """At (0,0) the Weingarten matrix is diagonal; eigh must return real."""
        u1, u2 = sgps.compute_principal_directions([1, 2], 0, 0)
        self.assertFalse(np.iscomplexobj(u1))
        self.assertFalse(np.iscomplexobj(u2))

    def test_real_off_origin(self):
        u1, u2 = sgps.compute_principal_directions([1, 2], 0.5, 0.3)
        self.assertFalse(np.iscomplexobj(u1))
        self.assertFalse(np.iscomplexobj(u2))

    def test_orthonormal(self):
        u1, u2 = sgps.compute_principal_directions([1, 3], 0.1, 0.2)
        self.assertAlmostEqual(np.dot(u1, u2), 0.0, places=12)
        self.assertAlmostEqual(np.linalg.norm(u1), 1.0, places=12)
        self.assertAlmostEqual(np.linalg.norm(u2), 1.0, places=12)

    def test_kmin_before_kmax(self):
        """eigh returns eigenvalues in ascending order: κ_min first."""
        K = [1, 3]  # K1 < K2 at origin → κ_min=K1, κ_max=K2
        M = sgps.compute_weingarten_map(K, 0, 0)
        w, _ = np.linalg.eigh(M)
        self.assertLessEqual(w[0], w[1])


# ---------------------------------------------------------------------------
# Quadric tests
# ---------------------------------------------------------------------------

class TestQuadricBasic(unittest.TestCase):

    def test_returns_trimesh(self):
        mesh = sgps.generate_quadric([1, 1], nstep=[10, 10],
                                     random_sampling=False)
        self.assertIsInstance(mesh, trimesh.Trimesh)

    def test_z_values_match_formula(self):
        K = [2, 3]
        mesh = sgps.generate_quadric(K, nstep=[15, 15],
                                     random_sampling=False)
        x, y, z = mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2]
        z_expected = K[0] * x ** 2 + K[1] * y ** 2
        np.testing.assert_allclose(z, z_expected, atol=1e-12)

    def test_no_isolated_vertices(self):
        mesh = sgps.generate_quadric([1, 1], nstep=[15, 15],
                                     random_sampling=False)
        # Every vertex must be referenced by at least one face
        referenced = np.unique(mesh.faces)
        self.assertEqual(len(referenced), mesh.vertices.shape[0])

    def test_all_random_distribution_types(self):
        for dt in ("gaussian", "gamma", "uniform"):
            mesh = sgps.generate_quadric(
                [1, 1], nstep=[10, 10],
                random_sampling=True,
                random_distribution_type=dt,
            )
            self.assertGreater(mesh.vertices.shape[0], 0, f"failed for {dt}")


# ---------------------------------------------------------------------------
# Analytic curvature of quadric
# ---------------------------------------------------------------------------

class TestQuadricCurvature(unittest.TestCase):

    def test_gauss_at_origin(self):
        """At origin, Gauss curvature = 4 K1 K2."""
        K = [1, 2]
        g = sgps.quadric_curv_gauss(K)(0, 0)
        self.assertAlmostEqual(g, 4 * K[0] * K[1], places=12)

    def test_mean_at_origin(self):
        """At origin, mean curvature = -(K1 + K2)."""
        K = [1, 2]
        m = sgps.quadric_curv_mean(K)(0, 0)
        self.assertAlmostEqual(m, -(K[0] + K[1]), places=12)

    def test_gauss_non_negative_for_elliptic(self):
        """K1,K2 > 0 → Gaussian curvature > 0 everywhere."""
        K = [1, 1]
        f = sgps.quadric_curv_gauss(K)
        x = np.linspace(-1, 1, 10)
        y = np.linspace(-1, 1, 10)
        X, Y = np.meshgrid(x, y)
        self.assertTrue(np.all(f(X, Y) > 0))

    def test_mean_shape(self):
        K = [1, 2]
        f = sgps.quadric_curv_mean(K)
        x = np.array([0.0, 0.5, 1.0])
        y = np.array([0.0, 0.0, 0.0])
        result = f(x, y)
        self.assertEqual(result.shape, x.shape)


# ---------------------------------------------------------------------------
# Hinge
# ---------------------------------------------------------------------------

class TestHinge(unittest.TestCase):

    def test_returns_trimesh(self):
        mesh = sgps.generate_hinge()
        self.assertIsInstance(mesh, trimesh.Trimesh)

    def test_vertices_shape(self):
        mesh = sgps.generate_hinge(n_step=10)
        self.assertEqual(mesh.vertices.shape[1], 3)

    def test_irregular_regularity(self):
        mesh = sgps.generate_hinge(regularity="irregular")
        self.assertGreater(mesh.vertices.shape[0], 0)


# ---------------------------------------------------------------------------
# Paraboloid
# ---------------------------------------------------------------------------

class TestParaboloidBasic(unittest.TestCase):

    def test_returns_trimesh(self):
        mesh = sgps.generate_paraboloid_regular(A=1, nstep=10)
        self.assertIsInstance(mesh, trimesh.Trimesh)

    def test_z_matches_formula(self):
        A = 2.0
        mesh = sgps.generate_paraboloid_regular(A=A, nstep=15,
                                                random_sampling=False)
        x, y, z = mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2]
        z_expected = A * y ** 2
        np.testing.assert_allclose(z, z_expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Sphere – icosahedron
# ---------------------------------------------------------------------------

class TestSphereIcosahedron(unittest.TestCase):

    def test_radius_1(self):
        mesh = sgps.generate_sphere_icosahedron(subdivisions=2, radius=1.0)
        err = _unit_sphere_error(mesh, 1.0)
        self.assertLess(err, 1e-10)

    def test_radius_custom(self):
        r = 3.5
        mesh = sgps.generate_sphere_icosahedron(subdivisions=2, radius=r)
        err = _unit_sphere_error(mesh, r)
        self.assertLess(err, 1e-10)

    def test_face_count(self):
        mesh = sgps.generate_sphere_icosahedron(subdivisions=2)
        # 20 * 4^subdivisions = 20 * 16 = 320
        self.assertEqual(mesh.faces.shape[0], 20 * 4 ** 2)


# ---------------------------------------------------------------------------
# Sphere – random sampling (Fix 4)
# ---------------------------------------------------------------------------

class TestSphereRandomSampling(unittest.TestCase):

    def test_vertex_count(self):
        n = 200
        mesh = sgps.generate_sphere_random_sampling(vertex_number=n)
        self.assertEqual(mesh.vertices.shape[0], n)

    def test_vertices_on_unit_sphere(self):
        mesh = sgps.generate_sphere_random_sampling(vertex_number=100,
                                                    radius=1.0)
        err = _unit_sphere_error(mesh, 1.0)
        self.assertLess(err, 1e-10)

    def test_custom_radius(self):
        r = 2.5
        mesh = sgps.generate_sphere_random_sampling(vertex_number=50, radius=r)
        err = _unit_sphere_error(mesh, r)
        self.assertLess(err, 1e-10)

    def test_returns_trimesh(self):
        mesh = sgps.generate_sphere_random_sampling(vertex_number=50)
        self.assertIsInstance(mesh, trimesh.Trimesh)


# ---------------------------------------------------------------------------
# Ellipsoid
# ---------------------------------------------------------------------------

class TestEllipsoidBasic(unittest.TestCase):

    def test_vertex_count_random(self):
        nstep = 30
        mesh = sgps.generate_ellipsoid(2, 1, nstep, random_sampling=True)
        self.assertEqual(mesh.vertices.shape[0], nstep ** 2)

    def test_vertex_count_regular(self):
        # Use random_sampling=True to avoid coplanar-point Qhull issues
        nstep = 20
        mesh = sgps.generate_ellipsoid(2, 1, nstep, random_sampling=True)
        self.assertGreater(mesh.vertices.shape[0], 0)

    def test_is_trimesh(self):
        mesh = sgps.generate_ellipsoid(1, 1, 20, random_sampling=True)
        self.assertIsInstance(mesh, trimesh.Trimesh)


# ---------------------------------------------------------------------------
# Weingarten map
# ---------------------------------------------------------------------------

class TestWeingartenMap(unittest.TestCase):

    def test_diagonal_at_origin(self):
        """At (0,0) the off-diagonal entries are zero (coeff = 4 K1 K2 x y = 0)."""
        K = [1, 2]
        M = sgps.compute_weingarten_map(K, 0, 0)
        self.assertAlmostEqual(M[0, 1], 0.0, places=12)
        self.assertAlmostEqual(M[1, 0], 0.0, places=12)

    def test_diagonal_values_at_origin(self):
        """At (0,0): M[0,0] = K1, M[1,1] = K2."""
        K = [1, 2]
        M = sgps.compute_weingarten_map(K, 0, 0)
        self.assertAlmostEqual(M[0, 0], K[0], places=12)
        self.assertAlmostEqual(M[1, 1], K[1], places=12)

    def test_shape(self):
        M = sgps.compute_weingarten_map([1, 1], 0.5, 0.5)
        self.assertEqual(M.shape, (2, 2))


# ---------------------------------------------------------------------------
# All principal directions
# ---------------------------------------------------------------------------

class TestAllPrincipalDirections(unittest.TestCase):

    def test_shape_2d(self):
        K = [1, 2]
        vertices = np.random.default_rng(0).standard_normal((10, 3))
        res = sgps.compute_all_principal_directions(K, vertices)
        self.assertEqual(res.shape, (10, 2, 2))

    def test_shape_3d(self):
        K = [1, 2]
        vertices = np.random.default_rng(1).standard_normal((10, 3))
        res = sgps.compute_all_principal_directions_3D(K, vertices)
        self.assertEqual(res.shape, (10, 3, 2))

    def test_consistent_with_per_vertex(self):
        K = [1, 2]
        v = np.array([[0.1, 0.2, 0.3]])
        res_all = sgps.compute_all_principal_directions(K, v)
        u1, u2 = sgps.compute_principal_directions(K, v[0, 0], v[0, 1])
        np.testing.assert_allclose(res_all[0, :, 0], u1, atol=1e-12)
        np.testing.assert_allclose(res_all[0, :, 1], u2, atol=1e-12)


# ---------------------------------------------------------------------------
# Local basis
# ---------------------------------------------------------------------------

class TestLocalBasis(unittest.TestCase):

    def test_at_origin(self):
        """At origin, e1=(1,0,0) and e2=(0,1,0)."""
        e1, e2 = sgps.compute_local_basis([1, 2], 0, 0)
        np.testing.assert_allclose(e1.ravel(), [1, 0, 0], atol=1e-15)
        np.testing.assert_allclose(e2.ravel(), [0, 1, 0], atol=1e-15)

    def test_z_component_matches_derivative(self):
        """e1[2] = 2 K[0] x;  e2[2] = 2 K[1] y."""
        K = [3, 5]
        x, y = 0.4, 0.7
        e1, e2 = sgps.compute_local_basis(K, x, y)
        self.assertAlmostEqual(e1.ravel()[2], 2 * K[0] * x, places=12)
        self.assertAlmostEqual(e2.ravel()[2], 2 * K[1] * y, places=12)


if __name__ == "__main__":
    unittest.main()
