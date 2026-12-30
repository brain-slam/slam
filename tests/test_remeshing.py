"""
Tests for slam/remeshing.py

Coverage
--------
Fix 1  TestNormalizeSphereAssert   : assert replaced by ValueError
Fix 2  TestNormalizeSphereNorm     : row-wise normalisation is correct
Fix 3  TestNormalizeSphereInPlace  : in_place=False does not mutate input

TestNormalizeSphereCoords
  - unit sphere stays unit sphere
  - non-unit sphere scaled to unit sphere
  - off-centre sphere is re-centred
  - non-spherical mesh raises ValueError

TestSphericalInterpolationNN
  - same mesh → identity correspondence
  - same-radius spheres
  - return_distance=True returns tuple
  - distances are non-negative
  - index shape matches n_target_vertices

TestTextureSphericalInterpolationNN
  - 1-D texture interpolated correctly
  - 2-D texture shape preserved
  - same mesh → texture unchanged
  - normalize_spheres=True path runs without error
"""

import unittest

import numpy as np
import trimesh

import slam.remeshing as srem


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _unit_sphere(subdivisions=2):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)


def _sphere(radius=2.0, subdivisions=2):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def _non_spherical():
    """An ellipsoid — vertex norms vary, so spread > SPHERE_CHECK_TOL."""
    # Use generate_parametric_surfaces to create an ellipsoid with a:b ratio 3:1
    import slam.generate_parametric_surfaces as sgps
    return sgps.generate_ellipsoid(a=3, b=1, nstep=20, random_sampling=True)


# ---------------------------------------------------------------------------
# Fix 1 – ValueError instead of bare assert
# ---------------------------------------------------------------------------

class TestNormalizeSphereAssert(unittest.TestCase):

    def test_non_spherical_raises_value_error(self):
        mesh = _non_spherical()
        with self.assertRaises(ValueError):
            srem.normalize_sphere_coords(mesh)

    def test_error_message_informative(self):
        mesh = _non_spherical()
        try:
            srem.normalize_sphere_coords(mesh)
        except ValueError as e:
            self.assertIn("tolerance", str(e).lower())


# ---------------------------------------------------------------------------
# Fix 2 – row-wise normalisation
# ---------------------------------------------------------------------------

class TestNormalizeSphereNorm(unittest.TestCase):

    def test_all_vertices_on_unit_sphere(self):
        """After normalisation every vertex must be at radius 1."""
        mesh = _sphere(radius=3.0)
        normalised = srem.normalize_sphere_coords(mesh)
        norms = np.linalg.norm(normalised.vertices, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_unit_sphere_unchanged(self):
        """Unit sphere should not be rescaled (radius ≤ 1 + tol)."""
        mesh = _unit_sphere()
        verts_before = mesh.vertices.copy()
        result = srem.normalize_sphere_coords(mesh)
        norms = np.linalg.norm(result.vertices, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Fix 3 – in_place=False does not mutate input
# ---------------------------------------------------------------------------

class TestNormalizeSphereInPlace(unittest.TestCase):

    def test_default_does_not_mutate(self):
        """in_place=False (default) must leave the input mesh unchanged."""
        mesh = _sphere(radius=3.0)
        verts_before = mesh.vertices.copy()
        _ = srem.normalize_sphere_coords(mesh, in_place=False)
        np.testing.assert_array_equal(mesh.vertices, verts_before)

    def test_in_place_true_mutates(self):
        """in_place=True must modify the original mesh."""
        mesh = _sphere(radius=3.0)
        verts_before = mesh.vertices.copy()
        result = srem.normalize_sphere_coords(mesh, in_place=True)
        self.assertIs(result, mesh)
        # vertices should now differ from original
        self.assertFalse(np.allclose(mesh.vertices, verts_before))


# ---------------------------------------------------------------------------
# normalize_sphere_coords: further properties
# ---------------------------------------------------------------------------

class TestNormalizeSphereCoords(unittest.TestCase):

    def test_recentered(self):
        """Off-centre sphere is moved so centre of mass ≈ (0, 0, 0)."""
        mesh = _unit_sphere()
        mesh.vertices += np.array([5., 3., -2.])   # shift away from origin
        normalised = srem.normalize_sphere_coords(mesh)
        cm = normalised.center_mass
        np.testing.assert_allclose(cm, [0., 0., 0.], atol=1e-5)

    def test_faces_preserved(self):
        mesh = _sphere(radius=2.0)
        faces_before = mesh.faces.copy()
        normalised = srem.normalize_sphere_coords(mesh)
        np.testing.assert_array_equal(normalised.faces, faces_before)

    def test_custom_tol_accepted(self):
        """A wider tolerance should allow a slightly non-spherical mesh."""
        mesh = _unit_sphere()
        # Slightly deform one vertex
        mesh.vertices[0] *= 1.005
        with self.assertRaises(ValueError):
            srem.normalize_sphere_coords(mesh, tol=0.001)
        # With wider tolerance it should pass
        result = srem.normalize_sphere_coords(mesh, tol=0.01)
        self.assertIsNotNone(result)


# ---------------------------------------------------------------------------
# spherical_interpolation_nearest_neighbor
# ---------------------------------------------------------------------------

class TestSphericalInterpolationNN(unittest.TestCase):

    def test_same_mesh_identity(self):
        """Querying a sphere against itself must return range(n)."""
        mesh = _unit_sphere(subdivisions=1)
        index = srem.spherical_interpolation_nearest_neighbor(mesh, mesh)
        expected = np.arange(mesh.vertices.shape[0])
        np.testing.assert_array_equal(index, expected)

    def test_index_shape(self):
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        index = srem.spherical_interpolation_nearest_neighbor(source, target)
        self.assertEqual(index.shape, (target.vertices.shape[0],))

    def test_index_valid_range(self):
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        index = srem.spherical_interpolation_nearest_neighbor(source, target)
        self.assertTrue(np.all(index >= 0))
        self.assertTrue(np.all(index < source.vertices.shape[0]))

    def test_return_distance_flag(self):
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        result = srem.spherical_interpolation_nearest_neighbor(
            source, target, return_distance=True)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        index, distance = result
        self.assertEqual(distance.shape, (target.vertices.shape[0],))

    def test_distances_non_negative(self):
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        _, distance = srem.spherical_interpolation_nearest_neighbor(
            source, target, return_distance=True)
        self.assertTrue(np.all(distance >= 0))

    def test_same_mesh_distance_zero(self):
        """Self-query distances must be zero."""
        mesh = _unit_sphere(subdivisions=1)
        _, distance = srem.spherical_interpolation_nearest_neighbor(
            mesh, mesh, return_distance=True)
        np.testing.assert_allclose(distance, 0.0, atol=1e-10)

    def test_normalize_spheres_runs(self):
        source = _sphere(radius=2.0, subdivisions=1)
        target = _sphere(radius=2.0, subdivisions=2)
        index = srem.spherical_interpolation_nearest_neighbor(
            source, target, normalize_spheres=True)
        self.assertEqual(index.shape[0], target.vertices.shape[0])


# ---------------------------------------------------------------------------
# texture_spherical_interpolation_nearest_neighbor
# ---------------------------------------------------------------------------

class TestTextureSphericalInterpolationNN(unittest.TestCase):

    def test_same_mesh_texture_identity(self):
        """Resampling a texture onto the same mesh returns the original."""
        mesh = _unit_sphere(subdivisions=1)
        tex = np.arange(mesh.vertices.shape[0], dtype=float)
        result = srem.texture_spherical_interpolation_nearest_neighbor(
            mesh, mesh, tex)
        np.testing.assert_array_equal(result, tex)

    def test_output_shape_1d(self):
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        tex = np.random.default_rng(0).standard_normal(source.vertices.shape[0])
        result = srem.texture_spherical_interpolation_nearest_neighbor(
            source, target, tex)
        self.assertEqual(result.shape, (target.vertices.shape[0],))

    def test_output_shape_2d(self):
        """Multi-channel texture: shape (n_source, k) → (n_target, k)."""
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        tex = np.random.default_rng(1).standard_normal(
            (source.vertices.shape[0], 3))
        result = srem.texture_spherical_interpolation_nearest_neighbor(
            source, target, tex)
        self.assertEqual(result.shape, (target.vertices.shape[0], 3))

    def test_values_from_source(self):
        """Every resampled value must appear in the source texture."""
        source = _unit_sphere(subdivisions=1)
        target = _unit_sphere(subdivisions=2)
        tex = np.arange(source.vertices.shape[0], dtype=float)
        result = srem.texture_spherical_interpolation_nearest_neighbor(
            source, target, tex)
        # All result values must be valid source indices
        self.assertTrue(np.all((result >= 0) & (result < len(tex))))

    def test_normalize_spheres_path(self):
        source = _sphere(radius=2.0, subdivisions=1)
        target = _sphere(radius=2.0, subdivisions=2)
        tex = np.ones(source.vertices.shape[0])
        result = srem.texture_spherical_interpolation_nearest_neighbor(
            source, target, tex, normalize_spheres=True)
        self.assertEqual(result.shape[0], target.vertices.shape[0])
        np.testing.assert_array_equal(result, 1.0)


if __name__ == "__main__":
    unittest.main()
