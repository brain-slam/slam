"""
Tests for slam/mapping.py

Coverage
--------
Fix 2  TestUnknownMappingType    : ValueError for bad mapping_type
Fix 3  TestReturnTypes           : consistent return type for all mapping_types
Fix 4  TestNoPrint               : disk_conformal_mapping produces no stdout
Fix 5  TestStereoVectorised      : stereo_projection output matches loop formula
Fix 6  TestStereoPoleWarning     : RuntimeWarning at north-pole vertex
Fix 7  TestLgmresInfo            : (integration; solver normally converges)

TestSphericalMappingLaplacian    : faces preserved, vertices on unit sphere
TestSphericalMappingRefinement   : conformal / authalic / combined run correctly
TestDiskConformalMapping         : faces preserved, boundary on unit circle, z=0
TestMoebiusTransformation        : identity transform, inversion, z preserved
TestStereoRoundTrip              : stereo ∘ inverse_stereo ≈ identity
TestStereoProjectionProperties   : southern hemisphere maps to disk, z=h
TestInverseStereoProjectionProps : all vertices on unit sphere after inversion
"""

import io
import sys
import unittest
import warnings

import numpy as np
import trimesh

import slam.generate_parametric_surfaces as sgps
import slam.mapping as smap
import slam.topology as stop


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _icosphere(subdivisions=2, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def _open_mesh():
    """Small open (disk-topology) quadric mesh."""
    K = [-1, -1]
    return sgps.generate_quadric(K, nstep=[5, 5], random_sampling=False)


# ---------------------------------------------------------------------------
# Fix 2 – ValueError for unknown mapping_type
# ---------------------------------------------------------------------------

class TestUnknownMappingType(unittest.TestCase):

    def test_raises_value_error(self):
        mesh = _icosphere()
        with self.assertRaises(ValueError):
            smap.spherical_mapping(mesh, mapping_type="bad_type")

    def test_error_message_contains_type(self):
        mesh = _icosphere()
        with self.assertRaises(ValueError) as cm:
            smap.spherical_mapping(mesh, mapping_type="bad_type")
        self.assertIn("bad_type", str(cm.exception))


# ---------------------------------------------------------------------------
# Fix 3 – return types
# ---------------------------------------------------------------------------

class TestReturnTypes(unittest.TestCase):

    def test_laplacian_eigenvectors_returns_trimesh(self):
        mesh = _icosphere()
        result = smap.spherical_mapping(mesh, mapping_type="laplacian_eigenvectors")
        self.assertIsInstance(result, trimesh.Trimesh)

    def test_conformal_returns_tuple(self):
        mesh = _icosphere()
        result = smap.spherical_mapping(mesh, mapping_type="conformal",
                                        nb_it=5, dt=0.01)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], trimesh.Trimesh)
        self.assertIsInstance(result[1], list)

    def test_authalic_returns_tuple(self):
        mesh = _icosphere()
        result = smap.spherical_mapping(mesh, mapping_type="authalic",
                                        nb_it=5, dt=0.01)
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[0], trimesh.Trimesh)

    def test_combined_returns_tuple(self):
        mesh = _icosphere()
        result = smap.spherical_mapping(mesh, mapping_type="combined",
                                        nb_it=5, dt=0.01)
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[0], trimesh.Trimesh)


# ---------------------------------------------------------------------------
# Fix 4 – no stdout from disk_conformal_mapping
# ---------------------------------------------------------------------------

class TestNoPrint(unittest.TestCase):

    def test_no_stdout(self):
        mesh = _open_mesh()
        old, sys.stdout = sys.stdout, io.StringIO()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                smap.disk_conformal_mapping(mesh)
            out = sys.stdout.getvalue()
        finally:
            sys.stdout = old
        self.assertEqual(out, "")


# ---------------------------------------------------------------------------
# Fix 5 – stereo_projection vectorised output matches formula
# ---------------------------------------------------------------------------

class TestStereoVectorised(unittest.TestCase):

    def test_matches_loop_formula(self):
        """Vectorised result equals the original per-vertex loop formula."""
        mesh = _icosphere(subdivisions=1)
        # Remove north-pole vertices to avoid singularity
        mask = mesh.vertices[:, 2] < 0.99
        verts = mesh.vertices[mask]
        faces_flat = np.isin(mesh.faces, np.where(mask)[0])
        # Build a small mesh from southern-hemisphere vertices only
        sub = trimesh.Trimesh(vertices=verts,
                              faces=np.zeros((0, 3), dtype=int), process=False)
        h = -1.0

        # Vectorised (new code)
        result = smap.stereo_projection(sub, h=h, invert=False)
        v_new = result.vertices

        # Reference loop
        v_ref = verts.copy()
        for i, vert in enumerate(verts):
            denom = 1.0 - vert[2]
            v_ref[i, 0] = (-h + 1) * vert[0] / denom
            v_ref[i, 1] = (-h + 1) * vert[1] / denom
            v_ref[i, 2] = h

        np.testing.assert_allclose(v_new, v_ref, atol=1e-12)


# ---------------------------------------------------------------------------
# Fix 6 – RuntimeWarning at north pole
# ---------------------------------------------------------------------------

class TestStereoPoleWarning(unittest.TestCase):

    def _mesh_with_north_pole(self):
        """Small mesh that includes the north pole vertex (0,0,1)."""
        verts = np.array([
            [0.0, 0.0, 1.0],   # north pole
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ])
        faces = np.array([[1, 2, 0], [2, 3, 0], [3, 1, 0]])
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def test_emits_runtime_warning(self):
        mesh = self._mesh_with_north_pole()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            smap.stereo_projection(mesh, h=-1, invert=False)
        cats = [x.category for x in w]
        self.assertIn(RuntimeWarning, cats)

    def test_no_crash(self):
        mesh = self._mesh_with_north_pole()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = smap.stereo_projection(mesh, h=-1, invert=False)
        self.assertIsInstance(result, trimesh.Trimesh)


# ---------------------------------------------------------------------------
# Spherical mapping – laplacian eigenvectors
# ---------------------------------------------------------------------------

class TestSphericalMappingLaplacian(unittest.TestCase):

    def test_faces_preserved(self):
        mesh = _icosphere()
        sphere = smap.spherical_mapping(mesh, mapping_type="laplacian_eigenvectors")
        np.testing.assert_array_equal(sphere.faces, mesh.faces)

    def test_vertices_on_unit_sphere(self):
        mesh = _icosphere()
        sphere = smap.spherical_mapping(mesh, mapping_type="laplacian_eigenvectors")
        radii = np.linalg.norm(sphere.vertices, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=1e-12)

    def test_n_vertices_preserved(self):
        mesh = _icosphere()
        sphere = smap.spherical_mapping(mesh, mapping_type="laplacian_eigenvectors")
        self.assertEqual(sphere.vertices.shape[0], mesh.vertices.shape[0])


# ---------------------------------------------------------------------------
# Spherical mapping – refinement methods
# ---------------------------------------------------------------------------

class TestSphericalMappingRefinement(unittest.TestCase):

    def _run(self, mapping_type, nb_it=5):
        mesh = _icosphere(subdivisions=1)
        sphere, evol = smap.spherical_mapping(
            mesh, mapping_type=mapping_type, nb_it=nb_it, dt=0.001)
        return sphere, evol

    def test_conformal_faces_preserved(self):
        mesh = _icosphere(subdivisions=1)
        sphere, _ = smap.spherical_mapping(mesh, mapping_type="conformal",
                                           nb_it=5, dt=0.001)
        np.testing.assert_array_equal(sphere.faces, mesh.faces)

    def test_conformal_vertices_on_sphere(self):
        sphere, _ = self._run("conformal")
        radii = np.linalg.norm(sphere.vertices, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=1e-10)

    def test_authalic_vertices_on_sphere(self):
        sphere, _ = self._run("authalic")
        radii = np.linalg.norm(sphere.vertices, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=1e-10)

    def test_combined_vertices_on_sphere(self):
        sphere, _ = self._run("combined")
        radii = np.linalg.norm(sphere.vertices, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=1e-10)

    def test_evol_is_list(self):
        _, evol = self._run("conformal", nb_it=10)
        self.assertIsInstance(evol, list)
        self.assertGreater(len(evol), 0)
        self.assertEqual(len(evol[0]), 3)  # [angle, area, edge]


# ---------------------------------------------------------------------------
# Disk conformal mapping
# ---------------------------------------------------------------------------

class TestDiskConformalMapping(unittest.TestCase):

    def setUp(self):
        self.mesh = _open_mesh()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.disk = smap.disk_conformal_mapping(self.mesh)

    def test_faces_preserved(self):
        np.testing.assert_array_equal(self.disk.faces, self.mesh.faces)

    def test_z_coordinates_zero(self):
        np.testing.assert_allclose(self.disk.vertices[:, 2], 0.0, atol=1e-10)

    def test_n_vertices_preserved(self):
        self.assertEqual(self.disk.vertices.shape[0],
                         self.mesh.vertices.shape[0])

    def test_boundary_on_unit_circle(self):
        """Boundary vertices must lie on the unit circle."""
        boundary = stop.mesh_boundary(self.mesh)[0]
        x = self.disk.vertices[boundary, 0]
        y = self.disk.vertices[boundary, 1]
        radii = np.sqrt(x ** 2 + y ** 2)
        np.testing.assert_allclose(radii, 1.0, atol=1e-6)

    def test_returns_trimesh(self):
        self.assertIsInstance(self.disk, trimesh.Trimesh)


# ---------------------------------------------------------------------------
# Möbius transformation
# ---------------------------------------------------------------------------

class TestMoebiusTransformation(unittest.TestCase):

    def _flat_mesh(self):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                          [1, 1, 0]], dtype=float)
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    def test_identity_transform(self):
        """f(z) = (1*z + 0)/(0*z + 1) = z leaves mesh unchanged."""
        mesh = self._flat_mesh()
        result = smap.moebius_transformation(1+0j, 0+0j, 0+0j, 1+0j, mesh)
        np.testing.assert_allclose(result.vertices, mesh.vertices, atol=1e-14)

    def test_z_coordinate_preserved(self):
        """Möbius transformation preserves the z coordinate."""
        mesh = self._flat_mesh()
        result = smap.moebius_transformation(2+0j, 1+0j, 0+0j, 1+0j, mesh)
        np.testing.assert_allclose(
            result.vertices[:, 2], mesh.vertices[:, 2], atol=1e-14)

    def test_faces_preserved(self):
        mesh = self._flat_mesh()
        result = smap.moebius_transformation(1+1j, 0+0j, 0+0j, 1+0j, mesh)
        np.testing.assert_array_equal(result.faces, mesh.faces)

    def test_inversion_z_equals_neg_1_over_z(self):
        """f(z) = -1/z applied twice returns the original mesh."""
        mesh = self._flat_mesh()
        # Avoid z=0 vertex
        mesh.vertices[0] = [0.1, 0.1, 0]
        once = smap.moebius_transformation(0+0j, -1+0j, 1+0j, 0+0j, mesh)
        twice = smap.moebius_transformation(0+0j, -1+0j, 1+0j, 0+0j, once)
        np.testing.assert_allclose(twice.vertices, mesh.vertices, atol=1e-12)


# ---------------------------------------------------------------------------
# Stereo + inverse stereo round-trip
# ---------------------------------------------------------------------------

class TestStereoRoundTrip(unittest.TestCase):

    def test_round_trip_southern_hemisphere(self):
        """stereo_projection ∘ inverse_stereo_projection ≈ identity."""
        # Use only southern-hemisphere vertices to avoid north-pole singularity
        sphere = _icosphere(subdivisions=1)
        south = sphere.vertices[:, 2] < 0.9
        verts = sphere.vertices[south]
        sub = trimesh.Trimesh(
            vertices=verts, faces=np.zeros((0, 3), dtype=int), process=False)

        h = -1.0
        plane = smap.stereo_projection(sub, h=h, invert=False)
        back = smap.inverse_stereo_projection(plane, h=h, invert=False)

        np.testing.assert_allclose(back.vertices, verts, atol=1e-10)

    def test_inverse_stereo_on_unit_sphere(self):
        """After inverse projection all vertices should be on the unit sphere."""
        sphere = _icosphere(subdivisions=1)
        south_mask = sphere.vertices[:, 2] < 0.9
        verts = sphere.vertices[south_mask]
        sub = trimesh.Trimesh(vertices=verts,
                              faces=np.zeros((0, 3), dtype=int), process=False)
        plane = smap.stereo_projection(sub, h=-1.0, invert=False)
        back = smap.inverse_stereo_projection(plane, h=-1.0, invert=False)
        radii = np.linalg.norm(back.vertices, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=1e-10)


class TestStereoProjectionProperties(unittest.TestCase):

    def test_z_coordinate_equals_h(self):
        sphere = _icosphere(subdivisions=1)
        south_mask = sphere.vertices[:, 2] < 0.9
        verts = sphere.vertices[south_mask]
        sub = trimesh.Trimesh(vertices=verts,
                              faces=np.zeros((0, 3), dtype=int), process=False)
        h = -0.5
        plane = smap.stereo_projection(sub, h=h, invert=False)
        np.testing.assert_allclose(plane.vertices[:, 2], h, atol=1e-12)

    def test_faces_preserved(self):
        mesh = _icosphere(subdivisions=1)
        # Build a mesh using only southern hemisphere vertices for safety
        south_idx = np.where(mesh.vertices[:, 2] < 0)[0]
        faces_ok = np.all(np.isin(mesh.faces, south_idx), axis=1)
        sub = trimesh.Trimesh(
            vertices=mesh.vertices, faces=mesh.faces[faces_ok], process=False)
        sub.remove_unreferenced_vertices()
        plane = smap.stereo_projection(sub, h=-1, invert=False)
        np.testing.assert_array_equal(plane.faces, sub.faces)


if __name__ == "__main__":
    unittest.main()
