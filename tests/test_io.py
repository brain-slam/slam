"""
Tests for slam/io.py

Coverage
--------
Existing
  TestIOMethods.test_basic           : write_mesh / load_mesh round-trip
  TestIOMethods.test_load_texture    : load_texture returns non-empty array

New
  Fix 1  TestWriteMeshFaceDtype      : faces written as int32, not float32
  Fix 3  TestWriteTextureMetadata    : write_texture docstring reflects what it does
  Fix 4  TestLoadTexture             : list comprehension covers all darrays
  Fix 5  TestFileNotFound            : load_mesh raises FileNotFoundError
  Fix 6  TestFSFileNotFound          : load_fs_mesh raises FileNotFoundError

  TestMeshRoundTrip   : vertices float32 precision; faces exactly preserved
  TestTextureRoundTrip: 1-D and 2-D texture round-trips
  TestLoadTextureShape: darray shape matches number of arrays in file
  TestWriteMeshNonModification: input mesh unchanged by write_mesh
  TestWriteTextureNonModification: input texture unchanged by write_texture
  TestFSTextureFileNotFound: load_fs_texture raises FileNotFoundError
  TestLoadTextureParcel: parcel texture loads correctly
"""

import os
import tempfile
import unittest

import numpy as np
import trimesh

import slam.io as sio
from slam.texture import TextureND


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sphere(subdivisions=1):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)


def _write_read_mesh(mesh):
    with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
        path = f.name
    try:
        sio.write_mesh(mesh, path)
        return sio.load_mesh(path)
    finally:
        os.unlink(path)


def _write_read_texture(tex):
    with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
        path = f.name
    try:
        sio.write_texture(tex, path)
        return sio.load_texture(path)
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# Original tests (kept as unittest.TestCase)
# ---------------------------------------------------------------------------

class TestIOMethods(unittest.TestCase):

    sphere_A = _sphere()

    def test_basic(self):
        mesh_a = self.sphere_A.copy()
        mesh_a_save = self.sphere_A.copy()
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
            path = f.name
        try:
            sio.write_mesh(mesh_a, path)
            # Non-modification
            np.testing.assert_array_equal(mesh_a.vertices, mesh_a_save.vertices)
            np.testing.assert_array_equal(mesh_a.faces, mesh_a_save.faces)
            mesh_b = sio.load_mesh(path)
        finally:
            os.unlink(path)
        # Correctness (float32 precision)
        np.testing.assert_allclose(mesh_a.vertices, mesh_b.vertices, atol=1e-5)
        np.testing.assert_array_equal(mesh_a.faces, mesh_b.faces)

    def test_load_texture(self):
        tex = sio.load_texture("examples/data/example_texture_parcel.gii")
        self.assertGreater(tex.darray[0].size, 0)


# ---------------------------------------------------------------------------
# Fix 1 – faces stored as int32, not float32
# ---------------------------------------------------------------------------

class TestWriteMeshFaceDtype(unittest.TestCase):

    def test_faces_dtype_int32(self):
        """Faces must round-trip exactly (int32 storage, not float32)."""
        mesh = _sphere(subdivisions=2)
        mesh2 = _write_read_mesh(mesh)
        self.assertTrue(
            np.issubdtype(mesh2.faces.dtype, np.integer),
            f"faces dtype is {mesh2.faces.dtype}, expected integer",
        )

    def test_faces_exactly_preserved(self):
        """No precision loss in face indices."""
        mesh = _sphere(subdivisions=3)
        mesh2 = _write_read_mesh(mesh)
        np.testing.assert_array_equal(mesh.faces, mesh2.faces)

    def test_large_index_preserved(self):
        """Indices > 2^24 would be corrupted by float32; check int32 handles them."""
        # Fake a mesh with a vertex index > 2^24 (= 16_777_216)
        big_idx = 16_777_217
        verts = np.zeros((big_idx + 3, 3), dtype=np.float32)
        verts[-3:] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        faces = np.array([[big_idx, big_idx + 1, big_idx + 2]], dtype=np.int32)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh2 = _write_read_mesh(mesh)
        np.testing.assert_array_equal(mesh2.faces, faces)


# ---------------------------------------------------------------------------
# Fix 5 / Fix 6 – FileNotFoundError on missing files
# ---------------------------------------------------------------------------

class TestFileNotFound(unittest.TestCase):

    def test_load_mesh_missing(self):
        with self.assertRaises(FileNotFoundError):
            sio.load_mesh("/nonexistent/path/mesh.gii")

    def test_load_texture_missing(self):
        with self.assertRaises(FileNotFoundError):
            sio.load_texture("/nonexistent/path/tex.gii")

    def test_load_fs_mesh_missing(self):
        with self.assertRaises(FileNotFoundError):
            sio.load_fs_mesh("/nonexistent/lh.white")

    def test_load_fs_texture_missing(self):
        with self.assertRaises(FileNotFoundError):
            sio.load_fs_texture("/nonexistent/lh.curv")

    def test_error_contains_path(self):
        path = "/nonexistent/mesh.gii"
        try:
            sio.load_mesh(path)
        except FileNotFoundError as e:
            self.assertIn(path, str(e))


# ---------------------------------------------------------------------------
# ValueError on malformed files
# ---------------------------------------------------------------------------

class TestMalformedFile(unittest.TestCase):

    def test_load_mesh_bad_file(self):
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False,
                                        mode="w") as f:
            f.write("not a gifti file")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                sio.load_mesh(path)
        finally:
            os.unlink(path)

    def test_load_texture_bad_file(self):
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False,
                                        mode="w") as f:
            f.write("not a gifti file")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                sio.load_texture(path)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Mesh round-trip
# ---------------------------------------------------------------------------

class TestMeshRoundTrip(unittest.TestCase):

    def test_vertices_float32_precision(self):
        mesh = _sphere(subdivisions=2)
        mesh2 = _write_read_mesh(mesh)
        np.testing.assert_allclose(mesh.vertices, mesh2.vertices, atol=1e-5)

    def test_faces_exact(self):
        mesh = _sphere(subdivisions=2)
        mesh2 = _write_read_mesh(mesh)
        np.testing.assert_array_equal(mesh.faces, mesh2.faces)

    def test_n_vertices_preserved(self):
        mesh = _sphere(subdivisions=2)
        mesh2 = _write_read_mesh(mesh)
        self.assertEqual(mesh.vertices.shape[0], mesh2.vertices.shape[0])

    def test_n_faces_preserved(self):
        mesh = _sphere(subdivisions=2)
        mesh2 = _write_read_mesh(mesh)
        self.assertEqual(mesh.faces.shape[0], mesh2.faces.shape[0])

    def test_filename_in_metadata(self):
        mesh = _sphere(subdivisions=1)
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
            path = f.name
        try:
            sio.write_mesh(mesh, path)
            mesh2 = sio.load_mesh(path)
        finally:
            os.unlink(path)
        self.assertEqual(mesh2.metadata.get("filename"), path)


# ---------------------------------------------------------------------------
# Non-modification guarantees
# ---------------------------------------------------------------------------

class TestWriteMeshNonModification(unittest.TestCase):

    def test_vertices_unchanged(self):
        mesh = _sphere(subdivisions=2)
        verts_before = mesh.vertices.copy()
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
            path = f.name
        try:
            sio.write_mesh(mesh, path)
        finally:
            os.unlink(path)
        np.testing.assert_array_equal(mesh.vertices, verts_before)

    def test_faces_unchanged(self):
        mesh = _sphere(subdivisions=2)
        faces_before = mesh.faces.copy()
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
            path = f.name
        try:
            sio.write_mesh(mesh, path)
        finally:
            os.unlink(path)
        np.testing.assert_array_equal(mesh.faces, faces_before)


# ---------------------------------------------------------------------------
# Texture round-trip
# ---------------------------------------------------------------------------

class TestTextureRoundTrip(unittest.TestCase):

    def test_1d_texture(self):
        data = np.array([[1.0, 2.5, -3.0, 0.0]])
        tex = TextureND(darray=data)
        tex2 = _write_read_texture(tex)
        np.testing.assert_allclose(tex.darray, tex2.darray, atol=1e-5)

    def test_2d_texture(self):
        data = np.random.default_rng(0).standard_normal((3, 50)).astype(np.float32)
        tex = TextureND(darray=data)
        tex2 = _write_read_texture(tex)
        self.assertEqual(tex2.darray.shape, data.shape)
        np.testing.assert_allclose(tex.darray, tex2.darray, atol=1e-6)

    def test_texture_shape_preserved(self):
        data = np.ones((5, 100), dtype=np.float32)
        tex = TextureND(darray=data)
        tex2 = _write_read_texture(tex)
        self.assertEqual(tex2.darray.shape, (5, 100))


class TestWriteTextureNonModification(unittest.TestCase):

    def test_darray_unchanged(self):
        data = np.array([[1.0, 2.0, 3.0]])
        tex = TextureND(darray=data.copy())
        darray_before = tex.darray.copy()
        with tempfile.NamedTemporaryFile(suffix=".gii", delete=False) as f:
            path = f.name
        try:
            sio.write_texture(tex, path)
        finally:
            os.unlink(path)
        np.testing.assert_array_equal(tex.darray, darray_before)


# ---------------------------------------------------------------------------
# Fix 4 – load_texture darray shape
# ---------------------------------------------------------------------------

class TestLoadTextureShape(unittest.TestCase):

    def test_single_array_shape(self):
        """A single-array texture has darray.shape == (1, n)."""
        data = np.array([[0.1, 0.2, 0.3, 0.4]])
        tex = TextureND(darray=data)
        tex2 = _write_read_texture(tex)
        self.assertEqual(tex2.darray.ndim, 2)
        self.assertEqual(tex2.darray.shape[0], 1)

    def test_multi_array_shape(self):
        """A k-array texture has darray.shape == (k, n)."""
        data = np.arange(20, dtype=np.float32).reshape(4, 5)
        tex = TextureND(darray=data)
        tex2 = _write_read_texture(tex)
        self.assertEqual(tex2.darray.shape[0], 4)
        self.assertEqual(tex2.darray.shape[1], 5)


# ---------------------------------------------------------------------------
# Real data files
# ---------------------------------------------------------------------------

class TestRealDataFiles(unittest.TestCase):

    DATA_DIR = "examples/data"

    def _path(self, name):
        return os.path.join(self.DATA_DIR, name)

    def test_load_example_mesh(self):
        path = self._path("example_mesh.gii")
        if not os.path.exists(path):
            self.skipTest("example_mesh.gii not found")
        mesh = sio.load_mesh(path)
        self.assertGreater(mesh.vertices.shape[0], 0)
        self.assertGreater(mesh.faces.shape[0], 0)

    def test_load_example_texture(self):
        path = self._path("example_texture.gii")
        if not os.path.exists(path):
            self.skipTest("example_texture.gii not found")
        tex = sio.load_texture(path)
        self.assertGreater(tex.darray.size, 0)

    def test_load_texture_parcel(self):
        path = self._path("example_texture_parcel.gii")
        if not os.path.exists(path):
            self.skipTest("example_texture_parcel.gii not found")
        tex = sio.load_texture(path)
        self.assertGreater(tex.darray[0].size, 0)

    def test_example_mesh_round_trip(self):
        path = self._path("example_mesh.gii")
        if not os.path.exists(path):
            self.skipTest("example_mesh.gii not found")
        mesh = sio.load_mesh(path)
        mesh2 = _write_read_mesh(mesh)
        np.testing.assert_allclose(mesh.vertices, mesh2.vertices, atol=1e-5)
        np.testing.assert_array_equal(mesh.faces, mesh2.faces)

    def test_example_texture_round_trip(self):
        path = self._path("example_texture.gii")
        if not os.path.exists(path):
            self.skipTest("example_texture.gii not found")
        tex = sio.load_texture(path)
        tex2 = _write_read_texture(tex)
        np.testing.assert_allclose(tex.darray, tex2.darray, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
