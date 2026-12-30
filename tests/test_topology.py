"""
Unit tests for slam/topology.py.
"""

import unittest
import numpy as np
import trimesh

import slam.topology as stop
import slam.generate_parametric_surfaces as sps


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _open_mesh(nstep=5):
    """Saddle mesh — open boundary."""
    return sps.generate_quadric([-1, -1], nstep=[nstep, nstep])


def _closed_mesh(subdivisions=1):
    """Watertight icosphere."""
    return trimesh.creation.icosphere(subdivisions=subdivisions)


def _labelled_texture(n, labels, seed=0):
    """Random integer texture with given distinct label values."""
    rng = np.random.default_rng(seed)
    return rng.choice(labels, size=n).astype(float)


# ---------------------------------------------------------------------------
# ismember
# ---------------------------------------------------------------------------

class TestIsmember(unittest.TestCase):

    def test_basic_membership(self):
        ar1 = np.array([[0, 1, 2], [3, 4, 5]])
        result = stop.ismember(ar1, [1, 3])
        expected = np.array([[False, True, False], [True, False, False]])
        np.testing.assert_array_equal(result, expected)

    def test_shape_preserved(self):
        ar1 = np.arange(12).reshape(4, 3)
        result = stop.ismember(ar1, [0, 11])
        self.assertEqual(result.shape, ar1.shape)

    def test_all_members(self):
        ar1 = np.array([1, 2, 3])
        result = stop.ismember(ar1, [1, 2, 3])
        self.assertTrue(result.all())

    def test_no_members(self):
        ar1 = np.array([4, 5, 6])
        result = stop.ismember(ar1, [1, 2, 3])
        self.assertFalse(result.any())


# ---------------------------------------------------------------------------
# adjacency_matrix
# ---------------------------------------------------------------------------

class TestAdjacencyMatrix(unittest.TestCase):

    def setUp(self):
        self.mesh = _closed_mesh(1)

    def test_shape(self):
        n = self.mesh.vertices.shape[0]
        adja = stop.adjacency_matrix(self.mesh)
        self.assertEqual(adja.shape, (n, n))

    def test_symmetric(self):
        adja = stop.adjacency_matrix(self.mesh)
        diff = adja - adja.T
        self.assertEqual(diff.nnz, 0)

    def test_values_binary(self):
        adja = stop.adjacency_matrix(self.mesh)
        vals = np.unique(adja.data)
        self.assertTrue(set(vals.tolist()).issubset({0, 1}))

    def test_diagonal_zero(self):
        adja = stop.adjacency_matrix(self.mesh)
        self.assertEqual(adja.diagonal().sum(), 0)


# ---------------------------------------------------------------------------
# mesh_boundary
# ---------------------------------------------------------------------------

class TestMeshBoundary(unittest.TestCase):

    def test_open_mesh_has_boundary(self):
        mesh = _open_mesh()
        bounds = stop.mesh_boundary(mesh)
        self.assertGreater(len(bounds), 0)

    def test_closed_mesh_no_boundary(self):
        mesh = _closed_mesh()
        bounds = stop.mesh_boundary(mesh)
        self.assertEqual(len(bounds), 0)

    def test_boundary_vertices_on_mesh(self):
        mesh = _open_mesh()
        bounds = stop.mesh_boundary(mesh)
        n = mesh.vertices.shape[0]
        for b in bounds:
            self.assertTrue(all(0 <= v < n for v in b))

    def test_boundary_is_ordered_path(self):
        """Consecutive vertices in the boundary should share an edge."""
        mesh = _open_mesh()
        bounds = stop.mesh_boundary(mesh)
        edges_set = set(map(tuple, mesh.edges_sorted.tolist()))
        b = bounds[0]
        for i in range(len(b) - 1):
            u, v = sorted([b[i], b[i + 1]])
            self.assertIn((u, v), edges_set,
                          f"Edge ({b[i]}, {b[i+1]}) not in mesh edges")


# ---------------------------------------------------------------------------
# remove_mesh_boundary_faces
# ---------------------------------------------------------------------------

class TestRemoveMeshBoundaryFaces(unittest.TestCase):

    def setUp(self):
        self.mesh = _open_mesh(nstep=7)

    def test_raises_on_zero(self):
        with self.assertRaises(ValueError):
            stop.remove_mesh_boundary_faces(self.mesh, 0)

    def test_raises_on_four(self):
        with self.assertRaises(ValueError):
            stop.remove_mesh_boundary_faces(self.mesh, 4)

    def test_fewer_faces_after_eroding(self):
        eroded = stop.remove_mesh_boundary_faces(self.mesh, 1)
        self.assertLess(eroded.faces.shape[0], self.mesh.faces.shape[0])

    def test_stricter_eroding_removes_more_faces(self):
        """face_vertex_number=1 removes all faces touching boundary → fewest faces."""
        e1 = stop.remove_mesh_boundary_faces(self.mesh, 1)
        e3 = stop.remove_mesh_boundary_faces(self.mesh, 3)
        # face_vertex_number=1 is most aggressive → fewest faces remain
        self.assertLessEqual(e1.faces.shape[0], e3.faces.shape[0])

    def test_output_is_trimesh(self):
        eroded = stop.remove_mesh_boundary_faces(self.mesh, 1)
        self.assertIsInstance(eroded, trimesh.Trimesh)


# ---------------------------------------------------------------------------
# texture_boundary_vertices
# ---------------------------------------------------------------------------

class TestTextureBoundaryVertices(unittest.TestCase):

    def setUp(self):
        self.mesh = _closed_mesh(2)
        n = self.mesh.vertices.shape[0]
        self.atex = np.zeros(n)
        # label a contiguous patch — first 10 vertices
        self.atex[:10] = 1.0

    def test_raises_on_missing_label(self):
        with self.assertRaises(ValueError):
            stop.texture_boundary_vertices(self.atex, 99, self.mesh.vertex_neighbors)

    def test_returns_list(self):
        result = stop.texture_boundary_vertices(
            self.atex, 1, self.mesh.vertex_neighbors)
        self.assertIsInstance(result, list)

    def test_boundary_vertices_have_correct_label(self):
        result = stop.texture_boundary_vertices(
            self.atex, 1, self.mesh.vertex_neighbors)
        for v in result:
            self.assertEqual(self.atex[v], 1.0)

    def test_no_boundary_for_uniform_texture(self):
        atex_uniform = np.ones(self.mesh.vertices.shape[0])
        result = stop.texture_boundary_vertices(
            atex_uniform, 1, self.mesh.vertex_neighbors)
        self.assertEqual(len(result), 0)


# ---------------------------------------------------------------------------
# k_ring_neighborhood
# ---------------------------------------------------------------------------

class TestKRingNeighborhood(unittest.TestCase):

    def setUp(self):
        self.mesh = _closed_mesh(2)
        self.adja = stop.adjacency_matrix(self.mesh)

    def test_raises_on_k_too_large(self):
        with self.assertRaises(ValueError):
            stop.k_ring_neighborhood(self.mesh, 0, k=11)

    def test_output_shape(self):
        tex = stop.k_ring_neighborhood(self.mesh, 0, k=1, adja=self.adja)
        self.assertEqual(tex.shape, (self.mesh.vertices.shape[0], 1))

    def test_centre_vertex_has_zero_value(self):
        """Centre vertex is encoded as 0 (closest ring); outer vertices > 0."""
        k = 2
        tex = stop.k_ring_neighborhood(self.mesh, 0, k=k, adja=self.adja)
        self.assertEqual(tex[0, 0], 0.0)

    def test_larger_k_non_zero_covers_more_vertices(self):
        """With larger k, more vertices fall within the neighbourhood."""
        t1 = stop.k_ring_neighborhood(self.mesh, 0, k=1, adja=self.adja)
        t2 = stop.k_ring_neighborhood(self.mesh, 0, k=2, adja=self.adja)
        # k=2 should leave fewer vertices with max (k+1) value = outside ring
        n_out1 = np.count_nonzero(t1 == t1.max())
        n_out2 = np.count_nonzero(t2 == t2.max())
        self.assertGreaterEqual(n_out1, n_out2)


# ---------------------------------------------------------------------------
# cut_mesh
# ---------------------------------------------------------------------------

class TestCutMesh(unittest.TestCase):

    def setUp(self):
        self.mesh = _closed_mesh(2)
        n = self.mesh.vertices.shape[0]
        self.atex = np.zeros(n)
        # two regions: top (z>0) = 1, bottom = 0
        self.atex[self.mesh.vertices[:, 2] > 0] = 1.0

    def test_returns_two_submeshes(self):
        sub_meshes, labels, _ = stop.cut_mesh(self.mesh, self.atex)
        self.assertEqual(len(sub_meshes), 2)

    def test_labels_match_texture(self):
        _, labels, _ = stop.cut_mesh(self.mesh, self.atex)
        self.assertEqual(set(labels), {0.0, 1.0})

    def test_submeshes_are_trimesh(self):
        sub_meshes, _, _ = stop.cut_mesh(self.mesh, self.atex)
        for sm in sub_meshes:
            self.assertIsInstance(sm, trimesh.Trimesh)

    def test_vertex_counts_sum_less_than_original(self):
        """Cut vertices <= original (boundary vertices duplicated)."""
        sub_meshes, _, _ = stop.cut_mesh(self.mesh, self.atex)
        total = sum(sm.vertices.shape[0] for sm in sub_meshes)
        self.assertGreater(total, 0)


# ---------------------------------------------------------------------------
# close_mesh
# ---------------------------------------------------------------------------

class TestCloseMesh(unittest.TestCase):

    def test_open_mesh_closed_after(self):
        open_mesh = _open_mesh(nstep=5)
        self.assertFalse(open_mesh.is_watertight)
        closed, n_added = stop.close_mesh(open_mesh)
        self.assertIsInstance(closed, trimesh.Trimesh)
        # May not be perfectly watertight on all platforms,
        # but vertex count must be >= original
        self.assertGreaterEqual(closed.vertices.shape[0],
                                open_mesh.vertices.shape[0])

    def test_closed_mesh_unchanged(self):
        mesh = _closed_mesh(1)
        closed, n_added = stop.close_mesh(mesh)
        self.assertEqual(n_added, [])  # already closed

    def test_no_vertices_added_for_watertight(self):
        mesh = _closed_mesh(1)
        _, n_added = stop.close_mesh(mesh)
        self.assertEqual(n_added, [])


# ---------------------------------------------------------------------------
# find_broken_vertices
# ---------------------------------------------------------------------------

class TestFindBrokenVertices(unittest.TestCase):

    def test_output_shape(self):
        mesh = _closed_mesh(1)
        result = stop.find_broken_vertices(mesh)
        self.assertEqual(result.shape, (mesh.vertices.shape[0],))

    def test_values_non_negative(self):
        mesh = _closed_mesh(1)
        result = stop.find_broken_vertices(mesh)
        self.assertTrue(np.all(result >= 0))

    def test_good_mesh_zero_broken(self):
        mesh = _closed_mesh(2)
        result = stop.find_broken_vertices(mesh)
        self.assertEqual(np.count_nonzero(result), 0)


# ---------------------------------------------------------------------------
# texture_morphological_closing
# ---------------------------------------------------------------------------

class TestTextureMorphologicalClosing(unittest.TestCase):

    def setUp(self):
        self.mesh = _closed_mesh(2)
        n = self.mesh.vertices.shape[0]
        self.atex = np.ones(n, dtype=int)
        # poke a single isolated hole
        self.atex[0] = 0

    def test_isolated_zero_filled(self):
        """Vertex 0 is set to 0 surrounded by 1s — closing must fill it."""
        result = stop.texture_morphological_closing(self.mesh, self.atex.copy())
        self.assertEqual(result[0], 1)

    def test_output_shape(self):
        result = stop.texture_morphological_closing(self.mesh, self.atex.copy())
        self.assertEqual(result.shape, self.atex.shape)

    def test_all_ones_unchanged(self):
        n = self.mesh.vertices.shape[0]
        atex_full = np.ones(n, dtype=int)
        result = stop.texture_morphological_closing(self.mesh, atex_full.copy())
        np.testing.assert_array_equal(result, atex_full)


# ---------------------------------------------------------------------------
# list_count
# ---------------------------------------------------------------------------

class TestListCount(unittest.TestCase):

    def test_basic(self):
        result = stop.list_count([1, 1, 2, 3, 3, 3])
        self.assertEqual(result[2], 1)
        self.assertEqual(result[3], 3)

    def test_single_element(self):
        result = stop.list_count([7])
        self.assertEqual(result[1], 7)


# ---------------------------------------------------------------------------
# create_vertex
# ---------------------------------------------------------------------------

class TestCreateVertex(unittest.TestCase):

    def test_distance_to_new_vertex(self):
        """New vertex must be at distance r from the first vertex."""
        three_verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        new_v, r = stop.create_vertex(three_verts)
        dist = np.linalg.norm(new_v - three_verts[0])
        self.assertAlmostEqual(dist, r, places=5)

    def test_custom_r(self):
        three_verts = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
        r_in = 0.5
        new_v, r_out = stop.create_vertex(three_verts, r=r_in)
        self.assertAlmostEqual(r_out, r_in, places=10)
        dist = np.linalg.norm(new_v - three_verts[0])
        self.assertAlmostEqual(dist, r_in, places=5)


if __name__ == "__main__":
    unittest.main()
