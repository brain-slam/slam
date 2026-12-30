"""
Tests for slam/geodesics.py

Coverage
--------
  TestComputeGdist        : L2/L1 diameter bound on a rectangular grid
  TestComputeGdistTarget  : single-target query matches full-distance array
  TestTargetIdZero        : target_id=0 must not fall back to all-vertices
  TestSourceIdArray       : list/array source_id works without crash
  TestTargetIdArray       : list/array target_id works without crash
  TestTargetLinspace      : all-vertex count correct, self-distance = 0
  TestShortestPath        : path endpoints, monotone length, edges connected
  TestGdistSymmetry       : d(i→j) ≈ d(j→i)
  TestGdistTriangle       : triangle mesh distances within heat-method tolerance
  TestGdistAllVertices    : shape and non-negative
  TestLocalGdistMatrix    : sparse matrix properties
  TestMeshGeodesicSolver  : solver class API
"""

import io
import sys
import unittest

import numpy as np
import trimesh
from scipy.spatial import Delaunay

import slam.geodesics as sg


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _rect_grid(rows=4, cols=5):
    """Flat rectangular grid as a Trimesh (no print)."""
    x = np.arange(rows)
    y = np.arange(cols)
    X, Y = np.meshgrid(x, y)
    X, Y = X.flatten(), Y.flatten()
    Z = np.zeros_like(X)
    coords = np.vstack((X, Y, Z)).T
    tri = Delaunay(np.vstack((X, Y)).T, qhull_options="QJ Qt Qbb")
    return trimesh.Trimesh(faces=tri.simplices, vertices=coords, process=False)


def _triangle_mesh():
    """Single right triangle with known geodesic distances."""
    verts = np.array([[0., 0., 0.], [3., 0., 0.], [0., 4., 0.]])
    faces = np.array([[0, 1, 2]])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


# ---------------------------------------------------------------------------
# Fix 3 – target_id=0 must not fall back to all vertices
# ---------------------------------------------------------------------------

class TestTargetIdZero(unittest.TestCase):

    def test_target_zero_returns_single_value(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, 1, 0)
        self.assertEqual(d.shape, (1,))

    def test_target_zero_matches_full_array(self):
        mesh = _rect_grid()
        d_all = sg.compute_gdist(mesh, 1)
        d_to_0 = sg.compute_gdist(mesh, 1, 0)
        self.assertAlmostEqual(float(d_all[0]), float(d_to_0[0]), places=8)


# ---------------------------------------------------------------------------
# Fix 4 / Fix 6 – list source_id and target_id
# ---------------------------------------------------------------------------

class TestSourceIdArray(unittest.TestCase):

    def test_list_source_no_crash(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, [0, 1])
        self.assertEqual(d.shape[0], mesh.vertices.shape[0])

    def test_array_source_no_crash(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, np.array([0, 2]))
        self.assertEqual(d.shape[0], mesh.vertices.shape[0])


class TestTargetIdArray(unittest.TestCase):

    def test_list_target_no_crash(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, 0, [1, 2, 3])
        self.assertEqual(d.shape, (3,))

    def test_array_target_no_crash(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, 0, np.array([1, 2]))
        self.assertEqual(d.shape, (2,))


# ---------------------------------------------------------------------------
# Fix 5 – arange target is correct (linspace could have rounding)
# ---------------------------------------------------------------------------

class TestTargetLinspace(unittest.TestCase):

    def test_all_vertices_count(self):
        mesh = _rect_grid(3, 4)
        d = sg.compute_gdist(mesh, 0)
        self.assertEqual(d.shape[0], mesh.vertices.shape[0])

    def test_self_distance_is_zero(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, 0)
        self.assertAlmostEqual(float(d[0]), 0.0, places=10)


# ---------------------------------------------------------------------------
# Original tests (cleaned up — no print)
# ---------------------------------------------------------------------------

class TestComputeGdist(unittest.TestCase):

    def test_diameter_bounds(self):
        """Geodesic diameter of a 4×5 grid is between L2 and L1 diameters."""
        m, n = 4, 5
        rect = _rect_grid(m, n)
        distance = sg.compute_gdist(rect, 0)
        low = np.sqrt((m - 1) ** 2 + (n - 1) ** 2)
        high = (m - 1) + (n - 1)
        far = float(distance[m * n - 1])
        self.assertGreaterEqual(far, low)
        self.assertLessEqual(far, high)


class TestComputeGdistTarget(unittest.TestCase):

    def test_single_target_matches_full(self):
        m, n = 4, 5
        rect = _rect_grid(m, n)
        target = 10
        d_all = sg.compute_gdist(rect, 0)
        d_one = sg.compute_gdist(rect, 0, target)
        self.assertAlmostEqual(float(d_all[target]), float(d_one[0]), places=8)


# ---------------------------------------------------------------------------
# shortest_path
# ---------------------------------------------------------------------------

class TestShortestPath(unittest.TestCase):

    def test_endpoints(self):
        mesh = _rect_grid()
        path = sg.shortest_path(mesh, 0, mesh.vertices.shape[0] - 1)
        self.assertEqual(path[0], 0)
        self.assertEqual(path[-1], mesh.vertices.shape[0] - 1)

    def test_path_length_positive(self):
        mesh = _rect_grid()
        path = sg.shortest_path(mesh, 0, 5)
        self.assertGreater(len(path), 1)

    def test_self_path(self):
        mesh = _rect_grid()
        path = sg.shortest_path(mesh, 3, 3)
        self.assertEqual(path, [3])

    def test_path_vertices_connected(self):
        """Every consecutive pair in the path must be connected by an edge."""
        mesh = _rect_grid()
        path = sg.shortest_path(mesh, 0, mesh.vertices.shape[0] - 1)
        edges = set(map(tuple, mesh.edges_unique))
        for a, b in zip(path, path[1:]):
            self.assertTrue(
                (min(a, b), max(a, b)) in edges,
                f"({a},{b}) not a mesh edge")

    def test_monotone_length(self):
        """Graph path length ≤ geodesic distance + small tolerance."""
        mesh = _rect_grid()
        src, tgt = 0, mesh.vertices.shape[0] - 1
        path = sg.shortest_path(mesh, src, tgt)
        path_len = sum(
            np.linalg.norm(mesh.vertices[path[i + 1]] - mesh.vertices[path[i]])
            for i in range(len(path) - 1)
        )
        d_geo = float(sg.compute_gdist(mesh, src, tgt)[0])
        # Graph geodesic is always ≥ surface geodesic
        self.assertGreaterEqual(path_len, d_geo - 1e-8)


# ---------------------------------------------------------------------------
# Geodesic symmetry
# ---------------------------------------------------------------------------

class TestGdistSymmetry(unittest.TestCase):

    def test_symmetry(self):
        """Heat-method geodesics are approximately symmetric (< 10 % error)."""
        mesh = _rect_grid()
        i, j = 2, 15
        d_ij = float(sg.compute_gdist(mesh, i, j)[0])
        d_ji = float(sg.compute_gdist(mesh, j, i)[0])
        rel_err = abs(d_ij - d_ji) / max(d_ij, d_ji)
        self.assertLess(rel_err, 0.10)


# ---------------------------------------------------------------------------
# Triangle mesh – known distances
# ---------------------------------------------------------------------------

class TestGdistTriangle(unittest.TestCase):
    # The heat method is a numerical approximation; accuracy improves with
    # mesh resolution.  On a single coarse triangle we only test basic
    # ordering properties, not tight numerical bounds.

    def test_distance_to_self_is_zero(self):
        mesh = _triangle_mesh()
        d = sg.compute_gdist(mesh, 0, 0)
        self.assertAlmostEqual(float(d[0]), 0.0, places=10)

    def test_distance_positive_to_other_vertices(self):
        mesh = _triangle_mesh()
        d = sg.compute_gdist(mesh, 0)
        self.assertGreater(float(d[1]), 0.0)
        self.assertGreater(float(d[2]), 0.0)

    def test_distances_on_sphere_accurate(self):
        """On a fine icosphere the heat method is accurate to < 5 % vs analytic."""
        import trimesh
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        # Pick a vertex close to the north pole as source
        north_idx = int(np.argmax(sphere.vertices[:, 2]))
        d_heat = sg.compute_gdist(sphere, north_idx)
        # Analytic great-circle distance from the north pole
        cos_theta = np.clip(
            np.dot(sphere.vertices, sphere.vertices[north_idx]), -1.0, 1.0)
        d_analytic = np.arccos(cos_theta)
        mask = d_analytic > 0.01
        rel_err = np.abs(d_heat[mask] - d_analytic[mask]).mean() / d_analytic[mask].mean()
        self.assertLess(rel_err, 0.05)


# ---------------------------------------------------------------------------
# max_distance parameter
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# All-vertices case
# ---------------------------------------------------------------------------

class TestGdistAllVertices(unittest.TestCase):

    def test_shape(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, 0)
        self.assertEqual(d.shape[0], mesh.vertices.shape[0])

    def test_non_negative(self):
        mesh = _rect_grid()
        d = sg.compute_gdist(mesh, 0)
        self.assertTrue(np.all(d >= 0))


# ---------------------------------------------------------------------------
# local_gdist_matrix
# ---------------------------------------------------------------------------

class TestLocalGdistMatrix(unittest.TestCase):

    def test_shape(self):
        mesh = _rect_grid(3, 4)
        n = mesh.vertices.shape[0]
        G = sg.local_gdist_matrix(mesh, max_geodist=2.0)
        self.assertEqual(G.shape, (n, n))

    def test_non_negative_entries(self):
        mesh = _rect_grid(3, 4)
        G = sg.local_gdist_matrix(mesh, max_geodist=2.0)
        self.assertTrue((G.data >= 0).all())

    def test_all_entries_within_max_geodist(self):
        """All stored distances must be ≤ max_geodist."""
        mesh = _rect_grid(3, 4)
        max_d = 2.0
        G = sg.local_gdist_matrix(mesh, max_geodist=max_d)
        self.assertTrue(np.all(G.data <= max_d + 1e-10))

    def test_diagonal_zero_or_absent(self):
        """Self-distances should be 0 or absent from the sparse matrix."""
        mesh = _rect_grid(3, 3)
        G = sg.local_gdist_matrix(mesh, max_geodist=1.5)
        diag = np.array(G.diagonal())
        self.assertTrue(np.all(diag == 0.0))

    def test_symmetric(self):
        """The output matrix must be symmetric."""
        mesh = _rect_grid(3, 4)
        G = sg.local_gdist_matrix(mesh, max_geodist=2.0)
        diff = G - G.T
        self.assertAlmostEqual(abs(diff).max(), 0.0, places=10)

    def test_format_csc(self):
        mesh = _rect_grid(3, 3)
        G = sg.local_gdist_matrix(mesh, max_geodist=2.0)
        self.assertEqual(G.format, 'csc')

    def test_large_max_includes_all(self):
        """With a very large max_distance every off-diagonal pair is reachable."""
        mesh = _rect_grid(3, 3)
        n = mesh.vertices.shape[0]
        G = sg.local_gdist_matrix(mesh, max_geodist=1e6)
        G_dense = G.toarray()
        np.fill_diagonal(G_dense, 1.0)   # ignore diagonal
        self.assertTrue(np.all(G_dense > 0))


# ---------------------------------------------------------------------------
# MeshGeodesicSolver class
# ---------------------------------------------------------------------------

class TestMeshGeodesicSolver(unittest.TestCase):

    def setUp(self):
        self.mesh = _rect_grid(4, 5)
        self.solver = sg.MeshGeodesicSolver(self.mesh)

    def test_compute_distance_shape(self):
        d = self.solver.compute_distance(0)
        self.assertEqual(d.shape[0], self.mesh.vertices.shape[0])

    def test_compute_distance_self_zero(self):
        d = self.solver.compute_distance(0)
        self.assertAlmostEqual(float(d[0]), 0.0, places=10)

    def test_compute_distance_non_negative(self):
        d = self.solver.compute_distance(0)
        self.assertTrue(np.all(d >= 0))

    def test_multisource_shape(self):
        d = self.solver.compute_distance_multisource([0, 5, 10])
        self.assertEqual(d.shape[0], self.mesh.vertices.shape[0])

    def test_multisource_mean_closer_than_single(self):
        """Mean distance from two sources ≤ mean distance from one source."""
        d_one = self.solver.compute_distance(0)
        d_two = self.solver.compute_distance_multisource([0, 19])
        self.assertLessEqual(d_two.mean(), d_one.mean())

    def test_solver_reuse(self):
        """Multiple queries on the same solver should give consistent results."""
        d1 = self.solver.compute_distance(0)
        d2 = self.solver.compute_distance(0)
        np.testing.assert_array_equal(d1, d2)

    def test_matches_compute_gdist(self):
        """MeshGeodesicSolver result should match compute_gdist."""
        d_solver = self.solver.compute_distance(0)
        d_func = sg.compute_gdist(self.mesh, 0)
        np.testing.assert_array_equal(d_solver, d_func)


if __name__ == "__main__":
    unittest.main()
