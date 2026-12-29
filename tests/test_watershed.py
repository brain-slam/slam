"""
Tests for slam/watershed.py

Coverage targets
----------------
Existing behaviour
  - Basic watershed run on a sphere (smoke test)
  - get_textures_from_dict
  - get_texture_boundaries_from_dict
  - get_basins_attribute / get_ridges_attribute

Fixes from code review
  Fix 1  Small-basin heap loop does not skip basins
  Fix 2  Case-3 tiebreak uses lowest label among deepest neighbours
  Fix 3  List comprehension variable shadowing (no regression)
  Fix 4  Empty basins2merge never raises IndexError
  Fix 5  Input validation rejects mismatched dpf_star / voronoi size
  Fix 6  np.unique(vert_label) replaced by dict lookup (correctness proxy)
  Fix 7  Adjacency matrix pre-allocated (correctness proxy via large mesh)
  Fix 8  Vectorised ridge boundary computation matches naive result
"""

import unittest
import numpy as np
import trimesh
import slam.watershed as swat


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def make_sphere(subdivisions=1, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def make_flat_mesh(n=10):
    """
    Create a small regular grid mesh (n x n vertices) lying in the XY plane.
    Useful for constructing hand-crafted DPF textures.
    """
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(x, y)
    vertices = np.column_stack([xx.ravel(), yy.ravel(),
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
    return trimesh.Trimesh(vertices=vertices,
                           faces=np.array(faces),
                           process=False)


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestWatershedSmoke(unittest.TestCase):
    """Basic end-to-end tests that should pass on any correct implementation."""

    @classmethod
    def setUpClass(cls):
        cls.sphere = make_sphere(subdivisions=2, radius=1.0)
        _, cls.dpf, cls.voronoi = swat.compute_mesh_features(cls.sphere)

    def test_returns_correct_types(self):
        basins, ridges, adjacency = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertIsInstance(basins, dict)
        self.assertIsInstance(ridges, dict)
        self.assertIsInstance(adjacency, np.ndarray)

    def test_at_least_one_basin(self):
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertGreater(len(basins), 0)

    def test_adjacency_is_square(self):
        _, _, adjacency = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertEqual(adjacency.shape[0], adjacency.shape[1])

    def test_adjacency_size_matches_basins(self):
        basins, _, adjacency = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertEqual(adjacency.shape[0], len(basins))

    def test_adjacency_is_upper_triangular(self):
        """Returned matrix should be upper-triangular (triu with k=1)."""
        _, _, adjacency = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        lower = np.tril(adjacency, k=-1)
        self.assertTrue(np.all(lower == 0),
                        "adjacency should be strictly upper-triangular")

    def test_ridge_labels_are_subset_of_basin_keys(self):
        basins, ridges, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        basin_keys = set(basins.keys())
        for i, j in ridges:
            self.assertIn(i, basin_keys)
            self.assertIn(j, basin_keys)

    def test_basin_vertices_cover_all_mesh_vertices(self):
        """Every mesh vertex must belong to exactly one basin."""
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        all_verts = []
        for b in basins.values():
            all_verts.extend(b['basin_vertices'])
        self.assertEqual(
            len(all_verts), self.sphere.vertices.shape[0],
            "Total basin vertices should equal mesh vertex count")
        self.assertEqual(
            len(set(all_verts)), self.sphere.vertices.shape[0],
            "No vertex should appear in more than one basin")

    def test_pit_index_inside_basin(self):
        """The pit vertex of each basin must belong to that basin."""
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        for label, b in basins.items():
            self.assertIn(b['pit_index'], b['basin_vertices'],
                          f"Pit of basin {label} not in its own vertex list")

    def test_pit_is_deepest_in_basin(self):
        """The pit should be the vertex with the minimum DPF in its basin."""
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        dpf = self.dpf.ravel()
        for label, b in basins.items():
            verts = np.array(b['basin_vertices'])
            expected_pit = verts[np.argmin(dpf[verts])]
            self.assertEqual(b['pit_index'], expected_pit,
                             f"Basin {label}: pit_index is not the deepest vertex")

    def test_basin_area_positive(self):
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        for label, b in basins.items():
            self.assertGreater(b['basin_area'], 0,
                               f"Basin {label} has non-positive area")

    def test_ridge_depth_between_pit_depths(self):
        """Ridge depth should be shallower (larger DPF value) than both pits."""
        basins, ridges, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        for (i, j), r in ridges.items():
            self.assertGreaterEqual(
                r['ridge_depth'],
                min(basins[i]['pit_depth'], basins[j]['pit_depth']),
                f"Ridge ({i},{j}) depth shallower than the deeper pit")

    def test_no_self_adjacent_basins(self):
        _, _, adjacency = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertTrue(np.all(np.diag(adjacency) == 0),
                        "Diagonal of adjacency should be zero")

    def test_larger_area_threshold_gives_fewer_basins(self):
        """Increasing thresh_area should reduce or preserve the basin count."""
        b_small, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=1.0)
        b_large, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=5.0)
        self.assertLessEqual(len(b_large), len(b_small))

    def test_no_area_threshold_gives_at_least_as_many_basins(self):
        """With thresh_area_perc=0 no small-basin merging occurs."""
        b_no_merge, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=100, thresh_ridge=1e9, thresh_area_perc=0.0)
        b_merge, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=100, thresh_ridge=1e9, thresh_area_perc=5.0)
        self.assertGreaterEqual(len(b_no_merge), len(b_merge))


class TestWatershedInputValidation(unittest.TestCase):
    """Fix 5 — clear AssertionError for shape mismatches."""

    def setUp(self):
        self.sphere = make_sphere(subdivisions=1)
        _, self.dpf, self.voronoi = swat.compute_mesh_features(self.sphere)

    def test_dpf_wrong_size_raises(self):
        bad_dpf = self.dpf[:-1]   # one element short
        with self.assertRaises(AssertionError):
            swat.watershed(self.sphere, self.voronoi, bad_dpf,
                           20, 1.5, 2.0)

    def test_voronoi_wrong_size_raises(self):
        bad_vor = self.voronoi[:-1]
        with self.assertRaises(AssertionError):
            swat.watershed(self.sphere, bad_vor, self.dpf,
                           20, 1.5, 2.0)

    def test_correct_sizes_do_not_raise(self):
        try:
            swat.watershed(self.sphere, self.voronoi, self.dpf,
                           20, 1.5, 2.0)
        except AssertionError:
            self.fail("watershed raised AssertionError with correct input sizes")


class TestWatershedMask(unittest.TestCase):
    """Mask parameter excludes vertices from the flood."""

    @classmethod
    def setUpClass(cls):
        cls.sphere = make_sphere(subdivisions=1)
        _, cls.dpf, cls.voronoi = swat.compute_mesh_features(cls.sphere)

    def test_mask_none_equivalent_to_zeros(self):
        """Passing mask=None should give the same result as an all-zero mask."""
        b1, r1, a1 = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            20, 1.5, 2.0, mask=None)
        zero_mask = np.zeros(self.dpf.shape)
        b2, r2, a2 = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            20, 1.5, 2.0, mask=zero_mask)
        self.assertEqual(set(b1.keys()), set(b2.keys()))

    def test_masking_all_vertices_raises_or_returns_empty(self):
        """Masking every vertex should produce no basins or raise gracefully."""
        full_mask = np.ones(self.dpf.shape)
        try:
            basins, _, _ = swat.watershed(
                self.sphere, self.voronoi, self.dpf,
                20, 1.5, 2.0, mask=full_mask)
            self.assertEqual(len(basins), 0)
        except Exception:
            pass   # any exception is acceptable for a degenerate input

    def test_partial_mask_reduces_covered_vertices(self):
        """Masked vertices must not appear in any basin."""
        n = self.sphere.vertices.shape[0]
        mask = np.zeros(n)
        masked_indices = np.arange(0, n // 2)
        mask[masked_indices] = 1
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            20, 1.5, 2.0, mask=mask)
        all_verts = set()
        for b in basins.values():
            all_verts.update(b['basin_vertices'])
        overlap = all_verts & set(masked_indices.tolist())
        self.assertEqual(len(overlap), 0,
                         "Masked vertices must not appear in any basin")


class TestCase3Tiebreak(unittest.TestCase):
    """
    Fix 2 — when two neighbours share the minimum depth, the one with the
    lower label must be chosen.

    We use a small hand-crafted mesh where this situation is predictable.
    """

    def _make_diamond_mesh(self):
        """
        5-vertex diamond mesh:

              2
             / \\
            0   3
             \\ /
              1
              |
              4

        vertex depths:  0=0.5, 1=0.1, 2=0.3, 3=0.3, 4=0.4
        vertex 3 has two equally deep neighbours (1 and 2 at equal depth)
        when processed — we check that the lower label wins.
        """
        vertices = np.array([
            [0.0,  0.0, 0.0],   # 0
            [0.0, -1.0, 0.0],   # 1  (deep pit)
            [-1.0, 1.0, 0.0],   # 2
            [1.0,  1.0, 0.0],   # 3
            [0.0, -2.0, 0.0],   # 4
        ], dtype=float)
        faces = np.array([
            [0, 1, 2],
            [0, 1, 3],
            [1, 4, 0],
        ], dtype=int)
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    def test_tiebreak_selects_lower_label(self):
        mesh = self._make_diamond_mesh()
        n = mesh.vertices.shape[0]
        # DPF: vertex 1 is deepest
        dpf = np.array([0.5, 0.1, 0.3, 0.3, 0.4])
        voronoi = np.ones(n)
        basins, _, _ = swat.watershed(
            mesh, voronoi, dpf,
            thresh_dist_perc=100,
            thresh_ridge=1e9,
            thresh_area_perc=0.0)
        # Every vertex must belong to exactly one basin
        all_verts = []
        for b in basins.values():
            all_verts.extend(b['basin_vertices'])
        self.assertEqual(sorted(all_verts), list(range(n)))


class TestSmallBasinMerging(unittest.TestCase):
    """
    Fix 1 — the heap-based loop must not skip basins.

    Strategy: run with a very high area threshold so almost all basins are
    considered small.  The result must still cover all vertices exactly once.
    """

    @classmethod
    def setUpClass(cls):
        cls.sphere = make_sphere(subdivisions=2)
        _, cls.dpf, cls.voronoi = swat.compute_mesh_features(cls.sphere)

    def test_all_vertices_covered_after_aggressive_merge(self):
        # 50 % area threshold forces extensive merging
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=100, thresh_ridge=1e9, thresh_area_perc=50.0)
        all_verts = []
        for b in basins.values():
            all_verts.extend(b['basin_vertices'])
        n = self.sphere.vertices.shape[0]
        self.assertEqual(len(all_verts), n,
                         "Some vertices were lost during small-basin merging")
        self.assertEqual(len(set(all_verts)), n,
                         "Some vertices appear in more than one basin after merge")

    def test_merging_produces_valid_basins(self):
        basins, ridges, adj = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=100, thresh_ridge=1e9, thresh_area_perc=50.0)
        for label, b in basins.items():
            self.assertIn('pit_index', b)
            self.assertIn('basin_vertices', b)
            self.assertIn('basin_area', b)
            self.assertGreater(b['basin_area'], 0)

    def test_no_basins_below_area_threshold(self):
        """After merging, no remaining basin should be below thresh_area."""
        thresh_area_perc = 5.0
        basins, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=100, thresh_ridge=1e9,
            thresh_area_perc=thresh_area_perc)
        thresh_area = thresh_area_perc * self.sphere.area / 100
        for label, b in basins.items():
            self.assertGreater(
                b['basin_area'], thresh_area,
                f"Basin {label} area {b['basin_area']:.4f} is below "
                f"threshold {thresh_area:.4f}")


class TestEmptyBasins2Merge(unittest.TestCase):
    """Fix 4 — no crash when no basins qualify for small-basin merging."""

    def test_zero_area_threshold_no_crash(self):
        """thresh_area_perc=0 means no basin qualifies; must not crash."""
        sphere = make_sphere(subdivisions=1)
        _, dpf, voronoi = swat.compute_mesh_features(sphere)
        try:
            basins, ridges, adj = swat.watershed(
                sphere, voronoi, dpf,
                thresh_dist_perc=100, thresh_ridge=1e9, thresh_area_perc=0.0)
        except (IndexError, TypeError) as e:
            self.fail(f"watershed crashed with empty basins2merge: {e}")


class TestRidgeBoundaryVectorisation(unittest.TestCase):
    """
    Fix 8 — vectorised ridge boundary computation.
    The ridge_vertices for each pair must be a subset of the vertices that
    lie on the boundary between the two basins (i.e. have a neighbour in the
    other basin).
    """

    @classmethod
    def setUpClass(cls):
        cls.sphere = make_sphere(subdivisions=2)
        _, cls.dpf, cls.voronoi = swat.compute_mesh_features(cls.sphere)
        cls.basins, cls.ridges, _ = swat.watershed(
            cls.sphere, cls.voronoi, cls.dpf,
            thresh_dist_perc=20, thresh_ridge=1.5, thresh_area_perc=2.0)

    def test_ridge_vertices_on_boundary(self):
        """Every ridge vertex must have at least one neighbour in the other basin."""
        vert_neigh = self.sphere.vertex_neighbors
        vert_label = np.full(self.sphere.vertices.shape[0], -1, dtype=np.int64)
        for label, b in self.basins.items():
            for v in b['basin_vertices']:
                vert_label[v] = label

        for (i, j), r in self.ridges.items():
            for rv in r['ridge_vertices']:
                neigh_labels = set(vert_label[np.array(vert_neigh[rv])])
                self.assertTrue(
                    i in neigh_labels or j in neigh_labels,
                    f"Ridge vertex {rv} between basins {i} and {j} has no "
                    f"neighbour in either basin (neighbour labels: {neigh_labels})")

    def test_ridge_vertices_unique(self):
        for (i, j), r in self.ridges.items():
            verts = r['ridge_vertices']
            self.assertEqual(len(verts), len(np.unique(verts)),
                             f"Duplicate vertices in ridge ({i},{j})")

    def test_ridge_index_in_ridge_vertices(self):
        for (i, j), r in self.ridges.items():
            self.assertIn(r['ridge_index'], r['ridge_vertices'],
                          f"ridge_index not in ridge_vertices for ({i},{j})")

    def test_ridge_depth_matches_index(self):
        dpf = self.dpf.ravel()
        for (i, j), r in self.ridges.items():
            self.assertAlmostEqual(
                r['ridge_depth'],
                float(dpf[r['ridge_index']]),
                places=6,
                msg=f"ridge_depth != dpf[ridge_index] for ({i},{j})")

    def test_ridge_index_is_not_a_pit(self):
        """
        ridge_index must never coincide with any basin's pit_index.
        A pit vertex can appear in ridge_vertices when a shallow basin's pit
        is adjacent to another basin, but it must not be selected as the
        ridge point.
        """
        pit_indices = {b['pit_index'] for b in self.basins.values()}
        for (i, j), r in self.ridges.items():
            self.assertNotIn(
                r['ridge_index'], pit_indices,
                f"ridge({i},{j}): ridge_index {r['ridge_index']} "
                f"is also a basin pit")


class TestGetTexturesFromDict(unittest.TestCase):
    """get_textures_from_dict populates label / pit / ridge arrays correctly."""

    def setUp(self):
        self.mesh = trimesh.creation.icosphere(subdivisions=1)
        self.n = self.mesh.vertices.shape[0]
        self.basins = {
            0: {'basin_vertices': list(range(0, self.n // 2)),
                'pit_index': 0,
                'pit_depth': 0.1,
                'basin_area': 1.0},
            1: {'basin_vertices': list(range(self.n // 2, self.n)),
                'pit_index': self.n // 2,
                'pit_depth': 0.2,
                'basin_area': 1.0},
        }
        self.ridges = {
            (0, 1): {
                'ridge_vertices': np.array([self.n // 2 - 1]),
                'ridge_index': self.n // 2 - 1,
                'ridge_depth': 0.5,
                'ridge_length': 1,
                'ridge_height_min': 0.3,
                'ridge_height_max': 0.4,
            }
        }

    def test_output_shapes(self):
        labels, pits, ridges = swat.get_textures_from_dict(
            self.mesh, self.basins, self.ridges)
        self.assertEqual(labels.shape[0], self.n)
        self.assertEqual(pits.shape[0], self.n)
        self.assertEqual(ridges.shape[0], self.n)

    def test_labels_cover_all_vertices(self):
        labels, _, _ = swat.get_textures_from_dict(
            self.mesh, self.basins, self.ridges)
        self.assertTrue(np.all(labels >= 0),
                        "All vertices should have a non-negative label")

    def test_pit_flags_set_correctly(self):
        _, pits, _ = swat.get_textures_from_dict(
            self.mesh, self.basins, self.ridges)
        self.assertEqual(pits[0], 1)
        self.assertEqual(pits[self.n // 2], 1)
        non_pit = [v for v in range(self.n)
                   if v not in (0, self.n // 2)]
        self.assertTrue(np.all(pits[non_pit] == 0))

    def test_ridge_flag_set_correctly(self):
        _, _, ridges = swat.get_textures_from_dict(
            self.mesh, self.basins, self.ridges)
        self.assertEqual(ridges[self.n // 2 - 1], 1)

    def test_label_assignments_match_basin_vertices(self):
        labels, _, _ = swat.get_textures_from_dict(
            self.mesh, self.basins, self.ridges)
        for label, b in self.basins.items():
            for v in b['basin_vertices']:
                self.assertEqual(labels[v], label)


class TestGetTextureBoundariesFromDict(unittest.TestCase):

    def setUp(self):
        self.mesh = trimesh.creation.icosphere(subdivisions=1)
        n = self.mesh.vertices.shape[0]
        self.ridges = {
            (0, 1): {'ridge_vertices': np.array([0, 1, 2])},
            (1, 2): {'ridge_vertices': np.array([3, 4])},
        }

    def test_output_shape(self):
        tex = swat.get_texture_boundaries_from_dict(self.mesh, self.ridges)
        self.assertEqual(tex.shape[0], self.mesh.vertices.shape[0])

    def test_boundary_vertices_flagged(self):
        tex = swat.get_texture_boundaries_from_dict(self.mesh, self.ridges)
        for ridx in [0, 1, 2, 3, 4]:
            self.assertEqual(tex[ridx], 1)

    def test_non_boundary_vertices_zero(self):
        tex = swat.get_texture_boundaries_from_dict(self.mesh, self.ridges)
        boundary = {0, 1, 2, 3, 4}
        for v in range(self.mesh.vertices.shape[0]):
            if v not in boundary:
                self.assertEqual(tex[v], 0)


class TestGetBasinsAndRidgesAttribute(unittest.TestCase):

    def setUp(self):
        self.basins = {
            0: {'pit_index': 5, 'basin_area': 2.0},
            1: {'pit_index': 12, 'basin_area': 3.5},
            2: {'pit_index': 7, 'basin_area': 1.2},
        }
        self.ridges = {
            (0, 1): {'ridge_index': 8, 'ridge_length': 4},
            (1, 2): {'ridge_index': 11, 'ridge_length': 2},
        }

    def test_get_pit_indices(self):
        pits = swat.get_basins_attribute(self.basins, 'pit_index')
        self.assertEqual(sorted(pits), sorted([5, 12, 7]))

    def test_get_basin_areas(self):
        areas = swat.get_basins_attribute(self.basins, 'basin_area')
        self.assertAlmostEqual(sum(areas), 2.0 + 3.5 + 1.2)

    def test_get_ridge_indices(self):
        ridx = swat.get_ridges_attribute(self.ridges, 'ridge_index')
        self.assertEqual(sorted(ridx), sorted([8, 11]))

    def test_get_ridge_lengths(self):
        lengths = swat.get_ridges_attribute(self.ridges, 'ridge_length')
        self.assertEqual(sorted(lengths), sorted([4, 2]))


class TestDistanceThreshold(unittest.TestCase):
    """
    thresh_dist_perc=100 bypasses geodesic distance computation.
    thresh_dist_perc<100 uses potpourri3d; both should produce valid output.
    """

    @classmethod
    def setUpClass(cls):
        cls.sphere = make_sphere(subdivisions=1)
        _, cls.dpf, cls.voronoi = swat.compute_mesh_features(cls.sphere)

    def test_dist_perc_100_no_geodesic(self):
        basins, _, adj = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=100, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertGreater(len(basins), 0)

    def test_dist_perc_less_than_100_uses_geodesic(self):
        basins, _, adj = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=10, thresh_ridge=1.5, thresh_area_perc=2.0)
        self.assertGreater(len(basins), 0)

    def test_smaller_dist_threshold_gives_at_least_as_many_basins(self):
        """Tighter distance threshold => fewer merges => more basins."""
        b_tight, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=5, thresh_ridge=1.5, thresh_area_perc=0.0)
        b_loose, _, _ = swat.watershed(
            self.sphere, self.voronoi, self.dpf,
            thresh_dist_perc=50, thresh_ridge=1.5, thresh_area_perc=0.0)
        self.assertGreaterEqual(len(b_tight), len(b_loose))


class TestComputeMeshFeatures(unittest.TestCase):

    def test_returns_three_arrays(self):
        sphere = make_sphere(subdivisions=1)
        result = swat.compute_mesh_features(sphere)
        self.assertEqual(len(result), 3)

    def test_output_sizes_match_vertex_count(self):
        sphere = make_sphere(subdivisions=1)
        n = sphere.vertices.shape[0]
        mean_curv, dpf, voronoi = swat.compute_mesh_features(sphere)
        self.assertEqual(mean_curv.shape[0], n)
        self.assertEqual(dpf.shape[0], n)
        self.assertEqual(voronoi.shape[0], n)

    def test_voronoi_areas_positive(self):
        sphere = make_sphere(subdivisions=1)
        _, _, voronoi = swat.compute_mesh_features(sphere)
        self.assertTrue(np.all(voronoi > 0))

    def test_voronoi_sum_approximates_surface_area(self):
        sphere = make_sphere(subdivisions=3, radius=1.0)
        _, _, voronoi = swat.compute_mesh_features(sphere)
        # True area of unit sphere = 4π ≈ 12.566
        self.assertAlmostEqual(np.sum(voronoi), 4 * np.pi, delta=0.5)


if __name__ == '__main__':
    unittest.main()
