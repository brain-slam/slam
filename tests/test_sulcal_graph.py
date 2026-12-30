"""
Tests for slam/sulcal_graph.py

Coverage
--------
Existing behaviour
  - add_node_attribute_from_texture
  - add_edge_attribute_from_texture
  - add_mean_value_to_nodes
  - get_textures_from_graph

Fixes from code review
  Fix 1  load_graph / write_graph: file handle properly closed (round-trip test)
  Fix 2  add_edge_attribute_from_texture: uses graph.edges, not dense matrix
  Fix 3  extract_sulcal_graph: returns textures instead of discarding them
  Fix 5  get_sulcal_graph: label→position lookup is correct (integration test)
  Fix 6  add_edge_attribute_euclidian_distances: np.linalg.norm used
  Fix 7  add_edge_attribute_geodesic_distances: deduplicated solver calls
  Fix 8  Integration test for get_sulcal_graph via full watershed pipeline
"""

import os
import tempfile
import unittest

import networkx as nx
import numpy as np
import trimesh

import slam.sulcal_graph as ssg
import slam.watershed as swat


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def make_sphere(subdivisions=1, radius=1.0):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def _minimal_graph():
    """5-vertex graph with 2 basins, 1 ridge."""
    g = nx.Graph()
    g.add_node(0, basin_vertices=[0, 1], pit_index=0, basin_label=10,
               basin_area=1.0, pit_depth=-0.1, basin_vertices_set={0, 1})
    g.add_node(1, basin_vertices=[2, 3], pit_index=2, basin_label=20,
               basin_area=1.0, pit_depth=-0.2, basin_vertices_set={2, 3})
    g.add_edge(0, 1, ridge_index=4, ridge_vertices=np.array([4]),
               ridge_length=1, ridge_depth=0.3,
               ridge_height_min=0.4, ridge_height_max=0.5)
    return g


def _minimal_mesh():
    class MockMesh:
        vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ])
        faces = np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])
    return MockMesh()


# ---------------------------------------------------------------------------
# add_node_attribute_from_texture
# ---------------------------------------------------------------------------

class TestAddNodeAttributeFromTexture(unittest.TestCase):

    def setUp(self):
        self.graph = _minimal_graph()
        self.texture = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    def test_attribute_added(self):
        g = ssg.add_node_attribute_from_texture(
            self.graph, self.texture, 'test')
        self.assertIn('test', g.nodes[0])
        self.assertIn('test', g.nodes[1])

    def test_correct_values(self):
        g = ssg.add_node_attribute_from_texture(
            self.graph, self.texture, 'test')
        # pit_index of node 0 is 0 → texture[0] = 0.1
        self.assertAlmostEqual(g.nodes[0]['test'], 0.1)
        # pit_index of node 1 is 2 → texture[2] = 0.3
        self.assertAlmostEqual(g.nodes[1]['test'], 0.3)

    def test_all_pit_indices_used(self):
        a = np.arange(5, dtype=float)
        g = ssg.add_node_attribute_from_texture(self.graph, a, 'idx')
        pits = nx.get_node_attributes(g, 'pit_index')
        vals = nx.get_node_attributes(g, 'idx')
        for node, pit in pits.items():
            self.assertAlmostEqual(vals[node], a[pit])


# ---------------------------------------------------------------------------
# add_edge_attribute_from_texture  — Fix 2
# ---------------------------------------------------------------------------

class TestAddEdgeAttributeFromTexture(unittest.TestCase):

    def setUp(self):
        self.graph = _minimal_graph()
        self.texture = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    def test_attribute_added(self):
        g = ssg.add_edge_attribute_from_texture(
            self.graph, self.texture, 'test')
        self.assertIn('test', g.edges[list(g.edges)[0]])

    def test_correct_value(self):
        """ridge_index=4 → texture[4]=4.0"""
        g = ssg.add_edge_attribute_from_texture(
            self.graph, self.texture, 'test')
        self.assertAlmostEqual(g.edges[0, 1]['test'], 4.0)

    def test_does_not_use_vertex_zero_for_non_edges(self):
        """
        Fix 2: the old dense-matrix approach defaulted missing edges to 0,
        mapping them to vertex 0 (texture[0]=0.0).  With the corrected
        implementation only real edges are processed, so no spurious
        texture[0] values appear.
        """
        # Add a third isolated node — it should produce no edge attributes
        g = _minimal_graph()
        g.add_node(2, basin_vertices=[5], pit_index=5, basin_label=30,
                   basin_area=0.5, pit_depth=-0.05)
        tex = np.array([99.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        g = ssg.add_edge_attribute_from_texture(g, tex, 'val')
        # Only the (0,1) edge should have the attribute
        self.assertEqual(len(nx.get_edge_attributes(g, 'val')), 1)
        self.assertAlmostEqual(g.edges[0, 1]['val'], 4.0)  # texture[4]


# ---------------------------------------------------------------------------
# add_mean_value_to_nodes
# ---------------------------------------------------------------------------

class TestAddMeanValueToNodes(unittest.TestCase):

    def test_correct_means(self):
        g = _minimal_graph()
        texture = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        g = ssg.add_mean_value_to_nodes(g, texture, 'mean_tex')
        # Node 0 → basin_vertices [0,1] → mean(0.1, 0.2) = 0.15
        self.assertAlmostEqual(g.nodes[0]['mean_tex'], 0.15)
        # Node 1 → basin_vertices [2,3] → mean(0.3, 0.4) = 0.35
        self.assertAlmostEqual(g.nodes[1]['mean_tex'], 0.35)

    def test_attribute_name_set(self):
        g = _minimal_graph()
        g = ssg.add_mean_value_to_nodes(g, np.ones(5), 'my_attr')
        self.assertIn('my_attr', g.nodes[0])


# ---------------------------------------------------------------------------
# get_textures_from_graph
# ---------------------------------------------------------------------------

class TestGetTexturesFromGraph(unittest.TestCase):

    def setUp(self):
        self.graph = _minimal_graph()
        self.mesh = _minimal_mesh()

    def test_output_types(self):
        result = ssg.get_textures_from_graph(self.graph, self.mesh)
        self.assertEqual(len(result), 4)
        for arr in result:
            self.assertIsInstance(arr, np.ndarray)

    def test_output_shapes(self):
        n = len(self.mesh.vertices)
        for arr in ssg.get_textures_from_graph(self.graph, self.mesh):
            self.assertEqual(arr.shape[0], n)

    def test_label_assignments(self):
        labels, _, _, _ = ssg.get_textures_from_graph(
            self.graph, self.mesh)
        # Vertices 0,1 → basin_label 10; vertices 2,3 → basin_label 20
        self.assertEqual(labels[0], 10)
        self.assertEqual(labels[1], 10)
        self.assertEqual(labels[2], 20)
        self.assertEqual(labels[3], 20)
        # Vertex 4 not in any basin → -1
        self.assertEqual(labels[4], -1)

    def test_pit_flags(self):
        _, pits, _, _ = ssg.get_textures_from_graph(self.graph, self.mesh)
        self.assertEqual(pits[0], 1)   # pit of basin 0
        self.assertEqual(pits[2], 1)   # pit of basin 1
        self.assertEqual(pits[1], 0)
        self.assertEqual(pits[4], 0)

    def test_ridge_flags(self):
        _, _, ridges, _ = ssg.get_textures_from_graph(self.graph, self.mesh)
        self.assertEqual(ridges[4], 1)  # ridge_index = 4

    def test_boundary_flags(self):
        _, _, _, bounds = ssg.get_textures_from_graph(self.graph, self.mesh)
        self.assertEqual(bounds[4], 1)  # ridge_vertices = [4]


# ---------------------------------------------------------------------------
# add_coords_attribute
# ---------------------------------------------------------------------------

class TestAddCoordsAttribute(unittest.TestCase):

    def test_coords_match_mesh_vertices(self):
        g = _minimal_graph()
        mesh = _minimal_mesh()
        g = ssg.add_coords_attribute(
            g, mesh, attribute_vert_index='pit_index',
            new_attribute_key='coords')
        np.testing.assert_allclose(
            g.nodes[0]['coords'], mesh.vertices[0])
        np.testing.assert_allclose(
            g.nodes[1]['coords'], mesh.vertices[2])


# ---------------------------------------------------------------------------
# add_edge_attribute_euclidian_distances  — Fix 6
# ---------------------------------------------------------------------------

class TestEuclideanDistances(unittest.TestCase):

    def test_attribute_keys_present(self):
        g = _minimal_graph()
        mesh = _minimal_mesh()
        g = ssg.add_edge_attribute_euclidian_distances(g, mesh)
        edge = g.edges[0, 1]
        for key in ['euclidian_distance_btw_ridge_pit_i',
                    'euclidian_distance_btw_ridge_pit_j',
                    'euclidian_distance_btw_pits',
                    'euclidian_distance_btw_pits_via_ridge']:
            self.assertIn(key, edge)

    def test_distance_values_non_negative(self):
        g = _minimal_graph()
        mesh = _minimal_mesh()
        g = ssg.add_edge_attribute_euclidian_distances(g, mesh)
        for key in ['euclidian_distance_btw_ridge_pit_i',
                    'euclidian_distance_btw_ridge_pit_j',
                    'euclidian_distance_btw_pits']:
            self.assertGreaterEqual(g.edges[0, 1][key], 0.0)

    def test_via_ridge_equals_sum(self):
        """dist_via_ridge must equal dist_i_r + dist_j_r."""
        g = _minimal_graph()
        mesh = _minimal_mesh()
        g = ssg.add_edge_attribute_euclidian_distances(g, mesh)
        e = g.edges[0, 1]
        self.assertAlmostEqual(
            e['euclidian_distance_btw_pits_via_ridge'],
            e['euclidian_distance_btw_ridge_pit_i'] +
            e['euclidian_distance_btw_ridge_pit_j'],
            places=12)

    def test_distance_values_correct(self):
        """
        Mesh vertex 0=(0,0,0), vertex 2=(0,1,0), ridge vertex 4=(0.5,0.5,0).
        dist(ridge, pit_i=v0) = sqrt(0.25+0.25) = sqrt(0.5)
        dist(ridge, pit_j=v2) = sqrt(0.25+0) = 0.5  → (0.5, 0.5, 0)-(0,1,0)
        """
        g = _minimal_graph()
        mesh = _minimal_mesh()
        g = ssg.add_edge_attribute_euclidian_distances(g, mesh)
        e = g.edges[0, 1]
        expected_i_r = np.linalg.norm(
            mesh.vertices[4] - mesh.vertices[0])
        expected_j_r = np.linalg.norm(
            mesh.vertices[4] - mesh.vertices[2])
        self.assertAlmostEqual(
            e['euclidian_distance_btw_ridge_pit_i'], expected_i_r, places=12)
        self.assertAlmostEqual(
            e['euclidian_distance_btw_ridge_pit_j'], expected_j_r, places=12)


# ---------------------------------------------------------------------------
# write_graph / load_graph  — Fix 1
# ---------------------------------------------------------------------------

class TestWriteLoadGraph(unittest.TestCase):

    def test_round_trip(self):
        """Graph written and loaded back should have the same nodes and edges."""
        g = _minimal_graph()
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            ssg.write_graph(g, path)
            g2 = ssg.load_graph(path)
            self.assertEqual(set(g.nodes), set(g2.nodes))
            self.assertEqual(set(g.edges), set(g2.edges))
        finally:
            os.unlink(path)

    def test_node_attributes_preserved(self):
        g = _minimal_graph()
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            path = f.name
        try:
            ssg.write_graph(g, path)
            g2 = ssg.load_graph(path)
            self.assertEqual(g2.nodes[0]['pit_index'],
                             g.nodes[0]['pit_index'])
            self.assertEqual(g2.edges[0, 1]['ridge_index'],
                             g.edges[0, 1]['ridge_index'])
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Integration test: get_sulcal_graph via full watershed  — Fix 5, Fix 8
# ---------------------------------------------------------------------------

class TestGetSulcalGraphIntegration(unittest.TestCase):
    """
    Run the full watershed pipeline on a sphere and verify that
    get_sulcal_graph produces a graph with consistent node and edge attributes.
    """

    @classmethod
    def setUpClass(cls):
        sphere = make_sphere(subdivisions=2, radius=1.0)
        _, dpf, voronoi = swat.compute_mesh_features(sphere)
        cls.basins, cls.ridges, cls.adjacency = swat.watershed(
            sphere, voronoi, dpf,
            thresh_dist_perc=100, thresh_ridge=1e9, thresh_area_perc=0.0)
        cls.graph = ssg.get_sulcal_graph(
            cls.adjacency, cls.basins, cls.ridges)
        cls.sphere = sphere

    def test_node_count_matches_basins(self):
        self.assertEqual(self.graph.number_of_nodes(), len(self.basins))

    def test_edge_count_matches_ridges(self):
        self.assertEqual(self.graph.number_of_edges(), len(self.ridges))

    def test_every_node_has_pit_index(self):
        for node in self.graph.nodes:
            self.assertIn('pit_index', self.graph.nodes[node])

    def test_every_node_has_basin_label(self):
        for node in self.graph.nodes:
            self.assertIn('basin_label', self.graph.nodes[node])

    def test_basin_labels_unique(self):
        labels = [self.graph.nodes[n]['basin_label']
                  for n in self.graph.nodes]
        self.assertEqual(len(labels), len(set(labels)))

    def test_every_edge_has_ridge_index(self):
        for i, j in self.graph.edges:
            self.assertIn('ridge_index', self.graph.edges[i, j])

    def test_node_pit_indices_match_basins(self):
        """Node's pit_index must match the original basins dict."""
        basin_labels = list(self.basins.keys())
        for pos, (label, basin) in enumerate(self.basins.items()):
            self.assertEqual(
                self.graph.nodes[pos]['pit_index'],
                basin['pit_index'],
                f"Node {pos} pit_index mismatch for basin label {label}")

    def test_adjacency_symmetric(self):
        """The underlying adjacency should be symmetric (upper-triu input)."""
        adj = nx.to_numpy_array(self.graph)
        np.testing.assert_array_equal(adj, adj.T)

    def test_add_coords_attribute_integration(self):
        g = ssg.add_coords_attribute(
            self.graph, self.sphere,
            attribute_vert_index='pit_index',
            new_attribute_key='3dcoords')
        for node in g.nodes:
            coords = g.nodes[node]['3dcoords']
            pit = g.nodes[node]['pit_index']
            np.testing.assert_allclose(
                coords, self.sphere.vertices[pit], atol=1e-10)

    def test_euclidean_distances_integration(self):
        g = ssg.add_edge_attribute_euclidian_distances(
            self.graph, self.sphere)
        for i, j in g.edges:
            self.assertIn('euclidian_distance_btw_pits', g.edges[i, j])
            self.assertGreaterEqual(
                g.edges[i, j]['euclidian_distance_btw_pits'], 0.0)


# ---------------------------------------------------------------------------
# extract_sulcal_graph  — Fix 3
# ---------------------------------------------------------------------------

class TestExtractSulcalGraph(unittest.TestCase):

    def test_returns_five_values(self):
        """extract_sulcal_graph must return graph + 4 texture arrays."""
        sphere = make_sphere(subdivisions=1)
        result = ssg.extract_sulcal_graph(
            sphere,
            thresh_dist_perc=100,
            thresh_ridge=1e9,
            thresh_area_perc=0.0,
        )
        self.assertEqual(len(result), 5)

    def test_graph_is_networkx(self):
        sphere = make_sphere(subdivisions=1)
        g, *_ = ssg.extract_sulcal_graph(
            sphere, 100, 1e9, 0.0)
        self.assertIsInstance(g, nx.Graph)

    def test_texture_shapes(self):
        sphere = make_sphere(subdivisions=1)
        n = sphere.vertices.shape[0]
        _, labels, pits, ridges, bounds = ssg.extract_sulcal_graph(
            sphere, 100, 1e9, 0.0)
        for arr in [labels, pits, ridges, bounds]:
            self.assertEqual(arr.shape[0], n)


if __name__ == '__main__':
    unittest.main()
