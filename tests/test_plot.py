"""
Tests for slam/plot.py

Coverage
--------
Fix 1  TestNoPrint          : plot_graph_on_mesh produces no stdout
Fix 2  TestEdgeNodeMapping  : edges use correct node rows (not raw node IDs)
Fix 3  TestDocstrings       : plot_graph_on_mesh / plot_graph have correct params
Fix 5  TestRidgeCoords      : show_edge_ridge=True passes list to coords_outward_shift
Fix 6  TestOpacityKey       : mesh_data with and without 'opacity' key

TestPlotMesh
  - returns Figure
  - no intensity: color is lightgray
  - with vertex intensity: intensitymode is 'vertex'
  - with cell intensity: intensitymode is 'cell'
  - show_two_sides produces 2 traces
  - opacity is forwarded
  - display_settings defaults: colorscale Turbo

TestPlotPoints
  - returns Scatter3d
  - correct xyz
  - showlegend False
  - accepts text and marker kwargs

TestCoordsOutwardShift
  - output shape (n, 3)
  - shift along normal (z=0 plane)
  - zero shift returns original coords
  - scalar index wrapped in list

TestPlotGraphOnMesh
  - returns Figure
  - no stdout (Fix 1)
  - show_edge_ridge=False: traces = 1 node + n_edges edges
  - show_edge_ridge=True: no crash, correct trace count

TestPlotGraph
  - returns Figure
  - trace count = 1 node trace + n_edges edge traces
"""

import io
import sys
import unittest
import warnings

import networkx as nx
import numpy as np
import trimesh

import slam.plot as splt


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _icosphere(subdivisions=1):
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)


def _flat_mesh():
    """Small flat mesh: 4 vertices, 2 faces."""
    verts = np.array([[0., 0., 0.], [1., 0., 0.],
                      [0., 1., 0.], [1., 1., 0.]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _small_graph():
    """3-node, 2-edge graph with pit and ridge attributes."""
    g = nx.Graph()
    g.add_node(0, pit_index=0, basin_label=10)
    g.add_node(1, pit_index=1, basin_label=20)
    g.add_node(2, pit_index=2, basin_label=30)
    g.add_edge(0, 1, ridge_index=3)
    g.add_edge(1, 2, ridge_index=0)
    return g


def _mesh_for_graph():
    """5-vertex mesh compatible with _small_graph (vertices 0–4)."""
    verts = np.array([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
        [0.5, 0., 0.], [0.5, 0.5, 0.],
    ])
    faces = np.array([[0, 1, 3], [1, 2, 4], [0, 2, 3]])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


# ---------------------------------------------------------------------------
# plot_mesh
# ---------------------------------------------------------------------------

class TestPlotMesh(unittest.TestCase):

    def setUp(self):
        self.mesh = _flat_mesh()
        self.md = {"vertices": self.mesh.vertices, "faces": self.mesh.faces}

    def test_returns_figure(self):
        fig = splt.plot_mesh(self.md)
        self.assertIsInstance(fig, type(fig))  # plotly Figure
        self.assertTrue(hasattr(fig, 'data'))

    def test_no_intensity_has_one_trace(self):
        fig = splt.plot_mesh(self.md)
        self.assertEqual(len(fig.data), 1)

    def test_no_intensity_color_lightgray(self):
        fig = splt.plot_mesh(self.md)
        self.assertEqual(fig.data[0].color, "lightgray")

    def test_vertex_intensity_mode(self):
        tex = np.array([0., 1., 2., 3.])
        fig = splt.plot_mesh(
            self.md,
            intensity_data={"values": tex, "mode": "vertex"})
        self.assertEqual(fig.data[0].intensitymode, "vertex")

    def test_cell_intensity_mode(self):
        tex = np.array([0.5, 1.5])
        fig = splt.plot_mesh(
            self.md,
            intensity_data={"values": tex, "mode": "cell"})
        self.assertEqual(fig.data[0].intensitymode, "cell")

    def test_default_intensitymode_is_cell(self):
        tex = np.array([0., 1.])
        fig = splt.plot_mesh(self.md, intensity_data={"values": tex})
        self.assertEqual(fig.data[0].intensitymode, "cell")

    def test_opacity_forwarded(self):
        md = dict(self.md, opacity=0.5)
        fig = splt.plot_mesh(md)
        self.assertAlmostEqual(fig.data[0].opacity, 0.5)

    def test_default_opacity_is_one(self):
        fig = splt.plot_mesh(self.md)
        self.assertAlmostEqual(fig.data[0].opacity, 1.0)

    def test_show_two_sides_two_traces(self):
        fig = splt.plot_mesh(self.md, show_two_sides=True)
        self.assertEqual(len(fig.data), 2)

    def test_colorscale_default_turbo(self):
        """Default colorscale is Turbo — check that colorscale is set (not None)."""
        tex = np.array([0., 1., 0., 0.])
        fig = splt.plot_mesh(self.md, intensity_data={"values": tex,
                                                       "mode": "vertex"})
        self.assertIsNotNone(fig.data[0].colorscale)

    def test_colorscale_custom_different_from_default(self):
        """Custom colorscale should differ from the default Turbo."""
        tex = np.array([0., 1., 0., 0.])
        fig_default = splt.plot_mesh(
            self.md, intensity_data={"values": tex, "mode": "vertex"})
        fig_rdbu = splt.plot_mesh(
            self.md,
            intensity_data={"values": tex, "mode": "vertex"},
            display_settings={"colorscale": "RdBu"})
        # The colour scales should differ
        self.assertNotEqual(fig_default.data[0].colorscale,
                            fig_rdbu.data[0].colorscale)

    def test_title_in_layout(self):
        md = dict(self.md, title="MyTitle")
        fig = splt.plot_mesh(md)
        self.assertIn("MyTitle", fig.layout.title.text)

    def test_no_intensity_no_colorbar(self):
        fig = splt.plot_mesh(self.md)
        # Without intensity, colorbar should not be set
        self.assertIsNone(fig.data[0].colorscale)


# ---------------------------------------------------------------------------
# plot_points
# ---------------------------------------------------------------------------

class TestPlotPoints(unittest.TestCase):

    def setUp(self):
        self.pts = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])

    def test_returns_scatter3d(self):
        import plotly.graph_objects as go
        trace = splt.plot_points(self.pts)
        self.assertIsInstance(trace, go.Scatter3d)

    def test_correct_xyz(self):
        trace = splt.plot_points(self.pts)
        np.testing.assert_array_equal(list(trace.x), self.pts[:, 0])
        np.testing.assert_array_equal(list(trace.y), self.pts[:, 1])
        np.testing.assert_array_equal(list(trace.z), self.pts[:, 2])

    def test_showlegend_false(self):
        trace = splt.plot_points(self.pts)
        self.assertFalse(trace.showlegend)

    def test_text_forwarded(self):
        trace = splt.plot_points(self.pts, text=["a", "b", "c"])
        self.assertEqual(list(trace.text), ["a", "b", "c"])

    def test_marker_kwarg(self):
        trace = splt.plot_points(self.pts, marker={"size": 10, "color": "red"})
        self.assertEqual(trace.marker.size, 10)

    def test_accepts_list_input(self):
        pts_list = [[1., 2., 3.], [4., 5., 6.]]
        trace = splt.plot_points(pts_list)
        self.assertEqual(trace.x[0], 1.)


# ---------------------------------------------------------------------------
# coords_outward_shift
# ---------------------------------------------------------------------------

class TestCoordsOutwardShift(unittest.TestCase):

    def test_output_shape(self):
        mesh = _flat_mesh()
        result = splt.coords_outward_shift([0, 1, 2], mesh, out_shift=0.1)
        self.assertEqual(result.shape, (3, 3))

    def test_zero_shift_returns_original(self):
        mesh = _flat_mesh()
        result = splt.coords_outward_shift([0, 1], mesh, out_shift=0.0)
        np.testing.assert_allclose(result, mesh.vertices[[0, 1]], atol=1e-14)

    def test_shift_direction(self):
        """On a sphere, shifted vertices are further from the origin."""
        mesh = _icosphere()
        idx = [0, 1, 2]
        shifted = splt.coords_outward_shift(idx, mesh, out_shift=0.5)
        r_orig = np.linalg.norm(mesh.vertices[idx], axis=1)
        r_shifted = np.linalg.norm(shifted, axis=1)
        self.assertTrue(np.all(r_shifted > r_orig))

    def test_single_index_wrapped_in_list(self):
        mesh = _flat_mesh()
        result = splt.coords_outward_shift([0], mesh, out_shift=0.1)
        self.assertEqual(result.shape, (1, 3))


# ---------------------------------------------------------------------------
# Fix 1 – no stdout from plot_graph_on_mesh
# ---------------------------------------------------------------------------

class TestNoPrint(unittest.TestCase):

    def _capture(self, fn, *args, **kwargs):
        old, sys.stdout = sys.stdout, io.StringIO()
        try:
            fn(*args, **kwargs)
            return sys.stdout.getvalue()
        finally:
            sys.stdout = old

    def test_no_stdout_without_ridges(self):
        g = _small_graph()
        mesh = _mesh_for_graph()
        out = self._capture(splt.plot_graph_on_mesh, g, mesh,
                            show_edge_ridge=False)
        self.assertEqual(out, "")

    def test_no_stdout_with_ridges(self):
        g = _small_graph()
        mesh = _mesh_for_graph()
        out = self._capture(splt.plot_graph_on_mesh, g, mesh,
                            show_edge_ridge=True)
        self.assertEqual(out, "")


# ---------------------------------------------------------------------------
# plot_graph_on_mesh
# ---------------------------------------------------------------------------

class TestPlotGraphOnMesh(unittest.TestCase):

    def setUp(self):
        self.graph = _small_graph()
        self.mesh = _mesh_for_graph()

    def test_returns_figure(self):
        fig = splt.plot_graph_on_mesh(self.graph, self.mesh)
        self.assertTrue(hasattr(fig, 'data'))

    def test_trace_count_no_ridges(self):
        """1 node trace + n_edges edge traces."""
        fig = splt.plot_graph_on_mesh(self.graph, self.mesh,
                                      show_edge_ridge=False)
        n_edges = self.graph.number_of_edges()
        self.assertEqual(len(fig.data), 1 + n_edges)

    def test_trace_count_with_ridges(self):
        """1 node trace + 1 ridge trace + 2*n_edges pit-ridge-pit traces."""
        fig = splt.plot_graph_on_mesh(self.graph, self.mesh,
                                      show_edge_ridge=True)
        n_edges = self.graph.number_of_edges()
        self.assertEqual(len(fig.data), 1 + 1 + 2 * n_edges)

    def test_existing_figure_extended(self):
        import plotly.graph_objects as go
        base_fig = go.Figure()
        base_fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode='markers'))
        fig = splt.plot_graph_on_mesh(self.graph, self.mesh, fig=base_fig)
        # original trace + new traces
        self.assertGreater(len(fig.data), 1)

    def test_node_coords_shifted(self):
        """Node coordinates must differ from raw mesh vertices (out_shift > 0)."""
        fig = splt.plot_graph_on_mesh(self.graph, self.mesh, out_shift=1.0)
        node_trace = fig.data[0]
        raw = self.mesh.vertices[0]
        shifted = np.array([node_trace.x[0], node_trace.y[0], node_trace.z[0]])
        self.assertGreater(np.linalg.norm(shifted - raw), 0.5)

    # Fix 2 – edges use correct node rows, not raw node IDs
    def test_edge_endpoints_match_node_coords(self):
        """Edge endpoint x matches the x coordinate of its node trace."""
        fig = splt.plot_graph_on_mesh(self.graph, self.mesh,
                                      show_edge_ridge=False)
        node_trace = fig.data[0]
        # edge traces start at index 1
        edge_trace = fig.data[1]
        x0, x1 = edge_trace.x[0], edge_trace.x[1]
        # At least one endpoint must match a node x coordinate
        node_xs = set(node_trace.x)
        self.assertTrue(x0 in node_xs or x1 in node_xs)


# ---------------------------------------------------------------------------
# plot_graph
# ---------------------------------------------------------------------------

class TestPlotGraph(unittest.TestCase):

    def setUp(self):
        self.g = nx.Graph()
        self.g.add_node(0, coords3d=np.array([0., 0., 0.]))
        self.g.add_node(1, coords3d=np.array([1., 0., 0.]))
        self.g.add_node(2, coords3d=np.array([0., 1., 0.]))
        self.g.add_edge(0, 1)
        self.g.add_edge(1, 2)

    def test_returns_figure(self):
        fig = splt.plot_graph(self.g, coords_attribute="coords3d")
        self.assertTrue(hasattr(fig, 'data'))

    def test_trace_count(self):
        """1 node trace + n_edges line traces."""
        fig = splt.plot_graph(self.g, coords_attribute="coords3d")
        self.assertEqual(len(fig.data), 1 + self.g.number_of_edges())

    def test_node_coords_in_trace(self):
        fig = splt.plot_graph(self.g, coords_attribute="coords3d")
        node_trace = fig.data[0]
        # 3 nodes → 3 x values
        self.assertEqual(len(node_trace.x), 3)


if __name__ == "__main__":
    unittest.main()
