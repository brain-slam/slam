"""
plot.py

Centralised functions for 3-D mesh and graph visualisation using Plotly.

Authors: Zoë Laffitte, Guillaume Auzias
"""

import numpy as np
import networkx as nx
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_graph_on_mesh(graph, mesh, vertex_index_attribute="pit_index",
                       out_shift=0.1, show_edge_ridge=False, text=None,
                       fig=None, **kwargs):
    """Overlay a NetworkX graph on a 3-D mesh figure.

    Nodes are plotted at mesh vertex positions (optionally shifted outward
    along vertex normals), edges as line segments, and — when
    *show_edge_ridge* is True — ridge vertices as diamond markers connected
    to their adjacent pit nodes.

    Parameters
    ----------
    graph : networkx.Graph
        Graph whose nodes carry *vertex_index_attribute* (an integer index
        into *mesh*) and whose edges carry ``'ridge_index'`` (an integer
        index into *mesh*) when *show_edge_ridge* is True.
    mesh : trimesh.Trimesh
    vertex_index_attribute : str
        Node attribute that holds the mesh vertex index of each pit.
        Default is ``'pit_index'``.
    out_shift : float
        Outward shift (mm) along the vertex normal to lift graph elements
        above the mesh surface.  Default 0.1.
    show_edge_ridge : bool
        If True, draw ridge vertices as diamond markers and connect them to
        their two adjacent pit nodes.  Default False.
    text : list or None
        Hover text for each node.
    fig : plotly.graph_objects.Figure or None
        Existing figure to add traces to.  A new figure is created if None.
    **kwargs
        Additional arguments passed to the node ``plot_points`` call.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    # Node coordinates (pits)
    node_indices = list(
        nx.get_node_attributes(graph, vertex_index_attribute).values())
    nodes_coords = coords_outward_shift(node_indices,
                                        mesh,
                                        out_shift=out_shift)
    # Map graph node id → row index in nodes_coords for edge drawing
    node_id_to_row = {node_id: row
                      for row, node_id in enumerate(
                          nx.get_node_attributes(
                              graph, vertex_index_attribute))}

    trace_nodes = plot_points(
        nodes_coords,
        marker={"size": 6, "color": "red", "symbol": "square",
                "opacity": 0.8, "line": {"color": "black", "width": 2}},
    )
    if fig is None:
        fig = go.Figure()
    fig.add_trace(trace_nodes)

    line_marker = dict(color='black', width=4)

    if show_edge_ridge:
        # Collect all ridge vertices and draw them as diamond markers
        ridge_indices = list(nx.get_edge_attributes(
            graph, 'ridge_index').values())
        all_ridge_coords = coords_outward_shift(ridge_indices, mesh,
                                                out_shift=out_shift)
        trace_ridges = plot_points(
            all_ridge_coords,
            marker={"size": 6, "color": "white", "symbol": "diamond",
                    "line": {"color": "black", "width": 2}},
        )
        fig.add_trace(trace_ridges)

        for (node_i, node_j), edge_attrs in graph.edges.items():
            ridge_coord = coords_outward_shift(
                [edge_attrs['ridge_index']], mesh, out_shift=out_shift)
            rx = ridge_coord[0, 0]
            ry = ridge_coord[0, 1]
            rz = ridge_coord[0, 2]

            row_i = node_id_to_row[node_i]
            row_j = node_id_to_row[node_j]

            # pit_i → ridge
            fig.add_trace(go.Scatter3d(
                x=[nodes_coords[row_i, 0], rx],
                y=[nodes_coords[row_i, 1], ry],
                z=[nodes_coords[row_i, 2], rz],
                mode='lines', line=line_marker, showlegend=False))
            # ridge → pit_j
            fig.add_trace(go.Scatter3d(
                x=[rx, nodes_coords[row_j, 0]],
                y=[ry, nodes_coords[row_j, 1]],
                z=[rz, nodes_coords[row_j, 2]],
                mode='lines', line=line_marker, showlegend=False))
    else:
        for node_i, node_j in graph.edges:
            row_i = node_id_to_row[node_i]
            row_j = node_id_to_row[node_j]
            fig.add_trace(go.Scatter3d(
                x=[nodes_coords[row_i, 0], nodes_coords[row_j, 0]],
                y=[nodes_coords[row_i, 1], nodes_coords[row_j, 1]],
                z=[nodes_coords[row_i, 2], nodes_coords[row_j, 2]],
                mode='lines', line=line_marker, showlegend=False))

    return fig


def plot_graph(graph, coords_attribute="3dcoords", text=None, fig=None,
               **kwargs):
    """Plot a NetworkX graph in 3-D using pre-computed node coordinates.

    Parameters
    ----------
    graph : networkx.Graph
        Each node must carry *coords_attribute* as a (3,) array.
    coords_attribute : str
        Node attribute key holding the 3-D coordinates.
        Default is ``'3dcoords'``.
    text : list or None
        Hover text for each node.
    fig : plotly.graph_objects.Figure or None
        Existing figure to add traces to.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    nodes_coords = np.array(
        list(nx.get_node_attributes(graph, coords_attribute).values()))
    # Map graph node id → row index in nodes_coords
    node_id_to_row = {node_id: row
                      for row, node_id in enumerate(graph.nodes)}

    trace_nodes = go.Scatter3d(
        x=nodes_coords[:, 0],
        y=nodes_coords[:, 1],
        z=nodes_coords[:, 2],
        mode="markers",
        text=text,
        hoverinfo="text",
        showlegend=False,
        **kwargs
    )
    if fig is None:
        fig = go.Figure()
    fig.add_trace(trace_nodes)

    line_marker = dict(color='black', width=4)
    for node_i, node_j in graph.edges:
        row_i = node_id_to_row[node_i]
        row_j = node_id_to_row[node_j]
        fig.add_trace(go.Scatter3d(
            x=[nodes_coords[row_i, 0], nodes_coords[row_j, 0]],
            y=[nodes_coords[row_i, 1], nodes_coords[row_j, 1]],
            z=[nodes_coords[row_i, 2], nodes_coords[row_j, 2]],
            mode='lines', line=line_marker, showlegend=False))

    return fig


def coords_outward_shift(vertex_indices, mesh, out_shift=0.1):
    """Shift mesh vertex coordinates outward along vertex normals.

    Parameters
    ----------
    vertex_indices : array-like of int
        Indices of vertices in *mesh*.
    mesh : trimesh.Trimesh
    out_shift : float
        Magnitude of the outward shift (same units as mesh coordinates).
        Each vertex is moved by ``out_shift * vertex_normal``.

    Returns
    -------
    ndarray, shape (n, 3)
        Shifted vertex coordinates.
    """
    idx = np.asarray(vertex_indices)
    vert_coords = mesh.vertices[idx, :]
    vert_normals = mesh.vertex_normals[idx, :]
    return vert_coords + out_shift * vert_normals


def plot_points(points, text=None, **kwargs):
    """Create a 3-D scatter trace for a Plotly figure.

    Parameters
    ----------
    points : array-like, shape (N, 3)
        3-D coordinates of the points.
    text : list or None
        Hover text, one entry per point.
    **kwargs
        Additional arguments forwarded to
        :class:`plotly.graph_objects.Scatter3d`
        (e.g. ``marker``, ``hoverlabel``).

    Returns
    -------
    plotly.graph_objects.Scatter3d
    """
    pts = np.asarray(points)
    return go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers",
        text=text,
        hoverinfo="text",
        showlegend=False,
        **kwargs
    )


def plot_mesh(
    mesh_data, intensity_data=None, display_settings=None, show_two_sides=None
):
    """Create a 3-D Plotly figure of a triangular mesh.

    Parameters
    ----------
    mesh_data : dict
        Required keys:

        * ``'vertices'`` – ndarray (N, 3)
        * ``'faces'``    – ndarray (F, 3) of integer indices

        Optional keys:

        * ``'title'``   – figure title (default ``''``)
        * ``'opacity'`` – mesh opacity 0–1 (default 1)

    intensity_data : dict or None
        If provided, the mesh is coloured by an intensity texture.

        * ``'values'``  – ndarray of intensity values
        * ``'mode'``    – ``'vertex'`` or ``'cell'`` (default ``'cell'``)
        * ``'cmin'``    – colour scale minimum (default automatic)
        * ``'cmax'``    – colour scale maximum (default automatic)

    display_settings : dict or None
        * ``'colorscale'``    – Plotly colour scale name (default ``'Turbo'``)
        * ``'colorbar_label'``– colorbar title (default ``''``)
        * ``'template'``      – Plotly template (default ``'simple_white'``
          with hidden axes)
        * ``'tickvals'``      – colorbar tick positions
        * ``'ticktext'``      – colorbar tick labels

    show_two_sides : bool or None
        If True, produce a two-panel figure with the mesh viewed from both
        hemispheres (left eye ``x=+2.5``, right eye ``x=-2.5``).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    vertices = mesh_data["vertices"]
    faces = mesh_data["faces"]
    opacity = mesh_data.get("opacity", 1)
    title = mesh_data.get("title", "")

    if display_settings is None:
        display_settings = {}
    template = display_settings.get("template", None)

    lighting = {
        "ambient": 0.3,
        "diffuse": 0.5,
    }

    mesh_kwargs = {
        "x": vertices[:, 0],
        "y": vertices[:, 1],
        "z": vertices[:, 2],
        "i": faces[:, 0],
        "j": faces[:, 1],
        "k": faces[:, 2],
        "color": "lightgray",
        "opacity": opacity,
        "flatshading": False,
        "lighting": lighting,
        "lightposition": {"x": 1000, "y": 1000, "z": 100},
    }

    camera = {
        "eye": {"x": 2.5, "y": 0, "z": 0},
        "center": {"x": 0, "y": 0, "z": 0},
        "up": {"x": 0, "y": 0, "z": 1},
    }

    aff_dict = {
        "title": title,
        "title_x": 0.2,
        "height": 900,
        "width": 1200,
        "template": template,
        "legend": {
            "x": 0,
            "y": 1,
            "xanchor": "left",
            "yanchor": "top",
        },
        "scene": {"camera": camera},
    }

    if intensity_data is not None:
        mesh_kwargs.update({
            "intensity": intensity_data["values"],
            "intensitymode": intensity_data.get("mode", "cell"),
            "colorscale": display_settings.get("colorscale", "Turbo"),
            "cmin": intensity_data.get("cmin", None),
            "cmax": intensity_data.get("cmax", None),
            "colorbar": {
                "title": display_settings.get("colorbar_label", ""),
                "len": 0.85,
                "thickness": 25,
                "tickfont": {"size": 16},
            },
            "flatshading": True,
            "lighting": {
                "ambient": 1,
                "diffuse": 0,
                "specular": 0,
                "roughness": 0.8,
                "fresnel": 0,
            },
            "colorbar_tickvals": display_settings.get("tickvals", None),
            "colorbar_ticktext": display_settings.get("ticktext", None),
        })

    if show_two_sides:
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "scene"}, {"type": "scene"}]],
            horizontal_spacing=0,
        )
        for col in [1, 2]:
            fig.add_trace(go.Mesh3d(**mesh_kwargs), row=1, col=col)

        aff_dict["scene2"] = {
            "camera": {
                "eye": {"x": -2.5, "y": 0, "z": 0},
                "center": {"x": 0, "y": 0, "z": 0},
                "up": {"x": 0, "y": 0, "z": 1},
            },
            "aspectmode": "data",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
        }
    else:
        fig = go.Figure(data=[go.Mesh3d(**mesh_kwargs)])

    if template is None:
        aff_dict["template"] = "simple_white"
        aff_dict["scene"].update({
            "aspectmode": "data",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
        })

    fig.update_layout(**aff_dict)
    return fig
