"""
.. _example_plot:

=====================================
3-D mesh and graph visualisation in SLAM
=====================================

This example demonstrates the plotting utilities in :mod:`slam.plot`:

1. **plot_mesh** – 3-D mesh with optional texture overlay and two-sided view.
2. **plot_points** – scatter overlay of arbitrary 3-D points (e.g. hover text
   for vertex indices).
3. **coords_outward_shift** – lift a set of vertices above the mesh surface
   along vertex normals.
4. **plot_graph_on_mesh** – overlay a sulcal NetworkX graph (pits, ridges,
   edges) on a mesh figure.
5. **plot_graph** – standalone 3-D graph visualisation using pre-computed node
   coordinates.
"""

# Authors:
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>
# Zoë Laffitte

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and data loading
###############################################################################
import numpy as np

import slam.io as sio
import slam.plot as splt

mesh_file = "../examples/data/example_mesh.gii"
mesh = sio.load_mesh(mesh_file)
print(f"Mesh: {mesh.vertices.shape[0]} vertices, {mesh.faces.shape[0]} faces")

# %%
###############################################################################
# Part 2 – Bare mesh (no texture)
###############################################################################
# The simplest call: vertices, faces, and an optional title.

fig1 = splt.plot_mesh(
    mesh_data={
        "vertices": mesh.vertices,
        "faces": mesh.faces,
        "title": "Bare mesh (no texture)",
    }
)
fig1.show()
fig1

# %%
###############################################################################
# Part 3 – Mesh with texture (vertex mode)
###############################################################################

tex = sio.load_texture("../examples/data/example_dpf.gii")
dpf = tex.darray[0]

fig2 = splt.plot_mesh(
    mesh_data={
        "vertices": mesh.vertices,
        "faces": mesh.faces,
        "title": "DPF* texture (vertex mode)",
    },
    intensity_data={
        "values": dpf,
        "mode": "vertex",           # interpolated per vertex
    },
    display_settings={
        "colorbar_label": "DPF*",
        "colorscale": "Turbo",
    },
)
fig2.show()
fig2

# %%
###############################################################################
# Part 4 – All plot_mesh parameters
###############################################################################

fig3 = splt.plot_mesh(
    mesh_data={
        "vertices": mesh.vertices,
        "faces": mesh.faces,
        "title": "Full parameter example",
        "opacity": 0.9,
    },
    intensity_data={
        "values": dpf,
        "mode": "vertex",
        "cmin": float(np.percentile(dpf, 5)),   # clip colour scale
        "cmax": float(np.percentile(dpf, 95)),
    },
    display_settings={
        "colorscale": "RdBu",
        "colorbar_label": "DPF* (5–95th percentile)",
        "template": "plotly_dark",
        "tickvals": [-0.5, 0.0, 0.5],
        "ticktext": ["−0.5", "0", "0.5"],
    },
    show_two_sides=True,            # lateral and medial views side by side
)

# Add interactive vertex-index hover on both panels
hover_text = [f"v{i}" for i in range(mesh.vertices.shape[0])]
trace_hover = splt.plot_points(
    mesh.vertices,
    text=hover_text,
    marker={"size": 2, "color": "rgba(0,0,0,0)"},   # invisible markers
)
fig3.add_trace(trace_hover, row=1, col=1)
fig3.add_trace(trace_hover, row=1, col=2)
fig3.show()
fig3

# %%
###############################################################################
# Part 5 – plot_points: scatter overlay
###############################################################################
# Highlight specific vertices (e.g. local DPF* minima) on the mesh.

n_top = 20
top_idx = np.argsort(dpf)[:n_top]       # deepest DPF* vertices
top_coords = mesh.vertices[top_idx]

# Shift the markers 1 mm above the surface so they are visible
shifted = splt.coords_outward_shift(top_idx.tolist(), mesh, out_shift=1.0)
print(f"\nTop {n_top} deepest DPF* vertices:")
print(f"  indices: {top_idx[:5]} ...")
print(f"  raw z:     {mesh.vertices[top_idx[:5], 2].round(2)}")
print(f"  shifted z: {shifted[:5, 2].round(2)}")

trace_top = splt.plot_points(
    shifted,
    text=[f"v{i}  DPF*={dpf[i]:.3f}" for i in top_idx],
    marker={"size": 8, "color": "blue", "symbol": "diamond",
            "line": {"color": "white", "width": 1}},
)
fig4 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "title": f"Top {n_top} deepest DPF* vertices (blue diamonds)"},
    intensity_data={"values": dpf, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig4.add_trace(trace_top)
fig4.show()
fig4

# %%
###############################################################################
# Part 6 – plot_graph_on_mesh: sulcal graph overlay
###############################################################################
# Run the watershed to get a sulcal graph, then overlay it on the mesh.

import slam.sulcal_graph as ssg
import slam.watershed as swat

_, dpf_ws, voronoi = swat.compute_mesh_features(mesh)
basins, ridges, adjacency = swat.watershed(mesh, voronoi, dpf_ws, 0, 0, 0)
graph = ssg.get_sulcal_graph(adjacency, basins, ridges)

print(f"\nSulcal graph: {graph.number_of_nodes()} nodes, "
      f"{graph.number_of_edges()} edges")

# Fig 5a: graph without ridge markers
fig5a = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.5,
               "title": "Sulcal graph (pits=red, edges=black)"},
    intensity_data={"values": dpf_ws, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig5a = splt.plot_graph_on_mesh(
    graph, mesh,
    vertex_index_attribute="pit_index",
    out_shift=0.5,
    show_edge_ridge=False,
    fig=fig5a,
)
fig5a.show()
fig5a

# %%
# Fig 5b: graph with ridge markers (white diamonds)
fig5b = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.5,
               "title": "Sulcal graph (pits=red, ridges=white, edges=black)"},
    intensity_data={"values": dpf_ws, "mode": "vertex"},
    display_settings={"colorbar_label": "DPF*"},
)
fig5b = splt.plot_graph_on_mesh(
    graph, mesh,
    vertex_index_attribute="pit_index",
    out_shift=0.5,
    show_edge_ridge=True,
    fig=fig5b,
)
fig5b.show()
fig5b

# %%
###############################################################################
# Part 7 – plot_graph: standalone 3-D graph with 3-D coordinates
###############################################################################
# Attach 3-D vertex coordinates to graph nodes then plot the graph alone.

import plotly.graph_objects as go

graph = ssg.add_coords_attribute(
    graph, mesh, attribute_vert_index="pit_index",
    new_attribute_key="3dcoords")

fig6 = splt.plot_graph(
    graph,
    coords_attribute="3dcoords",
    marker={"size": 6, "color": "red"},
)
fig6.update_layout(title="Sulcal graph (standalone)")
fig6.show()
fig6
