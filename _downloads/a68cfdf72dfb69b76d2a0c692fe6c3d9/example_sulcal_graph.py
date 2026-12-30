"""
.. _example_sulcal_graph:

===================================
Sulcal graph construction in SLAM
===================================

This example demonstrates the full pipeline for building and analysing a
sulcal graph from a cortical surface mesh using the Depth Potential Function
(DPF*, Auzias 2015):

1. **Fast path** – ``extract_sulcal_graph`` runs the full watershed in one
   call and returns both the graph *and* four vertex textures.
2. **Explicit path** – ``compute_mesh_features`` → ``watershed`` →
   ``get_sulcal_graph`` gives full control over thresholds.
3. **Node / edge attributes** – pit depth, basin area, Euclidean & geodesic
   inter-pit distances.
4. **Cross-subject projection** – ``vertex_index_interpolation`` maps pits
   onto a target spherical mesh via nearest-neighbour lookup.
5. **Visualisation** – histograms of graph attributes and 3-D mesh overlays.
"""

# Authors:
# Lucile Hashimoto <lucile-hashimoto>
# Guillaume Auzias <guillaume.auzias@univ-amu.fr>

# License: MIT
# sphinx_gallery_thumbnail_number = 2

# %%
###############################################################################
# Part 1 – Imports and data loading
###############################################################################
import time
import warnings

import networkx as nx
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import slam.io as sio
import slam.plot as splt
import slam.remeshing as srem
import slam.sulcal_graph as ssg
import slam.watershed as swat

# -------------------------------------------------------------------------
# Mesh and DPF texture
# -------------------------------------------------------------------------
path_to_mesh = "../examples/data/example_mesh.gii"
path_to_texture = "../examples/data/example_texture.gii"
path_to_mask = None          # set to a .gii path to exclude the cingular pole

mesh = sio.load_mesh(path_to_mesh)
texture = sio.load_texture(path_to_texture)
dpf = np.array(texture.darray[0])

mask = sio.load_texture(path_to_mask).darray[0] if path_to_mask else None

n_vert = mesh.vertices.shape[0]
n_face = mesh.faces.shape[0]
print(f"Mesh: {n_vert} vertices, {n_face} faces")
print(f"DPF range: [{dpf.min():.4f}, {dpf.max():.4f}]")

# Watershed thresholds (no merging → all basins kept)
thresh_dist_perc = 0
thresh_ridge = 0
thresh_area_perc = 0

# %%
###############################################################################
# Part 2 – Fast path: extract_sulcal_graph
###############################################################################
# ``extract_sulcal_graph`` is the one-stop wrapper: it calls
# ``compute_mesh_features``, ``watershed``, ``get_sulcal_graph`` and
# ``get_textures_from_graph`` in sequence, returning the graph *and* the four
# vertex textures that Fix 3 of the code review made available.

print("\n--- Part 2: extract_sulcal_graph (fast path) ---")
g_fast, atex_labels, atex_pits, atex_ridges, atex_boundaries = (
    ssg.extract_sulcal_graph(
        mesh,
        thresh_dist_perc=thresh_dist_perc,
        thresh_ridge=thresh_ridge,
        thresh_area_perc=thresh_area_perc,
        mask=mask,
    )
)

print(f"Graph: {g_fast.number_of_nodes()} nodes (basins), "
      f"{g_fast.number_of_edges()} edges (ridges)")
print(f"Texture shapes — labels:{atex_labels.shape}  pits:{atex_pits.shape}  "
      f"ridges:{atex_ridges.shape}  boundaries:{atex_boundaries.shape}")
print(f"Pit vertices (atex_pits==1): {int(atex_pits.sum())}")
print(f"Ridge vertices (atex_ridges==1): {int(atex_ridges.sum())}")
print(f"Boundary vertices (atex_boundaries==1): {int(atex_boundaries.sum())}")

# Invariant: pits and ridge vertices must be disjoint
overlap = int(np.sum((atex_pits == 1) & (atex_ridges == 1)))
print(f"Pit / ridge vertex overlap (must be 0): {overlap}")
assert overlap == 0, "Pit/ridge overlap detected – check watershed fixes!"

# %%
###############################################################################
# Part 3 – Explicit path: full control over watershed
###############################################################################
# Using the individual functions lets you inspect intermediate outputs.

print("\n--- Part 3: explicit watershed path ---")
mean_curvature, dpf_ws, voronoi = swat.compute_mesh_features(mesh)

t0 = time.time()
basins, ridges, adjacency = swat.watershed(
    mesh, voronoi, dpf_ws,
    thresh_dist_perc, thresh_ridge, thresh_area_perc,
    mask,
)
print(f"Watershed: {len(basins)} basins, {len(ridges)} ridges  "
      f"({time.time()-t0:.2f} s)")

g = ssg.get_sulcal_graph(adjacency, basins, ridges)

# -------------------------------------------------------------------------
# Cross-check: textures from explicit path must match fast path
# -------------------------------------------------------------------------
atex_labels_g, atex_pits_g, atex_ridges_g, atex_boundaries_g = (
    ssg.get_textures_from_graph(g, mesh)
)
ridge_max_diff = np.max(np.abs(atex_ridges - atex_ridges_g))
print(f"Max |ridge texture fast − explicit|: {ridge_max_diff:.6f}  (must be 0)")
assert ridge_max_diff == 0, "Texture mismatch between fast and explicit paths!"

# %%
###############################################################################
# Part 4 – Enrich graph with attributes
###############################################################################

print("\n--- Part 4: graph attribute enrichment ---")

# -- Node attributes --
g = ssg.add_node_attribute_from_texture(g, dpf_ws, attribute_name='pit_depth')
g = ssg.add_mean_value_to_nodes(g, dpf_ws, attribute_name='basin_mean_depth')
print("Node attribute keys:", list(g.nodes[0].keys()))

# -- Edge attributes --
g = ssg.add_edge_attribute_from_texture(g, dpf_ws, attribute_name='ridge_depth_dpf')

t0 = time.time()
g = ssg.add_edge_attribute_euclidian_distances(g, mesh)
print(f"Euclidean distances: {time.time()-t0:.3f} s")

t0 = time.time()
g = ssg.add_edge_attribute_geodesic_distances(g, mesh)
print(f"Geodesic distances:  {time.time()-t0:.3f} s")

first_edge = list(g.edges)[0]
print("Edge attribute keys:", list(g.edges[first_edge].keys()))

# -- Collect arrays for plots --
nodes_pit_depth = np.array(list(
    nx.get_node_attributes(g, "pit_depth").values()))
nodes_basin_area = np.array(list(
    nx.get_node_attributes(g, "basin_area").values()))
nodes_basin_label = np.array(list(
    nx.get_node_attributes(g, "basin_label").values()))
nodes_basin_mean_depth = np.array(list(
    nx.get_node_attributes(g, "basin_mean_depth").values()))

edges_ridge_depth = np.array(list(
    nx.get_edge_attributes(g, "ridge_depth").values()))
edges_ridge_height_min = np.array(list(
    nx.get_edge_attributes(g, "ridge_height_min").values()))
edges_ridge_height_max = np.array(list(
    nx.get_edge_attributes(g, "ridge_height_max").values()))
diff_ridge_height = edges_ridge_height_max - edges_ridge_height_min

edges_eucl_dist = np.array(list(
    nx.get_edge_attributes(g, "euclidian_distance_btw_pits").values()))
edges_geo_dist = np.array(list(
    nx.get_edge_attributes(g, "geodesic_distance_btw_pits").values()))

# -- Print summary table --
print("\nNode attribute summary")
print(f"  {'Attribute':<25} {'min':>8} {'mean':>8} {'max':>8}")
for name, arr in [("pit_depth", nodes_pit_depth),
                  ("basin_area", nodes_basin_area),
                  ("basin_mean_depth", nodes_basin_mean_depth)]:
    print(f"  {name:<25} {arr.min():8.4f} {arr.mean():8.4f} {arr.max():8.4f}")

print("\nEdge attribute summary")
print(f"  {'Attribute':<30} {'min':>8} {'mean':>8} {'max':>8}")
for name, arr in [("ridge_depth", edges_ridge_depth),
                  ("ridge_height_min", edges_ridge_height_min),
                  ("ridge_height_max", edges_ridge_height_max),
                  ("diff_ridge_height", diff_ridge_height),
                  ("eucl_dist_btw_pits", edges_eucl_dist),
                  ("geo_dist_btw_pits", edges_geo_dist)]:
    print(f"  {name:<30} {arr.min():8.4f} {arr.mean():8.4f} {arr.max():8.4f}")

# %%
###############################################################################
# Part 5 – Geodesic vs Euclidean distance scatter
###############################################################################

fig_geo_vs_eucl = go.Figure(data=[go.Scatter(
    x=edges_geo_dist,
    y=edges_eucl_dist,
    mode='markers',
    marker=dict(color='steelblue', size=5, opacity=0.7,
                line=dict(color='white', width=0.5)),
    name='ridge pairs',
)])
# Diagonal reference line (geo ≥ eucl always)
dmax = max(edges_geo_dist.max(), edges_eucl_dist.max())
fig_geo_vs_eucl.add_trace(go.Scatter(
    x=[0, dmax], y=[0, dmax],
    mode='lines',
    line=dict(color='red', dash='dash', width=1),
    name='geo = eucl',
))
fig_geo_vs_eucl.update_layout(
    title='Geodesic vs Euclidean inter-pit distance',
    xaxis_title='Geodesic distance (mm)',
    yaxis_title='Euclidean distance (mm)',
    legend=dict(x=0.02, y=0.98),
)
fig_geo_vs_eucl.show()
fig_geo_vs_eucl

# %%
###############################################################################
# Part 6 – Attribute distribution dashboard (8 panels)
###############################################################################


def _hist(values, title, xlabel, color):
    return go.Histogram(
        x=values, nbinsx=12,
        histnorm='probability density',
        marker_color=color, opacity=0.7,
        name=title,
    )


fig_dist = make_subplots(
    rows=2, cols=4,
    subplot_titles=[
        'Pit depth (DPF*)', 'Basin area (mm²)',
        'Basin mean depth', 'Pit depth vs area',
        'Ridge depth (DPF*)', 'Ridge height min',
        'Ridge height max', 'Δ ridge height',
    ],
)

# Row 1: node attributes
fig_dist.add_trace(_hist(nodes_pit_depth, 'pit_depth', 'DPF*', 'royalblue'),
                   row=1, col=1)
fig_dist.add_trace(_hist(nodes_basin_area, 'basin_area', 'mm²', 'seagreen'),
                   row=1, col=2)
fig_dist.add_trace(_hist(nodes_basin_mean_depth, 'basin_mean_depth', 'DPF*', 'darkorange'),
                   row=1, col=3)
fig_dist.add_trace(go.Scatter(
    x=nodes_basin_area, y=nodes_pit_depth,
    mode='markers',
    marker=dict(color='crimson', size=4, opacity=0.6),
    name='pit_depth vs basin_area',
), row=1, col=4)

# Row 2: edge attributes
fig_dist.add_trace(_hist(edges_ridge_depth, 'ridge_depth', 'DPF*', 'gold'),
                   row=2, col=1)
fig_dist.add_trace(_hist(edges_ridge_height_min, 'h_min', 'DPF*', 'mediumturquoise'),
                   row=2, col=2)
fig_dist.add_trace(_hist(edges_ridge_height_max, 'h_max', 'DPF*', 'mediumpurple'),
                   row=2, col=3)
fig_dist.add_trace(_hist(diff_ridge_height, 'Δh', 'DPF*', 'mediumspringgreen'),
                   row=2, col=4)

fig_dist.update_layout(
    title_text='Sulcal graph attribute distributions',
    height=600, showlegend=False,
)
# Axis labels
for col, xlabel in enumerate(['DPF*', 'mm²', 'DPF*', 'mm²'], start=1):
    fig_dist.update_xaxes(title_text=xlabel, row=1, col=col)
for col, xlabel in enumerate(['DPF*', 'DPF*', 'DPF*', 'DPF*'], start=1):
    fig_dist.update_xaxes(title_text=xlabel, row=2, col=col)
fig_dist.show()
fig_dist

# %%
###############################################################################
# Part 7 – Cross-subject projection via spherical registration
###############################################################################

print("\n--- Part 7: cross-subject projection ---")

source_spherical_mesh_file = "../examples/data/example_mesh_spherical.gii"
source_spherical_mesh = sio.load_mesh(source_spherical_mesh_file)
target_mesh_file = "../examples/data/example_mesh_2.gii"
target_mesh = sio.load_mesh(target_mesh_file)
target_spherical_mesh_file = "../examples/data/example_mesh_2_spherical.gii"
target_spherical_mesh = sio.load_mesh(target_spherical_mesh_file)

# Attach 3-D coordinates to nodes for source and target spheres
g = ssg.add_coords_attribute(
    g, mesh,
    attribute_vert_index='pit_index',
    new_attribute_key='3dcoords',
)
g = ssg.add_coords_attribute(
    g, source_spherical_mesh,
    attribute_vert_index='pit_index',
    new_attribute_key='sphere_3dcoords',
)

# Map pits onto target sphere using nearest-neighbour interpolation
g = ssg.vertex_index_interpolation(
    g, target_spherical_mesh,
    graph_spherical_coords_attribute='sphere_3dcoords',
    interpolated_attribute='interpolated_pits_index',
)
g = ssg.add_coords_attribute(
    g, target_spherical_mesh,
    attribute_vert_index='interpolated_pits_index',
    new_attribute_key='target_sphere_3dcoords',
)
g = ssg.add_coords_attribute(
    g, target_mesh,
    attribute_vert_index='interpolated_pits_index',
    new_attribute_key='target_mesh_3dcoords',
)

interp_pits_inds = np.array(list(
    nx.get_node_attributes(g, 'interpolated_pits_index').values()))
print(f"Nodes: {g.number_of_nodes()}  |  Edges: {g.number_of_edges()}")
print(f"Source pit indices range:  "
      f"[{np.array(list(nx.get_node_attributes(g, 'pit_index').values())).min()}, "
      f"{np.array(list(nx.get_node_attributes(g, 'pit_index').values())).max()}]")
print(f"Interpolated pit indices range:  "
      f"[{interp_pits_inds.min()}, {interp_pits_inds.max()}]")

# Reproject DPF from source to target sphere for texture overlay
interpolated_dpf = srem.texture_spherical_interpolation_nearest_neighbor(
    source_spherical_mesh, target_spherical_mesh, dpf_ws)

# %%
###############################################################################
# Part 8 – 3-D visualisations
###############################################################################

out_shift = 0.5  # mm above mesh surface for graph overlays

# -- Fig 1: source mesh + sulcal graph (pits, ridges, edges) --
tex_plot = dpf_ws.copy()
tex_plot[atex_boundaries == 1] = dpf_ws.min()

fig1 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.5, "title": "Source mesh – boundaries"},
    intensity_data={"values": tex_plot, "mode": "vertex"},
)
fig1 = splt.plot_graph_on_mesh(
    g, mesh, vertex_index_attribute='pit_index',
    out_shift=out_shift, show_edge_ridge=True, fig=fig1,
)
fig1.show()
fig1

# %%
# -- Fig 2: ridge vertices coloured by Δ ridge height --
fig2 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.5, "title": "Source mesh – Δ ridge height"},
    intensity_data={"values": tex_plot, "mode": "vertex"},
)
fig2 = splt.plot_graph_on_mesh(
    g, mesh, vertex_index_attribute='pit_index',
    out_shift=out_shift, show_edge_ridge=True, fig=fig2,
)
ridge_coords = splt.coords_outward_shift(
    list(nx.get_edge_attributes(g, 'ridge_index').values()),
    mesh, out_shift=out_shift,
)
trace_ridges = splt.plot_points(
    ridge_coords,
    marker={"size": 6, "color": diff_ridge_height,
            "colorscale": "Viridis",
            "colorbar": {"title": "Δ ridge height", "thickness": 12},
            "symbol": "diamond",
            "line": {"color": "black", "width": 1}},
)
fig2.add_trace(trace_ridges)
fig2.show()
fig2

# %%
# -- Fig 3: source mesh + graph, raw DPF overlay --
fig3 = splt.plot_mesh(
    mesh_data={"vertices": mesh.vertices, "faces": mesh.faces,
               "opacity": 0.5, "title": "Source mesh – DPF"},
    intensity_data={"values": dpf_ws, "mode": "vertex"},
)
fig3 = splt.plot_graph_on_mesh(
    g, mesh, vertex_index_attribute='pit_index',
    out_shift=out_shift, show_edge_ridge=False, fig=fig3,
)
fig3.show()
fig3

# %%
# -- Fig 4: source spherical mesh + source pit locations --
pits_coords_sphere = np.array(
    list(nx.get_node_attributes(g, 'sphere_3dcoords').values()))
fig4 = splt.plot_mesh(
    mesh_data={"vertices": source_spherical_mesh.vertices,
               "faces": source_spherical_mesh.faces,
               "title": "Source sphere – pit locations"},
    intensity_data={"values": dpf_ws, "mode": "vertex"},
)
fig4.add_trace(splt.plot_points(
    pits_coords_sphere,
    marker={"size": 6, "color": "red", "symbol": "square",
            "opacity": 0.8, "line": {"color": "black", "width": 2}},
))
fig4.show()
fig4

# %%
# -- Fig 5: target spherical mesh – source (red) & interpolated (violet) pits --
pits_coords_target_sphere = np.array(
    list(nx.get_node_attributes(g, 'target_sphere_3dcoords').values()))
fig5 = splt.plot_mesh(
    mesh_data={"vertices": target_spherical_mesh.vertices,
               "faces": target_spherical_mesh.faces,
               "title": "Target sphere – source (red) vs interpolated (violet) pits"},
    intensity_data={"values": interpolated_dpf, "mode": "vertex"},
)
fig5.add_trace(splt.plot_points(
    pits_coords_sphere,
    marker={"size": 6, "color": "red", "symbol": "square",
            "opacity": 0.8, "line": {"color": "black", "width": 2}},
))
fig5.add_trace(splt.plot_points(
    pits_coords_target_sphere,
    marker={"size": 6, "color": "violet", "symbol": "square",
            "opacity": 0.8, "line": {"color": "black", "width": 2}},
))
fig5.show()
fig5

# %%
# -- Fig 6: target mesh – interpolated pits --
pits_coords_target_mesh = np.array(
    list(nx.get_node_attributes(g, 'target_mesh_3dcoords').values()))
fig6 = splt.plot_mesh(
    mesh_data={"vertices": target_mesh.vertices,
               "faces": target_mesh.faces,
               "title": "Target mesh – interpolated pits"},
    intensity_data={"values": interpolated_dpf, "mode": "vertex"},
)
fig6.add_trace(splt.plot_points(
    pits_coords_target_mesh,
    marker={"size": 6, "color": "violet", "symbol": "square",
            "opacity": 0.8, "line": {"color": "black", "width": 2}},
))
fig6.show()
fig6
